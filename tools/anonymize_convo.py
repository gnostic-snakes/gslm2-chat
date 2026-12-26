"""Anonymize the human user's turns in a saved GSLM2 conversation using VoxCPM2 Voice Design + faster-whisper.

Keeps every GSLM2 AI reply (turn_XX_ai.wav) 100% untouched while re-speaking all user turns
in a brand-new synthetic voice described in plain English (e.g. "a burly grumbly man",
"a warm gentle woman"). Outputs both WAV and MP3 ready for sharing.

Optional tool — install in a separate Python venv:
  pip install voxcpm faster-whisper soundfile torchaudio
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import secrets
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

TARGET_SR = 16000
ANCHOR_TEXT = "Hey there, I was just thinking we could have a nice casual chat today and see where it goes."


def normalize_path(p: str) -> Path:
    if len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        rest = p[2:].replace("\\", "/")
        return Path(f"/mnt/{drive}{rest}")
    return Path(p)


def slugify(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (s[:max_len] or "custom_voice").strip("_")


def trim_edges(wav: np.ndarray, sr: int, keep_pad_s: float = 0.08) -> np.ndarray:
    win = max(1, int(0.02 * sr))
    n_frames = len(wav) // win
    if n_frames < 4:
        return wav
    frames = wav[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    peak = float(np.max(rms))
    if peak < 1e-4:
        return wav
    active = np.where(rms >= max(0.004, peak * 0.03))[0]
    if len(active) == 0:
        return wav
    start = max(0, int(active[0] * win - keep_pad_s * sr))
    end = min(len(wav), int((active[-1] + 1) * win + keep_pad_s * sr))
    return wav[start:end]


def rms_level(wav: np.ndarray) -> float:
    return float(np.sqrt(np.mean(wav**2) + 1e-12)) if len(wav) else 0.0


def match_rms(wav: np.ndarray, target_rms: float) -> np.ndarray:
    cur = rms_level(wav)
    if cur < 1e-5 or target_rms < 1e-5:
        return wav
    gain = np.clip(target_rms / cur, 0.25, 3.0)
    out = wav * float(gain)
    peak = float(np.max(np.abs(out)))
    if peak > 0.96:
        out = out * (0.96 / peak)
    return out.astype(np.float32)


def crossfade_concat(a: np.ndarray, b: np.ndarray, fade_samples: int = 320) -> np.ndarray:
    if len(a) == 0:
        return b
    if len(b) == 0:
        return a
    fade = min(fade_samples, len(a) // 4, len(b) // 4)
    if fade <= 0:
        return np.concatenate([a, b])
    ramp_out = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    ramp_in = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    mid = a[-fade:] * ramp_out + b[:fade] * ramp_in
    return np.concatenate([a[:-fade], mid, b[fade:]])


def resample_to_16k(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if orig_sr == TARGET_SR:
        return wav.astype(np.float32)
    t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    return AF.resample(t, orig_freq=orig_sr, new_freq=TARGET_SR).numpy().astype(np.float32)


def transcribe_user_turns(turns: list[dict], whisper_model_name: str) -> list[dict]:
    from faster_whisper import WhisperModel

    print(f"[ASR] Loading faster-whisper ({whisper_model_name}) on CPU...", flush=True)
    asr = WhisperModel(whisper_model_name, device="cpu", compute_type="int8")
    out = []
    for t in turns:
        u_wav = normalize_path(t["user_wav"])
        u_data, u_sr = sf.read(u_wav, dtype="float32")
        u_16k = resample_to_16k(u_data, u_sr)
        segments, _ = asr.transcribe(u_16k, language="en", vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        print(f"[ASR]   Turn {t['turn']:02d}: {text!r}", flush=True)
        out.append({"turn": int(t["turn"]), "text": text})
    del asr
    gc.collect()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Anonymize user voice in a GSLM2 conversation with VoxCPM2.")
    parser.add_argument("--convo-dir", type=Path, required=True, help="Conversation directory containing session.json")
    parser.add_argument(
        "--voice",
        type=str,
        default="a warm friendly young man, relaxed conversational tone",
        help="VoxCPM2 Voice Design description",
    )
    parser.add_argument(
        "--voxcpm-model",
        type=str,
        default="openbmb/VoxCPM2",
        help="Local VoxCPM2 directory or Hugging Face repo ID (default: openbmb/VoxCPM2)",
    )
    parser.add_argument("--out-name", type=str, default="", help="Optional output subfolder name inside anonymized/")
    parser.add_argument("--whisper-model", type=str, default="base.en")
    parser.add_argument("--use-existing-transcripts", action="store_true")
    parser.add_argument("--dry-run-transcribe", action="store_true")
    parser.add_argument("--no-consistent-voice", action="store_true")
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=-1)
    args = parser.parse_args()

    session_file = args.convo_dir / "session.json"
    if not session_file.exists():
        raise FileNotFoundError(f"session.json not found in {args.convo_dir}")

    session = json.loads(session_file.read_text(encoding="utf-8"))
    turns: list[dict] = session.get("turns", [])
    if not turns:
        raise ValueError(f"No turns found in {session_file}")

    anon_root = args.convo_dir / "anonymized"
    anon_root.mkdir(parents=True, exist_ok=True)
    transcripts_file = anon_root / "user_transcripts.json"

    if args.use_existing_transcripts and transcripts_file.exists():
        transcripts = json.loads(transcripts_file.read_text(encoding="utf-8"))
    else:
        transcripts = transcribe_user_turns(turns, args.whisper_model)
        transcripts_file.write_text(json.dumps(transcripts, indent=2), encoding="utf-8")

    if args.dry_run_transcribe:
        print(f"[Done] Transcripts saved to {transcripts_file}")
        return

    text_by_turn = {int(x["turn"]): str(x["text"]).strip() for x in transcripts}
    seed = secrets.randbelow(2**31 - 1000) if args.seed < 0 else args.seed
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))

    out_dir = anon_root / (args.out_name.strip() or slugify(args.voice))
    out_dir.mkdir(parents=True, exist_ok=True)

    from voxcpm import VoxCPM

    print(f"[VoxCPM2] Loading {args.voxcpm_model} (seed={seed})...", flush=True)
    t0 = time.time()
    model = VoxCPM.from_pretrained(args.voxcpm_model, load_denoiser=False)
    vox_sr = int(model.tts_model.sample_rate)
    print(f"[VoxCPM2] Ready in {time.time() - t0:.2f}s ({vox_sr} Hz).", flush=True)

    voice_desc = args.voice.strip().strip("()")
    anchor_wav_path = out_dir / "designed_voice_anchor.wav"

    if not args.no_consistent_voice:
        anchor_audio = model.generate(
            text=f"({voice_desc}){ANCHOR_TEXT}",
            cfg_value=args.cfg_value,
            inference_timesteps=args.steps,
        )
        sf.write(anchor_wav_path, anchor_audio, vox_sr)

    ai_wavs: list[np.ndarray] = []
    for t in turns:
        a_data, a_sr = sf.read(normalize_path(t["ai_wav"]), dtype="float32")
        ai_wavs.append(resample_to_16k(a_data, a_sr))
    target_rms = float(np.median([rms_level(w) for w in ai_wavs if len(w) > 0])) or 0.08

    pause = np.zeros(int(0.20 * TARGET_SR), dtype=np.float32)
    stitched = np.zeros(0, dtype=np.float32)

    for idx, t in enumerate(turns):
        tnum = int(t["turn"])
        spoken = text_by_turn.get(tnum, "").strip()
        user_out_wav = out_dir / f"turn_{tnum:02d}_user_anon.wav"

        if not spoken:
            u_16k = np.zeros(int(0.5 * TARGET_SR), dtype=np.float32)
        else:
            if args.no_consistent_voice:
                raw_wav = model.generate(
                    text=f"({voice_desc}){spoken}",
                    cfg_value=args.cfg_value,
                    inference_timesteps=args.steps,
                )
            else:
                raw_wav = model.generate(
                    text=spoken,
                    prompt_wav_path=str(anchor_wav_path),
                    prompt_text=ANCHOR_TEXT,
                    reference_wav_path=str(anchor_wav_path),
                    cfg_value=args.cfg_value,
                    inference_timesteps=args.steps,
                )
            u_16k = match_rms(trim_edges(resample_to_16k(raw_wav, vox_sr), TARGET_SR, keep_pad_s=0.07), target_rms)

        sf.write(user_out_wav, u_16k, TARGET_SR)
        if len(stitched) > 0:
            stitched = np.concatenate([stitched, pause])
        stitched = crossfade_concat(stitched, u_16k, fade_samples=240)
        stitched = np.concatenate([stitched, np.zeros(int(0.14 * TARGET_SR), dtype=np.float32)])
        stitched = crossfade_concat(stitched, ai_wavs[idx], fade_samples=320)

    out_wav = out_dir / "anonymized_conversation.wav"
    out_mp3 = out_dir / "anonymized_conversation.mp3"
    sf.write(out_wav, stitched, TARGET_SR)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(out_wav), "-b:a", "192k", str(out_mp3)],
            check=True,
        )
    except Exception:
        pass
    print(f"[Done] Saved anonymized conversation ({len(stitched) / TARGET_SR:.2f}s) -> {out_wav}", flush=True)


if __name__ == "__main__":
    main()
