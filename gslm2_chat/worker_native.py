"""Persistent CPU worker (gslm2 native env) for fast SpidR 2.0 encoding and Duration+HiFi-GAN vocoding.

Runs strictly on CPU (~1.6 GB RAM, 0 MiB VRAM) so GSLM2-6.5B can stay permanently resident on GPU.
Communicates via strict JSON lines on stdin/stdout; all logs go to stderr.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from gslm2.duration.predict import expand_streams, load_duration_predictor, predict_durations
from gslm2.encoder.config import SpidRConfig
from gslm2.encoder.data.collators import conv_length
from gslm2.encoder.data.masking.speech import build_attention_mask
from gslm2.encoder.models import build_model
from gslm2.shared.audio_io import normalize_waveform
from gslm2.shared.units import cross_stream_run_length_encode
from gslm2.vocoder.model import SAMPLE_RATE, UnitVocoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gslm2_chat.paths import get_duration_checkpoint, get_spidr_checkpoint, get_vocoder_checkpoint  # noqa: E402

LAYERS = [5, 6, 7, 8, 9, 10]
HOP_SAMPLES = 320  # 20ms @ 16 kHz


def _log(msg: str) -> None:
    print(f"[Native] {msg}", file=sys.stderr, flush=True)


def _send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def trim_and_pad_audio(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    keep_lead_sec: float = 0.12,
    keep_tail_sec: float = 0.25,
    pad_end_sec: float = 0.22,
) -> np.ndarray:
    """Trim dead air at recording edges while keeping a crisp natural pause at the end of a turn."""
    if len(wav) < int(0.3 * sr):
        return wav
    win = int(0.02 * sr)
    n_frames = len(wav) // win
    if n_frames < 5:
        return wav
    frames = wav[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    peak = float(np.max(rms))
    if peak < 1e-4:
        return wav
    thresh = max(0.006, peak * 0.04)
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return wav

    start_sample = max(0, int(active[0] * win - keep_lead_sec * sr))
    end_sample = min(len(wav), int((active[-1] + 1) * win + keep_tail_sec * sr))
    trimmed = wav[start_sample:end_sample]
    tail_pad = np.zeros(int(pad_end_sec * sr), dtype=np.float32)
    return np.concatenate([trimmed, tail_pad])


def load_as_16k_mono(audio_path: Path, out_wav: Path, trim_silence: bool = True, pad_end_sec: float = 0.22) -> np.ndarray:
    """Decode any audio format (wav, webm, ogg, mp3, m4a...) to 16 kHz mono PCM via ffmpeg."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_wav.with_suffix(".raw16k.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(tmp_wav),
    ]
    subprocess.run(cmd, check=True)
    data, sr = sf.read(tmp_wav, dtype="float32")
    try:
        tmp_wav.unlink(missing_ok=True)
    except OSError:
        pass
    if data.ndim > 1:
        data = data.mean(axis=1)
    assert sr == SAMPLE_RATE, f"Expected {SAMPLE_RATE} Hz, got {sr}"
    if trim_silence:
        data = trim_and_pad_audio(data, sr=SAMPLE_RATE, pad_end_sec=pad_end_sec)
    sf.write(out_wav, data, SAMPLE_RATE)
    return data


def find_pause_snap_step(
    reply_audio: np.ndarray,
    reply_durs: list[int],
    min_keep_frac: float = 0.50,
    search_tail_frac: float = 0.40,
    pause_ms: int = 180,
) -> tuple[int, int] | None:
    """Find a clean natural pause near the end of reply_audio and map it to a dedup unit boundary."""
    n_samples = len(reply_audio)
    if n_samples < int(2.8 * SAMPLE_RATE) or len(reply_durs) < 10:
        return None
    win = HOP_SAMPLES
    n_frames = n_samples // win
    if n_frames < 20:
        return None
    frames = reply_audio[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    peak = float(np.percentile(rms, 95))
    if peak < 1e-3:
        return None
    thresh = max(0.008, peak * 0.05)
    quiet = rms < thresh
    min_pause_frames = max(4, pause_ms // 20)
    min_frame = max(1, int(n_frames * max(min_keep_frac, 1.0 - search_tail_frac)))
    max_frame = n_frames - 4

    run_len = 0
    best_frame = None
    for idx in range(max_frame, min_frame - 1, -1):
        if quiet[idx]:
            run_len += 1
        else:
            if run_len >= min_pause_frames:
                best_frame = idx + 1 + min(4, run_len // 2)
                break
            run_len = 0
    if best_frame is None and run_len >= min_pause_frames:
        best_frame = min_frame + min(4, run_len // 2)
    if best_frame is None:
        return None

    cum = np.cumsum(reply_durs)
    cut_step = max(1, min(len(reply_durs), int(np.searchsorted(cum, best_frame, side="right"))))
    actual_frame = int(cum[cut_step - 1])
    cut_sample = min(n_samples, actual_frame * HOP_SAMPLES)
    if cut_sample < int(n_samples * min_keep_frac) or (n_samples - cut_sample) < int(0.15 * SAMPLE_RATE):
        return None
    return cut_step, cut_sample


@torch.inference_mode()
def main() -> None:
    device = torch.device("cpu")
    spidr_ckpt = get_spidr_checkpoint()
    dur_ckpt = get_duration_checkpoint()
    voc_ckpt = get_vocoder_checkpoint()

    t0 = time.time()
    _log(f"Loading SpidR 2.0 + DurationPredictor + UnitVocoder on CPU...")
    spidr = build_model(model_type="spidr", checkpoint=spidr_ckpt).to(device).eval()
    predictor, pred_cfg = load_duration_predictor(dur_ckpt, device)
    vocoder = UnitVocoder.from_pretrained(voc_ckpt).eval().to(device)
    log_duration = bool(pred_cfg.get("log_duration", True))
    conv_cfg = SpidRConfig().extractor_conv_layer_config
    load_sec = time.time() - t0
    _log(f"Ready in {load_sec:.2f}s (CPU-only, 0 MiB VRAM).")
    _send({"ready": True, "load_seconds": round(load_sec, 2)})

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = req.get("cmd")

                if cmd == "shutdown":
                    _send({"ok": True, "cmd": "shutdown"})
                    break

                elif cmd == "encode":
                    t1 = time.time()
                    audio_path = Path(req["audio_path"])
                    out_wav = Path(req["out_wav"])
                    trim_silence = bool(req.get("trim_silence", True))
                    pad_end_sec = float(req.get("pad_end_sec", 0.22))

                    data = load_as_16k_mono(audio_path, out_wav, trim_silence=trim_silence, pad_end_sec=pad_end_sec)
                    duration_sec = len(data) / SAMPLE_RATE
                    if duration_sec < 0.2:
                        raise ValueError(f"Recording is too short ({duration_sec:.2f}s). Speak for at least 0.3s.")

                    waveform = torch.from_numpy(data)
                    norm_wav = normalize_waveform(waveform.unsqueeze(0)).to(device)
                    lengths = torch.tensor([norm_wav.shape[1]], dtype=torch.long, device=device)
                    c_lens = conv_length(conv_cfg, lengths)
                    attn_mask = build_attention_mask(c_lens)
                    onehots = spidr.get_codebooks(norm_wav, attention_mask=attn_mask, layers=LAYERS, onehot=True)

                    frame_count = int(c_lens[0].item())
                    full_streams: list[list[int]] = []
                    for layer in LAYERS:
                        codes = onehots[layer - 1].argmax(dim=-1)
                        if codes.ndim == 2:
                            codes = codes[0]
                        full_streams.append(codes[:frame_count].tolist())

                    dedup_streams, dedup_durs = cross_stream_run_length_encode(full_streams)
                    elapsed = time.time() - t1
                    _log(f"Encoded {duration_sec:.2f}s -> {len(dedup_streams[0])} dedup steps in {elapsed:.2f}s.")
                    _send(
                        {
                            "ok": True,
                            "cmd": "encode",
                            "duration_seconds": round(duration_sec, 3),
                            "prompt_frames": frame_count,
                            "dedup_len": len(dedup_streams[0]),
                            "full_streams": full_streams,
                            "dedup_streams": dedup_streams,
                            "dedup_durations": dedup_durs,
                            "out_wav": str(out_wav),
                            "elapsed_seconds": round(elapsed, 3),
                        }
                    )

                elif cmd == "vocode":
                    t1 = time.time()
                    context_dedup: list[list[int]] = req["context_dedup"]
                    context_full: list[list[int]] = req["context_full"]
                    reply_dedup: list[list[int]] = req["reply_dedup"]
                    out_wav = Path(req["out_wav"])
                    max_seconds = float(req.get("max_seconds", 15.0))
                    snap_to_pause = bool(req.get("snap_to_pause", True))

                    ctx_dedup_tail = [s[-400:] for s in context_dedup]
                    ctx_dedup_len = len(ctx_dedup_tail[0])
                    combined_dedup = [ctx_dedup_tail[i] + reply_dedup[i] for i in range(6)]
                    all_durs = predict_durations(predictor, combined_dedup, log_duration=log_duration)
                    reply_durs = all_durs[ctx_dedup_len:]

                    max_frames = max(10, int(max_seconds * 1.25 / 0.02))
                    cum_frames = 0
                    keep_steps = len(reply_durs)
                    for i, d in enumerate(reply_durs):
                        cum_frames += int(d)
                        if cum_frames >= max_frames:
                            keep_steps = i + 1
                            break
                    reply_dedup_trimmed = [s[:keep_steps] for s in reply_dedup]
                    reply_durs_trimmed = reply_durs[:keep_steps]
                    reply_expanded = expand_streams(reply_dedup_trimmed, reply_durs_trimmed)

                    ctx_full_tail = [s[-150:] for s in context_full]
                    ctx_full_len = len(ctx_full_tail[0])
                    full_streams = [ctx_full_tail[i] + reply_expanded[i] for i in range(6)]

                    full_tensor = torch.tensor(full_streams, dtype=torch.long, device=device)
                    full_audio = vocoder.generate(full_tensor.unsqueeze(0)).squeeze(0).numpy()
                    reply_audio = full_audio[ctx_full_len * HOP_SAMPLES :]

                    snapped = False
                    if snap_to_pause:
                        snap = find_pause_snap_step(reply_audio, reply_durs_trimmed)
                        if snap is not None:
                            cut_step, cut_sample = snap
                            reply_audio = reply_audio[:cut_sample]
                            reply_dedup_trimmed = [s[:cut_step] for s in reply_dedup_trimmed]
                            reply_durs_trimmed = reply_durs_trimmed[:cut_step]
                            reply_expanded = expand_streams(reply_dedup_trimmed, reply_durs_trimmed)
                            snapped = True

                    fade = min(240, len(reply_audio) // 8)
                    if fade > 0:
                        reply_audio = reply_audio.copy()
                        reply_audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

                    out_wav.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(out_wav, reply_audio, SAMPLE_RATE)
                    elapsed = time.time() - t1
                    dur_sec = len(reply_audio) / SAMPLE_RATE
                    _log(
                        f"Vocoded {dur_sec:.2f}s reply ({len(reply_dedup_trimmed[0])} dedup steps, "
                        f"snapped={snapped}) in {elapsed:.2f}s."
                    )
                    _send(
                        {
                            "ok": True,
                            "cmd": "vocode",
                            "duration_seconds": round(dur_sec, 3),
                            "reply_dedup": reply_dedup_trimmed,
                            "reply_full": reply_expanded,
                            "snapped": snapped,
                            "out_wav": str(out_wav),
                            "elapsed_seconds": round(elapsed, 3),
                        }
                    )

                else:
                    _send({"ok": False, "error": f"Unknown command: {cmd}"})

            except Exception as exc:
                _log(f"ERROR: {exc}")
                _send({"ok": False, "error": str(exc)})
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
