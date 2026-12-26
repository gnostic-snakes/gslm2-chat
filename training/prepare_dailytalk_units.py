"""Encode all DailyTalk parquet turns into SpidR 2.0 6-stream deduplicated units.

Reads parquet files from `eustlb/dailytalk`, resamples each turn to 16 kHz mono,
normalizes with gslm2.shared.audio_io.normalize_waveform, extracts layers [5..10]
with SpidR 2.0, groups by conversation_id, and writes a compact PyTorch dataset
ready for local or cloud SFT.
"""

from __future__ import annotations

import argparse
import io
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio.functional as AF

from gslm2.encoder.config import SpidRConfig
from gslm2.encoder.data.collators import conv_length
from gslm2.encoder.data.masking.speech import build_attention_mask
from gslm2.encoder.models import build_model
from gslm2.shared.audio_io import normalize_waveform
from gslm2.shared.units import cross_stream_run_length_encode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gslm2_chat.paths import get_spidr_checkpoint  # noqa: E402

LAYERS = [5, 6, 7, 8, 9, 10]
TARGET_SR = 16000


def decode_audio_bytes(raw_bytes: bytes) -> tuple[torch.Tensor, int]:
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    wav = torch.from_numpy(np.ascontiguousarray(data))
    if sr != TARGET_SR:
        wav = AF.resample(wav, orig_freq=sr, new_freq=TARGET_SR)
    return wav, TARGET_SR


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Extract SpidR 2.0 6-stream units for DailyTalk.")
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        required=True,
        help="Directory containing DailyTalk .parquet files (from eustlb/dailytalk)",
    )
    parser.add_argument(
        "--spidr-checkpoint",
        type=Path,
        default=get_spidr_checkpoint(),
        help="Path to facebook/spidr-2.0 final.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/dailytalk_spidr2_units.pt"),
        help="Output .pt dataset path",
    )
    parser.add_argument("--val-conversations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-files", type=int, default=0, help="Optional limit on parquet files (0 = all)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parquet_files = sorted(args.parquet_dir.glob("*.parquet"))
    if args.max_files > 0:
        parquet_files = parquet_files[: args.max_files]
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in {args.parquet_dir}")

    print(f"[DailyTalk] Found {len(parquet_files)} parquet files in {args.parquet_dir}", flush=True)
    print(f"[DailyTalk] Loading SpidR 2.0 on {device}...", flush=True)
    t0 = time.time()
    model = build_model(model_type="spidr", checkpoint=args.spidr_checkpoint).to(device).eval()
    conv_cfg = SpidRConfig().extractor_conv_layer_config
    print(f"[DailyTalk] SpidR 2.0 ready in {time.time() - t0:.2f}s.", flush=True)

    conversations: dict[str, list[dict]] = defaultdict(list)
    total_turns = 0
    total_audio_sec = 0.0
    total_dedup_steps = 0
    skipped = 0
    t_start = time.time()

    for f_idx, pf in enumerate(parquet_files, 1):
        table = pq.read_table(pf, columns=["conversation_id", "turn_id", "speaker_id", "text", "audio"])
        conv_ids = table["conversation_id"].to_pylist()
        turn_ids = table["turn_id"].to_pylist()
        spk_ids = table["speaker_id"].to_pylist()
        texts = table["text"].to_pylist()
        audios = table["audio"].to_pylist()

        for cid, tid, sid, txt, aud in zip(conv_ids, turn_ids, spk_ids, texts, audios):
            raw_bytes = aud["bytes"] if isinstance(aud, dict) else aud
            if not raw_bytes:
                skipped += 1
                continue
            wav, sr = decode_audio_bytes(raw_bytes)
            dur_s = wav.numel() / sr
            if dur_s < 0.15:
                skipped += 1
                continue

            norm_wav = normalize_waveform(wav.unsqueeze(0)).to(device)
            lengths = torch.tensor([norm_wav.shape[1]], dtype=torch.long, device=device)
            c_lens = conv_length(conv_cfg, lengths)
            frame_count = int(c_lens[0].item())
            if frame_count < 2:
                skipped += 1
                continue

            attn_mask = build_attention_mask(c_lens)
            onehots = model.get_codebooks(norm_wav, attention_mask=attn_mask, layers=LAYERS, onehot=True)
            full_streams: list[list[int]] = []
            for layer in LAYERS:
                codes = onehots[layer - 1].argmax(dim=-1)
                if codes.ndim == 2:
                    codes = codes[0]
                full_streams.append(codes[:frame_count].cpu().tolist())

            dedup_streams, _ = cross_stream_run_length_encode(full_streams)
            dedup_u8 = torch.tensor(dedup_streams, dtype=torch.uint8)

            conversations[str(cid)].append(
                {
                    "turn_id": int(tid),
                    "speaker_id": int(sid),
                    "duration_s": round(dur_s, 3),
                    "text": str(txt) if txt is not None else "",
                    "units": dedup_u8,
                }
            )
            total_turns += 1
            total_audio_sec += dur_s
            total_dedup_steps += int(dedup_u8.shape[1])

            if total_turns % 2000 == 0:
                elapsed = time.time() - t_start
                print(
                    f"[DailyTalk]   {total_turns} turns ({total_audio_sec / 3600:.2f}h audio) "
                    f"in {elapsed:.1f}s ({total_turns / elapsed:.1f} turns/s)",
                    flush=True,
                )

        print(f"[DailyTalk] Finished shard {f_idx}/{len(parquet_files)}: {pf.name} (turns={total_turns})", flush=True)

    sorted_convs = []
    for cid in sorted(conversations.keys(), key=lambda x: (int(x) if x.isdigit() else 0, x)):
        turns = sorted(conversations[cid], key=lambda t: t["turn_id"])
        if len(turns) >= 2:
            sorted_convs.append({"conversation_id": cid, "turns": turns})

    rng = random.Random(args.seed)
    indices = list(range(len(sorted_convs)))
    rng.shuffle(indices)
    n_val = min(args.val_conversations, max(1, len(sorted_convs) // 10))
    val_set = set(indices[:n_val])

    train_convs = [sorted_convs[i] for i in range(len(sorted_convs)) if i not in val_set]
    val_convs = [sorted_convs[i] for i in range(len(sorted_convs)) if i in val_set]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "eustlb/dailytalk",
        "encoder": "facebook/spidr-2.0",
        "layers": LAYERS,
        "sample_rate": TARGET_SR,
        "total_conversations": len(sorted_convs),
        "total_turns": total_turns,
        "total_audio_hours": round(total_audio_sec / 3600, 3),
        "total_dedup_steps": total_dedup_steps,
        "train": train_convs,
        "val": val_convs,
    }
    torch.save(payload, args.output)
    size_mb = args.output.stat().st_size / (1024**2)
    elapsed = time.time() - t_start
    print(
        f"[DailyTalk] DONE in {elapsed:.1f}s! "
        f"{len(train_convs)} train + {len(val_convs)} val convs, "
        f"{total_turns} turns ({total_audio_sec / 3600:.2f}h, skipped={skipped}). "
        f"Saved {size_mb:.1f} MB -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
