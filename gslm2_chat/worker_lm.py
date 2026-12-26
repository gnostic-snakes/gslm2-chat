"""Persistent GPU worker (gslm2_lm env) keeping GSLM2-6.5B hot in VRAM across conversation turns.

Supports both Base GSLM2-6.5B and Chat-SFT LoRA adapters (with explicit <|user|>/<|assistant|>/<|eot|> turn tokens).
Communicates via strict JSON lines on stdin/stdout; all progress logs go to stderr.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import secrets
import sys
import time
import warnings
from pathlib import Path

import torch
from fairseq2.nn import BatchLayout, IncrementalStateBag

from gslm2.lm.inference import DecodingOptions
from gslm2.lm.models.opt.multi_stream_model import TransformerLMMultiStream

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gslm2_chat.loader import load_gslm2_streaming, select_lm_device  # noqa: E402
from gslm2_chat.lora import ASSISTANT_TOKEN, EOT_TOKEN, USER_TOKEN, load_chat_adapter  # noqa: E402
from gslm2_chat.paths import get_lm_model_dir  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, message=".*TypedStorage is deprecated.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)


def _log(msg: str) -> None:
    print(f"[LM] {msg}", file=sys.stderr, flush=True)


def _send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


@torch.inference_mode()
def sample_depformer_chat_step(
    model: TransformerLMMultiStream,
    context_last: torch.Tensor,
    options: DecodingOptions,
    *,
    allow_eot: bool,
) -> tuple[torch.Tensor, bool]:
    """Sample one 6-stream step while masking reserved/non-assistant special tokens."""
    num_streams = model.num_streams
    step_temps = [
        options.temperature * (1.0 - (1.0 - options.temp_anneal) * i / max(num_streams - 1, 1))
        for i in range(num_streams)
    ]
    context_emb = model.depformer_context_proj(context_last)
    running_inputs: list[torch.Tensor] = []
    tokens_by_stream: dict[int, torch.Tensor] = {}

    def _mask_chat_logits(logits: torch.Tensor, stream_step: int) -> torch.Tensor:
        out = model._mask_special_logits(logits)
        vocab = out.size(-1)
        if vocab > USER_TOKEN:
            out[..., USER_TOKEN] = float("-inf")
        if vocab > ASSISTANT_TOKEN:
            out[..., ASSISTANT_TOKEN] = float("-inf")
        if vocab > EOT_TOKEN and (not allow_eot or stream_step > 0):
            out[..., EOT_TOKEN] = float("-inf")
        return out

    prev_ids: torch.Tensor | None = None
    for step, stream_idx in enumerate(model.generation_order):
        if step == 0:
            token_emb = model.depformer_bos.view(1, 1, -1)
        else:
            prev_stream = model.generation_order[step - 1]
            assert prev_ids is not None
            step_layout = BatchLayout(shape=(1, 1), seq_lens=[1], packed=False, device=context_last.device)
            token_emb, _ = model.depformer_decoder_frontend[prev_stream](prev_ids, step_layout, state_bag=None)

        running_inputs.append(context_emb + token_emb)
        dep_in = torch.cat(running_inputs, dim=1)
        dep_layout = BatchLayout(shape=(1, step + 1), seq_lens=[step + 1], packed=False, device=context_last.device)
        dep_out = model.depformer_decoder(dep_in, dep_layout, state_bag=None)

        logits = model.depformer_final_proj[stream_idx](dep_out[:, -1, :]).unsqueeze(1)
        masked = _mask_chat_logits(logits, step)
        prev_ids = model._select_depformer_token(masked, step_temps[step], options.top_p, 0, sample=True)

        if step == 0 and int(prev_ids.item()) == EOT_TOKEN:
            return torch.full((num_streams, 1), EOT_TOKEN, dtype=torch.long, device=context_last.device), True

        tokens_by_stream[stream_idx] = prev_ids

    next_tok = torch.stack([tokens_by_stream[i][0] for i in range(num_streams)], dim=0)
    return next_tok, False


@torch.inference_mode()
def generate_reply_kv_cached(
    loaded,
    prompt_tensor: torch.Tensor,
    steps: int,
    options: DecodingOptions,
    *,
    chat_mode: bool = False,
    min_steps: int = 12,
) -> tuple[torch.Tensor, int, bool]:
    """Generate up to `steps` new 6-stream units with fairseq2 KV caching, returning ONLY new reply units."""
    model = loaded.model
    assert isinstance(model, TransformerLMMultiStream)

    max_total_len = model.max_seq_len - 2  # 4095 safe ceiling for LearnedPositionEncoder
    prompt_len = prompt_tensor.shape[1]
    if prompt_len >= max_total_len:
        prompt_tensor = prompt_tensor[:, -(max_total_len - 1) :]
        prompt_len = prompt_tensor.shape[1]
    max_new_steps = max_total_len - prompt_len
    if steps > max_new_steps:
        _log(f"Clamping steps {steps} -> {max_new_steps} (4095-step limit with {prompt_len}-step context).")
        steps = max_new_steps
    if steps <= 0:
        return prompt_tensor[:, :0], 0, False

    state_bag = IncrementalStateBag(max_num_steps=prompt_len + steps + 2)

    def _step_backbone(toks: torch.Tensor) -> torch.Tensor:
        t_len = toks.shape[1]
        layout = BatchLayout(shape=(1, t_len), seq_lens=[t_len], packed=False, device=toks.device)
        stream_embs = [
            model.decoder_frontend[i](toks[i : i + 1], layout, state_bag=state_bag)[0]
            for i in range(model.num_streams)
        ]
        multi_in = torch.stack(stream_embs, dim=0).mean(0)
        dec_out = model.decoder(multi_in, layout, state_bag=state_bag)
        state_bag.increment_step_nr(t_len)
        return dec_out

    t_prefill = time.time()
    dec_out = _step_backbone(prompt_tensor)
    _log(f"Prefill {prompt_len} steps in {time.time() - t_prefill:.2f}s; generating up to {steps} steps...")

    generated: list[torch.Tensor] = []
    hit_eot = False

    for step_idx in range(steps):
        if chat_mode:
            next_token, is_eot = sample_depformer_chat_step(
                model,
                dec_out[:, -1:, :],
                options,
                allow_eot=(step_idx >= min_steps),
            )
            if is_eot:
                hit_eot = True
                _log(f"  <|eot|> emitted at step {step_idx + 1}/{steps}!")
                break
        else:
            candidates, _ = model.forward_depformer_inference(
                dec_out[:, -1:, :],
                options.temperature,
                options.top_p,
                temp_anneal=options.temp_anneal,
            )
            next_token = torch.stack(candidates)[:, 0, 0, :]

        generated.append(next_token)
        if step_idx + 1 < steps:
            dec_out = _step_backbone(next_token)
        if (step_idx + 1) % 60 == 0 or (step_idx + 1) == steps:
            if (step_idx + 1) % 100 == 0 and prompt_tensor.device.type == "cuda":
                torch.cuda.empty_cache()
            _log(f"  step {step_idx + 1}/{steps}")

    reply_tensor = torch.cat(generated, dim=-1) if generated else prompt_tensor[:, :0]
    actual_steps = reply_tensor.shape[1]
    del state_bag, dec_out, generated
    return reply_tensor, actual_steps, hit_eot


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent GSLM2 GPU worker.")
    parser.add_argument("--adapter", type=str, default="", help="Optional path to Chat-SFT adapter_best.pt")
    parser.add_argument("--model-dir", type=str, default="", help="Optional base model directory override")
    args = parser.parse_args()

    device = select_lm_device()
    model_dir = Path(args.model_dir) if args.model_dir else get_lm_model_dir()

    t0 = time.time()
    with contextlib.redirect_stdout(sys.stderr):
        loaded = load_gslm2_streaming(model_dir / "model.pt", model_dir / "config.yaml", device=device)

    chat_mode = False
    adapter_meta: dict = {}
    if args.adapter:
        adapter_path = Path(args.adapter)
        if not adapter_path.exists():
            raise FileNotFoundError(f"Adapter not found: {adapter_path}")
        t_ad = time.time()
        _log(f"Loading and merging Chat-SFT adapter: {adapter_path.name}...")
        info = load_chat_adapter(loaded.model, adapter_path, merge=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        chat_mode = True
        adapter_meta = info.get("meta", {})
        _log(f"Merged Chat-SFT adapter in {time.time() - t_ad:.2f}s (chat_mode=ON, <|eot|> stopping enabled).")

    load_sec = time.time() - t0
    alloc_mb = round(torch.cuda.memory_allocated() / (1024**2)) if device.type == "cuda" else 0
    free_mb = round(torch.cuda.mem_get_info()[0] / (1024**2)) if device.type == "cuda" else 0
    _send(
        {
            "ready": True,
            "device": str(device),
            "load_seconds": round(load_sec, 2),
            "vram_alloc_mb": alloc_mb,
            "vram_free_mb": free_mb,
            "max_context_steps": loaded.model.max_seq_len - 2,
            "chat_mode": chat_mode,
            "adapter_meta": adapter_meta,
        }
    )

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

                elif cmd == "generate":
                    steps = int(req.get("steps", 240))
                    temperature = float(req.get("temperature", 1.1))
                    top_p = float(req.get("top_p", 0.9))
                    temp_anneal = float(req.get("temp_anneal", 0.5))
                    req_seed = int(req.get("seed", -1))
                    min_steps = int(req.get("min_steps", 12))

                    seed = secrets.randbelow(2**31 - 1000) if req_seed < 0 else req_seed
                    torch.manual_seed(seed)
                    options = DecodingOptions(temperature=temperature, top_p=top_p, temp_anneal=temp_anneal)

                    if "prompt_lm_ids" in req:
                        prompt_tensor = torch.tensor(req["prompt_lm_ids"], dtype=torch.long, device=device)
                    else:
                        prompt_tensor = (
                            torch.tensor(req["prompt_dedup"], dtype=torch.long, device=device) + loaded.unit_offset
                        )

                    t1 = time.time()
                    reply_tensor, actual_steps, hit_eot = generate_reply_kv_cached(
                        loaded,
                        prompt_tensor,
                        steps,
                        options,
                        chat_mode=chat_mode,
                        min_steps=min_steps,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    elapsed = time.time() - t1

                    reply_raw = (reply_tensor - loaded.unit_offset).clamp(min=0, max=255).cpu().tolist()
                    del prompt_tensor, reply_tensor
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    sps = actual_steps / max(elapsed, 1e-3)
                    _log(
                        f"Generated {actual_steps} steps in {elapsed:.2f}s "
                        f"({sps:.1f} steps/s, hit_eot={hit_eot}, seed={seed})."
                    )
                    _send(
                        {
                            "ok": True,
                            "cmd": "generate",
                            "seed": seed,
                            "steps": actual_steps,
                            "hit_eot": hit_eot,
                            "elapsed_seconds": round(elapsed, 2),
                            "steps_per_sec": round(sps, 1),
                            "reply_dedup": reply_raw,
                        }
                    )

                else:
                    _send({"ok": False, "error": f"Unknown command: {cmd}"})

            except Exception as exc:
                _log(f"ERROR: {exc}")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _send({"ok": False, "error": str(exc)})
    except KeyboardInterrupt:
        pass
    finally:
        del loaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
