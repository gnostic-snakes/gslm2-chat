"""Turn-taking Chat SFT script for GSLM2 Multi-Stream OPT (runs locally on 90M/300M or on A100-80GB for 6.5B).

Teaches GSLM2 explicit turn-taking with 3 special tokens across all 6 streams:
  258 = <|user|>,  259 = <|assistant|>,  260 = <|eot|>

Format:
  <|user|> [user turn units] <|assistant|> [assistant turn units] <|eot|> <|user|> ...

Computes Depformer generative cross-entropy loss ONLY on assistant turn units + <|eot|>.
Uses both speaker perspectives of every DailyTalk dialogue to double training conversations.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from fairseq2.nn import BatchLayout, IncrementalStateBag

from gslm2.lm.models.opt.multi_stream_model import TransformerLMMultiStream

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gslm2_chat.loader import load_gslm2_streaming  # noqa: E402
from gslm2_chat.lora import (  # noqa: E402
    ASSISTANT_TOKEN,
    CHAT_VOCAB_SIZE,
    EOT_TOKEN,
    USER_TOKEN,
    apply_chat_lora,
    enable_gradient_checkpointing,
    expand_vocab_for_chat,
    load_chat_adapter,
    save_chat_adapter,
)


def build_chat_examples(
    conversations: list[dict],
    *,
    unit_offset: int = 2,
    max_seq_len: int = 2048,
    both_perspectives: bool = True,
) -> list[dict]:
    examples: list[dict] = []

    def _tok_col(tok_id: int) -> torch.Tensor:
        return torch.full((6, 1), tok_id, dtype=torch.long)

    user_col = _tok_col(USER_TOKEN)
    asst_col = _tok_col(ASSISTANT_TOKEN)
    eot_col = _tok_col(EOT_TOKEN)

    for conv in conversations:
        turns = conv["turns"]
        if len(turns) < 2:
            continue

        start_offsets = [0, 1] if (both_perspectives and len(turns) >= 3) else [0]
        for start_idx in start_offsets:
            sub = turns[start_idx:]
            n_pairs = len(sub) // 2
            if n_pairs < 1:
                continue

            chunks: list[torch.Tensor] = []
            mask_chunks: list[torch.Tensor] = []
            total_len = 0

            for p in range(n_pairs):
                u_units = sub[2 * p]["units"].to(torch.long) + unit_offset
                a_units = sub[2 * p + 1]["units"].to(torch.long) + unit_offset
                pair_len = 1 + u_units.shape[1] + 1 + a_units.shape[1] + 1
                if total_len + pair_len > max_seq_len + 1:
                    if total_len == 0:
                        avail = max_seq_len + 1 - 3
                        u_max = min(u_units.shape[1], avail // 2)
                        a_max = min(a_units.shape[1], avail - u_max)
                        u_units = u_units[:, :u_max]
                        a_units = a_units[:, :a_max]
                    else:
                        break

                chunks.extend([user_col, u_units, asst_col, a_units, eot_col])
                mask_chunks.extend(
                    [
                        torch.zeros(1, dtype=torch.bool),
                        torch.zeros(u_units.shape[1], dtype=torch.bool),
                        torch.zeros(1, dtype=torch.bool),
                        torch.ones(a_units.shape[1], dtype=torch.bool),
                        torch.ones(1, dtype=torch.bool),
                    ]
                )
                total_len += 1 + u_units.shape[1] + 1 + a_units.shape[1] + 1

            if not chunks:
                continue

            full_seq = torch.cat(chunks, dim=1)
            full_mask = torch.cat(mask_chunks, dim=0)
            if full_seq.shape[1] < 6:
                continue

            seqs = full_seq[:, :-1]
            targets = full_seq[:, 1:]
            loss_mask = full_mask[1:]
            if int(loss_mask.sum().item()) < 2:
                continue

            examples.append(
                {
                    "seqs": seqs,
                    "targets": targets,
                    "loss_mask": loss_mask,
                    "conversation_id": conv["conversation_id"],
                }
            )

    return examples


def compute_sft_loss(
    model: TransformerLMMultiStream,
    seqs: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    eot_weight: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    L = seqs.shape[1]
    layout = BatchLayout(shape=(1, L), seq_lens=[L], packed=False, device=seqs.device)

    stream_embs = [
        model.decoder_frontend[i](seqs[i : i + 1], layout, state_bag=None)[0] for i in range(model.num_streams)
    ]
    multi_in = torch.stack(stream_embs, dim=0).mean(0)
    dec_out = model.decoder(multi_in, layout, state_bag=None)

    targets_gen = targets.unsqueeze(1)
    depformer_logits = model.forward_depformer(dec_out, targets_gen, layout)

    is_eot = (targets[0] == EOT_TOKEN) & loss_mask
    weights = loss_mask.float() + is_eot.float() * max(0.0, eot_weight - 1.0)
    weight_sum = weights.sum().clamp(min=1.0)

    total_loss = dec_out.new_tensor(0.0, dtype=torch.float32)
    eot_loss_sum = 0.0
    eot_correct = 0
    eot_count = int(is_eot.sum().item())
    unit_loss_sum = 0.0

    for s in range(model.num_streams):
        logits_s = depformer_logits[s][0].float()
        target_s = targets[s]
        per_tok = F.cross_entropy(logits_s, target_s, reduction="none")
        total_loss = total_loss + (per_tok * weights).sum() / weight_sum

        with torch.no_grad():
            non_eot = loss_mask & (~is_eot)
            if non_eot.any():
                unit_loss_sum += float(per_tok[non_eot].mean().item())
            if eot_count > 0:
                eot_loss_sum += float(per_tok[is_eot].mean().item())
                if s == model.generation_order[0]:
                    preds = logits_s[is_eot].argmax(dim=-1)
                    eot_correct = int((preds == EOT_TOKEN).sum().item())

    loss = total_loss / float(model.num_streams)
    metrics = {
        "loss": float(loss.detach().item()),
        "unit_loss": unit_loss_sum / float(model.num_streams),
        "eot_loss": (eot_loss_sum / float(model.num_streams)) if eot_count > 0 else 0.0,
        "eot_acc": (eot_correct / eot_count) if eot_count > 0 else 0.0,
        "eot_count": float(eot_count),
        "tokens": float(loss_mask.sum().item()),
    }
    return loss, metrics


@torch.inference_mode()
def evaluate(model: TransformerLMMultiStream, val_examples: list[dict], max_examples: int = 80) -> dict[str, float]:
    model.eval()
    subset = val_examples[:max_examples]
    sum_loss = sum_unit = sum_eot_loss = sum_eot_acc = 0.0
    n_eot_ex = 0

    for ex in subset:
        seqs = ex["seqs"].cuda(non_blocking=True)
        targets = ex["targets"].cuda(non_blocking=True)
        mask = ex["loss_mask"].cuda(non_blocking=True)
        _, m = compute_sft_loss(model, seqs, targets, mask, eot_weight=1.0)
        sum_loss += m["loss"]
        sum_unit += m["unit_loss"]
        if m["eot_count"] > 0:
            sum_eot_loss += m["eot_loss"]
            sum_eot_acc += m["eot_acc"]
            n_eot_ex += 1

    n = max(1, len(subset))
    return {
        "val_loss": sum_loss / n,
        "val_unit_loss": sum_unit / n,
        "val_eot_loss": sum_eot_loss / max(1, n_eot_ex),
        "val_eot_acc": sum_eot_acc / max(1, n_eot_ex),
    }


@torch.inference_mode()
def test_eot_generation(
    model: TransformerLMMultiStream,
    sample_example: dict,
    max_new_steps: int = 220,
    temperature: float = 0.9,
    top_p: float = 0.9,
) -> dict:
    model.eval()
    seqs = sample_example["seqs"]
    asst_positions = (seqs[0] == ASSISTANT_TOKEN).nonzero(as_tuple=False)
    if len(asst_positions) == 0:
        return {"hit_eot": False, "generated_steps": 0}
    first_asst = int(asst_positions[0].item())
    prompt = seqs[:, : first_asst + 1].cuda()

    prompt_len = prompt.shape[1]
    state_bag = IncrementalStateBag(max_num_steps=prompt_len + max_new_steps + 2)

    def _step(toks: torch.Tensor) -> torch.Tensor:
        t_len = toks.shape[1]
        layout = BatchLayout(shape=(1, t_len), seq_lens=[t_len], packed=False, device=toks.device)
        embs = [
            model.decoder_frontend[i](toks[i : i + 1], layout, state_bag=state_bag)[0]
            for i in range(model.num_streams)
        ]
        dec_out = model.decoder(torch.stack(embs, dim=0).mean(0), layout, state_bag=state_bag)
        state_bag.increment_step_nr(t_len)
        return dec_out

    dec_out = _step(prompt)
    first_stream = model.generation_order[0]
    hit_eot = False
    gen_steps = 0

    for step in range(max_new_steps):
        candidates, _ = model.forward_depformer_inference(dec_out[:, -1:, :], temperature, top_p, temp_anneal=0.5)
        next_tok = torch.stack(candidates)[:, 0, 0, :]
        gen_steps += 1
        eot_votes = int((next_tok[:, 0] == EOT_TOKEN).sum().item())
        if gen_steps >= 8 and (int(next_tok[first_stream, 0].item()) == EOT_TOKEN or eot_votes >= 3):
            hit_eot = True
            break
        if step + 1 < max_new_steps:
            dec_out = _step(next_tok)

    return {"prompt_steps": prompt_len, "generated_steps": gen_steps, "hit_eot": hit_eot}


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA + Turn-Token SFT for GSLM2 Multi-Stream OPT.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory with model.pt and config.yaml")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to dailytalk_spidr2_units.pt")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for adapter checkpoints")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--embed-lr", type=float, default=3.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--eot-weight", type=float, default=1.5)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[SFT] Loading dataset: {args.dataset}", flush=True)
    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    train_examples = build_chat_examples(ds["train"], max_seq_len=args.max_seq_len, both_perspectives=True)
    val_examples = build_chat_examples(ds["val"], max_seq_len=args.max_seq_len, both_perspectives=True)
    avg_len = sum(e["seqs"].shape[1] for e in train_examples) / max(1, len(train_examples))
    print(
        f"[SFT] Built {len(train_examples)} train examples, {len(val_examples)} val examples "
        f"(avg seq len={avg_len:.0f} steps, max={args.max_seq_len}).",
        flush=True,
    )

    loaded = load_gslm2_streaming(args.model_dir / "model.pt", args.model_dir / "config.yaml")
    model = loaded.model
    assert isinstance(model, TransformerLMMultiStream)

    expand_vocab_for_chat(model, new_vocab_size=CHAT_VOCAB_SIZE)
    stats = apply_chat_lora(
        model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        train_embeddings=True,
    )
    if args.grad_checkpoint:
        enable_gradient_checkpointing(model)
        print("[SFT] Enabled gradient checkpointing on OPT decoder layers.", flush=True)

    pct = 100.0 * stats["trainable_params"] / stats["total_params"]
    print(
        f"[SFT] Applied LoRA (r={args.lora_rank}, alpha={args.lora_alpha}) to {stats['lora_modules']} projections. "
        f"Trainable: {stats['trainable_params']:,} / {stats['total_params']:,} ({pct:.2f}%).",
        flush=True,
    )

    lora_params, embed_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (lora_params if "lora_" in name else embed_params).append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": embed_params, "lr": args.embed_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    steps_per_epoch = max(1, len(train_examples) // args.grad_accum)
    total_opt_steps = steps_per_epoch * args.epochs
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup_steps = max(5, int(total_opt_steps * args.warmup_ratio))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)

    init_val = evaluate(model, val_examples, max_examples=60)
    print(
        f"[SFT] Step 0 (baseline): val_loss={init_val['val_loss']:.4f}, "
        f"unit_loss={init_val['val_unit_loss']:.4f}, eot_loss={init_val['val_eot_loss']:.4f}, "
        f"eot_acc={init_val['val_eot_acc'] * 100:.1f}%",
        flush=True,
    )

    best_val_loss = float("inf")
    opt_step = micro_step = accum_n = 0
    accum_loss = accum_eot_loss = accum_eot_acc = 0.0
    t0 = time.time()
    history: list[dict] = [{"step": 0, **init_val}]

    optimizer.zero_grad(set_to_none=True)
    model.train()

    done = False
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_examples)))
        random.Random(args.seed + epoch).shuffle(order)

        for idx in order:
            ex = train_examples[idx]
            seqs = ex["seqs"].cuda(non_blocking=True)
            targets = ex["targets"].cuda(non_blocking=True)
            mask = ex["loss_mask"].cuda(non_blocking=True)

            loss, m = compute_sft_loss(model, seqs, targets, mask, eot_weight=args.eot_weight)
            (loss / args.grad_accum).backward()

            accum_loss += m["loss"]
            accum_eot_loss += m["eot_loss"]
            accum_eot_acc += m["eot_acc"]
            accum_n += 1
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 10 == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    elapsed = time.time() - t0
                    cur_lr = scheduler.get_last_lr()[0]
                    vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
                    print(
                        f"[SFT] ep={epoch} step={opt_step}/{total_opt_steps} "
                        f"loss={accum_loss / accum_n:.4f} eot_loss={accum_eot_loss / accum_n:.4f} "
                        f"eot_acc={100 * accum_eot_acc / accum_n:.1f}% lr={cur_lr:.2e} "
                        f"peak_vram={vram_mb:.0f}MiB ({elapsed:.1f}s)",
                        flush=True,
                    )
                    accum_loss = accum_eot_loss = accum_eot_acc = 0.0
                    accum_n = 0

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
                    val_m = evaluate(model, val_examples, max_examples=80)
                    gen_probe = test_eot_generation(model, val_examples[0])
                    print(
                        f"[SFT] EVAL step={opt_step}: val_loss={val_m['val_loss']:.4f}, "
                        f"unit_loss={val_m['val_unit_loss']:.4f}, eot_loss={val_m['val_eot_loss']:.4f}, "
                        f"eot_acc={val_m['val_eot_acc'] * 100:.1f}% | "
                        f"gen_probe: hit_eot={gen_probe['hit_eot']} in {gen_probe['generated_steps']} steps",
                        flush=True,
                    )
                    history.append({"step": opt_step, **val_m, "gen_probe": gen_probe})
                    if val_m["val_loss"] < best_val_loss:
                        best_val_loss = val_m["val_loss"]
                        save_chat_adapter(
                            model,
                            args.output_dir / "adapter_best.pt",
                            rank=args.lora_rank,
                            alpha=args.lora_alpha,
                            meta={"step": opt_step, "epoch": epoch, **val_m, "base_model": str(args.model_dir.name)},
                        )
                        print(f"[SFT]   -> Saved new best adapter ({best_val_loss:.4f})", flush=True)
                    model.train()
                    torch.cuda.empty_cache()

                if opt_step >= total_opt_steps:
                    done = True
                    break
        if done:
            break

    final_path = args.output_dir / "adapter_final.pt"
    save_chat_adapter(
        model,
        final_path,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        meta={"step": opt_step, "best_val_loss": best_val_loss, "base_model": str(args.model_dir.name)},
    )
    (args.output_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    size_mb = final_path.stat().st_size / (1024**2)
    print(f"[SFT] Done! Final adapter ({size_mb:.1f} MB) saved to {final_path}", flush=True)

    del model, loaded, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print("[SFT] Verifying adapter load & merge on fresh model...", flush=True)
    loaded2 = load_gslm2_streaming(args.model_dir / "model.pt", args.model_dir / "config.yaml")
    load_chat_adapter(loaded2.model, args.output_dir / "adapter_best.pt", merge=True)
    probes = [test_eot_generation(loaded2.model, val_examples[i]) for i in range(min(5, len(val_examples)))]
    hit_count = sum(1 for p in probes if p["hit_eot"])
    print(f"[SFT] Reload+merge verified! {hit_count}/{len(probes)} val prompts emitted <|eot|>: {probes}", flush=True)


if __name__ == "__main__":
    main()
