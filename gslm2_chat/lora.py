"""Shared LoRA + Chat Turn-Token helpers for GSLM2 Multi-Stream OPT (used by both SFT training and inference)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from fairseq2.nn import Linear as FairseqLinear
from fairseq2.nn import Projection, StandardEmbedding

from gslm2.lm.models.opt.multi_stream_model import TransformerLMMultiStream

# Real SpidR 2.0 units occupy IDs 2..257 (unit_offset=2).
# Place the 3 chat turn tokens right above them so _mask_special_logits (< 2) never masks them.
BASE_VOCAB_SIZE = 258
USER_TOKEN = 258
ASSISTANT_TOKEN = 259
EOT_TOKEN = 260
CHAT_VOCAB_SIZE = 261
SPECIAL_CHAT_TOKENS = {"user": USER_TOKEN, "assistant": ASSISTANT_TOKEN, "eot": EOT_TOKEN}


def _resize_embedding(emb: StandardEmbedding, new_num: int, seed: int) -> StandardEmbedding:
    old_num, dim = emb.weight.shape
    if old_num == new_num:
        return emb
    assert new_num > old_num, f"Expected new_num ({new_num}) > old_num ({old_num})"
    device = emb.weight.device
    dtype = emb.weight.dtype

    new_emb = StandardEmbedding(new_num, dim, pad_idx=emb.pad_idx, device=device, dtype=dtype)
    with torch.no_grad():
        new_emb.weight[:old_num].copy_(emb.weight)
        mean_vec = emb.weight[2:old_num].float().mean(dim=0, keepdim=True)
        std = float(emb.weight[2:old_num].float().std().item()) * 0.15
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((new_num - old_num, dim), generator=gen) * std
        new_emb.weight[old_num:].copy_((mean_vec.cpu() + noise).to(device=device, dtype=dtype))
    return new_emb


def _resize_linear_out(proj: FairseqLinear, new_out: int, seed: int) -> FairseqLinear:
    old_out, in_dim = proj.weight.shape
    if old_out == new_out:
        return proj
    assert new_out > old_out, f"Expected new_out ({new_out}) > old_out ({old_out})"
    device = proj.weight.device
    dtype = proj.weight.dtype
    has_bias = proj.bias is not None

    new_proj = FairseqLinear(in_dim, new_out, bias=has_bias, device=device, dtype=dtype)
    with torch.no_grad():
        new_proj.weight[:old_out].copy_(proj.weight)
        mean_w = proj.weight[2:old_out].float().mean(dim=0, keepdim=True)
        std = float(proj.weight[2:old_out].float().std().item()) * 0.10
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((new_out - old_out, in_dim), generator=gen) * std
        new_proj.weight[old_out:].copy_((mean_w.cpu() + noise).to(device=device, dtype=dtype))
        if has_bias and proj.bias is not None and new_proj.bias is not None:
            new_proj.bias[:old_out].copy_(proj.bias)
            mean_b = proj.bias[2:old_out].float().mean()
            new_proj.bias[old_out:].fill_(float(mean_b.item()))
    return new_proj


def expand_vocab_for_chat(model: TransformerLMMultiStream, new_vocab_size: int = CHAT_VOCAB_SIZE) -> None:
    """Expand all 6 stream embeddings and output projections from 258 -> 261 for <|user|>/<|assistant|>/<|eot|>."""
    for i in range(model.num_streams):
        model.decoder_frontend[i].embed = _resize_embedding(
            model.decoder_frontend[i].embed, new_vocab_size, seed=1000 + i
        )
        model.depformer_decoder_frontend[i].embed = _resize_embedding(
            model.depformer_decoder_frontend[i].embed, new_vocab_size, seed=2000 + i
        )
        model.depformer_final_proj[i] = _resize_linear_out(
            model.depformer_final_proj[i], new_vocab_size, seed=3000 + i
        )
        model.final_proj[i] = _resize_linear_out(
            model.final_proj[i], new_vocab_size, seed=4000 + i
        )


class LoRAProjection(Projection):
    """Lightweight pure-PyTorch LoRA wrapper compatible with fairseq2.nn.Projection and torch.nn.Linear."""

    def __init__(
        self,
        base: nn.Module,
        rank: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.05,
    ) -> None:
        out_dim, in_dim = base.weight.shape
        super().__init__(in_dim, out_dim)
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype

        self.base.weight.requires_grad_(False)
        if getattr(self.base, "bias", None) is not None:
            self.base.bias.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty((rank, in_dim), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_dim, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return out + delta

    @torch.no_grad()
    def merge_into_base(self) -> nn.Module:
        delta_w = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        self.base.weight.add_(delta_w.to(dtype=self.base.weight.dtype, device=self.base.weight.device))
        return self.base


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def apply_chat_lora(
    model: TransformerLMMultiStream,
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    train_embeddings: bool = True,
) -> dict[str, int]:
    """Freeze base GSLM2, wrap decoder + depformer projections with LoRA, and unfreeze embeddings/heads."""
    for p in model.parameters():
        p.requires_grad_(False)

    lora_targets: list[tuple[str, nn.Module]] = []
    target_suffixes = ("q_proj", "k_proj", "v_proj", "output_proj", "inner_proj")

    for name, mod in model.named_modules():
        if name.startswith("decoder.layers.") or name.startswith("depformer_decoder.layers."):
            if name.endswith(target_suffixes) and isinstance(mod, (FairseqLinear, nn.Linear)):
                lora_targets.append((name, mod))
        elif name == "depformer_context_proj" and isinstance(mod, (FairseqLinear, nn.Linear)):
            lora_targets.append((name, mod))

    for name, mod in lora_targets:
        _set_submodule(model, name, LoRAProjection(mod, rank=rank, alpha=alpha, dropout=dropout))

    if train_embeddings:
        for i in range(model.num_streams):
            model.decoder_frontend[i].embed.weight.requires_grad_(True)
            model.depformer_decoder_frontend[i].embed.weight.requires_grad_(True)
            model.depformer_final_proj[i].weight.requires_grad_(True)
            if model.depformer_final_proj[i].bias is not None:
                model.depformer_final_proj[i].bias.requires_grad_(True)
        model.depformer_bos.requires_grad_(True)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "lora_modules": len(lora_targets),
        "total_params": total_params,
        "trainable_params": trainable_params,
    }


def enable_gradient_checkpointing(model: TransformerLMMultiStream) -> None:
    """Wrap each OPT decoder layer forward with activation checkpointing to cut training VRAM ~3x."""
    from torch.utils.checkpoint import checkpoint

    for layer in model.decoder.layers:
        orig_forward = layer.forward

        def _make_ckpt_forward(fn):
            def _ckpt_forward(*args, **kwargs):
                if torch.is_grad_enabled() and not kwargs:
                    return checkpoint(fn, *args, use_reentrant=False)
                return fn(*args, **kwargs)

            return _ckpt_forward

        layer.forward = _make_ckpt_forward(orig_forward)


def save_chat_adapter(
    model: TransformerLMMultiStream,
    save_path: Path,
    *,
    rank: int,
    alpha: float,
    meta: dict | None = None,
) -> None:
    """Save only LoRA weights + unfrozen embeddings/depformer heads (~160 MB for 6.5B)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            state[name] = param.detach().to(device="cpu", dtype=torch.bfloat16)

    payload = {
        "format": "gslm2_chat_lora_v1",
        "vocab_size": CHAT_VOCAB_SIZE,
        "special_tokens": SPECIAL_CHAT_TOKENS,
        "lora": {"rank": rank, "alpha": alpha},
        "meta": meta or {},
        "state_dict": state,
    }
    torch.save(payload, save_path)


def load_chat_adapter(
    model: TransformerLMMultiStream,
    adapter_path: Path,
    *,
    merge: bool = True,
) -> dict:
    """Expand vocab, apply matching LoRA structure, load adapter weights, and optionally merge for zero-overhead inference."""
    payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
    vocab_size = int(payload.get("vocab_size", CHAT_VOCAB_SIZE))
    lora_cfg = payload["lora"]

    expand_vocab_for_chat(model, new_vocab_size=vocab_size)
    apply_chat_lora(model, rank=int(lora_cfg["rank"]), alpha=float(lora_cfg["alpha"]), dropout=0.0)

    state: dict[str, torch.Tensor] = payload["state_dict"]
    model_params = dict(model.named_parameters())
    missing = []
    with torch.no_grad():
        for k, v in state.items():
            if k not in model_params:
                missing.append(k)
                continue
            model_params[k].copy_(v.to(device=model_params[k].device, dtype=model_params[k].dtype))
    if missing:
        raise RuntimeError(f"Adapter had {len(missing)} unrecognized keys (first: {missing[0]}).")

    if merge:
        to_merge = [(n, m) for n, m in model.named_modules() if isinstance(m, LoRAProjection)]
        for n, m in to_merge:
            _set_submodule(model, n, m.merge_into_base())

    return payload
