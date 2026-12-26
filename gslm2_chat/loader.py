"""Streaming meta-device loader for GSLM2-6.5B (loads 13.1 GB weights straight to GPU in bf16 with <300 MB CPU RAM)."""

from __future__ import annotations

import gc
import os
import pickle
import time
import warnings
import zipfile
from pathlib import Path

import torch
import yaml
from fairseq2 import init_fairseq2
from fairseq2.error import InvalidOperationError
from fairseq2.runtime.dependency import get_dependency_resolver

from gslm2.lm.inference import LoadedOptModel, build_opt_config, parse_model_overrides
from gslm2.lm.models.opt import create_opt_model
from gslm2.lm.recipes.train.config import load_unit_lm_train_config

warnings.filterwarnings("ignore", category=UserWarning, message=".*TypedStorage is deprecated.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)


def select_lm_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def stream_load_pt_to_device(
    ckpt_path: Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Stream tensors one-by-one from an uncompressed PyTorch zip straight onto `device`."""
    with open(ckpt_path, "rb") as raw_fp, zipfile.ZipFile(raw_fp, "r") as zf:
        fd = raw_fp.fileno()
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]
        tensor_count = 0

        class _StreamingUnpickler(pickle.Unpickler):
            def persistent_load(self, saved_id):
                nonlocal tensor_count
                _, storage_type, key, _location, _numel = saved_id
                raw = zf.read(f"{prefix}data/{key}")
                cpu_storage = torch.UntypedStorage.from_buffer(raw, dtype=torch.uint8)
                typed = torch.TypedStorage(wrap_storage=cpu_storage, dtype=storage_type().dtype)
                dev_typed = typed.to(device=device)
                del raw, cpu_storage, typed
                tensor_count += 1
                if tensor_count % 8 == 0 and hasattr(os, "posix_fadvise"):
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
                if tensor_count % 150 == 0 and device.type == "cuda":
                    alloc = torch.cuda.memory_allocated() / (1024**2)
                    print(f"[Loader]   streamed {tensor_count} tensors ({alloc:.0f} MiB VRAM)...", flush=True)
                return dev_typed

        with zf.open(pkl_name) as f:
            state = _StreamingUnpickler(f).load()

        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    sd = state.get("model", state)
    for k, v in list(sd.items()):
        if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != dtype:
            sd[k] = v.to(dtype=dtype)
    return sd


def load_gslm2_streaming(ckpt_path: Path, cfg_path: Path, device: torch.device | None = None) -> LoadedOptModel:
    """Build OPT multi-stream model on meta device and stream weights directly onto `device` in bfloat16."""
    try:
        get_dependency_resolver()
    except InvalidOperationError:
        init_fairseq2()

    target_device = device or select_lm_device()
    with cfg_path.open(encoding="utf-8") as f:
        values = yaml.safe_load(f)
    if "slm" in values:
        values = values["slm"]["train"]
    recipe = load_unit_lm_train_config(values)
    overrides = {
        "distill_temperature": recipe.distill_temperature,
        "depformer_generation_order": recipe.depformer_generation_order,
        "multi_pred_loss_weight": recipe.multi_pred_loss_weight,
        "self_distil_loss_weight": recipe.self_distil_loss_weight,
        "gen_loss_weight": recipe.gen_loss_weight,
    }
    overrides.update(parse_model_overrides(recipe.model.config_overrides))
    config = build_opt_config(
        recipe.model_preset,
        recipe.model.vocab_size,
        recipe.dataset.unit_offset,
        model_config_overrides=overrides,
    )

    with torch.device("meta"):
        model = create_opt_model(config)

    t0 = time.time()
    print(f"[Loader] Streaming {ckpt_path.name} onto {target_device} (bf16)...", flush=True)
    sd = stream_load_pt_to_device(ckpt_path, device=target_device, dtype=torch.bfloat16)
    model.load_state_dict(sd, assign=True, strict=True)
    del sd
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        alloc_mb = torch.cuda.memory_allocated() / (1024**2)
        free_mb = torch.cuda.mem_get_info()[0] / (1024**2)
        print(f"[Loader] Loaded GSLM2 in {time.time() - t0:.1f}s (alloc={alloc_mb:.0f} MiB, free={free_mb:.0f} MiB).", flush=True)
    else:
        print(f"[Loader] Loaded GSLM2 on {target_device} in {time.time() - t0:.1f}s.", flush=True)

    model = model.eval()
    sizes = tuple(s - recipe.dataset.unit_offset for s in config.vocab_size)
    return LoadedOptModel(model=model, unit_offset=recipe.dataset.unit_offset, vocabulary_sizes=sizes)
