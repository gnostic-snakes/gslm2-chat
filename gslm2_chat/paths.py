"""Portable path and environment resolution for GSLM2-Chat (Linux, WSL2, and RunPod)."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _first_existing(candidates: list[Path], fallback: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return fallback


def get_checkpoints_dir() -> Path:
    env_dir = os.environ.get("GSLM2_CHECKPOINTS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return _first_existing(
        [
            REPO_ROOT / "checkpoints",
            Path.home() / "gslm2-checkpoints",
        ],
        REPO_ROOT / "checkpoints",
    )


def get_spidr_checkpoint() -> Path:
    env_p = os.environ.get("GSLM2_SPIDR_CHECKPOINT")
    if env_p:
        return Path(env_p).expanduser().resolve()
    ckpts = get_checkpoints_dir()
    return _first_existing(
        [
            ckpts / "spidr-2.0" / "final.pt",
            REPO_ROOT / "checkpoints" / "spidr-2.0" / "final.pt",
        ],
        ckpts / "spidr-2.0" / "final.pt",
    )


def get_duration_checkpoint() -> Path:
    env_p = os.environ.get("GSLM2_DURATION_CHECKPOINT")
    if env_p:
        return Path(env_p).expanduser().resolve()
    ckpts = get_checkpoints_dir()
    return _first_existing(
        [
            ckpts / "gslm2-duration-predictor" / "best.pt",
            REPO_ROOT / "checkpoints" / "gslm2-duration-predictor" / "best.pt",
        ],
        ckpts / "gslm2-duration-predictor" / "best.pt",
    )


def get_vocoder_checkpoint() -> Path:
    env_p = os.environ.get("GSLM2_VOCODER_CHECKPOINT")
    if env_p:
        return Path(env_p).expanduser().resolve()
    ckpts = get_checkpoints_dir()
    return _first_existing(
        [
            ckpts / "gslm2-vocoder",
            REPO_ROOT / "checkpoints" / "gslm2-vocoder",
        ],
        ckpts / "gslm2-vocoder",
    )


def get_lm_model_dir() -> Path:
    env_p = os.environ.get("GSLM2_LM_MODEL_DIR")
    if env_p:
        return Path(env_p).expanduser().resolve()
    ckpts = get_checkpoints_dir()
    # Prefer native Linux ext4 over WSL2 /mnt/* DrvFS for fast, crash-free 13 GB streaming
    return _first_existing(
        [
            Path.home() / "gslm2-checkpoints" / "gslm2-6.5b",
            ckpts / "gslm2-6.5b",
            REPO_ROOT / "checkpoints" / "gslm2-6.5b",
        ],
        ckpts / "gslm2-6.5b",
    )


def get_default_adapter_path() -> Path | None:
    env_p = os.environ.get("GSLM2_ADAPTER_PATH")
    if env_p:
        p = Path(env_p).expanduser().resolve()
        return p if p.exists() else None
    ckpts = get_checkpoints_dir()
    for candidate in (
        ckpts / "gslm2-6.5b-chat-lora" / "adapter_best.pt",
        ckpts / "gslm2-chat" / "adapter_best.pt",
        REPO_ROOT / "checkpoints" / "gslm2-6.5b-chat-lora" / "adapter_best.pt",
        REPO_ROOT / "checkpoints" / "gslm2-chat" / "adapter_best.pt",
    ):
        if candidate.exists():
            return candidate
    return None


def get_native_python() -> tuple[Path, Path | None]:
    """Return (python_executable, optional_ld_library_path) for the gslm2 native env."""
    env_py = os.environ.get("GSLM2_NATIVE_PYTHON")
    if env_py:
        py = Path(env_py).expanduser().resolve()
        lib = py.parent.parent / "lib"
        return py, (lib if lib.exists() else None)
    for base in (
        REPO_ROOT / ".venv_native",
        Path.home() / "micromamba" / "envs" / "gslm2",
        Path.home() / "conda" / "envs" / "gslm2",
        Path.home() / "miniconda3" / "envs" / "gslm2",
    ):
        py = base / "bin" / "python"
        if py.exists():
            lib = base / "lib"
            return py, (lib if (lib / "libcudnn.so.9").exists() or (lib / "libsndfile.so").exists() else None)
    return Path("python3"), None


def get_lm_python() -> Path:
    """Return python executable for the gslm2_lm (fairseq2) env."""
    env_py = os.environ.get("GSLM2_LM_PYTHON")
    if env_py:
        return Path(env_py).expanduser().resolve()
    for base in (
        REPO_ROOT / ".venv_lm",
        Path.home() / "micromamba" / "envs" / "gslm2_lm",
        Path.home() / "conda" / "envs" / "gslm2_lm",
        Path.home() / "miniconda3" / "envs" / "gslm2_lm",
    ):
        py = base / "bin" / "python"
        if py.exists():
            return py
    return Path("python3")


def get_conversations_dir() -> Path:
    env_p = os.environ.get("GSLM2_CONVERSATIONS_DIR")
    if env_p:
        return Path(env_p).expanduser().resolve()
    return REPO_ROOT / "conversations"
