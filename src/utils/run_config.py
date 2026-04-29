# src/utils/run_config.py
# Capture run-level metadata for reproducibility:
# seeds (Python/NumPy/PyTorch), package versions, checkpoint hash, CLI args.

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

from src.utils.helpers import ensure_dir, save_json, set_seed


def seed_all(seed: int = 42) -> None:
    """Seed Python random, NumPy, and PyTorch (CPU+CUDA)."""
    set_seed(seed)


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return None


def _hash_file(path: str, max_bytes: int = 1 << 30) -> str | None:
    """SHA-256 of a file, capped at max_bytes to avoid hashing huge weights."""
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    read = 0
    try:
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
                read += len(chunk)
                if read >= max_bytes:
                    break
        return h.hexdigest()
    except Exception:
        return None


def _hash_checkpoint_dir(ckpt_dir: str) -> str | None:
    """SHA-256 of the safetensors / pytorch_model.bin if present."""
    if not os.path.isdir(ckpt_dir):
        return None
    for fname in ("model.safetensors", "pytorch_model.bin"):
        p = os.path.join(ckpt_dir, fname)
        if os.path.isfile(p):
            return _hash_file(p)
    return None


def _package_versions(packages: list[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[pkg] = "not-installed"
    return versions


def _gpu_info() -> dict:
    info: dict = {"available": False}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["available"] = True
            info["device_name"] = torch.cuda.get_device_name(0)
            info["device_count"] = torch.cuda.device_count()
    except Exception:
        pass
    return info


def write_run_config(
    out_path: str,
    *,
    args: dict,
    checkpoint_path: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Build a run_config dict, write it as JSON, and return it.

    args: parsed CLI args (dict-friendly).
    checkpoint_path: directory containing the model weights — its weights file
        will be SHA-256-hashed for tamper detection.
    extra: anything the caller wants to record beyond the standard fields.
    """
    config = {
        "timestamp_utc":   datetime.now(timezone.utc).isoformat(),
        "git_commit":      _git_commit(),
        "python_version":  sys.version,
        "platform":        platform.platform(),
        "args":            args,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": _hash_checkpoint_dir(checkpoint_path) if checkpoint_path else None,
        "packages": _package_versions([
            "torch", "transformers", "datasets", "evaluate",
            "bert_score", "numpy", "scipy", "sklearn",
        ]),
        "gpu": _gpu_info(),
    }
    if extra:
        config["extra"] = extra
    save_json(config, out_path)
    return config


def dump_pip_freeze(out_path: str) -> bool:
    """Capture `pip freeze` output. Returns True on success."""
    ensure_dir(os.path.dirname(out_path) or ".")
    try:
        out = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            stderr=subprocess.DEVNULL,
        ).decode()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(out)
        return True
    except Exception as e:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"# pip freeze failed: {e}\n")
        return False
