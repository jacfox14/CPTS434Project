# src/utils/helpers.py
# Shared utility functions used across the project.

import os
import random
import json
import numpy as np


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for full reproducibility.

    Call this at the top of every training and evaluation script.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass  # torch not available in this environment


def ensure_dir(path: str) -> str:
    """Create directory and all parents if they do not exist.

    Args:
        path: Directory path to create.

    Returns:
        The same path (for chaining).
    """
    os.makedirs(path, exist_ok=True)
    return path


def save_json(data: dict | list, path: str, indent: int = 2) -> None:
    """Serialize data to a JSON file, creating parent directories as needed."""
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(path: str) -> dict | list:
    """Load and return JSON data from a file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def batch_iterable(iterable: list, batch_size: int):
    """Yield successive batches of a fixed size from a list.

    Args:
        iterable:   Any list.
        batch_size: Number of items per batch.

    Yields:
        Sublists of length <= batch_size.
    """
    for start in range(0, len(iterable), batch_size):
        yield iterable[start : start + batch_size]
