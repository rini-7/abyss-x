from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def open_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def normalize_map(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x -= x.min()
    den = x.max()
    if den > 1e-8:
        x /= den
    return x


def topk_mask(x: np.ndarray, fraction: float = 0.10) -> np.ndarray:
    x = normalize_map(x)
    fraction = float(np.clip(fraction, 1e-4, 1.0))
    threshold = np.quantile(x, 1.0 - fraction)
    return x >= threshold


def resize_map(x: np.ndarray, height: int, width: int) -> np.ndarray:
    image = Image.fromarray((normalize_map(x) * 255).astype(np.uint8))
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def pairwise(items: Iterable[str]):
    items = list(items)
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            yield items[i], items[j]
