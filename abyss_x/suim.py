from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .uieb import image_files


SUIM_CATEGORIES = {
    "BW": "background / waterbody",
    "HD": "human diver",
    "PF": "aquatic plant / sea-grass",
    "WR": "wreck / ruins",
    "RO": "robot / underwater instrument",
    "RI": "reef / invertebrate",
    "FV": "fish / vertebrate",
    "SR": "sea-floor / rocks",
}


def load_suim_pairs(image_dir: str | Path, mask_dir: str | Path) -> list[tuple[Path, Path]]:
    """Match SUIM RGB images to masks by filename stem."""
    images = image_files(image_dir)
    masks = {path.stem: path for path in image_files(mask_dir)}
    return [(image, masks[image.stem]) for image in images if image.stem in masks]


def open_suim_mask(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def foreground_mask(mask: Image.Image | np.ndarray) -> np.ndarray:
    """Return all non-background SUIM pixels as a boolean mask.

    SUIM encodes background/waterbody as black. This foreground version is
    class-agnostic and is useful when the prompt-to-class mapping is still being
    debugged. For final experiments, use a class-specific mask where possible.
    """
    array = np.asarray(mask.convert("RGB") if isinstance(mask, Image.Image) else mask)
    return np.any(array > 0, axis=-1)


def category_mask(mask: Image.Image | np.ndarray, category: str) -> np.ndarray:
    """Extract a SUIM class mask from its 3-bit RGB category encoding."""
    array = np.asarray(mask.convert("RGB") if isinstance(mask, Image.Image) else mask)
    bits = {
        "BW": (0, 0, 0),
        "HD": (0, 0, 255),
        "PF": (0, 255, 0),
        "WR": (0, 255, 255),
        "RO": (255, 0, 0),
        "RI": (255, 0, 255),
        "FV": (255, 255, 0),
        "SR": (255, 255, 255),
    }
    if category not in bits:
        raise ValueError(f"Unknown SUIM category: {category}")
    return np.all(array == np.asarray(bits[category], dtype=np.uint8), axis=-1)
