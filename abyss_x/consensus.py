from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .utils import normalize_map, pairwise, resize_map, topk_mask


@dataclass
class CTSResult:
    agreement: float
    raw_reference_stability: float | None
    localization: float | None
    faithfulness: float | None
    cts: float
    flag: str


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def pairwise_agreement(maps: Mapping[str, np.ndarray], top_fraction: float = 0.10) -> float:
    masks = {name: topk_mask(value, top_fraction) for name, value in maps.items()}
    scores = [iou(masks[a], masks[b]) for a, b in pairwise(masks)]
    return float(np.mean(scores)) if scores else 0.0


def consensus_map(maps: Mapping[str, np.ndarray]) -> np.ndarray:
    values = [normalize_map(value) for value in maps.values()]
    return normalize_map(np.mean(values, axis=0))


def stability_score(map_a: np.ndarray, map_b: np.ndarray, top_fraction: float = 0.10) -> float:
    return iou(topk_mask(map_a, top_fraction), topk_mask(map_b, top_fraction))


def localization_score(
    explanation: np.ndarray,
    ground_truth: np.ndarray,
    top_fraction: float = 0.10,
) -> float:
    """IoU between the consensus top-k region and a SUIM foreground/class mask."""
    return iou(topk_mask(explanation, top_fraction), ground_truth)


def deletion_faithfulness(
    backend,
    image,
    prompt: str,
    explanation: np.ndarray,
    top_fraction: float = 0.10,
) -> float:
    """Score drop after deleting the salient region, normalized by baseline score."""
    import numpy as np
    from PIL import Image

    array = np.asarray(image.convert("RGB"))
    heat = resize_map(explanation, array.shape[0], array.shape[1])
    mask = topk_mask(heat, top_fraction)
    original = float(backend.score_image_text(image, [prompt])[0].item())
    masked_array = array.copy()
    masked_array[mask] = 0
    masked_image = Image.fromarray(masked_array)
    masked = float(backend.score_image_text(masked_image, [prompt])[0].item())
    denominator = abs(original) + 1e-8
    return float(np.clip((original - masked) / denominator, -1.0, 1.0))


def calculate_cts(
    maps: Mapping[str, np.ndarray],
    raw_reference_stability: float | None = None,
    localization: float | None = None,
    faithfulness: float | None = None,
    top_fraction: float = 0.10,
    agreement_weight: float = 0.5,
    stability_weight: float = 0.25,
    faithfulness_weight: float = 0.25,
    threshold: float = 0.40,
) -> CTSResult:
    agreement = pairwise_agreement(maps, top_fraction)
    components = [agreement]
    weights = [agreement_weight]
    if raw_reference_stability is not None:
        components.append(float(np.clip(raw_reference_stability, 0, 1)))
        weights.append(stability_weight)
    if localization is not None:
        components.append(float(np.clip(localization, 0, 1)))
        weights.append(stability_weight)
    if faithfulness is not None:
        components.append(float(np.clip(faithfulness, 0, 1)))
        weights.append(faithfulness_weight)
    cts = float(np.average(components, weights=weights))
    flag = "TRUSTED" if cts >= threshold else "UNTRUSTED"
    return CTSResult(agreement, raw_reference_stability, localization, faithfulness, cts, flag)
