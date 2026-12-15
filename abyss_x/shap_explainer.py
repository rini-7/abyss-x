from __future__ import annotations

import numpy as np
import shap
from PIL import Image

from .model import FrozenAquaticCLIP
from .utils import normalize_map


def shap_map(
    backend: FrozenAquaticCLIP,
    image: Image.Image,
    prompt: str,
    max_evals: int = 80,
) -> np.ndarray:
    """Compute a SHAP image explanation using superpixel masking.

    This is deliberately capped for a laptop. Increase max_evals only after
    validating runtime and stability on a small subset.
    """
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    masker = shap.maskers.Image("blur(16,16)", array.shape)

    def predict(batch: np.ndarray) -> np.ndarray:
        values = []
        for item in batch:
            pil = Image.fromarray(np.clip(item * 255.0, 0, 255).astype(np.uint8))
            score = backend.score_image_text(pil, [prompt], requires_grad=False)[0]
            values.append(float(score.detach().cpu().item()))
        return np.asarray(values, dtype=np.float32).reshape(-1, 1)

    explainer = shap.Explainer(predict, masker, algorithm="partition")
    explanation = explainer(
        np.expand_dims(array, axis=0), max_evals=max_evals, outputs=shap.Explanation.argsort.flip[:1]
    )
    values = explanation.values[0]
    if values.ndim == 4:
        heat = np.abs(values).sum(axis=-1)
    else:
        heat = np.abs(values)
    return normalize_map(heat)
