from __future__ import annotations

import math
import torch
import numpy as np
from PIL import Image

from .model import FrozenAquaticCLIP
from .utils import normalize_map


def grad_eclip_map(
    backend: FrozenAquaticCLIP, image: Image.Image, prompt: str
) -> np.ndarray:
    """Create a CLIP image-text gradient map over visual Transformer patches.

    This is an educational Grad-ECLIP-style implementation. The exact official
    Grad-ECLIP implementation should be used if the AquaticCLIP repository
    supplies one. The model is frozen in the optimization sense, but gradients
    are temporarily enabled because gradients are required for attribution.
    """
    model = backend.model
    inputs = backend.processor(text=[prompt], images=image, return_tensors="pt")
    inputs = {k: v.to(backend.device) for k, v in inputs.items()}

    captured = {}
    layer = model.vision_model.encoder.layers[-1]

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden.retain_grad()
        captured["hidden"] = hidden

    handle = layer.register_forward_hook(hook)
    previous = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    try:
        output = model(**inputs)
        output.logits_per_image[0, 0].backward()
        hidden = captured["hidden"]
        grad = hidden.grad
        token_score = (hidden * grad).abs().mean(dim=-1)[0]
        token_score = token_score[1:]
        side = int(math.sqrt(token_score.numel()))
        if side * side != token_score.numel():
            raise RuntimeError("Visual token count is not a square patch grid")
        heat = token_score.reshape(side, side).detach().cpu().numpy()
    finally:
        handle.remove()
        for p, state in zip(model.parameters(), previous):
            p.requires_grad_(state)
        model.zero_grad(set_to_none=True)
    return normalize_map(heat)
