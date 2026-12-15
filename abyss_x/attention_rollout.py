from __future__ import annotations

import math
import numpy as np
import torch
from PIL import Image

from .model import FrozenAquaticCLIP
from .utils import normalize_map


def attention_rollout_map(backend: FrozenAquaticCLIP, image: Image.Image) -> np.ndarray:
    """Roll out CLS-to-patch attention through the CLIP vision Transformer."""
    inputs = backend.processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(backend.device)
    with torch.no_grad():
        vision = backend.model.vision_model(
            pixel_values=pixel_values, output_attentions=True, return_dict=True
        )
    attentions = vision.attentions
    if not attentions:
        raise RuntimeError("The selected visual encoder did not return attentions")

    # Start with identity, then multiply averaged attention matrices layer by layer.
    token_count = attentions[0].shape[-1]
    rollout = torch.eye(token_count, device=backend.device).unsqueeze(0)
    for attention in attentions:
        mean_attention = attention.mean(dim=1)
        identity = torch.eye(token_count, device=backend.device).unsqueeze(0)
        fused = mean_attention + identity
        fused = fused / fused.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        rollout = fused @ rollout

    cls_to_patch = rollout[0, 0, 1:]
    side = int(math.sqrt(cls_to_patch.numel()))
    if side * side != cls_to_patch.numel():
        raise RuntimeError("Visual token count is not a square patch grid")
    return normalize_map(cls_to_patch.reshape(side, side).cpu().numpy())
