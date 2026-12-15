from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .utils import choose_device


@dataclass
class Prediction:
    prompts: list[str]
    scores: torch.Tensor
    index: int
    label: str


class FrozenAquaticCLIP:
    """CLIP-compatible frozen image-text scorer.

    The default checkpoint is a debugging fallback. Replace `model_name` with a
    verified AquaticCLIP checkpoint only after confirming its model API. The
    XAI modules rely on the backend's score_image_text method and do not assume
    a particular checkpoint path.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device=None):
        self.device = device or choose_device()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name, attn_implementation="eager").eval().to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model_name = model_name

    def _inputs(self, image: Image.Image, prompts: Sequence[str]):
        return self.processor(
            text=list(prompts), images=image, return_tensors="pt", padding=True
        )

    def score_image_text(
        self, image: Image.Image, prompts: Sequence[str], requires_grad: bool = False
    ) -> torch.Tensor:
        inputs = self._inputs(image, prompts)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        if requires_grad:
            outputs = self.model(**inputs)
        else:
            with torch.no_grad():
                outputs = self.model(**inputs)
        # CLIP logits_per_image has shape [1, number_of_prompts].
        return outputs.logits_per_image[0]

    def predict(self, image: Image.Image, prompts: Sequence[str]) -> Prediction:
        scores = self.score_image_text(image, prompts, requires_grad=False)
        index = int(torch.argmax(scores).item())
        return Prediction(list(prompts), scores.detach().cpu(), index, prompts[index])

    def masked_score(
        self, image: Image.Image, prompt: str, keep_mask, baseline=(0.0, 0.0, 0.0)
    ) -> float:
        """Score an image after masking pixels where keep_mask is False."""
        import numpy as np
        from PIL import Image as PILImage

        array = np.asarray(image).copy()
        mask = np.asarray(keep_mask).astype(bool)
        array[~mask] = np.array(baseline, dtype=np.uint8)
        masked = PILImage.fromarray(array)
        return float(self.score_image_text(masked, [prompt], requires_grad=False)[0].item())


# Future adapter contract:
# class AquaticCLIPBackend(FrozenAquaticCLIP):
#     Replace model loading and forward hooks with the official repository's
#     checkpoint/API. Keep predict(), score_image_text(), and masked_score().
