# ABYSS-X Implementation Guide

## Methodology mapped to code

### Stage 1 — Predict

`abyss_x/model.py` loads a frozen CLIP-compatible vision–language model. It receives a SUIM underwater image and a list of text prompts. It returns an image–text similarity score for every prompt. The prompt with the highest score is the prediction.

The model weights are never updated. Gradients are temporarily enabled only when Grad-ECLIP-style attribution is calculated.

### Stage 2 — Explain and combine

For the selected prompt, the project generates three heatmaps:

| Method | Code | Evidence |
|---|---|---|
| Grad-ECLIP-style attribution | `grad_eclip.py` | Gradient × activation relevance for the selected image–text score |
| Attention Rollout | `attention_rollout.py` | Accumulated CLS-to-patch Transformer attention |
| SHAP | `shap_explainer.py` | Change in image–text score under region masking |

All maps are normalized, converted to top-k salient masks, and compared pairwise using IoU. The mean pairwise IoU is the explanation-agreement component of CTS.

### Stage 3 — Validate and flag

`consensus.py` calculates:

- explanation agreement;
- consensus-to-ground-truth localization when a SUIM mask is available;
- deletion faithfulness, measured as the score drop after masking salient regions;
- CTS and the `TRUSTED`/`UNTRUSTED` flag.

SUIM provides RGB semantic masks. The Streamlit app can evaluate the consensus top-k region against all annotated foreground pixels or one selected SUIM class. UIEB may still be used as an optional raw/reference robustness set, but SUIM is now the primary validation dataset.

## First setup in VS Code

```bash
cd /path/to/abyss_x_impl
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-macos.txt
```

Select `.venv/bin/python` in the VS Code Python extension.

## SUIM download and layout

Download SUIM from the official University of Minnesota page:

https://irvlab.cs.umn.edu/resources/suim-dataset

The page provides the official Google Drive download. After extracting the archive, arrange it as:

```text
data/suim/train_val/images/*
data/suim/train_val/masks/*
data/suim/TEST/images/*
data/suim/TEST/masks/*
```

The official dataset page describes 1,525 paired training/validation samples and 110 paired test samples. SUIM masks use RGB category codes: black background, blue divers, green plants, cyan wrecks, red robots, magenta reefs, yellow fish, and white sea-floor/rocks.

Check test pair matching:

```bash
python - <<'PY'
from abyss_x.suim import load_suim_pairs
pairs = load_suim_pairs('data/suim/TEST/images', 'data/suim/TEST/masks')
print(f'Matched SUIM test pairs: {len(pairs)}')
print(pairs[:3])
PY
```

## Run the Streamlit dashboard

```bash
streamlit run streamlit_app.py
```

In the browser, upload an image from `data/suim/TEST/images/` and its matching RGB mask from `data/suim/TEST/masks/`. Start with `All annotated foreground`; later select a specific class such as `FV: fish / vertebrate` when appropriate.

For a MacBook smoke test, use 30–50 SHAP evaluations. Increase this only after checking runtime and explanation stability.

For reproducible batch processing:

```bash
python -m abyss_x.cli run-suim \
  --image-dir data/suim/TEST/images \
  --mask-dir data/suim/TEST/masks \
  --prompts-file configs/debris_prompts.txt \
  --limit 10 \
  --shap-evals 50 \
  --category all \
  --output outputs/suim_demo
```

## Debug the pipeline before AquaticCLIP

The default model is `openai/clip-vit-base-patch32` only so the code can be tested. It is **not AquaticCLIP** and must not be used for final paper results.

```bash
python -m abyss_x.cli explain \
  --image data/suim/TEST/images/0001.jpg \
  --prompts "an underwater image containing a fish" "an underwater scene" \
  --output outputs/sample_0001
```

Outputs include:

```text
outputs/sample_0001/result.json
outputs/sample_0001/grad_eclip.png
outputs/sample_0001/attention_rollout.png
outputs/sample_0001/shap.png
```

## How CTS is reported

```text
CTS = weighted explanation agreement
    + SUIM mask localization (when a mask is supplied)
    + deletion faithfulness
```

The default code uses a 10% top-saliency threshold and a CTS threshold of 0.40 as initial engineering values. Do not present 0.40 as a scientific threshold. Select the final threshold on a validation subset and report a sensitivity analysis.

Recommended final experiment columns:

```text
image_id, predicted_prompt, model_score,
agreement, suim_localization, faithfulness,
cts, flag
```

The final paper should report the distribution of CTS, the percentage of `UNTRUSTED` cases, consensus-to-mask IoU, and whether low CTS is associated with poor perturbation faithfulness.

## How to replace the fallback with AquaticCLIP

The official AquaticCLIP repository is https://github.com/BasitAlawode/AquaticCLIP. Its README describes a Linux-tested research environment and a training/inference notebook. The public repository does not expose a simple, universal `from_pretrained()` checkpoint call.

Before the final experiment:

1. Clone the official repository separately.
2. Follow its environment and checkpoint instructions.
3. Confirm how the visual encoder, text encoder, and image–text score are called.
4. Implement those calls behind the same methods in `FrozenAquaticCLIP`:
   - `predict(image, prompts)`;
   - `score_image_text(image, prompts)`;
   - `masked_score(image, prompt, keep_mask)`.
5. Verify that the visual encoder is Transformer-based before using Attention Rollout.
6. Check that the last visual layer exposes patch tokens and gradients before using the Grad-ECLIP-style module.

The XAI code should not be rewritten around undocumented internals. Only the backend adapter should change.
