# ABYSS-X: Runnable XAI Prototype

This repository implements the three-stage ABYSS-X methodology:

1. **Predict:** run a frozen CLIP-style underwater VLM on a SUIM underwater image and candidate prompts.
2. **Explain and combine:** generate a gradient-based CLIP attribution map, Attention Rollout, and SHAP explanation; normalize them and calculate the Consensus Trust Score (CTS).
3. **Validate and flag:** compare the consensus explanation with a SUIM ground-truth object mask and run deletion faithfulness tests. Low-consensus or poorly localized cases are flagged `UNTRUSTED`.

## Important AquaticCLIP note

The public AquaticCLIP repository is currently a research repository rather than a small pip-installable checkpoint. Its README says the environment was tested on Linux, the full training data are not public, and the public repository includes a training/inference notebook. Therefore this prototype includes a **working CLIP-compatible backend** using Hugging Face `openai/clip-vit-base-patch32`, plus an adapter point for the actual AquaticCLIP checkpoint. Do not describe the fallback CLIP model as AquaticCLIP in the paper. Use the fallback only to debug the XAI pipeline; replace it with the verified AquaticCLIP checkpoint before collecting final results.

## 1. VS Code and Python setup on a MacBook Pro M4 Pro

Install:

- VS Code: https://code.visualstudio.com/
- Git: https://git-scm.com/download/mac
- Python 3.11 or 3.12: https://www.python.org/downloads/macos/

Open this folder in VS Code, then open **Terminal → New Terminal**.

```bash
cd /path/to/abyss_x_impl
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-macos.txt
```

In VS Code, install the **Python** extension from Microsoft and select `.venv/bin/python` using `Cmd+Shift+P → Python: Select Interpreter`.

Check Apple Silicon acceleration:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

The first model download requires internet access. Hugging Face caches model files under `~/.cache/huggingface`.

## 2. Download and arrange SUIM

Download SUIM from the official University of Minnesota page:

https://irvlab.cs.umn.edu/resources/suim-dataset

The official page provides a Google Drive download. SUIM contains 1,525 paired training/validation images and masks, plus 110 paired test images and masks. After downloading and extracting the archive, arrange the folders like this:

```text
data/suim/train_val/images/
data/suim/train_val/masks/
data/suim/TEST/images/
data/suim/TEST/masks/
```

The image and mask filenames should have the same stem. For example:

```text
data/suim/TEST/images/0001.jpg
data/suim/TEST/masks/0001.png
```

SUIM masks are RGB-encoded. Black is background/waterbody; the other colors represent human divers, plants, wrecks, robots, reefs, fish, and sea-floor/rocks. The Streamlit app can evaluate all foreground pixels or one selected SUIM class.

You can verify matching files from the project directory with:

```bash
python - <<'PY'
from abyss_x.suim import load_suim_pairs
pairs = load_suim_pairs("data/suim/TEST/images", "data/suim/TEST/masks")
print(f"Matched SUIM test pairs: {len(pairs)}")
print(pairs[:3])
PY
```

## 3. Open the project in VS Code

1. Download and install [VS Code](https://code.visualstudio.com/).
2. Extract `ABYSS_X_implementation_streamlit.zip`.
3. In VS Code, choose **File → Open Folder** and select the extracted `abyss_x_impl` folder.
4. Open **Terminal → New Terminal**.
5. Create and activate the virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-macos.txt
```

6. Select the environment in VS Code with **Cmd+Shift+P → Python: Select Interpreter → `.venv/bin/python`**.
7. Confirm that the project imports:

```bash
python -c "from abyss_x.suim import load_suim_pairs; print('ABYSS-X SUIM support is ready')"
```

## 4. Run the Streamlit research dashboard

Start the dashboard from the same activated terminal:

```bash
streamlit run streamlit_app.py
```

In the browser:

1. Upload one file from `data/suim/TEST/images/` as the SUIM image.
2. Upload the matching file from `data/suim/TEST/masks/` as the RGB ground-truth mask.
3. Select **All annotated foreground** initially. Later, select a class such as `FV: fish / vertebrate` when evaluating a class-specific image.
4. Click **Run ABYSS-X analysis**.

The dashboard will show the model prediction, all three heatmaps, the consensus map, pairwise explanation agreement, SUIM localization IoU, deletion faithfulness, CTS, and the trust flag.

For reproducible batch processing rather than the browser dashboard:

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

Each sample directory contains the three method overlays, a consensus overlay, and `result.json`; the root output directory contains `summary.json`.

## 5. Run a command-line smoke test

This uses the CLIP-compatible fallback backend to verify the pipeline. It is not the final AquaticCLIP experiment.

```bash
python -m abyss_x.cli explain \
  --image data/suim/TEST/images/0001.jpg \
  --prompts "an underwater image containing marine debris" "an underwater underwater scene" \
  --output outputs/smoke_test
```

## 6. What each file does

| File | Purpose |
|---|---|
| `abyss_x/model.py` | Frozen CLIP-compatible image–text inference and score functions |
| `abyss_x/grad_eclip.py` | Gradient-based CLIP token attribution used as the Grad-ECLIP-style map |
| `abyss_x/attention_rollout.py` | Transformer attention rollout from CLS token to image patches |
| `abyss_x/shap_explainer.py` | SHAP image-region perturbation explanation |
| `abyss_x/consensus.py` | Heatmap normalization, overlap, SUIM localization, CTS, and trust flag |
| `abyss_x/uieb.py` | UIEB raw/reference pairing and preprocessing |
| `abyss_x/suim.py` | SUIM image/mask matching and RGB mask decoding |
| `abyss_x/cli.py` | Command-line entry points |
| `streamlit_app.py` | Interactive prediction, XAI, localization, and CTS dashboard |

## Scientific reporting rule

CTS is an **explanation-consistency and localization signal**, not a probability that the prediction is correct. The primary SUIM evaluation reports:

- pairwise heatmap IoU and mean agreement;
- consensus-to-mask localization IoU;
- deletion or occlusion faithfulness;
- the percentage of cases flagged `UNTRUSTED`.

UIEB can still be added later as an optional raw/reference robustness experiment, but it is no longer required for the main ABYSS-X result. The attached proposal presentation describes UIEB together with pixel-level debris masks; that combination is not available from UIEB alone. The implementation therefore uses SUIM for mask-based localization and reserves UIEB for raw/reference stability, which keeps the reported metrics valid.

## Replacing the fallback with AquaticCLIP

Before final experiments, verify the exact public checkpoint and model API from the AquaticCLIP repository. Then implement the `AquaticCLIPBackend` interface in `abyss_x/model.py`. The XAI modules should receive only three things from the backend:

1. the selected image–text score;
2. the visual-token activations/gradients or attentions;
3. a callable that scores masked images.

That separation keeps the XAI evaluation independent of the model-loading details.

## References

- Alawode et al. (2025), AquaticCLIP: https://arxiv.org/abs/2502.01785
- AquaticCLIP repository: https://github.com/BasitAlawode/AquaticCLIP
- Islam et al. (2020), SUIM: https://arxiv.org/abs/2004.01241
- SUIM official download page: https://irvlab.cs.umn.edu/resources/suim-dataset
- SHAP documentation: https://shap.readthedocs.io/
- Hugging Face Transformers: https://huggingface.co/docs/transformers

The code is an experimental research scaffold. Inspect outputs visually and fix the exact AquaticCLIP adapter before making scientific claims.
