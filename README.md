# ABYSS-X

**Multi-Method Explanation Consensus for Trustworthy Underwater Vision–Language Predictions**

ABYSS-X is a research prototype that audits *why* a vision–language model (VLM) matches an underwater image to a text prompt. It runs three independent explainability methods, combines them into a consensus heatmap, and checks whether the explanations agree with each other, overlap annotated objects, and actually affect the model's score. These signals are combined into a **Consensus Trust Score (CTS)** and a TRUSTED / UNTRUSTED review flag.

> Course project for **BCSE418L — Explainable Artificial Intelligence**, VIT Vellore (School of Computer Science and Engineering).
> Author: **Rini Vaishnavi R S**

![Stage 1 and 2: prediction and explanation maps](docs/figures/stage1_stage2_predict_explain.png)

---

## Why

Underwater images suffer from scattering, low visibility and colour casts. A VLM such as CLIP can still return a high image–text similarity score, but that score says nothing about *which* visual evidence the model used. Individual saliency maps can disagree, and a plausible-looking heatmap may not influence the prediction at all. ABYSS-X puts several checks into a single pipeline.

## Pipeline

```
SUIM image (.jpg) + candidate text prompts
        │
        ▼
Frozen CLIP ViT-B/32 ── image–text logits ── top prompt = explanation target
        │
        ├── Grad-ECLIP-style gradient attribution
        ├── ViT Attention Rollout
        └── SHAP (perturbation-based)
        │
        ▼
Resize + normalise maps → consensus heatmap  C = Normalize[(G + R + S) / 3]
        │
        ▼
Agreement (top-k IoU) + SUIM mask localisation + deletion faithfulness
        │
        ▼
Consensus Trust Score (CTS) → TRUSTED / UNTRUSTED
```

The Streamlit app shows these as three stages: **Predict → Explain → Validate**.

## Metrics

| Metric | Definition |
|---|---|
| Top-k saliency | Highest-valued k = 10% of pixels in each map (configurable) |
| Agreement **A** | Mean pairwise IoU of the top-k masks: `[IoU(G,R) + IoU(G,S) + IoU(R,S)] / 3` |
| Localisation **L** | `IoU(top-k(C), SUIM target mask)`, used only when a matching mask is given |
| Deletion faithfulness **fᵢ** | `clip[(s_orig − s_masked) / (|s_orig| + ε), −1, 1]` per method |
| Faithfulness **F** | `max(0, mean(f_Grad, f_Rollout, f_SHAP))` |
| **CTS** | `0.50·A + 0.25·L + 0.25·F`, re-normalised if a component is missing |

CTS ≥ threshold → **TRUSTED**; otherwise **UNTRUSTED** (needs manual review).

> ⚠️ The CTS weights and threshold are heuristic design choices. **CTS is not a calibrated probability that the prediction is correct.** It is an experimental indicator of how much explanation evidence there is.

## Example output

![Stage 3: validation dashboard](docs/figures/stage3_validate.png)

For a SUIM image with the prompt *"an underwater scene"* (CLIP logit 27.518):

| Signal | Value |
|---|---|
| Agreement A | 0.128 |
| SUIM localisation L | 0.102 |
| Faithfulness F | 0.020 (Grad-ECLIP 0.134, Rollout −0.030, SHAP −0.043) |
| **CTS** | **0.095** → UNTRUSTED |

A negative deletion score means that masking that method's top pixels *raised* the CLIP score, so the explanation was not faithful in this test.

## Repository structure

```
.
├── streamlit_app.py           # UI: upload inputs, run pipeline, show maps and metrics
├── abyss_x/
│   ├── model.py               # Frozen CLIP inference and image–text scoring
│   ├── grad_eclip.py          # Grad-ECLIP-style gradient explanation
│   ├── attention_rollout.py   # ViT attention propagation
│   ├── shap_explainer.py      # SHAP attribution
│   ├── consensus.py           # Agreement, localisation, faithfulness, CTS
│   ├── suim.py                # SUIM colour-mask decoding
│   ├── uieb.py                # UIEB dataset helpers
│   ├── utils.py               # Heatmap processing
│   └── cli.py                 # Command-line entry point
├── configs/
│   └── debris_prompts.txt     # Candidate text prompts
├── data/                      # Datasets go here (not committed, see data/README.md)
├── docs/                      # Report, slides, literature table, figures
├── IMPLEMENTATION_GUIDE.md
├── source_findings.md
└── requirements-macos.txt
```

## Getting started

Tested on macOS with Apple Silicon (PyTorch uses MPS when available).

```bash
git clone https://github.com/<your-username>/abyss-x.git
cd abyss-x

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-macos.txt
```

Download the SUIM dataset as described in [`data/README.md`](data/README.md), then run:

```bash
streamlit run streamlit_app.py
```

In the app:
1. Upload a SUIM `.jpg` image. You can also add its matching `.bmp` mask to get localisation.
2. Enter candidate prompts, one per line, or use `configs/debris_prompts.txt`.
3. Adjust the top-saliency fraction, the CTS threshold, the number of SHAP evaluations and the SUIM category.

The CLIP weights (`openai/clip-vit-base-patch32`) download automatically from Hugging Face the first time you run it.

> The image and its mask must be a matching pair (same file stem). An unrelated mask makes the localisation score meaningless.

## Limitations

- Uses standard CLIP ViT-B/32. Integrating AquaticCLIP, as originally proposed, is future work.
- Patch-level maps are coarse (7×7). Upsampling does not add spatial detail.
- Attention Rollout is not conditioned on the prompt.
- Signed SHAP channels are aggregated, which can lose information.
- Deletion uses black-pixel masking in a single step.
- CTS weights and threshold have not been validated. Top-k IoU is sensitive to object size.
- Results so far are single-image demonstrations, not a dataset-wide benchmark.

## Roadmap

- [ ] Dataset-wide SUIM evaluation and per-class localisation
- [ ] Top-k sensitivity experiments (5 / 10 / 20 / 30%)
- [ ] Deletion and insertion curves
- [ ] Automatic image–mask pairing and batch evaluation
- [ ] AquaticCLIP backend and comparison with the CLIP baseline
- [ ] Threshold calibration against expert or task labels

## Documentation

- [Project report (PDF)](docs/ABYSS-X_Report.pdf)
- [Slides (PDF)](docs/ABYSS-X_Slides.pdf)
- [Literature summary table](docs/ABYSS-X_Literature_Summary_Table.docx)

## Acknowledgements and references

- **SUIM dataset**: Islam, M. J., et al. *Semantic Segmentation of Underwater Imagery: Dataset and Benchmark.* IROS 2020.
- **Grad-ECLIP**: Zhao, C., et al. *Gradient-based Visual Explanation for Transformer-based CLIP.* ICML 2024.
- **CLIP**: Radford, A., et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021.
- **AquaticCLIP**: Alawode, B., et al. *AquaticCLIP: A Vision-Language Foundation Model for Underwater Scene Analysis.* 2025.

The full reference list is in the [report](docs/ABYSS-X_Report.pdf).

Faculty guide: Dr. Abdul Gaffar H, VIT Vellore.

## License

Code is released under the [MIT License](LICENSE). The SUIM dataset is **not** included and keeps its original license and terms.
