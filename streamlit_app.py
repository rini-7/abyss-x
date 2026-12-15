from __future__ import annotations

import io
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from abyss_x.attention_rollout import attention_rollout_map
from abyss_x.consensus import (
    calculate_cts,
    deletion_faithfulness,
    localization_score,
    stability_score,
)
from abyss_x.grad_eclip import grad_eclip_map
from abyss_x.model import FrozenAquaticCLIP
from abyss_x.shap_explainer import shap_map
from abyss_x.suim import SUIM_CATEGORIES, category_mask, foreground_mask
from abyss_x.utils import normalize_map, resize_map, seed_everything


st.set_page_config(
    page_title="ABYSS-X | Underwater XAI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f7f3ee; }
    [data-testid="stSidebar"] { background: #202f69; }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p {
        color: #f7f3ee;
    }

    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea,
    [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #202f69 !important;
    }
    h1, h2, h3 { color: #263b7a; }
    .hero { padding: 1.2rem 1.4rem; border-left: 7px solid #263b7a;
            background: #eee9e1; margin-bottom: 1rem; }
    .metric-card { background: #eee9e1; border-radius: 8px; padding: .8rem 1rem;
                   border: 1px solid #ded7cd; }
    .small-note { color: #5f687e; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_backend(model_name: str) -> FrozenAquaticCLIP:
    return FrozenAquaticCLIP(model_name=model_name)


def parse_prompts(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def image_from_upload(uploaded_file) -> Image.Image:
    return Image.open(io.BytesIO(uploaded_file.getvalue())).convert("RGB")


def mask_from_upload(uploaded_file) -> Image.Image:
    return Image.open(io.BytesIO(uploaded_file.getvalue())).convert("RGB")


def overlay_figure(image: Image.Image, heatmap: np.ndarray, title: str):
    rgb = np.asarray(image.convert("RGB"))
    resized = resize_map(heatmap, rgb.shape[0], rgb.shape[1])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title("Input")
    axes[1].imshow(rgb)
    axes[1].imshow(resized, cmap="jet", alpha=0.48, vmin=0, vmax=1)
    axes[1].set_title(title)
    for axis in axes:
        axis.axis("off")
    return fig


def agreement_table(maps: dict[str, np.ndarray], top_fraction: float) -> list[dict[str, Any]]:
    names = list(maps)
    rows = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            rows.append(
                {
                    "pair": f"{left.replace('_', ' ').title()} ↔ {right.replace('_', ' ').title()}",
                    "top-k IoU": round(
                        stability_score(maps[left], maps[right], top_fraction), 3
                    ),
                }
            )
    return rows


def explain_image(backend, image, prompt, shap_evals, progress=None):
    steps = [
        ("Grad-ECLIP", lambda: grad_eclip_map(backend, image, prompt)),
        ("Attention Rollout", lambda: attention_rollout_map(backend, image)),
        ("SHAP", lambda: shap_map(backend, image, prompt, max_evals=shap_evals)),
    ]
    maps = {}
    for name, fn in steps:
        maps[name.lower().replace(" ", "_")] = fn()
        if progress:
            progress.progress(min(1.0, len(maps) / len(steps)), text=f"Computed {name}")
    return maps


def main():
    seed_everything(42)
    st.markdown(
        '<div class="hero"><h1>ABYSS-X</h1>'
        '<p><b>Multi-Method Explanation Consensus for Trustworthy Underwater Vision–Language Predictions</b><br>'
        'An interactive research prototype for prediction, explanation, consensus, and validation.</p></div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Experiment controls")
        model_name = st.text_input(
            "Model checkpoint",
            value="openai/clip-vit-base-patch32",
            help="This default is a CLIP-compatible debugging fallback, not AquaticCLIP.",
        )
        prompts_text = st.text_area(
            "Candidate image-text prompts (one per line)",
            value=(
                "an underwater image containing marine debris\n"
                "an underwater image containing a fish\n"
                "an underwater image containing a coral reef\n"
                "an underwater scene"
            ),
            height=130,
        )
        top_fraction = st.slider(
            "Top-saliency fraction", min_value=0.05, max_value=0.30, value=0.10, step=0.01
        )
        cts_threshold = st.slider(
            "CTS review threshold", min_value=0.0, max_value=1.0, value=0.40, step=0.05
        )
        shap_evals = st.select_slider(
            "SHAP evaluations (runtime)", options=[30, 50, 80, 120], value=50
        )
        #st.caption("For a MacBook smoke test, start with 30–50 SHAP evaluations.")
        mask_category = st.selectbox(
            "SUIM mask used for localization",
            ["All foreground"] + list(SUIM_CATEGORIES),
            format_func=lambda value: "All annotated foreground" if value == "All foreground" else f"{value}: {SUIM_CATEGORIES[value]}",
        )

    st.info(
        "CTS measures explanation consistency, SUIM mask localization, and perturbation faithfulness. "
    )

    left, right = st.columns(2)
    with left:
        raw_upload = st.file_uploader(
            "Upload a SUIM underwater image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key="raw"
        )
    with right:
        mask_upload = st.file_uploader(
            "Upload a SUIM mask", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key="mask"
        )

    if raw_upload:
        raw_image = image_from_upload(raw_upload)
        st.image(raw_image, caption="Raw input", width=420)
    #else:
     #   st.markdown(
      #      '<p class="small-note">Upload a SUIM image to begin. The matching RGB mask is optional, but it enables annotated-object localization validation.</p>',
       #     unsafe_allow_html=True,
        #)

    run = st.button("Run ABYSS-X analysis", type="primary", disabled=raw_upload is None)
    if not run:
        with st.expander("Three-stage workflow", expanded=True):
            st.markdown(
                "**01 Predict** — score candidate prompts with the frozen image–text model.  \n"
                "**02 Explain and combine** — generate Grad-ECLIP-style, Attention Rollout, and SHAP maps, then measure top-k overlap.  \n"
                "**03 Validate and flag** — compare the consensus map with the SUIM mask, test deletion faithfulness, and produce CTS plus a trust flag."
            )
        return

    prompts = parse_prompts(prompts_text)
    if len(prompts) < 2:
        st.error("Enter at least two candidate prompts so the model can compare alternatives.")
        return

    try:
        with st.spinner(f"Loading frozen backend: {model_name}"):
            backend = load_backend(model_name)
        prediction = backend.predict(raw_image, prompts)
        progress = st.progress(0.0, text="Starting explanation stage")
        raw_maps = explain_image(backend, raw_image, prediction.label, shap_evals, progress)
        
        # Resize and standardize all explanation maps
        target_width, target_height = raw_image.size

        resized_maps = {}

        for name, heatmap in raw_maps.items():
            heatmap = np.asarray(heatmap)

            print(f"Original {name} shape: {heatmap.shape}")

            # Convert RGB or multi-channel heatmaps to 2D
            if heatmap.ndim == 3:
                if heatmap.shape[-1] in (1, 3, 4):
                    heatmap = np.mean(heatmap, axis=-1)
                elif heatmap.shape[0] in (1, 3, 4):
                    heatmap = np.mean(heatmap, axis=0)
                else:
                    raise ValueError(
                        f"Unexpected heatmap shape for {name}: {heatmap.shape}"
                    )

            if heatmap.ndim != 2:
                raise ValueError(
                    f"{name} must be 2D, got {heatmap.shape}"
                )

            # Resize to the same height and width
            heatmap = resize_map(
                normalize_map(heatmap),
                target_height,
                target_width
            )

            heatmap = np.asarray(heatmap)

            if heatmap.shape != (target_height, target_width):
                raise ValueError(
                    f"{name} resize failed: got {heatmap.shape}, "
                    f"expected {(target_height, target_width)}"
                )

            resized_maps[name] = normalize_map(heatmap)

            print(f"Final {name} shape: {resized_maps[name].shape}")

        raw_maps = resized_maps

        # Combine all maps
        stacked_maps = np.stack(list(raw_maps.values()), axis=0)

        consensus = normalize_map(
            np.mean(stacked_maps, axis=0)
        )

        print("Consensus shape:", consensus.shape)

        faithfulness_values = {
            name: deletion_faithfulness(backend, raw_image, prediction.label, heat, top_fraction)
            for name, heat in raw_maps.items()
        }
        faithfulness = max(0.0, float(np.mean(list(faithfulness_values.values()))))

        reference_stability = None
        reference_maps = None
        localization = None
        suim_mask = mask_from_upload(mask_upload) if mask_upload else None
        #consensus = normalize_map(np.mean([normalize_map(m) for m in raw_maps.values()], axis=0))

        

        if suim_mask is not None:
            mask_array = (
                foreground_mask(suim_mask)
                if mask_category == "All foreground"
                else category_mask(suim_mask, mask_category)
            )
            mask_array = np.asarray(
                Image.fromarray(mask_array.astype(np.uint8) * 255).resize(
                    (consensus.shape[1], consensus.shape[0]), Image.Resampling.NEAREST
                )
            ) > 0
            localization = localization_score(consensus, mask_array, top_fraction)

        cts_result = calculate_cts(
            raw_maps,
            raw_reference_stability=reference_stability,
            localization=localization,
            faithfulness=faithfulness,
            top_fraction=top_fraction,
            threshold=cts_threshold,
        )
        progress.empty()

        st.subheader("Stage 1 — Prediction")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Predicted prompt", prediction.label)
        metric_cols[1].metric("Model score", f"{float(prediction.scores[prediction.index]):.3f}")
        metric_cols[2].metric("CTS", f"{cts_result.cts:.3f}")
        metric_cols[3].metric("Trust flag", cts_result.flag)

        scores = {
            prompt: float(score) for prompt, score in zip(prediction.prompts, prediction.scores)
        }
        st.bar_chart(scores, horizontal=True)
        st.caption(
            f"Backend: `{model_name}` · device: `{backend.device}` · frozen parameters: yes"
        )

        st.subheader("Stage 2 — Explain and combine")

        st.markdown("### Comparison of XAI explanation methods")

        method_names = ["grad-eclip", "attention_rollout", "shap"]
        method_titles = ["Grad-ECLIP", "Attention Rollout", "SHAP"]

        cols = st.columns(3)

        for col, name, title in zip(cols, method_names, method_titles):
            with col:
                st.markdown(f"**{title}**")
                st.pyplot(
                    overlay_figure(raw_image, raw_maps[name], title),
                    clear_figure=True,
                    use_container_width=True
                )

        tabs = st.tabs(["Grad-ECLIP", "Attention Rollout", "SHAP", "Consensus map"])
        for tab, (name, heatmap) in zip(tabs[:3], raw_maps.items()):
            with tab:
                st.pyplot(overlay_figure(raw_image, heatmap, name.replace("_", " ").title()), clear_figure=True)
        with tabs[3]:
            st.pyplot(overlay_figure(raw_image, consensus, "Consensus map"), clear_figure=True)
            st.dataframe(agreement_table(raw_maps, top_fraction), use_container_width=True, hide_index=True)
        with st.expander("Trust Decision Demo (Illustrative)", expanded=False):
            st.caption(
                "This section uses illustrative metric values to test "
                "the CTS decision rule. It is not a real model prediction."
            )

            demo_agreement = st.slider(
                "Demo explanation agreement",
                0.0, 1.0, 0.80, 0.05,
                key="demo_agreement"
            )

            demo_localization = st.slider(
                "Demo SUIM localization",
                0.0, 1.0, 0.75, 0.05,
                key="demo_localization"
            )

            demo_faithfulness = st.slider(
                "Demo deletion faithfulness",
                0.0, 1.0, 0.70, 0.05,
                key="demo_faithfulness"
            )

            demo_cts = (
                0.50 * demo_agreement
                + 0.25 * demo_localization
                + 0.25 * demo_faithfulness
            )

            demo_flag = (
                "TRUSTED"
                if demo_cts >= cts_threshold
                else "UNTRUSTED"
            )

            col1, col2 = st.columns(2)
            col1.metric("Illustrative CTS", f"{demo_cts:.3f}")
            col2.metric("Illustrative decision", demo_flag)

            st.write(
                f"Decision rule: CTS ≥ {cts_threshold:.2f} → TRUSTED"
            )
        st.subheader("Stage 3 — Validate and flag")
        comp_cols = st.columns(5)
        comp_cols[0].metric("Explanation agreement", f"{cts_result.agreement:.3f}")
        comp_cols[1].metric("Deletion faithfulness", f"{faithfulness:.3f}")
        comp_cols[2].metric(
            "SUIM localization",
            "not run" if localization is None else f"{localization:.3f}",
        )
        comp_cols[3].metric("Decision threshold", f"{cts_threshold:.2f}")
        comp_cols[4].metric("Validation mask", "SUIM" if suim_mask is not None else "not uploaded")

        st.dataframe(
            [
                {"method": name.replace("_", " ").title(), "deletion faithfulness": round(value, 3)}
                for name, value in faithfulness_values.items()
            ],
            use_container_width=True,
            hide_index=True,
        )

        if suim_mask is not None:
            with st.expander("SUIM localization comparison", expanded=True):
                mask_cols = st.columns(3)
                mask_cols[0].image(raw_image, caption="SUIM image", use_container_width=True)
                mask_cols[1].image(suim_mask, caption="SUIM RGB ground-truth mask", use_container_width=True)
                mask_cols[2].pyplot(overlay_figure(raw_image, consensus, "Consensus vs SUIM object"), clear_figure=True)
                st.write(
                    "Consensus top-k versus selected SUIM mask IoU: "
                    f"**{localization:.3f}** ({'all foreground' if mask_category == 'All foreground' else mask_category})"
                )

        if cts_result.flag == "TRUSTED":
            st.success(
                "The explanation evidence is sufficiently consistent under the selected engineering threshold. "
                "This is a research trust signal, not a correctness guarantee."
            )
        else:
            st.warning(
                "UNTRUSTED: the explanation methods do not provide enough consistent evidence. "
                "Treat this prediction as requiring review."
            )

        with st.expander("Audit record", expanded=False):
            st.json(
                {
                    "model": model_name,
                    "prediction": prediction.label,
                    "scores": scores,
                    "cts": round(cts_result.cts, 5),
                    "flag": cts_result.flag,
                    "agreement": round(cts_result.agreement, 5),
                    "faithfulness": round(faithfulness, 5),
                    "suim_localization": None if localization is None else round(localization, 5),
                    "suim_mask_category": mask_category if suim_mask is not None else None,
                    "top_saliency_fraction": top_fraction,
                    "threshold": cts_threshold,
                }
            )

    except Exception as exc:
        st.error("The analysis failed. Check the model checkpoint, dependencies, and visual encoder compatibility.")
        st.exception(exc)


if __name__ == "__main__":
    main()
