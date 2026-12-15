from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .attention_rollout import attention_rollout_map
from .consensus import calculate_cts, consensus_map, deletion_faithfulness, localization_score
from .grad_eclip import grad_eclip_map
from .model import FrozenAquaticCLIP
from .shap_explainer import shap_map
from .suim import category_mask, foreground_mask, load_suim_pairs, open_suim_mask
from .uieb import load_pairs, open_pair, verify_pairs
from .utils import resize_map, seed_everything


def save_heatmap(path: Path, image, heatmap, title: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.imshow(image)
    plt.imshow(resize_map(heatmap, image.height, image.width), cmap="jet", alpha=0.45)
    plt.axis("off")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def explain_one(backend, image, prompts, output: Path, shap_evals: int = 80):
    output.mkdir(parents=True, exist_ok=True)
    prediction = backend.predict(image, prompts)
    prompt = prediction.label
    maps = {
        "grad_eclip": grad_eclip_map(backend, image, prompt),
        "attention_rollout": attention_rollout_map(backend, image),
        "shap": shap_map(backend, image, prompt, max_evals=shap_evals),
    }
    raw_reference_stability = None
    faithfulness_values = []
    for name, heat in maps.items():
        save_heatmap(output / f"{name}.png", image, heat, name)
        faithfulness_values.append(
            deletion_faithfulness(backend, image, prompt, heat)
        )
    faithfulness = max(0.0, float(np.mean(faithfulness_values)))
    result = calculate_cts(
        maps, raw_reference_stability=raw_reference_stability, faithfulness=faithfulness
    )
    payload = {
        "prompt": prompt,
        "scores": {p: float(s) for p, s in zip(prediction.prompts, prediction.scores)},
        "agreement": result.agreement,
        "faithfulness": result.faithfulness,
        "cts": result.cts,
        "flag": result.flag,
    }
    (output / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def check_uieb(args):
    pairs = load_pairs(args.raw_dir, args.reference_dir, args.pairs_csv)
    print(json.dumps(verify_pairs(pairs), indent=2))


def explain_command(args):
    seed_everything(42)
    from PIL import Image
    backend = FrozenAquaticCLIP(args.model_name)
    image = Image.open(args.image).convert("RGB")
    payload = explain_one(backend, image, args.prompts, Path(args.output), args.shap_evals)
    print(json.dumps(payload, indent=2))


def run_uieb(args):
    seed_everything(42)
    backend = FrozenAquaticCLIP(args.model_name)
    pairs = load_pairs(args.raw_dir, args.reference_dir, args.pairs_csv)[: args.limit]
    records = []
    for index, pair in enumerate(pairs):
        raw, reference = open_pair(pair)
        out = Path(args.output) / f"sample_{index:04d}"
        payload = explain_one(backend, raw, args.prompts, out, args.shap_evals)
        if reference is not None:
            pred = backend.predict(reference, args.prompts)
            maps_ref = {
                "grad_eclip": grad_eclip_map(backend, reference, pred.label),
                "attention_rollout": attention_rollout_map(backend, reference),
                "shap": shap_map(backend, reference, pred.label, max_evals=args.shap_evals),
            }
            raw_maps = {
                "grad_eclip": np.load(out / "grad_eclip.npy") if False else None
            }
            # A full paired-map cache can be added after the smoke test. This
            # score compares the prediction and explanation pipeline per pair.
            payload["reference_prompt"] = pred.label
            payload["raw_reference_prompt_agrees"] = bool(pred.label == payload["prompt"])
            for name, heat in maps_ref.items():
                save_heatmap(out / f"reference_{name}.png", reference, heat, f"reference {name}")
        payload["raw_path"] = str(pair.raw)
        payload["reference_path"] = str(pair.reference) if pair.reference else None
        records.append(payload)
        print(f"[{index + 1}/{len(pairs)}] {pair.raw.name}: {payload['flag']}")
    Path(args.output).mkdir(parents=True, exist_ok=True)
    (Path(args.output) / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def run_suim(args):
    """Run ABYSS-X over matched SUIM image/mask pairs."""
    from PIL import Image

    seed_everything(42)
    backend = FrozenAquaticCLIP(args.model_name)
    pairs = load_suim_pairs(args.image_dir, args.mask_dir)[: args.limit]
    records = []
    for index, (image_path, mask_path) in enumerate(pairs):
        image = Image.open(image_path).convert("RGB")
        mask_image = open_suim_mask(mask_path)
        prediction = backend.predict(image, args.prompts)
        prompt = prediction.label
        maps = {
            "grad_eclip": grad_eclip_map(backend, image, prompt),
            "attention_rollout": attention_rollout_map(backend, image),
            "shap": shap_map(backend, image, prompt, max_evals=args.shap_evals),
        }
        combined = consensus_map(maps)
        target = foreground_mask(mask_image) if args.category == "all" else category_mask(mask_image, args.category)
        target = np.asarray(
            Image.fromarray(target.astype(np.uint8) * 255).resize(
                (combined.shape[1], combined.shape[0]), Image.Resampling.NEAREST
            )
        ) > 0
        localization = localization_score(combined, target, args.top_fraction)
        faithfulness_values = [
            deletion_faithfulness(backend, image, prompt, heat, args.top_fraction)
            for heat in maps.values()
        ]
        faithfulness = max(0.0, float(np.mean(faithfulness_values)))
        result = calculate_cts(
            maps,
            localization=localization,
            faithfulness=faithfulness,
            top_fraction=args.top_fraction,
            threshold=args.threshold,
        )
        output = Path(args.output) / f"sample_{index:04d}"
        for name, heat in maps.items():
            save_heatmap(output / f"{name}.png", image, heat, name)
        save_heatmap(output / "consensus.png", image, combined, "consensus")
        payload = {
            "image_id": image_path.stem,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "prompt": prompt,
            "scores": {p: float(s) for p, s in zip(prediction.prompts, prediction.scores)},
            "agreement": result.agreement,
            "localization": result.localization,
            "faithfulness": result.faithfulness,
            "cts": result.cts,
            "flag": result.flag,
        }
        output.mkdir(parents=True, exist_ok=True)
        (output / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        records.append(payload)
        print(f"[{index + 1}/{len(pairs)}] {image_path.name}: {result.flag}")
    Path(args.output).mkdir(parents=True, exist_ok=True)
    (Path(args.output) / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser("ABYSS-X prototype")
    sub = parser.add_subparsers(required=True)
    check = sub.add_parser("check-uieb")
    check.add_argument("--raw-dir", required=True)
    check.add_argument("--reference-dir")
    check.add_argument("--pairs-csv")
    check.set_defaults(func=check_uieb)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    common.add_argument("--shap-evals", type=int, default=80)

    explain = sub.add_parser("explain", parents=[common])
    explain.add_argument("--image", required=True)
    explain.add_argument("--prompts", nargs="+")
    explain.add_argument("--prompts-file")
    explain.add_argument("--output", required=True)
    explain.set_defaults(func=explain_command)

    batch = sub.add_parser("run-uieb", parents=[common])
    batch.add_argument("--raw-dir", required=True)
    batch.add_argument("--reference-dir")
    batch.add_argument("--pairs-csv")
    batch.add_argument("--prompts-file", required=True)
    batch.add_argument("--limit", type=int, default=10)
    batch.add_argument("--output", required=True)
    batch.set_defaults(func=run_uieb)

    suim = sub.add_parser("run-suim", parents=[common])
    suim.add_argument("--image-dir", required=True)
    suim.add_argument("--mask-dir", required=True)
    suim.add_argument("--prompts-file", required=True)
    suim.add_argument("--limit", type=int, default=10)
    suim.add_argument("--top-fraction", type=float, default=0.10)
    suim.add_argument("--threshold", type=float, default=0.40)
    suim.add_argument("--category", choices=["all", "HD", "PF", "WR", "RO", "RI", "FV", "SR"], default="all")
    suim.add_argument("--output", required=True)
    suim.set_defaults(func=run_suim)

    args = parser.parse_args()
    if getattr(args, "prompts_file", None):
        args.prompts = [line.strip() for line in Path(args.prompts_file).read_text().splitlines() if line.strip()]
    if hasattr(args, "prompts") and not getattr(args, "prompts", None):
        parser.error("Provide --prompts or --prompts-file")
    args.func(args)


if __name__ == "__main__":
    main()
