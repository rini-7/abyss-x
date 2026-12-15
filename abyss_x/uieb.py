from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class UIEBPair:
    raw: Path
    reference: Path | None


def image_files(folder: str | Path) -> list[Path]:
    return sorted(
        path for path in Path(folder).rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_pairs(
    raw_dir: str | Path,
    reference_dir: str | Path | None = None,
    pairs_csv: str | Path | None = None,
) -> list[UIEBPair]:
    raw_dir = Path(raw_dir)
    reference_dir = Path(reference_dir) if reference_dir else None
    if pairs_csv:
        result = []
        with open(pairs_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                result.append(UIEBPair(Path(row["raw"]), Path(row["reference"])))
        return result

    raws = image_files(raw_dir)
    if reference_dir is None:
        return [UIEBPair(path, None) for path in raws]
    references = {path.stem: path for path in image_files(reference_dir)}
    pairs = []
    for raw in raws:
        pairs.append(UIEBPair(raw, references.get(raw.stem)))
    return pairs


def verify_pairs(pairs: list[UIEBPair]) -> dict:
    paired = sum(pair.reference is not None for pair in pairs)
    missing = [str(pair.raw) for pair in pairs if pair.reference is None]
    return {"raw_count": len(pairs), "paired_count": paired, "missing_references": missing}


def open_pair(pair: UIEBPair):
    raw = Image.open(pair.raw).convert("RGB")
    reference = Image.open(pair.reference).convert("RGB") if pair.reference else None
    return raw, reference
