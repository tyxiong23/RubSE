"""Read benchmark folders as distributed upstream."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class DatasetSample:
    id: str  # the screenshot's file stem, also used to name the HTML and rendering
    image: Path


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file of experiment records; a missing file has none."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _natural(path: Path) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.stem)]


def load_samples(folder: Path) -> list[DatasetSample]:
    """Load the reference screenshots of one benchmark folder.

    UI2Code_N folders (UI2Code-Real, Design2Code) list their screenshots in data.jsonl.
    Otherwise every screenshot in the folder is used; when the folder also holds the
    source pages, as Design2Code-HARD does, only screenshots with a matching .html count.
    """
    folder = Path(folder)
    if (folder / "data.jsonl").is_file():
        images = [folder / row["image_path"] for row in read_jsonl(folder / "data.jsonl")]
    elif folder.is_dir():
        images = sorted((p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), key=_natural)
        if any(folder.glob("*.html")):
            images = [p for p in images if p.with_suffix(".html").is_file()]
    else:
        raise SystemExit(f"Dataset folder not found: {folder}")
    samples = [DatasetSample(image.stem, image.resolve()) for image in images]
    if not samples:
        raise SystemExit(f"No screenshots found in {folder}")
    if len({sample.id for sample in samples}) != len(samples):
        raise SystemExit(f"Screenshot names in {folder} are not unique")
    missing = [str(sample.image) for sample in samples if not sample.image.is_file()]
    if missing:
        raise SystemExit(f"Missing screenshots, e.g. {missing[0]}")
    return samples
