"""Paths and ISSIA annotations for the optional training data pipeline."""
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"


def dataset_dir(root: Path, marker: str, nested: str) -> Path:
    """Prefer direct dataset mounts, with support for the older nested exports."""
    if (root / marker).exists():
        return root
    fallback = Path(os.path.normpath(root / nested))
    if (fallback / marker).exists():
        return fallback
    return root


DEFAULT_ISSIA_ROOT = dataset_dir(
    DATA / "issia_soccer", "original/annotations", "data/issia-soccer"
)
DEFAULT_SOCCERNET_V3_ROOT = dataset_dir(
    DATA / "soccernet_v3", "england_epl", "data/soccernet-v3"
)
DEFAULT_WORLDPOSE_ROOT = dataset_dir(
    DATA / "worldpose/data/worldpose_full_20261013", "split_assignment.json",
    "../football_match/data/worldpose_full_20261013",
)
if os.environ.get("SOCCER4D_WORLDPOSE_ROOT"):
    DEFAULT_WORLDPOSE_ROOT = Path(os.environ["SOCCER4D_WORLDPOSE_ROOT"]).expanduser().resolve()
DEFAULT_INDEX_DIR = ROOT / "outputs/data_index"


def get_issia_camera_paths(root: Path, cam_id: int) -> tuple[Path, Path]:
    prefix = f"Film Role-0 ID-{cam_id}"
    return (
        root / "original/videos" / f"{prefix} T-2 m00s00-000-m00s00-185.avi",
        root / "original/annotations" / f"{prefix} T-0 m00s00-026-m00s01-020.xgtf",
    )


def parse_issia_xgtf_persons(path: Path) -> tuple[int, dict[int, list[list[float]]]]:
    """Expand inclusive ViPER frame spans. Keep the source frame numbering."""
    tree = ElementTree.parse(path)
    count = tree.find(".//{*}file/{*}attribute[@name='NUMFRAMES']/{*}dvalue")
    boxes = defaultdict(list)
    for person in tree.iterfind(".//{*}object[@name='Person']"):
        for box in person.iterfind(".//{*}bbox"):
            attrs = box.attrib
            x, y, w, h = (float(attrs[k]) for k in ("x", "y", "width", "height"))
            if w < 1 or h < 1:
                continue
            for span in attrs.get("framespan", "").split():
                ends = span.split(":")
                for frame in range(int(ends[0]), int(ends[-1]) + 1):
                    boxes[frame].append([x, y, x + w, y + h])
    return int(count.get("value", "0")) if count is not None else 0, dict(boxes)


def clamp_boxes(boxes: list[list[float]], width: int, height: int) -> list[list[float]]:
    """Clip to image bounds, discarding boxes smaller than one pixel."""
    valid = []
    for x1, y1, x2, y2 in boxes:
        left, top = max(0.0, x1), max(0.0, y1)
        right, bottom = min(float(width), x2), min(float(height), y2)
        if right - left >= 1 and bottom - top >= 1:
            valid.append([left, top, right, bottom])
    return valid
