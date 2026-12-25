"""Supplement standard review windows with exhaustive source / WebGL contact sheets."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soccer_recon.reconstruction.review_images import make_review_pack


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_bytes())


def check_log(folder: Path, sheets: list[dict]) -> int:
    """Check the recorded coverage. Only the reviewer can assess visual accuracy."""
    notes = [json.loads(line) for line in (folder / "observations.jsonl").read_text(
        encoding="utf8").splitlines() if line.strip()]
    entries = {note["sheet"]: note for note in notes}
    if len(entries) != len(notes) or set(entries) != {s["sheet"] for s in sheets}:
        raise ValueError("Missing, unexpected or duplicate sheet observations")
    count = 0
    for s in sheets:
        if digest(folder / s["sheet"] / "comparison.jpg") != s["sha256"]:
            raise ValueError(f"Changed comparison image: {s['sheet']}")
        note = entries[s["sheet"]]
        if note["frames"] != s["frames"] or not isinstance(note["observation"], str) or not note["observation"].strip():
            raise ValueError(f"Review missing or incomplete: {s['sheet']}")
        count += len(s["frames"])
    return count


def run(base: Path, replay: Path, folder: Path, *, check=False):
    data = read(base / "web/data.json")
    ids = [f["frameId"] for f in data["frames"]]
    if not ids or ids != list(range(ids[0], ids[-1] + 1)):
        raise ValueError("Source frames must be continuous and in order")
    fingerprints = {name: digest(replay / "web" / name) for name in (
        "data.json", "smplx_anim.bin", "players_appearance.json", "motion.json"
    )}
    if check:
        record = read(folder / "index.json")
        if record["inputs"] != fingerprints or [i for s in record["sheets"] for i in s["frames"]] != ids:
            raise ValueError("Replay changed or coverage differs. Render to a fresh folder")
        count = check_log(folder, record["sheets"])
        print(f"Observation log covers {count} frames. Visual decisions still require review.")
        return
    folder.mkdir(parents=True, exist_ok=False)
    # Ten divides the regular 60-frame window, keeping detail sheets within each window.
    packs = make_review_pack(base, replay, folder, frames_per_window=10, frame_ids=ids)
    sheets = []
    for p in packs:
        img = p["images"][0]
        brief = read(img.parent / "brief.json")
        if brief["sampled_frames"] != p["frame_ids"]:
            raise ValueError(f"Non-exhaustive comparison: {img}")
        sheets.append({"sheet": img.parent.name, "frames": p["frame_ids"], "sha256": digest(img)})
    if [i for s in sheets for i in s["frames"]] != ids:
        raise ValueError("Rendered contact sheets do not cover the requested interval")
    (folder / "index.json").write_text(json.dumps({"inputs": fingerprints, "sheets": sheets}, indent=2) + "\n")
    print(f"Rendered {len(ids)} frames in {len(sheets)} sheets. Awaiting visual review.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Fresh initial reconstruction")
    parser.add_argument("replay", type=Path, help="Current replay for this review round")
    parser.add_argument("folder", type=Path, help="Separate evidence folder for this round")
    parser.add_argument("--check", action="store_true", help="Check observations before continuing the fit")
    run(**vars(parser.parse_args()))
