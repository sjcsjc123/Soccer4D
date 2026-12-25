"""Freeze and restore clip-specific review inputs for Chat and API reconstruction.

Compact bundles require the original initial solve. Portable bundles also carry
the initial numeric records and presentation assets, and use the caller's
original frames. A completed fit can be re-exported without rerunning inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

FORMAT = "soccer-visual-review/1"
_REQUIRED = ("evidence.json", "team/review.json", "pose_review/review.json")
_INITIAL = (
    "vlm_plan.json",
    "web/data.json",
    "web/camera.json",
    "web/players_appearance.json",
    "web/smplx_anim.bin",
    "web/smplx_pbr_mesh.bin",
)
_ASSETS = ("kit_*.png", "pitch_rgb.jpg", "ad_boards_*.jpg", "fitg_review.json")
_SOLUTION = ("work/solution.npz", "work/measurements.npz", "qa/pose_fit.json")


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(name: str) -> Path:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or name != p.as_posix() or not p.parts:
        raise ValueError(f"Invalid bundle path {name!r}")
    return p


def _empty(path: Path) -> bool:
    return not path.exists() or (path.is_dir() and not any(path.iterdir()))


@contextmanager
def _new_dir(path: Path):
    """Keep a failed restore out of the next run, even on mounts without directory renames."""
    if path.is_symlink() or not _empty(path):
        raise FileExistsError(f"Use a new directory, refusing to overwrite {path}")
    created = not path.exists()
    path.mkdir(exist_ok=not created, parents=True)
    marker = path / ".restore-in-progress"
    marker.touch(exist_ok=False)
    try:
        yield path
        marker.unlink()
    except BaseException:
        # We own a newly created or previously empty, exclusively claimed directory.
        shutil.rmtree(path)
        if not created:
            path.mkdir()
        raise


def _transfer(src: Path, names, dst: Path | None = None, expected: dict | None = None) -> dict:
    """Read once per asset. Copies are independent of subsequent source edits."""

    def one(name):
        rel = _relative(name)
        data = (src / rel).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if expected is not None and digest != expected[name]:
            raise ValueError(f"Review input does not match the frozen run: {src / rel}")
        if dst:
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        return name, digest

    with ThreadPoolExecutor(max_workers=8) as executor:
        return dict(executor.map(one, sorted(names)))


def _clip(base: Path):
    replay = _json(base / "web/data.json")
    meta, frames = replay["meta"], replay["frames"]
    fps = float(meta["fps"])
    if not math.isfinite(fps) or fps <= 0 or not frames:
        raise ValueError("Expected a nonempty initial solve with a positive fps")
    first = frames[0]["frameId"]
    images = {}
    for i, frame in enumerate(frames):
        fid = frame["frameId"]
        image = _relative(frame["image"])
        if fid != first + i or not math.isclose(frame["time"], i / fps, abs_tol=0.00051):
            raise ValueError(f"Source frame/time mismatch at {fid}")
        if image.parent != Path("frames") or image.name in images:
            raise ValueError(f"Invalid source image mapping at {fid}")
        images[image.name] = fid
    info = {
        "first_frame": first,
        "last_frame": frames[-1]["frameId"],
        "fps": fps,
        "frame_count": len(frames),
    }
    for field, key in (
        ("firstFrame", "first_frame"),
        ("lastFrame", "last_frame"),
        ("frameCount", "frame_count"),
    ):
        if meta.get(field, info[key]) != info[key]:
            raise ValueError(f"Inconsistent {field} in {base}")
    return info, images


def _files(root: Path, *patterns):
    return {
        p.relative_to(root).as_posix() for pattern in patterns for p in root.glob(pattern) if p.is_file()
    }


def _initial_files(base: Path, images: dict):
    names = set(_INITIAL)
    names.update(_files(base, "qa/goalkeeper_kits.json", *("web/" + p for p in _ASSETS)))
    for image in images:
        names.add(f"web/frames/{image}")
        names.add("raw_jsons/" + Path(image).with_suffix(".json").name)
    return names


def source_digest(base: Path, frames: list) -> str:
    """Detect a source or native pose change before reusing saved image comparisons."""
    names = set()
    for frame in frames:
        name = _relative(frame["image"]).name
        names.add("raw_jsons/" + name)
        names.add("raw_jsons/" + Path(name).with_suffix(".json").name)
    return hashlib.sha256(json.dumps(_transfer(base, names), sort_keys=True).encode()).hexdigest()


def freeze_review(base: Path, reviewed: Path, destination: Path, *, portable: bool = False) -> Path:
    """Save reviewed observations and bind them to the exact source and initial solve."""
    base, reviewed, destination = map(Path, (base, reviewed, destination))
    info, images = _clip(base)
    if (reviewed / "web/data.json").exists() and _clip(reviewed) != (info, images):
        raise ValueError("Initial and reviewed frame ranges, times or images differ")
    names = set(_REQUIRED) | _files(
        reviewed,
        "flight/review.json",
        "flight/visual_inputs.json",
        "flight/mid_review.json",
        "flight/qa_flight.jpg",
        "team/link_review.json",
        "review_state.json",
        "review_requests/config.json",
        "review_requests/round_*/done.json",
        "review_requests/round_*/**/window_*/reply.json",
        "review_requests/round_*/**/window_*/system.txt",
        "review_requests/round_*/**/window_*/prompt.txt",
        "review_requests/round_*/**/window_*/retry_prompt.txt",
        *("team/" + p for p in _ASSETS),
    )
    if portable:
        names.update(_files(reviewed, "qa/*.jpg", "team/team_final.jpg", "pose_review/review_panel.jpg"))
    plans = _files(base, "vlm_plan.json", "vlm_plan_chunk_*.json", "fitg_review.json")
    reference = _files(
        reviewed,
        "web/data.json",
        "web/motion.json",
        "web/tracks.csv",
        "web/trajectory.csv",
        "web/camera.json",
        "web/scene.glb",
        "web/pitch_rgb.jpg",
        "web/smplx_anim.bin",
        "web/players_appearance.json",
        "web/kit_*.png",
        "web/visual_review.json",
    )
    with _new_dir(destination) as out:
        plan_hashes = _transfer(base, plans, out / "plans")
        review_hashes = _transfer(reviewed, names, out / "review")
        initial = _initial_files(base, images)
        if portable:
            initial.update(
                _files(
                    base,
                    "web/motion.json",
                    "web/index.html",
                    "web/app.js",
                    "web/motion-renderer.js",
                    "web/webgl-renderer.js",
                    "web/style.css",
                )
            )
        base_hashes = _transfer(base, initial, out / "base" if portable else None)
        source = base / "raw_jsons"
        raw_hashes = _transfer(source, images)
        # Only basenames travel with the bundle; never depend on old absolute symlink targets.
        originals = {
            name: {"frame_id": fid, "file": (source / name).resolve().name, "sha256": raw_hashes[name]}
            for name, fid in images.items()
        }
        solution = {}
        if portable and all((reviewed / name).is_file() for name in _SOLUTION):
            import numpy as np

            cache = out / "solution"
            solution = _transfer(reviewed, [_SOLUTION[0], _SOLUTION[2]], cache)
            # The exporter needs only the rig hierarchy and which rows had native meshes.
            with np.load(reviewed / _SOLUTION[1], allow_pickle=False) as measurements:
                np.savez(cache / _SOLUTION[1], valid=measurements["valid"], parents=measurements["parents"])
            solution.update(_transfer(cache, [_SOLUTION[1]]))
        manifest = {
            "sequence_id": _json(reviewed / "web/data.json")["meta"].get("sequenceId")
            if (reviewed / "web/data.json").is_file()
            else None,
            "format": FORMAT,
            **info,
            "portable": portable,
            "images": originals,
            "base_sha256": base_hashes,
            "review_sha256": review_hashes,
            "plan_sha256": plan_hashes,
            "solution_sha256": solution,
            "reference_sha256": _transfer(reviewed, reference),
        }
        (out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return destination


def _check_sources(root: Path, originals: dict, images_dir: Path | None, link: bool):
    raw = root / "raw_jsons"
    if link:
        raw.mkdir(exist_ok=True)

    def one(item):
        name, spec = item
        for part in (name, spec["file"]):
            if _relative(part).name != part:
                raise ValueError(f"Invalid frame filename {part}")
        files = [raw / name] if not link else []
        if images_dir is not None:
            src = images_dir / spec["file"]
            if not src.is_file():
                src = images_dir / name
            files.append(src)
        for path in files:
            if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
                raise ValueError(f"Source frame {spec['frame_id']} differs from the frozen clip: {path}")
        if link:
            (raw / name).symlink_to(files[0].resolve())

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(one, originals.items()))


def _check_base(base: Path, manifest: dict):
    info, images = _clip(base)
    if any(manifest[key] != value for key, value in info.items()) or images != {
        k: row["frame_id"] for k, row in manifest["images"].items()
    }:
        raise ValueError("Frozen clip does not match the requested frame range or fps")
    if not _initial_files(base, images) <= set(manifest["base_sha256"]):
        raise ValueError("Unexpected initial assets or incomplete manifest")


def restore_review(
    bundle: Path,
    base: Path,
    reviewed: Path,
    *,
    images_dir: Path | None = None,
    reuse_solution: bool = False,
) -> dict:
    """Validate an existing base, or restore a portable one using exact source frames.

    With reuse_solution=True, run only the export stage afterwards. For a fresh
    fit, use the default and run prepare, fit and export in that order.
    """
    bundle, base, reviewed = map(Path, (bundle, base, reviewed))
    if base.resolve() == reviewed.resolve() or reviewed.resolve() in base.resolve().parents:
        raise ValueError("Keep the initial and reviewed directories separate")
    manifest = _json(bundle / "manifest.json")
    if manifest["format"] != FORMAT or not set(_REQUIRED) <= set(manifest["review_sha256"]):
        raise ValueError("Unsupported or incomplete visual review bundle")
    create = _empty(base)
    if create and (not manifest["portable"] or images_dir is None):
        raise ValueError("Restoring without an initial solve requires a portable bundle and images_dir")
    if reuse_solution and set(manifest["solution_sha256"]) != set(_SOLUTION):
        raise ValueError("This bundle contains no completed fit; use a fresh fit")
    if images_dir is not None:
        images_dir = Path(images_dir)
    with _new_dir(reviewed) as out:
        for key, target in (
            ("plans", None),
            ("review", out),
            ("solution", out if reuse_solution else None),
        ):
            expected = manifest[("plan" if key == "plans" else key) + "_sha256"]
            _transfer(bundle / key, expected, target, expected)
        expected = manifest["base_sha256"]
        if create:
            with _new_dir(base) as initial:
                _transfer(bundle / "base", expected, initial, expected)
                _check_base(initial, manifest)
                _check_sources(initial, manifest["images"], images_dir, True)
        else:
            _check_base(base, manifest)
            _transfer(base, expected, expected=expected)
            _check_sources(base, manifest["images"], images_dir, False)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    freeze = commands.add_parser("freeze")
    restore = commands.add_parser("restore")
    for cmd, args in [(freeze, ("base", "reviewed", "bundle")), (restore, ("bundle", "base", "reviewed"))]:
        for name in args:
            cmd.add_argument(name, type=Path)
    freeze.add_argument("--portable", action="store_true")
    restore.add_argument("--images-dir", type=Path)
    restore.add_argument("--reuse-solution", action="store_true")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze_review(args.base, args.reviewed, args.bundle, portable=args.portable)
        print(args.bundle / "manifest.json")
    else:
        restore_review(
            args.bundle,
            args.base,
            args.reviewed,
            images_dir=args.images_dir,
            reuse_solution=args.reuse_solution,
        )
        print(args.reviewed)


if __name__ == "__main__":
    main()
