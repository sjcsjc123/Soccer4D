"""Review packages bind corrections to the exact input clip and initial solve."""

import json
from pathlib import Path

import numpy as np
import pytest

from soccer_recon.reconstruction.review_bundle import freeze_review, restore_review


def _save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def clip(tmp_path):
    base, reviewed, images = (tmp_path / name for name in ["initial", "reviewed", "images"])
    for path in (base / "web/frames", base / "raw_jsons", reviewed / "team", reviewed / "work", images):
        path.mkdir(parents=True)
    frames = []
    for i in range(2):
        fid = 304 + i
        src = images / f"{fid:06d}.jpg"
        src.write_bytes(bytes([i, i]))
        name = f"{fid:011d}.jpg"
        (base / "raw_jsons" / name).symlink_to(src)
        _save((base / "raw_jsons" / name).with_suffix(".json"), {"joints": [i]})
        (base / "web/frames" / name).write_bytes(bytes([i]))
        frames.append({"frameId": fid, "image": "frames/" + name, "time": round(i / 30, 3)})
    for path in (base, reviewed):
        _save(path / "web/data.json", {"meta": {"fps": 30, "sequenceId": path.name}, "frames": frames})
    for name in [
        "vlm_plan.json",
        "qa/goalkeeper_kits.json",
        "web/camera.json",
        "web/players_appearance.json",
    ]:
        _save(base / name, {"id": "p2"})
    for name in ["smplx_anim.bin", "smplx_pbr_mesh.bin", "kit_gk_alt.png"]:
        (base / "web" / name).write_bytes(b"initial")
    for name in [
        "evidence.json",
        "team/review.json",
        "pose_review/review.json",
        "flight/review.json",
        "flight/visual_inputs.json",
        "qa/pose_fit.json",
    ]:
        _save(reviewed / name, {"frame_id": 304})
    (reviewed / "team/kit_away.png").write_bytes(b"corrected")
    (reviewed / "qa/qa_verify.jpg").write_bytes(b"visual QA")
    np.savez(reviewed / "work/measurements.npz", valid=[True, False], parents=[-1, 0], unused=[1])
    np.savez(reviewed / "work/solution.npz", xyz=[1, 2, 3])
    return base, reviewed, images


def test_restore_portable_without_initial_tree(clip, tmp_path):
    base, reviewed, images = clip
    bundle = freeze_review(base, reviewed, tmp_path / "portable", portable=True)
    assert not any((bundle / "base/raw_jsons").glob("*.jpg"))
    assert not any(p.is_symlink() for p in bundle.rglob("*"))
    base.rename(tmp_path / "archived")
    reviewed.rename(tmp_path / "older")
    restored, rec = tmp_path / "restored", tmp_path / "rec"
    manifest = restore_review(bundle, restored, rec, images_dir=images, reuse_solution=True)
    assert manifest["first_frame"] == 304 and manifest["last_frame"] == 305 and manifest["fps"] == 30
    assert manifest["sequence_id"] == "reviewed"
    assert (rec / "qa/qa_verify.jpg").read_bytes() == b"visual QA"
    assert (rec / "team/kit_away.png").read_bytes() == b"corrected"
    assert (rec / "flight/visual_inputs.json").is_file()
    assert (restored / "web/kit_gk_alt.png").read_bytes() == b"initial"
    assert (restored / "qa/goalkeeper_kits.json").is_file()
    assert (restored / "raw_jsons/00000000304.jpg").samefile(images / "000304.jpg")
    with np.load(rec / "work/measurements.npz") as cache:
        assert set(cache.files) == {"valid", "parents"}
    assert (rec / "work/solution.npz").is_file()
    rec2 = tmp_path / "fresh"
    restore_review(bundle, restored, rec2)
    assert not (rec2 / "work/solution.npz").exists()


def test_compact_validates_base_and_protects_existing_output(clip, tmp_path):
    base, reviewed, _ = clip
    bundle = freeze_review(base, reviewed, tmp_path / "compact")
    assert not (bundle / "base").exists()
    assert (bundle / "plans/vlm_plan.json").read_bytes() == (base / "vlm_plan.json").read_bytes()
    out = tmp_path / "fresh"
    out.mkdir()
    restore_review(bundle, base, out)
    assert (out / "team/review.json").read_bytes() == (reviewed / "team/review.json").read_bytes()
    with pytest.raises(FileExistsError):
        freeze_review(base, reviewed, bundle)
    with pytest.raises(FileExistsError):
        restore_review(bundle, base, reviewed)
    with pytest.raises(ValueError, match="portable"):
        restore_review(bundle, tmp_path / "missing", tmp_path / "new")
    with pytest.raises(ValueError, match="completed fit"):
        restore_review(bundle, base, tmp_path / "new", reuse_solution=True)


@pytest.mark.parametrize(
    "name",
    [
        "web/smplx_anim.bin",
        "web/smplx_pbr_mesh.bin",
        "web/players_appearance.json",
        "raw_jsons/00000000305.json",
        "web/camera.json",
        "web/frames/00000000304.jpg",
    ],
)
def test_rejects_different_initial_actors_camera_mesh_or_inputs(clip, tmp_path, name):
    base, reviewed, _ = clip
    bundle = freeze_review(base, reviewed, tmp_path / "frozen")
    (base / name).write_bytes(b"other")
    with pytest.raises(ValueError, match="does not match"):
        restore_review(bundle, base, tmp_path / "next")
    assert not (tmp_path / "next").exists()


def test_wrong_source_rolls_back_and_manifest_checks_time(clip, tmp_path):
    base, reviewed, images = clip
    bundle = freeze_review(base, reviewed, tmp_path / "frozen", portable=True)
    (images / "000304.jpg").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Source frame 304"):
        restore_review(bundle, tmp_path / "a", tmp_path / "b", images_dir=images)
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
    meta = json.loads((bundle / "manifest.json").read_text())
    _save(bundle / "manifest.json", {**meta, "fps": 25})
    with pytest.raises(ValueError, match="fps"):
        restore_review(bundle, base, tmp_path / "b")


def test_tampered_review_or_unsafe_filename(clip, tmp_path):
    base, reviewed, _ = clip
    bundle = freeze_review(base, reviewed, tmp_path / "frozen")
    (bundle / "review/team/review.json").write_text("{}")
    with pytest.raises(ValueError, match="does not match"):
        restore_review(bundle, base, tmp_path / "next")
    meta = json.loads((bundle / "manifest.json").read_text())
    meta["review_sha256"]["../oops"] = "x"
    _save(bundle / "manifest.json", meta)
    with pytest.raises(ValueError, match="Invalid bundle path"):
        restore_review(bundle, base, tmp_path / "next")
