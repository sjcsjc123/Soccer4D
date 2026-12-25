"""Release checks that need neither datasets nor inference weights."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from scripts import review_frames, setup_assets
from soccer_recon.perception.data.sources import (
    clamp_boxes, dataset_dir, parse_issia_xgtf_persons,
)


def test_dataset_layouts(tmp_path):
    root = tmp_path / "mounted"
    (root / "other/labels").mkdir(parents=True)
    assert dataset_dir(root, "labels", "other") == root / "other"
    (root / "labels").mkdir()
    assert dataset_dir(root, "labels", "other") == root


def test_issia_person_frames(tmp_path):
    file = tmp_path / "fixture.xgtf"
    file.write_text("""<root xmlns="viper" xmlns:d="data"><file>
    <attribute name="NUMFRAMES"><d:dvalue value="6"/></attribute></file>
    <object name="Person"><d:bbox framespan="1:2 5:5" x="-3" y="4" width="11" height="10"/></object>
    <object name="Ball"><d:bbox framespan="1:6" x="0" y="0" width="3" height="2"/></object></root>""")
    count, boxes = parse_issia_xgtf_persons(file)
    assert count == 6
    assert sorted(boxes) == [1, 2, 5]
    assert clamp_boxes(boxes[2], 10, 10) == [[0, 4, 8, 10]]


def test_setup_verifies_all_selected_files_before_writing(tmp_path, monkeypatch):
    good = tmp_path / "01_demo.tar.gz"
    with tarfile.open(good, "w:gz") as archive:
        item = tarfile.TarInfo("weights/example.txt")
        item.size = 2
        archive.addfile(item, io.BytesIO(b"ok"))
    cfg = tmp_path / "configs"
    cfg.mkdir()
    digest = hashlib.sha256(good.read_bytes()).hexdigest()
    (cfg / "asset_checksums.txt").write_text(f"{digest}  {good.name}\n")
    out = tmp_path / "install"
    monkeypatch.setattr(setup_assets, "ROOT", tmp_path)
    command = ["setup_assets", "--packages-dir", str(tmp_path), "--dest", str(out)]
    monkeypatch.setattr(sys, "argv", command + ["--only", "01_", "02_"])
    assert setup_assets.main() != 0 and not out.exists()
    monkeypatch.setattr(sys, "argv", command)
    (tmp_path / "SHA256SUMS.txt").write_text(f"{'0'*64}  {good.name}\n")
    assert setup_assets.main() != 0 and not out.exists()
    (tmp_path / "SHA256SUMS.txt").write_text(f"{digest}  {good.name}\n")
    assert setup_assets.main() == 0
    assert (out / "weights/example.txt").read_bytes() == b"ok"


def test_template_and_asset_pins():
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs/vlm_api_config.example.yaml").read_bytes())
    profile = cfg["models"][cfg["default_model"]]
    assert profile["api_key"].startswith("${")
    pins = setup_assets.load_checksums(root / "configs/asset_checksums.txt")
    assert sorted(n[:2] for n in pins) == ["01", "02", "03", "04", "05"]
    for name, checksum in pins.items():
        assert len(checksum) == 64 and name.endswith(".tar.gz")


def test_observations_require_exact_frames_and_unchanged_image(tmp_path):
    sheet = tmp_path / "window_0001"
    sheet.mkdir()
    img = sheet / "comparison.jpg"
    img.write_bytes(b"fixture")
    packs = [dict(sheet=sheet.name, frames=[152, 153], sha256=review_frames.digest(img))]
    log = tmp_path / "observations.jsonl"
    note = dict(sheet=sheet.name, frames=[152, 153], observation="test fixture")
    log.write_text(json.dumps(note))
    assert review_frames.check_log(tmp_path, packs) == 2
    for bad in (dict(note, frames=[152]), dict(note, observation=" ")):
        log.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            review_frames.check_log(tmp_path, packs)
    log.write_text(json.dumps(note))
    img.write_bytes(b"different")
    with pytest.raises(ValueError):
        review_frames.check_log(tmp_path, packs)
