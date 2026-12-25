"""Exercise the Chat and API CLIs with real checkpoints and a tiny portable review."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from soccer_recon.calibration import pitch_texture
from soccer_recon.reconstruction import review_images
from soccer_recon.reconstruction import run_api_reconstruction as api
from soccer_recon.reconstruction import run_visual_review as review
from soccer_recon.reconstruction.visual_review import prepare_assets, read, write


@pytest.fixture
def clip(tmp_path, monkeypatch):
    """Stub expensive computation only. All commands read their state back from disk."""
    base = tmp_path / "initial"
    out = tmp_path / "output"
    for path in (base / "web/frames", base / "raw_jsons"):
        path.mkdir(parents=True)
    frames = []
    for fid in range(31, 35):
        name = f"{fid:011d}.jpg"
        pixels = np.full((120, 200, 3), fid, dtype=np.uint8)
        assert cv2.imwrite(str(base / "raw_jsons" / name), pixels)
        (base / "web/frames" / name).write_bytes((base / "raw_jsons" / name).read_bytes())
        write((base / "raw_jsons" / name).with_suffix(".json"), {})
        frames.append(
            {
                "frameId": fid,
                "time": (fid - 31) / 50,
                "image": "frames/" + name,
                "imageSize": [200, 120],
                "ballObservation": "estimated",
                "players": [],
                "xyz": [0, 0, 0.11],
            }
        )
    write(base / "web/data.json", {"frames": frames, "meta": {"fps": 50}})
    write(base / "web/motion.json", {"frames": frames})
    write(base / "web/players_appearance.json", {"actors": []})
    write(base / "web/camera.json", {})
    write(base / "vlm_plan.json", {})
    for name in ("smplx_anim.bin", "smplx_pbr_mesh.bin"):
        (base / "web" / name).write_bytes(b"initial")

    def capture(replay, cache, ids):
        for fid in ids:
            (cache / f"{fid}.jpg").write_bytes((base / f"raw_jsons/{fid:011d}.jpg").read_bytes())

    def prepare(base, cache):
        np.savez(cache / "measurements.npz", valid=[True], parents=[-1])

    def fit(base, folder, device, steps):
        np.savez(folder / "work/solution.npz", xyz=[0, 0, 0.11])
        write(folder / "qa/pose_fit.json", {"after": {"steps": steps}})

    def export(base, folder, *, sequence_id=None, **kwargs):
        prepare_assets(base, folder)
        data = read(base / "web/data.json")
        data["meta"]["sequenceId"] = sequence_id or folder.name
        write(folder / "web/data.json", data)
        for name in ("motion.json", "players_appearance.json"):
            (folder / "web" / name).write_bytes((base / "web" / name).read_bytes())
        write(folder / "reconstruct_summary.json", {"frames": len(data["frames"])})

    monkeypatch.setattr(review_images, "capture_frames", Mock(side_effect=capture))
    monkeypatch.setattr(review, "prepare", Mock(side_effect=prepare))
    monkeypatch.setattr(review, "fit", Mock(side_effect=fit))
    monkeypatch.setattr(review, "export", Mock(side_effect=export))
    monkeypatch.setattr(api, "call_multimodal_api", Mock(side_effect=AssertionError("Unexpected API call")))
    monkeypatch.setattr(
        api, "run_stage_preprocess", Mock(side_effect=AssertionError("Unexpected inference"))
    )

    def invoke(module, *args):
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
        module.main()

    def run(module=review, rounds=1, destination=out):
        options = []
        if module is api:
            options = [
                "--config",
                tmp_path / "missing.yml",
                "--provider",
                "openai",
                "--model",
                "fake",
                "--api-key",
                "test-placeholder",
            ]
        invoke(
            module,
            "--review-base",
            base,
            "--work-dir",
            destination,
            "--review-rounds",
            rounds,
            "--review-window",
            2,
            "--device",
            "cpu",
            *options,
        )

    return SimpleNamespace(base=base, out=out, root=out / "review_requests", run=run, invoke=invoke)


def test_chat_resumes_partial_windows_details_and_finished_round(clip):
    pending = clip.root / "pending.json"
    clip.run(rounds=3)
    first, second = map(Path, read(pending))
    assert first.with_name("system.txt").is_file()
    assert first.with_name("prompt.txt").is_file()
    write(first, {"detail_frames": [32]})
    clip.run(rounds=3)
    assert read(pending) == [str(second)]
    review_images.capture_frames.assert_called_once()
    write(second, {})
    clip.run(rounds=3)
    (detail,) = map(Path, read(pending))
    assert read(detail.with_name("brief.json"))["sampled_frames"] == [32]
    review.fit.assert_not_called()
    centres = [[32, 99, 56]]
    write(detail, {"evidence": {"image_centres": centres}})
    clip.run(rounds=3)
    assert read(clip.root / "round_01/done.json")["responses"] == 3
    assert review_images.capture_frames.call_args.args[0] == clip.out
    next_first, next_second = map(Path, read(pending))
    prompt = next_first.with_name("prompt.txt").read_text(encoding="utf-8")
    assert json.loads(prompt.split("\n", 1)[1])["previous"]["evidence"]["image_centres"] == centres
    write(next_first, {})
    write(next_second, {})
    clip.run(rounds=3)
    result = read(clip.out / "review_run.json")
    assert result["mode"] == "chat"
    assert [row["changed"] for row in result["rounds"]] == [True, False]
    assert read(clip.out / "evidence.json")["image_centres"] == centres
    assert not pending.exists() and not (clip.root / "round_03").exists()
    assert (clip.out / "prediction_lock.sha256").is_file()
    review.prepare.assert_called_once()
    review.fit.assert_called_once()
    with pytest.raises(ValueError, match="locked"):
        clip.run(rounds=3)


def test_resume_rejects_corrupt_answer(clip):
    clip.run()
    reply = Path(read(clip.root / "pending.json")[0])
    reply.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid saved evidence"):
        clip.run()
    review.fit.assert_not_called()
    assert not (clip.out / "prediction_lock.sha256").exists()


@pytest.mark.parametrize(
    "asset", ["web/smplx_anim.bin", "raw_jsons/00000000031.jpg", "raw_jsons/00000000034.json"]
)
def test_resume_rejects_different_mesh_source_or_native_pose(clip, asset):
    clip.run()
    (clip.base / asset).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        clip.run()
    review_images.capture_frames.assert_called_once()
    review.fit.assert_not_called()
    assert not (clip.out / "prediction_lock.sha256").exists()


def test_api_retries_invalid_json_and_reuses_validated_reply_after_outage(clip):
    request = api.call_multimodal_api
    request.side_effect = [
        ("{", {}),
        ('{"evidence":{"unresolved":[31]}}', {}),
        TimeoutError("interrupted"),
        ("{}", {}),
    ]
    with pytest.raises(TimeoutError, match="interrupted"):
        clip.run(api)
    folder = clip.root / "round_01/window_0001"
    assert (folder / "response_1.txt").read_text() == "{"
    assert read(folder / "reply.json")["evidence"]["unresolved"] == [31]
    initial, retry, failed = [call.kwargs for call in request.call_args_list]
    assert initial["user_text"] == (folder / "prompt.txt").read_text(encoding="utf-8")
    assert retry["user_text"] == (folder / "retry_prompt.txt").read_text(encoding="utf-8")
    assert retry["user_text"].startswith(initial["user_text"] + "\n")
    assert len(initial["image_paths"]) == 4
    assert initial["image_paths"] == retry["image_paths"] != failed["image_paths"]
    review.fit.assert_not_called()
    clip.run(api)
    assert request.call_count == 4
    assert request.call_args.kwargs == failed
    assert read(clip.out / "evidence.json")["unresolved"] == [31]
    usage = read(clip.out / "api_usage.json")
    assert usage["visual_review"]["mode"] == "api"
    assert [call["request"] for call in usage["api_calls"]] == [
        "round_01/window_0001/1",
        "round_01/window_0001/2",
        "round_01/window_0002/1",
    ]
    review.fit.assert_called_once()


def test_api_stops_after_second_invalid_reply_without_caching_it(clip):
    api.call_multimodal_api.side_effect = [("bad json", {}), ('{"evidence":{"unresolved":[34]}}', {})]
    with pytest.raises(ValueError, match="Invalid visual review"):
        clip.run(api)
    folder = clip.root / "round_01/window_0001"
    assert (folder / "response_2.txt").exists()
    assert not (folder / "reply.json").exists()
    assert not (clip.out / "prediction_lock.sha256").exists()
    assert api.call_multimodal_api.call_count == 2
    review.fit.assert_not_called()


def test_chat_and_api_use_identical_prompts_images_and_evidence(clip, tmp_path):
    clip.run()
    answers = [{"evidence": {"image_centres": [[31, 90, 70]]}}, {"evidence": {"unresolved": [34]}}]
    replies = list(map(Path, read(clip.root / "pending.json")))
    for path, patch in zip(replies, answers, strict=True):
        write(path, patch)
    clip.run()
    alt = tmp_path / "api"
    api.call_multimodal_api.side_effect = [(json.dumps(a), {}) for a in answers]
    clip.run(api, destination=alt)
    for path, request in zip(replies, api.call_multimodal_api.call_args_list, strict=True):
        assert request.kwargs["system_prompt"] == path.with_name("system.txt").read_text(encoding="utf-8")
        assert request.kwargs["user_text"] == path.with_name("prompt.txt").read_text(encoding="utf-8")
        for image, _ in request.kwargs["image_paths"]:
            assert image.read_bytes() == path.with_name(image.name).read_bytes()
    # Chat keeps the submitted JSON. The API saves normalized JSON. Solver inputs must agree.
    for name in (
        "evidence.json",
        "team/review.json",
        "pose_review/review.json",
        "review_requests/round_01/merged.json",
    ):
        assert (clip.out / name).read_bytes() == (alt / name).read_bytes()


@pytest.mark.parametrize("target", ["base", "locked", "partial"])
def test_api_prevents_overwriting_initial_locked_or_partial_work(clip, monkeypatch, target):
    monkeypatch.setattr(api, "resolve_model_profile", Mock(side_effect=AssertionError("Model lookup")))
    output = clip.base if target == "base" else clip.out
    args = ["--review-base", clip.base]
    if target == "locked":
        output.mkdir()
        (output / "prediction_lock.sha256").touch()
    elif target == "partial":
        clip.run()
        args = ["--visual-review", "--images-dir", clip.base / "raw_jsons"]
    with pytest.raises(SystemExit) as error:
        clip.invoke(api, "--work-dir", output, *args)
    assert error.value.code == 2
    api.resolve_model_profile.assert_not_called()
    assert not (output / "api_usage.json").exists()


@pytest.mark.parametrize("refit", [False, True])
def test_api_restores_chat_bundle_without_provider_config_or_credentials(
    clip, tmp_path, monkeypatch, refit
):
    clip.run()
    for path in read(clip.root / "pending.json"):
        write(Path(path), {})
    clip.run()
    review.fit.reset_mock()
    review.prepare.reset_mock()
    for name in ("resolve_model_profile", "load_api_config_file", "_expand_env_value"):
        monkeypatch.setattr(api, name, Mock(side_effect=AssertionError(f"Unexpected {name}")))
    restored = tmp_path / "restored"
    clip.invoke(
        api,
        "--review-bundle",
        clip.out / "review_bundle",
        "--work-dir",
        restored,
        "--config",
        tmp_path / "missing.yml",
        "--profile",
        "unconfigured",
        "--images-dir",
        clip.base / "raw_jsons",
        "--device",
        "cpu",
        *(["--refit-review"] if refit else []),
    )
    usage = read(restored / "api_usage.json")
    report = usage["visual_review"]
    assert usage["api_calls"] == []
    assert report["mode"] == ("refit" if refit else "frozen")
    assert report["model_calls"] == 0
    assert report["fps"] == 50 and report["source_frames"] == 4
    assert report["checked_files"]["web/data.json"] and not report["different_files"]
    assert (restored / "prediction_lock.sha256").is_file()
    assert review.fit.call_count == review.prepare.call_count == int(refit)
    api.call_multimodal_api.assert_not_called()
    api.run_stage_preprocess.assert_not_called()


def test_refit_recovers_recorded_settings_and_review_history(clip, tmp_path):
    cmd = (review, "--review-base", clip.base, "--work-dir", clip.out, "--review-steps", 17)
    for _ in range(2):
        clip.invoke(*cmd)
        for path in read(clip.root / "pending.json"):
            write(Path(path), {})
    clip.invoke(*cmd)
    restored = tmp_path / "refit"
    clip.invoke(
        review,
        "--review-bundle",
        clip.out / "review_bundle",
        "--images-dir",
        clip.base / "raw_jsons",
        "--work-dir",
        restored,
        "--refit-review",
    )
    assert review.fit.call_args.args[-1] == read(restored / "review_run.json")["steps"] == 17
    for name in ("prompt.txt", "system.txt", "reply.json"):
        path = Path("review_requests/round_02/window_0001") / name
        assert (restored / path).read_bytes() == (clip.out / path).read_bytes()


@pytest.fixture
def legacy_bundle(clip, tmp_path):
    clip.run()
    for path in read(clip.root / "pending.json"):
        write(Path(path), {})
    clip.run()
    review.prepare.reset_mock()
    review.fit.reset_mock()

    # Older solves could carry textures in both the initial and the reviewed assets.
    data = read(clip.base / "web/data.json")
    data["meta"].update(hasAdBoardsFar=True, hasAdBoardsNear=True)
    write(clip.base / "web/data.json", data)
    (clip.base / "web/ad_boards_far.jpg").write_bytes(b"far")
    (clip.base / "web/pitch_rgb.jpg").write_bytes(b"old turf")
    (clip.out / "team/ad_boards_near.jpg").write_bytes(b"near")
    (clip.out / "team/pitch_rgb.jpg").write_bytes(b"old override")
    review.export(clip.base, clip.out, sequence_id="legacy")
    return review.freeze_review(clip.base, clip.out, tmp_path / "legacy", portable=True)


def test_legacy_bundle_replays_without_implicit_refresh(clip, legacy_bundle, tmp_path):
    restored = tmp_path / "legacy_replay"
    clip.invoke(
        review,
        "--review-bundle",
        legacy_bundle,
        "--review-base",
        clip.base,
        "--work-dir",
        restored,
    )
    assert review.export.call_args.kwargs["legacy_boards"]
    assert read(restored / "review_run.json")["checked_files"]["web/data.json"]
    assert (restored / "web/pitch_rgb.jpg").read_bytes() == b"old override"
    review.fit.assert_not_called()


@pytest.fixture
def clean_turf(monkeypatch):
    def rebuild(base, web, frames):
        assert frames == read(base / "web/data.json")["frames"]
        (web / "pitch_rgb.jpg").write_bytes(b"clean turf")
        return {"version": pitch_texture.VERSION}

    monkeypatch.setattr(pitch_texture, "rebuild_from_records", Mock(side_effect=rebuild))


def test_refitting_legacy_bundle_also_removes_boards(clip, legacy_bundle, tmp_path, clean_turf):
    updated = tmp_path / "new_fit"
    clip.invoke(
        review,
        "--review-bundle",
        legacy_bundle,
        "--review-base",
        clip.base,
        "--work-dir",
        updated,
        "--refit-review",
    )
    review.fit.assert_called_once()
    assert not review.export.call_args.kwargs["legacy_boards"]
    assert not list(updated.rglob("ad_boards_*.jpg"))
    assert (updated / "web/pitch_rgb.jpg").read_bytes() == b"clean turf"
    assert read(updated / "review_run.json")["mode"] == "refit"


def test_refresh_pitch_preserves_frozen_fit_and_exports_replayable_bundle(
    clip, legacy_bundle, tmp_path, clean_turf
):
    updated = tmp_path / "clean"
    before = {
        p: p.read_bytes() for root in (clip.base, legacy_bundle) for p in root.rglob("*") if p.is_file()
    }
    clip.invoke(
        review,
        "--review-bundle",
        legacy_bundle,
        "--review-base",
        clip.base,
        "--work-dir",
        updated,
        "--refresh-pitch",
    )
    assert all(path.read_bytes() == contents for path, contents in before.items())
    data = read(updated / "web/data.json")
    assert data["frames"] == read(clip.out / "web/data.json")["frames"]
    assert data["meta"]["pitchTextureVersion"] == pitch_texture.VERSION
    assert not {"hasAdBoardsFar", "hasAdBoardsNear"}.intersection(data["meta"])
    assert not list(updated.rglob("ad_boards_*.jpg"))
    assert (updated / "web/pitch_rgb.jpg").read_bytes() == b"clean turf"
    result = read(updated / "review_run.json")
    assert result["mode"] == "pitch_refresh" and not result["different_files"]
    assert "web/data.json" not in result["checked_files"]
    assert result["checked_files"]["web/motion.json"]

    restored = tmp_path / "replayed"
    clip.invoke(
        api,
        "--review-bundle",
        updated / "review_bundle",
        "--images-dir",
        clip.base / "raw_jsons",
        "--work-dir",
        restored,
    )
    report = read(restored / "review_run.json")
    assert report["mode"] == "frozen" and not report["different_files"]
    assert report["checked_files"]["web/pitch_rgb.jpg"]
    assert report["checked_files"]["web/data.json"]
    assert (restored / "work/solution.npz").read_bytes() == (clip.out / "work/solution.npz").read_bytes()
    pitch_texture.rebuild_from_records.assert_called_once()
    review.prepare.assert_not_called()
    review.fit.assert_not_called()
    api.call_multimodal_api.assert_not_called()
    api.run_stage_preprocess.assert_not_called()


@pytest.mark.parametrize("module", [review, api])
def test_pitch_refresh_requires_a_frozen_bundle(clip, legacy_bundle, tmp_path, module):
    dest = tmp_path / "invalid"
    args = [module, "--work-dir", dest, "--refresh-pitch"]
    with pytest.raises(SystemExit) as error:
        clip.invoke(*args, "--review-base", clip.base)
    assert error.value.code == 2
    with pytest.raises(ValueError, match="--refit-review"):
        clip.invoke(*args, "--review-bundle", legacy_bundle, "--refit-review")
    assert not dest.exists()
