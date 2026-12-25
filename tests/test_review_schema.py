"""Chat and API use the same sparse review, per-window coordinates and revision history."""

from __future__ import annotations

import json
from copy import deepcopy

import cv2
import numpy as np
import pytest

from soccer_recon.reconstruction.review_schema import (
    load_review,
    merge_reviews,
    review_user_prompt,
    validate_review,
    write_review,
)
from soccer_recon.reconstruction.visual_review import prepare_ball, write


@pytest.fixture
def replay():
    # The camera looks down, so a horizontal ground displacement of 0.2 m is 2 px.
    frames = []
    for src in range(101, 111):
        frames.append(
            {
                "frameId": src,
                "image": f"frames/{src:011d}.jpg",
                "imageSize": [200, 120],
                "visualUv": [100 + 2 * (src - 101), 60],
                "ballObservation": "visible",
                "xyz": [0.2 * (src - 101), 0.0, 0.11],
                "camera": {
                    "K": [[100.0, 0.0, 100.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]],
                    "R": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
                    "C": [0.0, 0.0, 10.11],
                },
                "players": [{"id": "p1" if src <= 105 else "p3"}, {"id": "p2"}],
            }
        )
    return {"frames": frames, "meta": {"fps": 25}}


def window(*ids):
    return {
        "window_id": 1,
        "frame_ids": list(ids or range(101, 111)),
        "brief": {"source_size": [200, 120], "actors": [["p1", "away", 101, 105, 104]]},
    }


def test_empty_reply_roundtrip_and_lock(tmp_path, replay):
    base = tmp_path / "initial"
    output = tmp_path / "review"
    patch = validate_review("{}", window(), replay)
    state = merge_reviews([patch], replay)
    assert patch["detail_frames"] == []
    assert state["pose_review"]["annotations"] == []
    assert state["evidence"]["image_centres"] == []
    before = deepcopy(state)
    assert write_review(state, base, output) == load_review(output) == before
    assert merge_reviews([patch], replay, previous=state) == before
    (output / "prediction_lock.sha256").touch()
    with pytest.raises(ValueError):
        write_review(state, base, output)
    with pytest.raises(ValueError):
        write_review(state, base, base)


def test_scene_notes_do_not_change_pose_or_ball_observations(replay):
    note = "第103帧场边有固定残影。"
    patch = validate_review({"evidence": {"notes": [note]}}, window(), replay)
    merged = merge_reviews([patch, patch], replay)
    assert merged["evidence"].pop("notes") == [note]
    merged["evidence"]["notes"] = []
    assert merged == merge_reviews([], replay)
    with pytest.raises(ValueError, match="Unknown evidence"):
        validate_review({"evidence": {"use_near_board": True}}, window(), replay)


def test_prompt_and_saved_reply_share_coordinates_and_support_undo(replay):
    patch = {
        "detail_frames": [103, 103, 101],
        "evidence": {
            "image_centres": [[102, 112.25, 62]],
            "contacts": [[102, "p1", "rightToe"]],
            "occlusion_order": [[101, 104, "p1", "front"]],
            "notes": ["右脚外侧触球。"],
        },
        "team": {
            "assignments": [{"id": "p1", "start": 102, "end": 103, "kit": "home", "note": "白底蓝条"}]
        },
        "pose_review": {
            "annotations": [
                {"id": "p1", "frame_id": 102, "joints": {"rightToe": [111, 63], "head": [118, 13]}}
            ]
        },
    }
    pack = window(101, 102, 103, 104)
    direct = validate_review(patch, pack, replay)
    encoded = validate_review("```json\n" + json.dumps(patch) + "\n```", pack, replay)
    assert direct == encoded == validate_review(encoded, pack, replay)
    assert direct["detail_frames"] == [101, 103]
    state = merge_reviews([direct], replay)
    original = deepcopy(state)
    brief = json.loads(review_user_prompt(pack, previous=state).split("\n", 1)[1])
    # Inferred shirt assignments span an entire shot. The next prompt must keep the editable source key.
    assert brief["previous"]["team"]["assignments"] == patch["team"]["assignments"]
    assert state["team"]["assignments"][0]["start"] == 101
    assert not json.loads(review_user_prompt(window(110), previous=state).split("\n", 1)[1])["previous"][
        "pose_review"
    ]["annotations"]
    revision = {
        "remove": {
            "assignments": [[102, 103, "p1"]],
            "contacts": [[102, "p1"]],
            "occlusion_order": [[101, 104, "p1"]],
        },
        "pose_review": {
            "annotations": [
                {"id": "p1", "frame_id": 102, "joints": {"rightToe": None, "leftToe": [97, 60]}}
            ]
        },
    }
    new = merge_reviews([validate_review(revision, pack, replay)], replay, previous=state)
    assert state == original
    assert new["team"]["assignments"] == []
    assert new["evidence"]["contacts"] == new["evidence"]["occlusion_order"] == []
    assert new["pose_review"]["annotations"][0]["joints"] == {"head": [118, 13], "leftToe": [97, 60]}


def test_merged_visibility_precedence_and_distinct_measurements(replay):
    first = {
        "image_centres": [[101, 20, 31]],
        "unresolved": [102],
        "offscreen": [103, 104],
        "inferred_bounces": [105],
    }
    second = {
        "image_centres": [[103, 10, 23]],
        "offscreen": [102],
        "unresolved": [101],
        "position_priors": [[101, 2, 3, 0.7]],
        "rejected_bounces": [105],
    }
    initial, final = [validate_review({"evidence": e}, window(), replay) for e in (first, second)]
    merged = merge_reviews([initial, final], replay)["evidence"]
    prior, uv, source = prepare_ball(replay, merged, {})
    assert source[:5].tolist() == ["estimated", "offscreen", "image_review", "offscreen", "detector"]
    assert np.isnan(uv[[0, 1, 3]]).all()
    np.testing.assert_allclose(prior[0], [2, 3, 0.7])
    np.testing.assert_array_equal(uv[2], [10, 23])
    assert merged["inferred_bounces"] == [] and merged["rejected_bounces"] == [105]


def test_identity_link_propagation_stops_at_cut_and_supports_rollback(replay):
    a = validate_review(
        {"team": {"assignments": [{"id": "p1", "start": 104, "end": 104, "kit": "home"}]}},
        window(104),
        replay,
    )
    b = validate_review(
        {"team": {"links": [{"from": "p1", "to": "p3", "frame_id": 106}]}}, window(106), replay
    )
    state = merge_reviews([a, b], replay)
    assert [p["id"] for p in state["team"]["assignments"]] == ["p1", "p3"]
    for repair in ({"remove": {"links": [[106, "p3"]]}}, {"evidence": {"cuts": [106]}}):
        result = merge_reviews([validate_review(repair, window(106), replay)], replay, previous=state)
        assert [p["id"] for p in result["team"]["assignments"]] == ["p1"]
    invalid = validate_review(
        {"team": {"links": [{"from": "p2", "to": "p3", "frame_id": 106}]}}, window(106), replay
    )
    with pytest.raises(ValueError, match="duplicate"):
        merge_reviews([invalid], replay)


def test_second_keeper_and_partial_palette(tmp_path, replay):
    base, output = tmp_path / "base", tmp_path / "out"
    base.mkdir()
    write(
        base / "vlm_plan.json",
        {"kits": {"home": {"shirt_rgb": [230, 240, 250], "shorts_rgb": [28, 29, 31]}}},
    )
    change = {
        "assignments": [{"id": "p2", "kit": "gk_away", "start": 106, "end": 110}],
        "kits": {"home": {"stripe_style": "vertical"}},
    }
    bad = merge_reviews([validate_review({"team": change}, window(), replay)], replay)
    with pytest.raises(ValueError, match="Missing reviewed kit"):
        write_review(bad, base, output)
    assert not (output / "evidence.json").exists()
    change["kits"]["gk_away"] = {"shirt_rgb": [217, 221, 22]}
    result = write_review(
        merge_reviews([validate_review({"team": change}, window(), replay)], replay), base, output
    )
    assert result["team"]["kits"]["home"]["shorts_rgb"] == [28, 29, 31]
    assert result["team"]["kits"]["gk_away"]["socks_rgb"] == [217, 221, 22]
    assert load_review(output) == result


@pytest.mark.parametrize(
    "reply",
    [
        '{"evidence": {}, "evidence": {}}',
        {"unexpected": []},
        {"evidence": {"image_centres": [[101, 200, 10]]}},
        {"evidence": {"image_centres": [[101, 100, float("nan")]]}},
        {"evidence": {"contacts": [[101, "p3", "leftToe"]]}},
        {"evidence": {"height_guides": [[101, 102, -1.0]]}},
        {"evidence": {"contacts": [[101, "p1", "unknown"]]}},
        {"evidence": {"uncertain": [[103, 101]]}},
        {"evidence": {"offscreen": [103], "unresolved": [103]}},
        {"evidence": {"image_centres": [[101, 22, 23], [101, 24, 23]]}},
        {"evidence": {"position_priors": [[102, 0, 0, -2]]}},
        {"evidence": {"occlusion_order": [[101, 102, "p2", "left"]]}},
        {"evidence": {"image_centres": [[105, 5, 5]]}},
        {"pose_review": {"annotations": [{"id": "p1", "frame_id": 101, "joints": {"leftHeel": [50, 22]}}]}},
        {"team": {"kits": {"home": {"shirt_rgb": [1, 256, 10]}}}},
        {"team": {"links": [{"from": "p1", "to": "p1", "frame_id": 102}]}},
        {
            "flights": [
                {"contacts": [101, 108], "rejected_from_visual_review": {"106": "outside requested window"}}
            ]
        },
        {"remove": {"uncertain": [[109, 110]]}},
    ],
)
def test_invalid_visual_response_is_rejected_before_merging(replay, reply):
    with pytest.raises(ValueError):
        validate_review(reply, window(101, 102, 103), replay)


def test_cross_window_flight_uses_only_inspected_pixels_and_respects_cuts(replay):
    first = validate_review(
        {
            "flights": [
                {
                    "contacts": [{"frame_id": 101, "xyz": [0, 0, 0.4]}, 110],
                    "image_landmarks": [[101, 100, 60], [104, 105, 61]],
                    "accepted_from_visual_review": [[101, 104]],
                    "rejected_from_visual_review": {"103": "occlusion"},
                }
            ]
        },
        window(101, 102, 103, 104),
        replay,
    )
    last = validate_review(
        {
            "flights": [
                {
                    "contacts": [101, 110],
                    "image_landmarks": [[110, 118, 60]],
                    "accepted_from_visual_review": [[106, 110]],
                }
            ]
        },
        window(106, 109, 110),
        replay,
    )
    state = merge_reviews([first, last], replay)
    flight = state["flights"][0]
    assert flight["accepted_from_visual_review"] == [[101, 102], [104, 104], [106, 106], [109, 110]]
    assert flight["contacts"][0]["xyz"] == [0, 0, 0.4]
    assert [r[0] for r in flight["image_landmarks"]] == [101, 104, 110]
    for event in ({"cuts": [102]}, {"inferred_bounces": [102]}, {"contacts": [[102, "p1", "leftToe"]]}):
        with pytest.raises(ValueError):
            merge_reviews([validate_review({"evidence": event}, window(), replay)], replay, previous=state)


def test_flight_fit_on_source_images_then_cache_and_undo(tmp_path, replay):
    base, output = tmp_path / "base", tmp_path / "review"
    (base / "web").mkdir(parents=True)
    (base / "raw_jsons").mkdir()
    for f in replay["frames"]:
        fid = f["frameId"]
        im = np.zeros((120, 200, 3), dtype=np.uint8)
        if fid in (105, 106, 110):
            f["ballObservation"] = "offscreen"
        else:
            cv2.circle(im, tuple(f["visualUv"]), 3, (255, 255, 255), -1)
        assert cv2.imwrite(str(base / "raw_jsons" / f"{fid:011d}.jpg"), im)
    write(base / "web/data.json", replay)
    patch = validate_review(
        {
            "flights": [
                {
                    "contacts": [101, 110],
                    "accepted_from_visual_review": [[101, 109]],
                    "rejected_from_visual_review": {"105": "behind player"},
                }
            ]
        },
        window(),
        replay,
    )
    state = write_review(merge_reviews([patch], replay), base, output)
    assert state == load_review(output)
    _, uv, source = prepare_ball(replay, state["evidence"], state["flight_result"])
    assert source[0] == "flight_review" and source[-1] == "offscreen"
    assert source[4:6].tolist() == ["estimated", "estimated"]
    assert np.isnan(uv[4:6]).all()
    np.testing.assert_allclose(uv[1], [102, 60], atol=0.5)
    # The next round needs no source images when all flight inputs were unchanged.
    for im in (base / "raw_jsons").glob("*.jpg"):
        im.unlink()
    assert write_review(merge_reviews([], replay, previous=state), base, output) == state
    undo = validate_review({"remove": {"flights": [[101, 110]]}}, window(105), replay)
    cleared = write_review(merge_reviews([undo], replay, previous=state), base, output)
    assert cleared["flights"] == [] and "flight_result" not in cleared
    assert not (output / "flight/review.json").exists()
