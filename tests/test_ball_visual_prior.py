"""Synthetic camera tests for optional, image-only soft observations."""

from copy import deepcopy

import numpy as np

from soccer_recon.reconstruction import stage_reconstruct as stage


def sequence():
    camera = (
        np.array([[700.0, 0.0, 300.0], [0.0, 700.0, 200.0], [0.0, 0.0, 1.0]]),
        np.diag([1.0, -1.0, -1.0]),
        np.array([0.0, 0.0, 60.0]),
    )
    recs = [
        {
            "frame_id": i,
            "image_wh": [600, 400],
            "ball": {"height_m": 1.7, "bbox_xyxy": [200 + i, 100, 210 + i, 110]},
            "visual_ball_prior": [205 + i, 105, 0.4],
        }
        for i in range(12)
    ]
    return recs, [camera] * len(recs)


def test_prior_changes_fused_height_but_not_detector_baseline():
    recs, cams = sequence()
    plain = deepcopy(recs)
    for r in plain:
        del r["visual_ball_prior"]

    def solve(seq, enabled):
        return stage.solve_dual_ref_ball(seq, cams, {}, 25, use_fitg=enabled)

    assert np.median(solve(recs, True)[:, 2]) < 0.65
    assert np.median(solve(plain, True)[:, 2]) > 1.5
    np.testing.assert_array_equal(solve(recs, False), solve(plain, False))


def test_absent_detections_do_not_turn_priors_into_visible_centres():
    recs, cams = sequence()
    for rec in recs:
        rec["ball"] = None
    recs[0]["visual_ball_prior"][0] = -1
    recs[1]["visual_ball_prior"][2] = float("nan")
    plan = {"skipped_segments": [{"start": 8, "end": 11, "reason": "offscreen_high_cross"}]}
    xyz = stage.solve_dual_ref_ball(recs, cams, plan, 25)
    np.testing.assert_allclose(xyz[2:8, 2], 0.4, atol=0.01)
    status, hidden = stage._classify_ball_observations(recs, plan, 25)
    assert hidden == {0, 1, 8, 9, 10, 11}
    assert all(status[i] == "estimated" for i in range(2, 8))


def test_replaced_detection_counts_as_estimated():
    recs, _ = sequence()
    recs[4]["visual_ball_replacement"] = True
    status, hidden = stage._classify_ball_observations(recs, {}, 25)
    assert not hidden
    assert status[4] == "estimated"
    assert status[5] == "visible"
