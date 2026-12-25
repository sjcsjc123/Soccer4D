"""Synthetic high crosses with a hidden apex. No match files or external services."""
import unittest

import numpy as np

from soccer_recon.reconstruction.ball3d_physics_wrapper import project_world_points
from soccer_recon.reconstruction import stage_reconstruct as stage


def cross(fps):
    start, end = 417, 417 + 2 * fps
    gap = [start + round(.6 * fps), start + round(1.4 * fps)]
    plan = dict(kick_frames=[dict(frame_id=f, z_est_m=.11) for f in (start, end)],
                fitg_segments=[dict(start=start + 1, end=gap[0] - 1, motion_type="arc")],
                skipped_segments=[dict(start=gap[0], end=gap[1], reason="offscreen_high_cross")])
    K = np.array([[1400., 0, 960], [0, 1400, 540], [0, 0, 1]])
    R = np.array([[1., 0, 0], [0, -.28, -.96], [0, .96, -.28]])
    recs, cams, xyz = [], [], []
    for fid in range(start, end + 1):
        t = (fid - start) / fps
        xyz.append([-11 + 11 * t, -5 + 7 * t, .11 + 4.905 * t * (2 - t)])
        cams.append((K, R, np.array([1.4 * t - 1, -37., 14.])))
        k1 = -.12 + .02 * t
        ball = None
        if not gap[0] <= fid <= gap[1]:
            (u, v), _ = project_world_points(xyz[-1], *cams[-1], k1=k1)
            ball = dict(bbox_xyxy=[u - 4, v - 4, u + 4, v + 4], height_m=xyz[-1][2])
        elif fid == start + fps:
            # Even a confident false detection must stay masked through the solve.
            ball = dict(bbox_xyxy=[110, 90, 120, 100], height_m=.1, score=.99)
        recs.append(dict(frame_id=fid, ball=ball, camera_refined=dict(k1=k1)))
    return recs, cams, plan, np.array(xyz), [start, end]


class ContactFlightTests(unittest.TestCase):
    def test_hidden_apex_with_moving_distorted_camera(self):
        for fps in (25, 50):
            with self.subTest(fps=fps):
                recs, cams, plan, xyz, span = cross(fps)
                reports = []
                result = stage.solve_dual_ref_ball(recs, cams, plan, fps, fallback_ranges=[span, span],
                                                   flight_reports=reports)
                self.assertEqual(len(reports), 1)
                self.assertTrue(reports[0]["used"], reports)
                self.assertLess(np.linalg.norm(result - xyz, axis=1).max(), .25)
                self.assertEqual(np.argmax(result[:, 2]), fps)
                self.assertFalse(any(r.get("ball_physics") for r in recs))
                _, hidden = stage._classify_ball_observations(recs, plan, fps)
                gap = plan["skipped_segments"][0]
                self.assertEqual(hidden, set(range(gap["start"], gap["end"] + 1)))

    def test_no_fitg_reference_ignores_fallback(self):
        recs, cams, plan, _, span = cross(25)
        reports = []
        baseline = stage.solve_dual_ref_ball(recs, cams, plan, 25, use_fitg=False)
        result = stage.solve_dual_ref_ball(recs, cams, plan, 25, use_fitg=False,
                                           fallback_ranges=[span], flight_reports=reports)
        np.testing.assert_array_equal(result, baseline)
        self.assertEqual(reports, [])

    def test_biased_heights_expose_depth_ambiguity_despite_small_image_error(self):
        recs, cams, plan, _, span = cross(25)
        for r in recs:
            if r["ball"]:
                r["ball"]["height_m"] *= .8
        reports = []
        stage.solve_dual_ref_ball(recs, cams, plan, 25, fallback_ranges=[span], flight_reports=reports)
        self.assertTrue(reports[0]["used"])
        self.assertLess(reports[0]["reproj_rmse_px"], 1.)
        self.assertGreater(reports[0]["hypothesis_gap_m"], 1.)

    def test_unsafe_constraints_are_skipped(self):
        for case in ("touch", "accepted_fit", "missing_contact", "hold", "missing_heights", "inconsistent_pixels"):
            with self.subTest(case=case):
                recs, cams, plan, xyz, span = cross(25)
                if case == "touch":
                    plan["kick_frames"].append(dict(frame_id=span[0] + 10, z_est_m=.5))
                elif case == "accepted_fit":
                    recs[8]["ball_physics"] = dict(motion_type="arc", xyz_m=xyz[8].tolist())
                elif case == "missing_contact":
                    recs[-1]["ball"] = None
                elif case == "hold":
                    plan["skipped_segments"].append(dict(start=span[0] + 21, end=span[0] + 25, reason="active_hold"))
                elif case == "missing_heights":
                    for r in recs:
                        if r["ball"]:
                            r["ball"].pop("height_m")
                else:
                    for i in range(1, 14, 2):
                        recs[i]["ball"]["bbox_xyxy"] = [1010, 700, 1020, 710]
                reports = []
                result = stage.solve_dual_ref_ball(recs, cams, plan, 25, fallback_ranges=[span],
                                                   flight_reports=reports)
                self.assertTrue(np.isfinite(result).all())
                self.assertFalse(reports[0]["used"], reports)
                self.assertTrue(reports[0]["reason"])
