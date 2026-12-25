"""Pose-event regression tests with a neutral 22-joint rig and nonzero source frame IDs."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from soccer_recon.reconstruction import player_pose_engine as pose


def neutral_rig():
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
    joints = np.zeros((22, 3))
    for j in range(1, 22):
        joints[j] = joints[parents[j]] + [0, .1, 0]
    for side, sign in enumerate((1., -1.)):
        for jid, y, fwd in [(1, -.10, 0.), (4, -.48, 0.), (7, -.89, 0.), (10, -.94, .12)]:
            joints[jid + side] = [.10 * sign, y, fwd]
        for jid, x in [(16, .18), (18, .42), (20, .67)]:
            joints[jid + side] = [x * sign, .4, 0]
    return joints, parents, .025


class PoseEventTests(unittest.TestCase):
    def setUp(self):
        self.rig = neutral_rig()
        rig = patch.object(pose, "load_canonical_smplx_rig", return_value=self.rig)
        rig.start()
        self.addCleanup(rig.stop)
        self.frame_ids = list(range(100, 140))
        self.span = np.arange(3, 37)
        n = len(self.span)
        rv = np.zeros((22, 3))
        rv[0] = Rotation.from_matrix(pose._build_standing_root(0.)).as_rotvec()
        self.track = dict(
            span=self.span, f0=3, actorIdx=0, vel=np.zeros((n, 2)), speed=np.zeros(n),
            xy_span=np.zeros((n, 2)), obs={f: dict(rotvec=rv, xy=np.zeros(2)) for f in self.span},
        )
        self.ball = np.full((40, 3), np.nan)
        self.ball[10] = [.43, .10, .11]
        self.ball[25] = [.60, -.10, .52]
        self.base, _ = self.fuse()

    def fuse(self, overrides=None):
        labels = {}
        output = pose.fuse_actor_pose_sequence(
            tr=self.track, frame_ids=self.frame_ids, fps=25,
            cams=[(np.eye(3), np.eye(3), np.zeros(3))] * 40, ball_xyz_all=self.ball,
            override=overrides, frame_actions=labels,
        )
        return output, labels

    def joints(self, result, fid):
        i = fid - 103
        return pose._fk_joints_world(
            result[0][i], result[1][i], result[2][i], *self.rig, z_pelvis_override=result[3][i]
        )[0]

    def test_two_contacts_are_local_and_preserve_support(self):
        result, labels = self.fuse([
            dict(action="kick_left", start=108, end=112, event_frame=110, mesh_trust=.1),
            dict(action="volley_right", event_frame=125, mesh_trust=.15),
        ])
        self.assertEqual(set(labels), set(range(108, 113)) | set(range(120, 131)))
        self.assertIn("左脚", labels[110])
        self.assertIn("右脚", labels[125])
        for idx in (0, 2, 3):
            np.testing.assert_array_equal(result[idx], self.base[idx])
        for fid in range(103, 137):
            old, new = self.joints(self.base, fid), self.joints(result, fid)
            if fid not in labels:
                np.testing.assert_array_equal(old, new)
                continue
            plant = 1 if fid < 120 else 0
            ids = np.array([1, 4, 7, 10]) + plant
            np.testing.assert_allclose(new[ids], old[ids], atol=1e-10)
            self.assertGreaterEqual(new[[7, 8, 10, 11], 2].min(), self.rig[2] - .008 - 1e-8)
            for j, k in pose.SMPLX_22_EDGES:
                self.assertAlmostEqual(np.linalg.norm(new[j] - new[k]), np.linalg.norm(old[j] - old[k]))
        for fid, toe, audit in zip((110, 125), (10, 11), result[-1]["pose_events"]):
            pt = self.ball[fid - 100]
            before = np.linalg.norm(self.joints(self.base, fid)[toe] - pt)
            after = np.linalg.norm(self.joints(result, fid)[toe] - pt)
            self.assertGreater(before - after, .1)
            self.assertGreaterEqual(after, .11)
            self.assertAlmostEqual(audit["toe_ball_after_m"], after, places=4)
            self.assertAlmostEqual(audit["toe_ball_before_m"], before, places=4)
        delta = Rotation.from_matrix(result[1].reshape(-1, 3, 3)).magnitude()
        self.assertLess(delta.max(), np.radians(42.))
        np.testing.assert_allclose(np.linalg.det(result[1]), 1., atol=1e-10)
        hip = np.linalg.norm(result[1][:, 0] - self.base[1][:, 0], axis=(1, 2))
        self.assertTrue(hip[5] < hip[6] < hip[7] > hip[8] > hip[9])

    def test_volley_reach_is_from_hip_not_resting_toe(self):
        self.ball[10] = [.73, .10, 1.13]
        updated, _ = self.fuse(dict(event_frame=110, action="volley_left", mesh_trust=.35))
        event = updated[-1]["pose_events"][0]
        self.assertGreater(event["toe_ball_before_m"], 1.20)
        self.assertLess(event["toe_ball_after_m"], event["toe_ball_before_m"])
        np.testing.assert_allclose(self.joints(updated, 110)[11], self.joints(self.base, 110)[11])

    def test_invalid_or_unreachable_contacts_never_move_actor(self):
        self.ball[11] = [20., 10., .11]
        self.ball[12] = [.12, .10, .11]  # Boot already intersects the contact region.
        for extra in [
            {}, dict(start=106, end=109), dict(event_frame=100), dict(event_frame=110, mesh_trust=1.),
            dict(event_frame=110, start=115, end=116), dict(event_frame=111), dict(event_frame=112),
            dict(event_frame=113), dict(event_frame=110, mesh_trust=float("nan")),
        ]:
            with self.subTest(extra=extra):
                got, _ = self.fuse(dict(action="pass_left", facing="left", upper_body="arms_out", **extra))
                for a, b in zip(got[:4], self.base[:4]):
                    np.testing.assert_array_equal(a, b)

    def test_interval_upper_body_preserves_feet_and_yaw_is_bounded(self):
        event = dict(action="linesman_flag", start=107, end=117, facing="up",
                     upper_body="upright_arm_right", mesh_trust=.2)
        got, labels = self.fuse(event)
        other, _ = self.fuse([event])
        self.assertEqual(set(labels), set(range(107, 118)))
        for a, b in zip(got[:4], other[:4]):
            np.testing.assert_array_equal(a, b)
        for fid in range(103, 137):
            old, new = self.joints(self.base, fid), self.joints(got, fid)
            if fid not in labels:
                np.testing.assert_array_equal(new, old)
            np.testing.assert_allclose(old[[7, 8, 10, 11]], new[[7, 8, 10, 11]], atol=1e-10)
        self.assertGreater(np.linalg.norm(self.joints(got, 112)[21] - self.joints(self.base, 112)[21]), .05)
        turn = Rotation.from_matrix(got[1][9, 2] @ self.base[1][9, 2].T).magnitude()
        self.assertGreater(turn, 0.)
        self.assertLessEqual(turn, np.radians(12.))

    def test_overlapping_events_do_not_stack(self):
        kick = dict(action="pass_left", event_frame=110)
        only, _ = self.fuse(kick)
        repeated, labels = self.fuse([dict(action="jog", start=103, end=136), kick, kick])
        self.assertIn("左脚", labels[110])
        self.assertEqual(labels[128], "慢跑")
        for a, b in zip(repeated[:4], only[:4]):
            np.testing.assert_array_equal(a, b)

    def test_legacy_untimed_kick_is_only_an_actor_summary(self):
        result, labels = self.fuse(dict(action="kick_right"))
        self.assertIn("右脚", result[5])
        self.assertEqual(labels, {})
        np.testing.assert_array_equal(result[1], self.base[1])

    def test_trust_scales_contact_work_and_malformed_ball_is_safe(self):
        event = dict(action="pass_left", event_frame=110, facing="ball")
        low, _ = self.fuse(dict(event, mesh_trust=.1))
        high, _ = self.fuse(dict(event, mesh_trust=.8))
        self.assertLess(low[-1]["pose_events"][0]["toe_ball_after_m"],
                        high[-1]["pose_events"][0]["toe_ball_after_m"])
        for invalid in (None, self.ball[:, :2], self.ball[1:]):
            self.ball = invalid
            skipped, _ = self.fuse(event)
            self.assertEqual(skipped[-1]["pose_events"][0]["skip_reason"], "no_valid_ball")
            np.testing.assert_array_equal(skipped[1], self.base[1])


if __name__ == "__main__":
    unittest.main()
