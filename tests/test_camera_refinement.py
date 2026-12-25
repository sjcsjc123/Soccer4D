"""Synthetic cameras only. Run with python -m unittest discover -s tests -p test_camera_refinement.py."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from soccer_recon.calibration import pitch_line_refiner as pitch
from soccer_recon.calibration import camera_ball_refiner as refine


K = np.array([[800., 0., 480.], [0., 800., 320.], [0., 0., 1.]])
R = np.diag([1., -1., -1.])
C = np.array([0., 0., 105.])


def synthetic_pitch(k1):
    image = np.full((640, 960, 3), (45, 115, 45), dtype=np.uint8)
    for pts, _, name, _ in pitch.build_standard_pitch_primitives()["segments"]:
        camera = (pts - C) @ R.T
        q = camera[:, :2] / camera[:, 2, None]
        uv = K[:2, 2] + K[0, 0] * q * (1 + k1 * np.sum(q*q, axis=1)[:, None])
        cv2.polylines(image, [np.rint(uv * 16).astype(np.int32)], name == "center_circle",
                      (240, 240, 240), 2, cv2.LINE_AA, 4)
    return image


class CameraRefinementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write_frame(self, frame, image, camera_valid=True):
        raw = {"K": K.tolist(), "R": R.tolist(), "C": C.tolist()}
        name = f"{frame:06}.png"
        cv2.imwrite(str(self.root / name), image)
        frame_json = self.root / f"{frame:06}.json"
        frame_json.write_text(json.dumps({
            "image": name, "frame_id": frame, "camera_valid": camera_valid,
            "camera": raw if camera_valid else None,
            "camera_refined": {**raw, "k1": 0.42, "source": "method1_pitch_line_refiner_static"},
        }))
        return frame_json

    def test_radial_validation_and_cache(self):
        frame = self.write_frame(0, synthetic_pitch(-0.09))
        first = refine.refine_sequence_dir(self.root)["method1"]
        self.assertFalse(first["reused_upfront"])
        self.assertAlmostEqual(first["k1"], -0.09, delta=0.035)
        self.assertTrue(first["radial_validation"]["accepted"])
        for zone in first["radial_validation"]["held_out"].values():
            self.assertLess(zone["radial_rmse_px"], zone["pinhole_rmse_px"])
        block = json.loads(frame.read_text())["camera_refined"]
        self.assertEqual(block["cache_version"], refine.CAMERA_REFINEMENT_VERSION)
        self.assertEqual(block["k_per_pixel_squared"], block["k1"] / block["K"][0][0]**2)
        second = refine.refine_sequence_dir(self.root)["method1"]
        self.assertTrue(second["reused_upfront"])
        for key in ("k1", "k_per_pixel_squared", "k1_source", "radial_validation"):
            self.assertEqual(first[key], second[key])
            self.assertEqual(second[key], block[key])
        third = refine.refine_sequence_dir(self.root, refine_distortion=False)["method1"]
        self.assertFalse(third["reused_upfront"])
        self.assertEqual(third["k1"], 0.0)

    def test_edge_regression_and_weak_improvement_are_rejected(self):
        edge = np.arange(100) < 10
        mask = np.ones(100, dtype=bool)
        pinhole = np.ones(100)
        # Overall RMSE improves, but the boundary degrades by 1 px.
        score = pitch._ridge_comparison(pinhole, np.where(edge, 2., .1), mask, edge)
        self.assertLess(score["all"]["radial_rmse_px"], .97)
        self.assertEqual(pitch._radial_gate(score, held_out=True), "edge_regression")
        score = pitch._ridge_comparison(pinhole, .99 * pinhole, mask, edge)
        self.assertEqual(pitch._radial_gate(score, held_out=True), "no_improvement")
        score = pitch._ridge_comparison(pinhole, .5 * pinhole, ~edge, edge)
        self.assertEqual(pitch._radial_gate(score, held_out=True), "insufficient_chalk")

    def test_blank_frame_force_and_mixed_cache(self):
        blank = np.zeros((128, 128, 3), dtype=np.uint8)
        frames = [self.write_frame(i, blank) for i in range(10)]
        result = refine.refine_sequence_dir(self.root)["method1"]
        self.assertFalse(result["accepted"])
        self.assertEqual(result["k1_source"], "unrefined")
        self.assertEqual(result["k1"], 0.)
        self.assertTrue(refine.refine_sequence_dir(self.root)["method1"]["reused_upfront"])
        stdout = io.StringIO()
        with patch.object(sys, "argv", ["refine", "--force-refine", "--sequence-dir", str(self.root)]):
            with contextlib.redirect_stdout(stdout):
                refine.main()
        forced = json.loads(stdout.getvalue())
        self.assertFalse(forced["method1"]["reused_upfront"])
        self.assertFalse(forced["method2"]["reused_upfront"])
        broken = json.loads(frames[-1].read_text())
        del broken["camera_refined"]["cache_version"]
        frames[-1].write_text(json.dumps(broken))
        self.assertFalse(refine.refine_sequence_dir(self.root)["method1"]["reused_upfront"])
        self.assertFalse(refine.refine_sequence_dir(self.root, pitch_length=103.)["method1"]["reused_upfront"])

    def test_unavailable_raw_camera_does_not_restore_stale_distortion(self):
        frame = self.write_frame(0, np.zeros((128, 128, 3), dtype=np.uint8), camera_valid=False)
        refine.refine_sequence_dir(self.root, dry_run=True)
        self.assertIn("camera_refined", json.loads(frame.read_text()))
        refine.refine_sequence_dir(self.root)
        self.assertNotIn("camera_refined", json.loads(frame.read_text()))

    def test_api_cache_checks_metadata_and_current_inputs(self):
        current = refine.camera_cache_is_current
        self.assertFalse(current(self.root, "missing"))
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        self.write_frame(0, image)
        frame = self.write_frame(1, image)
        key = refine.refine_sequence_dir(self.root)["method1"]["cache_key"]
        self.assertTrue(current(self.root, key))
        self.assertFalse(current(self.root, "different-key"))
        original = frame.read_text()
        record = json.loads(original)
        del record["camera_refined"]["k1_source"]
        frame.write_text(json.dumps(record))
        self.assertFalse(current(self.root, key))
        record = json.loads(original)
        record["camera"]["C"][2] += 1.0
        frame.write_text(json.dumps(record))
        self.assertFalse(current(self.root, key))
        frame.write_text(original)
        self.assertTrue(current(self.root, key))
        with frame.with_suffix(".png").open("ab") as stream:
            stream.write(b"changed")
        self.assertFalse(current(self.root, key))
        non_default = refine.refine_sequence_dir(self.root, refine_distortion=False)["method1"]["cache_key"]
        self.assertFalse(current(self.root, non_default))
        frame.write_text("{")
        self.assertFalse(current(self.root, key))

    def test_moving_camera_and_lk_do_not_inherit_static_distortion(self):
        frames = [self.write_frame(i, np.zeros((128, 128, 3), dtype=np.uint8), i != 1) for i in range(3)]
        zoom = K.copy()
        zoom[0, 0] = zoom[1, 1] = 850.
        with patch.object(refine, "smooth_cameras_shot_aware", return_value=[(K, R, C), None, (zoom, R, C)]):
            with patch.object(pitch, "_step_tripod_camera_lk", return_value=((K, R, C), 20, .35)):
                summary = refine.refine_sequence_dir(self.root)["method1"]
        self.assertFalse(summary["static_shot"])
        self.assertEqual(summary["n_propagated_frames"], 1)
        for i, frame in enumerate(frames):
            cam = json.loads(frame.read_text())["camera_refined"]
            self.assertEqual(cam["k1"], 0.)
            self.assertEqual(cam["k1_source"], "tripod_lk_pinhole" if i == 1 else "moving_pinhole")
        self.assertTrue(refine.refine_sequence_dir(self.root)["method1"]["reused_upfront"])
