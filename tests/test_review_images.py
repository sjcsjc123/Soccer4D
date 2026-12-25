"""Synthetic smoke tests for the offline image-review contract."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from soccer_recon.reconstruction import review_images as review


class ReviewImagesTest(TestCase):
    def test_selection_and_detail_ids(self):
        frames = {i: {"players": []} for i in range(24, 84)}
        frames[31]["players"] = [{"id": "p1", "box": [2, 4, 6, 8]}]
        chosen = review._sample(list(frames), frames, [48], 50)
        self.assertTrue({24, 31, 45, 48, 51, 83}.issubset(chosen))
        self.assertEqual(review._windows(frames, 4, [80, 30, 30]), [[30, 80]])
        self.assertEqual([i for w in review._windows(frames, 17, None) for i in w], list(frames))
        for bad in ([20], [], [80, 93]):
            with self.assertRaises(ValueError):
                review._windows(frames, 4, bad)

    def test_source_coordinates_and_lens(self):
        rect = review._rect((640, 360), [636, 314], 120)
        self.assertEqual(rect, [520, 240, 120, 120])
        self.assertEqual(review._tile_xy([540, 260], rect, (180, 180)), (30, 30))
        camera = {
            "C": [1, 2, 3],
            "K": [[100, 0, 55], [0, 120, 70], [0, 0, 1]],
            "R": np.eye(3).tolist(),
            "k1": 0.2,
        }
        projected = review._joints({"joints": {"head": [2, 2, 5], "pelvis": [0, 0, -1]}}, camera)
        self.assertEqual(projected, {"head": [107.5, 70.0]})

    def test_old_stadium_textures_do_not_enter_turf_review(self):
        with TemporaryDirectory() as tmp:
            web = Path(tmp)
            for side in ("near", "far"):
                path = web / f"ad_boards_{side}.jpg"
                self.assertTrue(cv2.imwrite(str(path), np.full((64, 1024, 3), 230, np.uint8)))
            self.assertFalse(review._turf_edges(web))
            (web / "pitch_rgb.jpg").write_bytes(b"invalid")
            self.assertFalse(review._turf_edges(web))

    def test_pack_uses_original_id_and_separates_observations(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            replay = root / "revised"
            for d in (base / "raw_jsons", base / "web", replay / "web"):
                d.mkdir(parents=True)

            def image(path, color):
                self.assertTrue(cv2.imwrite(str(path), np.full((96, 160, 3), color, np.uint8)))

            def capture(replay, cache, ids):
                for i in ids:
                    image(cache / f"{i}.jpg", 201)

            frames, motion = [], []
            for i in range(77, 80):
                name = f"{i:011d}.jpg"
                image(base / "raw_jsons" / name, 41)
                camera = {
                    "C": [0, 0, 0],
                    "K": [[100, 0, 80], [0, 100, 48], [0, 0, 1]],
                    "R": np.eye(3).tolist(),
                }
                p = {
                    "id": "p8",
                    "sourceId": "p2",
                    "team": "home",
                    "box": [72, 20, 94, 81],
                    "joints": {"pelvis": [0, 0, 5]},
                }
                frames.append(
                    {
                        "frameId": i,
                        "image": "frames/" + name,
                        "imageSize": [160, 96],
                        "camera": camera,
                        "xyz": [0, 0, 4],
                        "players": [p],
                        "ballObservation": "estimated",
                        "reprojection": [80, 48],
                    }
                )
                motion.append({"frameId": i, "players": [p]})
            replay_data = json.dumps({"meta": {"fps": 25}, "frames": frames})
            for folder in (base, replay):
                (folder / "web/data.json").write_text(replay_data)
            (base / "vlm_plan.json").write_text('{"kick_frames":[{"frame_id":77}]}')
            (replay / "web/motion.json").write_text(json.dumps({"frames": motion}))
            (replay / "web/players_appearance.json").write_text('{"actors":[{"id":"p8","kit":"home"}]}')
            # Take edge crops from the revised grass, preserving the field's +Y and -Y order.
            image(base / "web/pitch_rgb.jpg", 235)
            turf = np.zeros((240, 354, 3), np.uint8)
            turf[:24] = (60, 120, 30)
            turf[-24:] = (30, 210, 95)
            self.assertTrue(cv2.imwrite(str(replay / "web/pitch_rgb.jpg"), turf))
            with patch.object(review, "capture_frames", capture):
                packs = review.make_review_pack(base, replay, root / "out", frames_per_window=2)
            self.assertEqual([p["frame_ids"] for p in packs], [[77, 78], [79]])
            self.assertEqual([p["window_id"] for p in packs], [1, 2])
            for pack in packs:
                b = pack["brief"]
                self.assertEqual(len(pack["images"]), 4)
                self.assertEqual(b["actors"][0][:2], ["p2", "home"])
                self.assertEqual(b["poses"][0]["id"], "p2")
                self.assertEqual(b["poses"][0]["depth_to_ball_m"], 1.0)
                self.assertEqual(b["all_contacts"], [{"frame_id": 77, "xyz": [0, 0, 4]}])
                self.assertEqual(b["balls"][0][-1], "estimated")
                self.assertEqual(json.loads((pack["images"][0].parent / "brief.json").read_text()), b)
                self.assertTrue(all(p.is_file() for p in pack["images"]))
                comparison = cv2.imread(str(pack["images"][0]))
                self.assertLess(comparison[80, 100, 0], 65)
                self.assertGreater(comparison[80, 710, 0], 180)
                colors = comparison[:, 100].astype(int)
                far = np.where(np.max(np.abs(colors - [60, 120, 30]), axis=1) < 5)[0]
                near = np.where(np.max(np.abs(colors - [30, 210, 95]), axis=1) < 5)[0]
                self.assertTrue(len(far) > 20 and len(near) > 20 and far.max() < near.min())
                self.assertIn("evidence.notes", b["guide"]["comparison.jpg"])
