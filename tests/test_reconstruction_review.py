"""Cross-entry regression tests. No network, GPU, match files or GT required."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from soccer_recon.reconstruction import run_api_reconstruction as api
from soccer_recon.reconstruction import stage_reconstruct as stage
from soccer_recon.reconstruction.prompts import apply_reflection, merge_chunk_plans, validate_and_normalize_plan
from soccer_recon.reconstruction.stage_preprocess import _compute_chunk_windows
from soccer_recon.reconstruction.trajectory_review import (
    depth_diagnostics, fallback_flights, flag_roll_conflicts, segment_rmse, sustained_heights,
)


def record(i, h=1.3):
    x = 200 + i * 3
    return dict(frame_id=i, ball=dict(height_m=h, bbox_xyxy=[x, 100, x + 10, 110], score=.9),
                camera_refined=dict(K=[[700, 0, 300], [0, 700, 200], [0, 0, 1]],
                                    R=np.diag([1, -1, -1]).tolist(), C=[0, 0, 60]))


class TrajectoryTests(unittest.TestCase):
    def test_released_height_uses_single_reference_and_keeps_contact(self):
        recs = [record(i, 1.5 if i % 2 else 1.1) for i in range(40, 57)]
        cams = [tuple(np.asarray(r["camera_refined"][k], dtype=float) for k in ("K", "R", "C"))
                for r in recs]
        plan = dict(uncertain_height_ranges=[[40, 56]])
        direct = stage.solve_dual_ref_ball(recs, cams, plan, 25, use_fitg=False)
        reviewed = stage.solve_dual_ref_ball(recs, cams, plan, 25)
        np.testing.assert_allclose(reviewed, direct, atol=1e-6)
        plan["kick_frames"] = [dict(frame_id=48, z_est_m=.15)]
        anchored = stage.solve_dual_ref_ball(recs, cams, plan, 25)
        self.assertLess(anchored[8, 2], reviewed[8, 2] - .1)

    def test_rmse_reads_physics_key_and_preserves_zero(self):
        self.assertEqual(segment_rmse({"seg_rmse_px": 0., "reproj_rmse_px": 4.}), 0.)
        self.assertEqual(segment_rmse({"reproj_rmse_px": 1.23}), 1.23)
        self.assertIsNone(segment_rmse({"seg_rmse_px": 999.}))
        self.assertEqual(segment_rmse({}, 4.), 4.)

    def test_roll_review_only_changes_flagged_frames(self):
        kw = dict(frame_start=0, frame_end=60, fps=25)
        plan = validate_and_normalize_plan(dict(
            fitg_segments=[dict(start=0, end=39, motion_type="straight"),
                           dict(start=40, end=60, motion_type="arc")],
            ground_roll_ranges=[[0, 39]]), **kw)
        recs = [record(i, 1.3 if 15 <= i < 25 else .1) for i in range(61)]
        reports = [dict(segment_id=1, frames=[0, 39], motion_type="straight")]
        flag_roll_conflicts(reports, plan, recs, 25, set())
        self.assertEqual(reports[0]["height_evidence"][0]["frames"], [15, 24])
        self.assertFalse(sustained_heights(recs, 25, set(range(15, 25))))
        self.assertFalse(sustained_heights([record(i) for i in range(7)], 25))
        reply = dict(uncertain_height_ranges=[[-10, 100]], updated_fitg_segments=[plan["fitg_segments"][0]])
        revised = apply_reflection(plan, reply, reports, **kw)
        self.assertEqual(revised["ground_roll_ranges"], [[0, 14], [25, 39]])
        self.assertEqual([(s["start"], s["end"]) for s in revised["fitg_segments"]], [(0, 14), (25, 39), (40, 60)])
        self.assertEqual(plan["ground_roll_ranges"], [[0, 39]])
        self.assertEqual(validate_and_normalize_plan(revised, **kw), revised)

    def test_short_segments_and_bounce_boundaries(self):
        plan = validate_and_normalize_plan(
            {"fitg_segments": [dict(start=0, end=30, motion_type="arc")], "bounce_frames": [9, 17]},
            frame_start=0, frame_end=30, fps=25)
        self.assertEqual([(s["start"], s["end"]) for s in plan["fitg_segments"]], [(0, 9), (17, 30)])
        self.assertEqual(plan["skipped_segments"][0]["start"], 9)

    def test_review_preserves_neighbours_and_legacy_heights(self):
        kw = dict(frame_start=0, frame_end=18, fps=25)
        plan = validate_and_normalize_plan(dict(
            fitg_segments=[dict(start=0, end=9), dict(start=9, end=18)],
            bounce_frames=[9], uncertain_height_ranges=True), **kw)
        reports = [dict(segment_id=1, frames=[0, 9], motion_type="arc", flag_high_rmse=True)]
        self.assertEqual(apply_reflection(plan, {"updated_bounce_frames": [10]}, reports, **kw), plan)
        recs = [record(i, "1.2") for i in range(10)]
        self.assertEqual(sustained_heights(recs, 25)[0]["median_m"], 1.2)
        self.assertIsNone(stage.parse_frame_ball_height(record(1, "nan")))

    def test_long_cross_stays_hidden_outside_view(self):
        plan = validate_and_normalize_plan({
            "kick_frames": [100, 168], "skipped_segments": [
                dict(start=128, end=164, reason="offscreen_high_cross")]}, frame_start=100, frame_end=168, fps=25)
        report = dict(segment_id=1, motion_type="rejected", requested_motion_type="arc", frames=[101, 127])
        flights = fallback_flights(plan, [report], 25)
        self.assertEqual(flights, [[100, 168]])
        recs = [record(i) for i in range(100, 169)]
        status, hidden = stage._classify_ball_observations(recs, plan, 25)
        xyz = np.zeros((len(recs), 3))
        summary, flags = depth_diagnostics(list(status), status, xyz, xyz + 4., [report], plan, flights)
        self.assertEqual(summary["flagged_in_view_frames"], len(recs) - len(hidden))
        self.assertNotIn(131, flags)
        plan["skipped_segments"][0]["reason"] = "active_hold"
        self.assertEqual(fallback_flights(plan, [report], 25), [[100, 127]])

    def test_split_rejected_arcs_and_aerial_synonyms_merge_safely(self):
        # Two sibling rejected arcs separated by an inline false-positive mask merge into one deduplicated flight.
        plan = validate_and_normalize_plan({
            "kick_frames": [100, 174],
            "skipped_segments": [dict(start=149, end=150, reason="false_positive_player_limb")],
        }, frame_start=100, frame_end=174, fps=25)
        reps = [
            dict(segment_id=1, motion_type="rejected", requested_motion_type="arc", frames=[100, 148]),
            dict(segment_id=2, motion_type="rejected", requested_motion_type="arc", frames=[151, 174]),
        ]
        self.assertEqual(fallback_flights(plan, reps, 25), [[100, 174]])

        # Aerial synonyms (lofted/high_arc/offscreen) extend to contact, while out-of-bounds/bounce never bridges.
        plan2 = validate_and_normalize_plan({
            "kick_frames": [100, 173],
            "skipped_segments": [
                dict(start=101, end=138, reason="missed_lofted_cross_obs"),
                dict(start=115, end=163, reason="offscreen_and_false_positive_detections"),
            ],
        }, frame_start=100, frame_end=173, fps=25)
        rep2 = [dict(segment_id=1, motion_type="rejected", requested_motion_type="arc", frames=[164, 173])]
        self.assertEqual(fallback_flights(plan2, rep2, 25), [[100, 173]])

        plan2["skipped_segments"][1]["reason"] = "offscreen_out_of_bounds_dead_ball"
        self.assertEqual(fallback_flights(plan2, rep2, 25), [[164, 173]])
        plan2["skipped_segments"][1]["reason"] = "offscreen_bottom_bounce"
        self.assertEqual(fallback_flights(plan2, rep2, 25), [[164, 173]])

    def test_rejected_and_skipped_have_no_physics(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "raw_jsons").mkdir()
            for i in range(10):
                row = record(i)
                if i >= 4:
                    row["ball"] = None
                (work / "raw_jsons" / f"{i:04d}.json").write_text(json.dumps(row))
            result = stage.run_fitg_from_plan(work, {
                "fitg_segments": [dict(start=0, end=9, motion_type="arc")],
                "skipped_segments": [dict(start=0, end=5, reason="occluded_by_player")]}, 25)
            self.assertTrue(result["needs_reflection"])
            self.assertIsNone(result["segment_reports"][0]["reproj_rmse_px"])
            self.assertIn("insufficient_valid_obs", result["segment_reports"][0]["reject_reason"])
            self.assertTrue(all(bp is None for bp in result["per_frame_bp"]))
            self.assertEqual(result["recs"][0]["ball"], record(0)["ball"])

    def test_absolute_ids_and_contradictory_skips(self):
        plan = dict(fitg_segments=[dict(start=8, end=20, motion_type="straight")],
                    skipped_segments=[dict(start=9, end=13, reason="active_hold"),
                                      dict(start=19, end=20, reason="offscreen")])
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "raw_jsons").mkdir()
            for i in range(8, 21):
                (work / "raw_jsons" / f"{i}.json").write_text(json.dumps(record(i)))
            result = stage.run_fitg_from_plan(work, plan, 25)
            self.assertEqual([r["frame_id"] for r in result["recs"]], list(range(8, 21)))
            self.assertEqual(result["plan_norm"]["fitg_segments"], [])
            self.assertTrue(all(p is None for p in result["per_frame_bp"]))
            (work / "vlm_pack").mkdir()
            (work / "vlm_pack/pack_meta.json").write_text('{"fps":50}')
            with self.assertRaisesRegex(ValueError, "fps"):
                stage.run_fitg_from_plan(work, plan, 25)

    def test_event_merge_and_window_ownership(self):
        fids = list(range(400, 699))
        windows = _compute_chunk_windows(fids, 25, max_chunk_s=6, overlap_s=1, fixed_chunks=True)
        self.assertEqual([(c["start_idx"], c["end_idx"]) for c in windows], [(0, 149), (125, 274), (250, 298)])
        owned = [i for c in windows for i in range(c["core_start_idx"], c["core_end_idx"] + 1)]
        self.assertEqual(owned, list(range(299)))
        specs = [dict(frame_range=[400, 549], core_frame_range=[400, 536]),
                 dict(frame_range=[525, 674], core_frame_range=[537, 674])]
        plans = [{"player_pose_overrides": {"p3": [
            dict(action="stand", event_frame=410), dict(action="pass_left", event_frame=539)]}},
                 {"player_pose_overrides": {"p3": dict(action="volley_left", event_frame=538),
                                            "p2": dict(action="gk_rush", event_frame=590)}}]
        merged = merge_chunk_plans(plans, specs, frame_start=400, frame_end=674, fps=25)
        events = merged["player_pose_overrides"]
        self.assertEqual([e["action"] for e in events["p3"]], ["stand", "volley_left"])
        self.assertEqual(events["p2"][0]["event_frame"], 590)

    def test_api_cache_force_priority(self):
        args = SimpleNamespace(force_refine=True, reuse_preprocess=True)
        self.assertFalse(api._reuse_allowed({}, args, Path(".")))
        args.force_refine = False
        self.assertFalse(api._reuse_allowed({"refine_summary": {"method1": {"enabled": True}}}, args, Path(".")))

    def test_api_review_limits_sheets_and_prefers_owning_window(self):
        with tempfile.TemporaryDirectory() as directory:
            chunks = []
            reports = []
            for i in range(6):
                path = Path(directory) / str(i)
                path.touch()
                chunks.append(dict(core_frame_range=[100*i, 100*i+99],
                                   frame_range=[100*i-10, 100*i+109],
                                   vlm_pack=dict(sheet_events_zoom=str(path), sheet_ball_curve=str(path))))
                if i:
                    reports.append(dict(flag_roll_height_conflict=True, frames=[100*i-30, 100*i+10],
                                        height_evidence=[dict(frames=[100*i, 100*i+8])]))
            selected = api._review_images(chunks, reports, dict(zoom_detail='high', overview_detail='low'))
            self.assertEqual([(p.name, d) for p, d in selected], [(str(i), "high") for i in range(1, 5)])


    def test_api_and_chat_same_review(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            work = Path(directory)
            (work / "raw_jsons").mkdir()
            for i in range(30):
                (work / "raw_jsons" / f"{i:04d}.json").write_text(json.dumps(record(i, 1.5 if 10 <= i < 20 else .11)))
            # Test the actual request serializer, response parser and solver. Only HTTP, stage 0
            # and final asset generation are mocked. No real provider credentials are loaded.
            pack = {}
            for key in ("sheet_overview", "sheet_ball_curve", "sheet_events_zoom", "sheet_players_pose", "llm_brief"):
                path = work / key
                path.write_text(json.dumps({"frame_range": [0, 29]}))
                pack[key] = str(path)
            meta = dict(chunks=[dict(frame_range=[0, 29], vlm_pack=pack)], token_estimate={})
            initial = dict(fitg_segments=[dict(start=0, end=29, motion_type="straight")], ground_roll_ranges=[[0, 29]])
            review = dict(uncertain_height_ranges=[[10, 19]])
            calls = []
            def fake_post(url, **kwargs):
                calls.append(kwargs["json"]["messages"][-1]["content"])
                payload = initial if len(calls) == 1 else review
                return SimpleNamespace(status_code=200, headers={}, json=lambda: {
                    "choices": [{"message": {"content": json.dumps(payload)}}]})
            argv = ["api", "--work-dir", directory, "--config", str(work / "empty"), "--api-key", "test",
                    "--provider", "openai", "--model", "local", "--no-stream"]
            with patch.object(sys, "argv", argv), patch.object(api, "run_stage_preprocess", return_value=meta), \
                    patch.object(api.requests, "post", side_effect=fake_post), \
                    patch.object(api, "run_stage_reconstruct", return_value={}) as build:
                api.main()
                final = build.call_args.kwargs["plan"]
                self.assertEqual(final["ground_roll_ranges"], [[0, 9], [20, 29]])
                self.assertEqual([len(c) - 1 for c in calls], [4, 2])
                self.assertIn("flag_roll_height_conflict", calls[1][0]["text"])
            reply = work / "reply.json"
            reply.write_text(json.dumps(review))
            chat = ["stage_reconstruct", "--work-dir", directory, "--plan", str(work / "vlm_plan_before_review.json"),
                    "--fitg-check", "--reflection-reply", str(reply)]
            with patch.object(sys, "argv", chat):
                stage.main()
            self.assertEqual(json.loads((work / "vlm_plan.json").read_text()), final)
            self.assertFalse(json.loads((work / "fitg_review.json").read_text())["needs_reflection"])


if __name__ == "__main__":
    unittest.main()
