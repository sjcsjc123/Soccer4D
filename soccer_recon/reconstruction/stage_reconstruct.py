#!/usr/bin/env python3
"""Stage 2-4 (Deterministic Physics + Dual-Ref 3D Ball + Solution 2 PBR WebGL2 Scene Builder, 0 LLM tokens).

Consumes:
  - `work_dir/raw_jsons/*.json` (produced by Stage 0 `stage_preprocess.py` with `camera_refined` + `ball.uv_subpixel`)
  - `vlm_plan.json` (produced by EITHER Mode 1 Chat Agent OR Mode 2 Multimodal LLM API!)

Produces:
  1. `ball_physics` (`ball3d Fit-g`) written cleanly into `raw_jsons/*.json` on qualifying passive segments only.
  2. Dual-Reference 3D ball trajectory (`xyz`) + No-Fit-g comparison (`noFitgXyz`) + Fit-g (`fitgXyz`).
  3. Complete ready-to-serve Solution 2 PBR clothed 3D WebGL2 web app (`index.html`, `data.json`,
     `trajectory.csv`, `pitch_rgb.jpg`, `kit_{home,away,gk,referee}.png`, `smplx_pbr_mesh.bin`,
     `smplx_anim.bin`, `motion.json`, `players_appearance.json`, `frames/*.jpg`).
  4. Compact 4-panel visual verification collage `qa/qa_verify.jpg`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation, Slerp
import smplx
import torch

from soccer_recon.reconstruction.ball3d_physics_wrapper import (
    distort_norm_xy,
    parse_frame_ball_2d,
    parse_frame_ball_height,
    parse_frame_k1_list,
    run_sequence_ball_physics,
    smooth_cameras_shot_aware,
    undistort_norm_xy,
)
from soccer_recon.perception.geometry import DEFAULT_SMPLX_DIR
from soccer_recon.calibration.camera_ball_refiner import load_frame_records
from soccer_recon.reconstruction.contact_flight import contact_flight_prior
from soccer_recon.reconstruction.export_bundle import (
    export_camera_json,
    export_offline_replay_html,
    export_preview_videos,
    export_scene_glb,
    export_tracks_csv,
)
from soccer_recon.calibration.pitch_texture import build_pitch_mosaic as _build_pitch_mosaic
from soccer_recon.reconstruction.player_pose_engine import (
    _fk_joints_world,
    build_pose_mesh_qa_sheet,
    fuse_actor_pose_sequence,
    load_canonical_smplx_rig,
    track_scene_actors,
)
from soccer_recon.reconstruction.prompts import (
    apply_reflection, extract_json_object, merge_chunk_plans, needs_review, pose_events, validate_and_normalize_plan,
)
from soccer_recon.reconstruction.trajectory_review import (
    depth_diagnostics, fallback_flights, flag_roll_conflicts, segment_rmse,
)

WORKSPACE = Path(__file__).resolve().parents[2]
WEB_TEMPLATE_DIR = WORKSPACE / "web_template"
BALL_R = 0.11
OUTLIER_KEYWORDS = ("offscreen", "outlier", "false", "noise", "spurious", "pre_entry", "post_exit")


def _proj_pt(pt: np.ndarray, K: np.ndarray, R: np.ndarray, C: np.ndarray, k1: float = 0.0) -> np.ndarray:
    xc = R @ (pt - C)
    z = max(float(xc[2]), 0.5)
    xn = float(xc[0] / z)
    yn = float(xc[1] / z)
    xn, yn = distort_norm_xy(xn, yn, k1=k1)
    return np.array([K[0, 0] * xn + K[0, 2], K[1, 1] * yn + K[1, 2]], dtype=np.float64)


def _ray_at_z(u: float, v: float, z_target: float, K: np.ndarray, R: np.ndarray, C: np.ndarray, k1: float = 0.0) -> np.ndarray:
    xu, yu = undistort_norm_xy((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], k1=k1)
    d_w = R.T @ np.array([xu, yu, 1.0], dtype=np.float64)
    t = (z_target - C[2]) / (d_w[2] if abs(d_w[2]) > 1e-6 else -1e-6)
    p = C + t * d_w
    p[2] = z_target
    return p


def _huber_scale(r: np.ndarray, delta: float | np.ndarray) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= delta, r, np.sign(r) * np.sqrt(np.maximum(delta * (2.0 * a - delta), 0.0)))


# ---------------------------------------------------------------------------
# Stage 2: Fit-g Physics Solver driven by `vlm_plan.json`
# ---------------------------------------------------------------------------
def run_fitg_from_plan(
    work_dir: Path,
    plan: Dict[str, Any],
    fps: float,
) -> Dict[str, Any]:
    """Run `ball3d Fit-g` on qualifying passive segments from `plan` and write `ball_physics` to `raw_jsons`."""
    raw_dir = work_dir / "raw_jsons"
    json_paths, recs = load_frame_records(raw_dir)
    frame_ids = [int(r["frame_id"]) for r in recs]

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    meta_path = work_dir / "vlm_pack" / "pack_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("fps", fps) != fps or meta.get("n_frames", len(frame_ids)) != len(frame_ids)
                or meta.get("frame_range", [frame_ids[0], frame_ids[-1]]) != [frame_ids[0], frame_ids[-1]]):
            raise ValueError("Frame range or fps disagrees with Stage 0. Regenerate the pack for this clip.")
    plan_norm = validate_and_normalize_plan(plan, frame_start=frame_ids[0], frame_end=frame_ids[-1], fps=fps)
    manual_segs = [
        (int(s["start"]), int(s["end"]), str(s["motion_type"]))
        for s in plan_norm["fitg_segments"]
    ]
    kick_fids = [int(k["frame_id"]) for k in (plan_norm.get("kick_frames") or [])]
    # Mask false positives for both physics passes without altering the original detections.
    obs = {int(r["frame_id"]): np.asarray(b[:2]) for r in recs if (b := parse_frame_ball_2d(r)) is not None}
    excluded = _filter_2d_ball_outliers(obs, frame_ids, plan_norm)
    physics_recs = [
        dict(r, ball=None, objects=[o for o in r.get("objects") or [] if o.get("cls") != "ball"])
        if fid in excluded else r for fid, r in zip(frame_ids, recs)
    ]
    phys_out = run_sequence_ball_physics(
        physics_recs,
        fps=fps,
        model="fitg",
        manual_segments=manual_segs,  # An empty reviewed plan means no passive segments.
        kick_frame_ids=kick_fids,
        smooth_cameras=True,
    )
    per_frame_bp = phys_out["per_frame_ball_physics"]
    for i, fid in enumerate(frame_ids):
        if fid in excluded:
            per_frame_bp[i] = None
    count = sum(bp is not None for bp in per_frame_bp)
    phys_out["stats"].update(covered_frames=count, coverage_ratio=round(count / len(frame_ids), 4))
    for jp, rec, bp in zip(json_paths, recs, per_frame_bp):
        if "ball_physics" in rec and rec["ball_physics"] == bp:
            continue
        rec["ball_physics"] = bp
        jp.write_text(json.dumps(rec, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    seg_reports = []
    fitted = iter(phys_out["fitted_segments"])
    for candidate in phys_out["candidates"]:
        if not candidate.accepted:
            seg_reports.append(dict(
                segment_id=None, frames=[candidate.start_frame_id, candidate.end_frame_id],
                motion_type="rejected", requested_motion_type=candidate.forced_motion_type,
                reject_reason=candidate.skip_reason, flag_rejected=True,
                flag_high_rmse=False, flag_g_saturated=False, reproj_rmse_px=None,
            ))
            continue
        s = next(fitted)
        g_val = s.g_fit
        g_sat = (g_val is not None) and (g_val <= 6.45 or g_val >= 11.75)
        rejected = s.motion_type == "rejected"
        # A failed initial fit can carry a sentinel of 999. Preserve the actual ray retry separately.
        rmse = segment_rmse({"reproj_rmse_px": s.reproj_rmse_px})
        hi_err = rmse is not None and rmse > 8.0
        seg_reports.append(
            {
                "segment_id": int(s.segment_id),
                "frames": [int(s.start_frame_id), int(s.end_frame_id)],
                "motion_type": str(s.motion_type),
                "requested_motion_type": candidate.forced_motion_type,
                "reproj_rmse_px": round(rmse, 2) if rmse is not None else None,
                "reproj_median_px": None if rejected else round(float(s.reproj_median_px), 2),
                "flag_rejected": rejected,
                "reject_reason": s.reject_reason,
                "ray_fallback": s.ray_fallback,
                "g_fit": round(float(g_val), 3) if g_val is not None else None,
                "k3_drag": round(float(s.k3_drag), 4) if s.k3_drag is not None else None,
                "a_roll": round(float(s.a_roll), 3) if s.a_roll is not None else None,
                "max_height_m": None if rejected else round(float(s.max_height_m), 3),
                "v0_speed_mps": None if rejected else round(float(s.v0_speed_mps), 2),
                "flag_high_rmse": bool(hi_err),
                "flag_g_saturated": bool(g_sat),
            }
        )
    flag_roll_conflicts(seg_reports, plan_norm, recs, fps, excluded)
    return {
        "plan_norm": plan_norm,
        "recs": recs,
        "per_frame_bp": per_frame_bp,
        "segment_reports": seg_reports,
        "needs_reflection": any(map(needs_review, seg_reports)),
        "stats": phys_out["stats"],
    }


# ---------------------------------------------------------------------------
# Stage 3: General Dual-Reference 3D Ball Reconstruction (Static & Moving Cams)
# ---------------------------------------------------------------------------
def _filter_2d_ball_outliers(
    obs_uv: Dict[int, np.ndarray],
    frame_ids: List[int],
    plan: Dict[str, Any],
) -> set[int]:
    """Identify spurious/offscreen 2D ball detections (from VLM skipped_segments + kinematic islands)."""
    excluded: set[int] = set()
    # 1. Explicit VLM offscreen / outlier skipped ranges
    for sk in plan.get("skipped_segments") or []:
        reason = str(sk.get("reason") or "").lower()
        if any(kw in reason for kw in OUTLIER_KEYWORDS):
            s_f, e_f = int(sk["start"]), int(sk["end"])
            for fid in range(s_f, e_f + 1):
                if fid in obs_uv:
                    excluded.add(fid)

    # 2. Automatic kinematic island detector: discard short isolated runs (<= 2 frames) separated by
    #    >= 4 missed frames from coherent tracks (>= 5 frames) whose 2D position deviates > 100 px
    #    from linear extrapolation of the nearest coherent track.
    rem_fids = sorted(f for f in obs_uv.keys() if f not in excluded)
    if len(rem_fids) >= 6:
        runs: List[List[int]] = []
        cur: List[int] = [rem_fids[0]]
        for f in rem_fids[1:]:
            if f - cur[-1] <= 3:
                cur.append(f)
            else:
                runs.append(cur)
                cur = [f]
        runs.append(cur)
        coherent = [r for r in runs if len(r) >= 5]
        if coherent:
            for r in runs:
                if len(r) > 2:
                    continue
                # Find nearest coherent run
                best_c = min(coherent, key=lambda c: min(abs(r[-1] - c[0]), abs(r[0] - c[-1])))
                gap = min(abs(r[-1] - best_c[0]), abs(r[0] - best_c[-1]))
                if gap < 4:
                    continue
                # Extrapolate linear velocity from nearest edge of best_c
                if r[-1] < best_c[0]:
                    k_fit = min(5, len(best_c))
                    t_c = np.array(best_c[:k_fit], dtype=np.float64)
                else:
                    k_fit = min(5, len(best_c))
                    t_c = np.array(best_c[-k_fit:], dtype=np.float64)
                uv_c = np.array([obs_uv[int(f)] for f in t_c], dtype=np.float64)
                pu = np.polyfit(t_c, uv_c[:, 0], 1)
                pv = np.polyfit(t_c, uv_c[:, 1], 1)
                for f in r:
                    pred_uv = np.array([np.polyval(pu, float(f)), np.polyval(pv, float(f))])
                    if float(np.linalg.norm(obs_uv[f] - pred_uv)) > 100.0:
                        excluded.add(f)
    return excluded


def _visual_ball_priors(recs, plan):
    """Optional independent image/height estimates. Never extend explicit out-of-view spans."""
    hidden = set()
    for seg in plan.get("skipped_segments") or []:
        if any(word in str(seg.get("reason", "")).lower() for word in ("offscreen", "pre_entry", "post_exit")):
            hidden.update(range(int(seg["start"]), int(seg["end"]) + 1))
    points = {}
    for rec in recs:
        fid = int(rec["frame_id"])
        if fid in hidden or rec.get("visual_ball_prior") is None:
            continue
        u, v, z = map(float, rec["visual_ball_prior"])
        width, height = rec["image_wh"]
        if 0 <= u < width and 0 <= v < height and math.isfinite(z) and z >= 0:
            points[fid] = (u, v, max(BALL_R, z))
    return points


def _classify_ball_observations(
    recs: List[Dict[str, Any]], plan: Dict[str, Any], fps: float
) -> Tuple[Dict[int, str], set[int]]:
    """Classify every frame's ball observation into `'visible' | 'estimated' | 'offscreen'` (zero GT!).

    - `'offscreen'`: VLM offscreen/outlier spans, kinematic islands, unsupported leading/trailing runs
      outside visible observations, or interior unobserved gaps > 1.0 s (hidden in viewer & blank in tracks.csv).
    - `'visible'`: direct reliable 2D ball observation.
    - `'estimated'`: interior occluded/missed frame (gap <= 1.0 s) or VLM `missed_ball_obs` bridged smoothly by physics.
    """
    fids = [int(r["frame_id"]) for r in recs]
    obs = {fid: np.asarray(uv[:2]) for fid, r in zip(fids, recs) if (uv := parse_frame_ball_2d(r)) is not None}
    outliers = _filter_2d_ball_outliers(obs, fids, plan)
    offscreen = set(outliers)
    for sk in plan.get("skipped_segments") or []:
        if any(kw in str(sk.get("reason") or "").lower() for kw in OUTLIER_KEYWORDS):
            offscreen.update(range(int(sk["start"]), int(sk["end"]) + 1))
    missed_fids = {int(m["frame_id"]) for m in (plan.get("missed_ball_obs") or [])}
    offscreen.difference_update(missed_fids)
    reliable_obs = obs.keys() - offscreen
    missed_fids.update(_visual_ball_priors(recs, plan))
    offscreen.difference_update(missed_fids)
    reliable_obs.difference_update(int(r["frame_id"]) for r in recs if r.get("visual_ball_replacement"))
    anchors = reliable_obs | missed_fids
    if not anchors:
        return ({fid: "offscreen" for fid in fids}, set(fids))

    first_a, last_a = min(anchors), max(anchors)
    for fid in fids:
        if fid < first_a or fid > last_a:
            offscreen.add(fid)
    edges = [first_a, *sorted(anchors), last_a]
    for prev, nxt in zip(edges, edges[1:]):
        if nxt - prev - 1 > fps:
            offscreen.update(range(prev + 1, nxt))

    status: Dict[int, str] = {}
    for fid in fids:
        if fid in offscreen:
            status[fid] = "offscreen"
        elif fid in reliable_obs:
            status[fid] = "visible"
        else:
            status[fid] = "estimated"
    return status, offscreen


def _hidden_ball_frames(recs: List[Dict[str, Any]], plan: Dict[str, Any], fps: float) -> set[int]:
    """Suppress unsupported extrapolation in the viewer only. No GT is used for this mask."""
    _, offscreen = _classify_ball_observations(recs, plan, fps)
    return offscreen


def _solve_micro_bounce_cascade(
    frame_ids: List[int],
    fid_to_i: Dict[int, int],
    cams: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    k1s: np.ndarray,
    obs_uv: Dict[int, np.ndarray],
    kick_fids: Dict[int, float],
    bounce_fids: set[int],
    fitg_covered_fids: set[int],
    fps: float,
) -> Tuple[Dict[int, np.ndarray], List[Dict[str, Any]], set[int]]:
    """Analytically solve short rapid bounce hops (3 <= df <= 0.38s) with exact gravity g=9.806 m/s^2.

    For a short bounce-to-bounce hop [b_a, b_b], fixing gravity g=9.806 and ground contacts z=BALL_R
    at sub-frame touch times (t_a, t_b) completely eliminates monocular depth-height scale ambiguity:
        z(t) = max(BALL_R, BALL_R + 0.5 * g * (t - t_a) * (t_b - t))
    Also auto-augments clean decaying open-turf trailing micro-bounces (<= 0.28s) immediately following
    the last VLM bounce before a solved ground-roll segment begins. Strictly monocular, zero GT.
    """
    g_const = 9.806
    dt = 1.0 / max(float(fps), 1.0)
    max_hop_f = max(4, int(round(0.38 * fps)))
    max_auto_hop_f = max(4, int(round(0.28 * fps)))
    all_bounces = set(bounce_fids)

    # 1. Auto-detect clean trailing decaying micro-bounces after the last VLM bounce (only outside solved Fit-g segments!)
    if all_bounces:
        b_list = sorted(all_bounces)
        prev_gap = (b_list[-1] - b_list[-2]) if len(b_list) >= 2 else max_auto_hop_f
        cur_b = b_list[-1]
        scan_end = min(frame_ids[-1] - 2, cur_b + int(round(1.0 * fps)))
        while cur_b + 3 <= scan_end:
            best_nxt = None
            hi_f = min(scan_end, cur_b + min(max_auto_hop_f, max(4, prev_gap)))
            for f in range(cur_b + 3, hi_f + 1):
                if f in kick_fids or f in fitg_covered_fids:
                    break
                if f not in obs_uv or (f - 1) not in obs_uv or (f + 1) not in obs_uv:
                    continue
                v_l = obs_uv[f][1] - obs_uv[f - 1][1]
                v_r = obs_uv[f + 1][1] - obs_uv[f][1]
                if v_l > 0.22 and v_r < -0.14:
                    # Verify horizontal direction continuity (no reversal/kick)
                    u_l = obs_uv[f][0] - obs_uv[f - 1][0]
                    u_r = obs_uv[f + 1][0] - obs_uv[f][0]
                    if u_l * u_r >= -1.0:
                        best_nxt = f
                        break
            if best_nxt is None:
                break
            all_bounces.add(best_nxt)
            prev_gap = best_nxt - cur_b
            cur_b = best_nxt

    b_sorted = sorted(all_bounces)
    micro_xyz: Dict[int, np.ndarray] = {}
    micro_reports: List[Dict[str, Any]] = []
    micro_air_fids: set[int] = set()

    for k in range(len(b_sorted) - 1):
        ba, bb = b_sorted[k], b_sorted[k + 1]
        span_f = bb - ba
        if span_f < 3 or span_f > max_hop_f:
            continue
        if any(kf in range(ba + 1, bb) for kf in kick_fids):
            continue
        # Skip if interior is already covered by a solved Fit-g arc or low-RMSE straight segment
        if any(f in fitg_covered_fids for f in range(ba + 1, bb)):
            continue
        fids_hop = [f for f in range(ba, bb + 1) if f in fid_to_i]
        obs_hop = [f for f in fids_hop if f in obs_uv]
        if len(obs_hop) < 3:
            continue

        ia = fid_to_i[obs_hop[0]]
        ib = fid_to_i[obs_hop[-1]]
        pa0 = _ray_at_z(float(obs_uv[obs_hop[0]][0]), float(obs_uv[obs_hop[0]][1]), BALL_R, *cams[ia], k1=float(k1s[ia]))
        pb0 = _ray_at_z(float(obs_uv[obs_hop[-1]][0]), float(obs_uv[obs_hop[-1]][1]), BALL_R, *cams[ib], k1=float(k1s[ib]))
        if float(np.linalg.norm(pb0[:2] - pa0[:2])) > 14.0:
            continue

        t_obs = np.array([(f - ba) * dt for f in obs_hop], dtype=np.float64)
        uv_obs = np.array([obs_uv[f] for f in obs_hop], dtype=np.float64)
        idxs_obs = [fid_to_i[f] for f in obs_hop]
        T_nom = span_f * dt

        def eval_hop_pts(p: np.ndarray, ts: np.ndarray) -> np.ndarray:
            xa, ya, xb, yb, dta, dtb = p
            ta = dta
            tb = T_nom + dtb
            T_eff = max(tb - ta, 2.0 * dt)
            u = (ts - ta) / T_eff
            x = xa + u * (xb - xa)
            y = ya + u * (yb - ya)
            z = np.maximum(BALL_R, BALL_R + 0.5 * g_const * (ts - ta) * (tb - ts))
            return np.column_stack([x, y, z])

        def res_hop(p: np.ndarray) -> np.ndarray:
            pts = eval_hop_pts(p, t_obs)
            errs = []
            for j, gi in enumerate(idxs_obs):
                uv_p = _proj_pt(pts[j], *cams[gi], k1=float(k1s[gi]))
                errs.append((uv_p[0] - uv_obs[j, 0]) / 1.5)
                errs.append((uv_p[1] - uv_obs[j, 1]) / 1.5)
            # Mild prior keeping sub-frame touch offsets close to detected bounce frames
            errs.append(p[4] / (0.35 * dt))
            errs.append(p[5] / (0.35 * dt))
            return np.asarray(errs, dtype=np.float64)

        p0 = np.array([pa0[0], pa0[1], pb0[0], pb0[1], 0.0, 0.0], dtype=np.float64)
        lb = np.array([pa0[0] - 2.0, pa0[1] - 2.0, pb0[0] - 2.0, pb0[1] - 2.0, -0.45 * dt, -0.45 * dt])
        ub = np.array([pa0[0] + 2.0, pa0[1] + 2.0, pb0[0] + 2.0, pb0[1] + 2.0,  0.45 * dt,  0.45 * dt])
        try:
            sol = least_squares(res_hop, p0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=2.0, max_nfev=60)
        except Exception:
            continue

        pts_obs = eval_hop_pts(sol.x, t_obs)
        px_errs = [
            float(np.linalg.norm(_proj_pt(pts_obs[j], *cams[gi], k1=float(k1s[gi])) - uv_obs[j]))
            for j, gi in enumerate(idxs_obs)
        ]
        rmse_px = float(np.sqrt(np.mean(np.square(px_errs))))
        t_all = np.array([(f - ba) * dt for f in fids_hop], dtype=np.float64)
        pts_all = eval_hop_pts(sol.x, t_all)
        max_z = float(np.max(pts_all[:, 2]))
        if rmse_px <= 5.5 and max_z <= 1.25:
            for f, pt in zip(fids_hop, pts_all):
                micro_xyz[f] = pt
                if ba < f < bb:
                    micro_air_fids.add(f)
            micro_reports.append({
                "frames": [ba, bb],
                "dur_s": round(T_nom, 3),
                "max_height_m": round(max_z, 3),
                "reproj_rmse_px": round(rmse_px, 2),
            })

    return micro_xyz, micro_reports, all_bounces


def _warm_start_long_trajectory(residuals, x0, lb, ub, sparsity):
    """Damped steps on the same bounded dual-reference objective before TRF.

    Long unobserved spans make the iterative sparse linear solve poorly conditioned.
    Each residual depends on at most three adjacent XYZ vectors. Nine independent
    perturbations give the sparse Jacobian and J.T @ J has lower bandwidth six
    (second differences are per axis). Solve this narrow system directly.
    """
    jac = sparsity.tocoo().astype(float)
    row, col = jac.row, jac.col
    color = np.arange(x0.size) % 9
    x = x0.copy()
    r = residuals(x)
    cost = r @ r
    damping = 1.0
    step = 1e-6
    for _ in range(140):
        diff = np.stack([(residuals(x + step * (color == j)) - r) / step for j in range(9)])
        jac.data = diff[col % 9, row]
        J = jac.tocsr()
        grad = J.T @ r
        active = ((x <= lb) & (grad > 0)) | ((x >= ub) & (grad < 0))
        grad[active] = 0.0
        free = J.multiply((~active)[None, :]).tocsr()
        normal = (free.T @ free).tocoo()
        lower = normal.row >= normal.col
        band = np.zeros((7, x.size))
        band[normal.row[lower] - normal.col[lower], normal.col[lower]] = normal.data[lower]
        diagonal = band[0].copy()
        for _trial in range(24):
            band[0] = diagonal + damping
            delta = solveh_banded(band, -grad, lower=True)
            candidate = np.clip(x + delta, lb, ub)
            new_r = residuals(candidate)
            new_cost = new_r @ new_r
            if new_cost < cost:
                improvement = cost - new_cost
                x, r, cost = candidate, new_r, new_cost
                damping = max(1e-7, damping * 0.35)
                break
            damping *= 4.0
        else:
            break
        if improvement < 1e-8 * cost:
            break
    return x


def solve_dual_ref_ball(
    recs: List[Dict[str, Any]],
    cams: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    plan: Dict[str, Any],
    fps: float,
    *,
    use_fitg: bool = True,
    k1s: Optional[np.ndarray] = None,
    fallback_ranges: Sequence[Sequence[int]] = (),
    flight_reports: Optional[List[Dict[str, Any]]] = None,
) -> np.ndarray:
    """Solve full-clip 3D ball trajectory `(N, 3)` cleanly from monocular cameras + dual references."""
    N = len(recs)
    dt = 1.0 / fps
    frame_ids = [int(r["frame_id"]) for r in recs]
    fid_to_i = {fid: i for i, fid in enumerate(frame_ids)}
    k1_arr = np.asarray(k1s, dtype=np.float64) if k1s is not None else parse_frame_k1_list(recs)

    obs_uv: Dict[int, np.ndarray] = {}
    obs_h: Dict[int, float] = {}
    fitg_map: Dict[int, Dict[str, Any]] = {}
    for r in recs:
        fid = int(r["frame_id"])
        b2 = parse_frame_ball_2d(r)
        if b2 is not None:
            obs_uv[fid] = np.array([b2[0], b2[1]], dtype=np.float64)
        height = parse_frame_ball_height(r)
        if b2 is not None and height is not None:
            obs_h[fid] = height
        if use_fitg and r.get("ball_physics"):
            fitg_map[fid] = r["ball_physics"]

    # Drop offscreen / false-positive 2D ball outliers before optimization
    excluded_outliers = _filter_2d_ball_outliers(obs_uv, frame_ids, plan)
    for bad_f in excluded_outliers:
        obs_uv.pop(bad_f, None)
        obs_h.pop(bad_f, None)

    visual = _visual_ball_priors(recs, plan) if use_fitg else {}
    # VLM visual missed-ball anchors (only used where YOLO missed the ball)
    missed_obs: Dict[int, Tuple[float, float, float]] = {}
    for m in plan.get("missed_ball_obs") or []:
        fid = int(m["frame_id"])
        if fid in fid_to_i and fid not in obs_uv:
            missed_obs[fid] = (float(m["u"]), float(m["v"]), float(m.get("z_est_m", 0.6)))

    kick_fids = {int(k["frame_id"]): float(k.get("z_est_m", 0.5)) for k in (plan.get("kick_frames") or []) if int(k["frame_id"]) in fid_to_i}
    bounce_fids = {int(b) for b in (plan.get("bounce_frames") or []) if int(b) in fid_to_i}
    roll_fids = set()
    for s, e in plan.get("ground_roll_ranges") or []:
        for fid in range(int(s), int(e) + 1):
            if fid in fid_to_i:
                roll_fids.add(fid)

    # Solve gravity-locked micro-bounce cascade (< 0.38s hops) when physics mode is active!
    fg_covered_pre = {
        fid for fid, bp in fitg_map.items()
        if str(bp.get("motion_type", "")) == "arc"
        or (str(bp.get("motion_type", "")) == "straight" and segment_rmse(bp, 9.0) <= 2.5)
    }
    if use_fitg and bounce_fids:
        micro_xyz, _, aug_bounces = _solve_micro_bounce_cascade(
            frame_ids, fid_to_i, cams, k1_arr, obs_uv, kick_fids, bounce_fids, fg_covered_pre, fps
        )
        bounce_fids = set(aug_bounces)
        # Micro-bounce frames override Ground Roll constraint so small decaying hops are preserved cleanly!
        roll_fids -= set(micro_xyz.keys())
    else:
        micro_xyz = {}

    # Identify airborne spans (between kick/bounces excluding ground rolls)
    airborne_fids = set()
    arc_spans: List[Tuple[int, int]] = []
    for seg in plan.get("fitg_segments") or []:
        if seg.get("motion_type") == "arc":
            s_f, e_f = int(seg["start"]), int(seg["end"])
            arc_spans.append((s_f, e_f))
            for fid in range(s_f, e_f + 1):
                if fid in fid_to_i:
                    airborne_fids.add(fid)
    # Also include short gaps between consecutive bounces (including micro-bounce cascade!)
    b_sorted = sorted(bounce_fids)
    for k in range(len(b_sorted) - 1):
        if (b_sorted[k + 1] - b_sorted[k]) <= int(round(0.38 * fps)):
            for fid in range(b_sorted[k] + 1, b_sorted[k + 1]):
                if fid in fid_to_i:
                    airborne_fids.add(fid)
    # Extend airborne gravity cleanly across:
    #   (a) leading/trailing unobserved (offscreen) frames adjacent to an aerial arc
    #   (b) short occlusion gaps (<= 0.36s) between an aerial arc and an adjacent kick/bounce
    if arc_spans:
        arc_spans.sort()
        first_obs_f = min(obs_uv.keys()) if obs_uv else frame_ids[0]
        last_obs_f = max(obs_uv.keys()) if obs_uv else frame_ids[-1]
        if arc_spans[0][0] <= first_obs_f + 2:
            for fid in frame_ids:
                if fid < arc_spans[0][0]:
                    airborne_fids.add(fid)
        if arc_spans[-1][1] >= last_obs_f - 2:
            for fid in frame_ids:
                if fid > arc_spans[-1][1]:
                    airborne_fids.add(fid)
        max_gap_f = int(round(0.36 * fps))
        for s_f, e_f in arc_spans:
            for kf in sorted(kick_fids.keys() | bounce_fids):
                if 0 < (kf - e_f) <= max_gap_f:
                    for fid in range(e_f + 1, kf):
                        if fid in fid_to_i:
                            airborne_fids.add(fid)
                if 0 < (s_f - kf) <= max_gap_f:
                    for fid in range(kf + 1, s_f):
                        if fid in fid_to_i:
                            airborne_fids.add(fid)

    # Keep the interior of a rejected flight continuous through an explicitly described
    # aerial gap. Its invisible frames remain hidden, with no invented observations or Fit-g.
    fallback = {f for a, b in fallback_ranges for f in range(a, b + 1)} if use_fitg else set()
    airborne_fids.update(fallback)
    contact_xyz = {}
    if fallback:
        blocked = roll_fids | fitg_map.keys() | micro_xyz.keys()
        for lo, hi in sorted(set(map(tuple, fallback_ranges))):
            prior, review = contact_flight_prior(
                lo, hi, fps=fps, fid_to_i=fid_to_i, cams=cams, k1s=k1_arr, uv=obs_uv,
                heights=obs_h, missed=missed_obs, kicks=kick_fids, bounces=bounce_fids,
                blocked=blocked, skipped=plan.get("skipped_segments") or [],
            )
            contact_xyz.update(prior)
            if flight_reports is not None:
                flight_reports.append(review)
    seg_overrides = plan.get("segment_overrides") or {}

    # Initialization
    P0 = np.zeros((N, 3), dtype=np.float64)
    init_valid = []
    for i, fid in enumerate(frame_ids):
        K, R, C = cams[i]
        k1_i = float(k1_arr[i])
        if use_fitg and fid in fitg_map:
            P0[i] = np.asarray(fitg_map[fid]["xyz_m"], dtype=np.float64)
            init_valid.append(i)
        elif use_fitg and fid in micro_xyz:
            P0[i] = micro_xyz[fid].copy()
            init_valid.append(i)
        elif fid in contact_xyz:
            P0[i] = contact_xyz[fid]
            init_valid.append(i)
        elif fid in obs_uv:
            z0 = BALL_R if (use_fitg and (fid in bounce_fids or fid in roll_fids)) else float(obs_h.get(fid, 0.5))
            P0[i] = _ray_at_z(obs_uv[fid][0], obs_uv[fid][1], max(BALL_R, z0), K, R, C, k1=k1_i)
            init_valid.append(i)
        elif fid in missed_obs:
            u, v, z0 = missed_obs[fid]
            # If adjacent to a solved Fit-g arc, avoid initializing edge frame from noisy VLM height guess
            if use_fitg and (fid + 1 in fitg_map or fid - 1 in fitg_map):
                nbr = fitg_map.get(fid + 1) or fitg_map.get(fid - 1)
                z0 = float(nbr["xyz_m"][2])
            P0[i] = _ray_at_z(u, v, max(BALL_R, z0), K, R, C, k1=k1_i)
            init_valid.append(i)

        elif fid in visual:
            u, v, z0 = visual[fid]
            P0[i] = _ray_at_z(u, v, z0, K, R, C, k1=k1_i)
            init_valid.append(i)

    init_valid = sorted(set(init_valid))
    if not init_valid:
        return P0
    all_i = np.arange(N)
    for d in range(3):
        P0[:, d] = np.interp(all_i, init_valid, P0[init_valid, d])

    # Ballistic initialization for leading / trailing unobserved (offscreen) frames instead of flat clamping
    i_first = init_valid[0]
    if i_first > 0:
        f_first = frame_ids[i_first]
        if use_fitg and f_first in fitg_map and fitg_map[f_first].get("vel_mps") is not None:
            v_start = np.asarray(fitg_map[f_first]["vel_mps"], dtype=np.float64)
        elif i_first + 2 < N:
            v_start = (P0[i_first + 2] - P0[i_first]) / (2.0 * dt)
        else:
            v_start = np.zeros(3, dtype=np.float64)
        is_air_lead = frame_ids[i_first] in airborne_fids
        for i in range(i_first - 1, -1, -1):
            t_rel = (i - i_first) * dt  # negative
            P0[i] = P0[i_first] + v_start * t_rel
            if is_air_lead:
                P0[i, 2] += -0.5 * 9.81 * (t_rel ** 2)
    i_last = init_valid[-1]
    if i_last < N - 1:
        f_last = frame_ids[i_last]
        if use_fitg and f_last in fitg_map and fitg_map[f_last].get("vel_mps") is not None:
            v_end = np.asarray(fitg_map[f_last]["vel_mps"], dtype=np.float64)
        elif i_last >= 2:
            v_end = (P0[i_last] - P0[i_last - 2]) / (2.0 * dt)
        else:
            v_end = np.zeros(3, dtype=np.float64)
        is_air_tail = frame_ids[i_last] in airborne_fids
        for i in range(i_last + 1, N):
            t_rel = (i - i_last) * dt
            P0[i] = P0[i_last] + v_end * t_rel
            if is_air_tail:
                P0[i, 2] += -0.5 * 9.81 * (t_rel ** 2)
    P0[:, 2] = np.maximum(P0[:, 2], BALL_R)

    # Pre-build index arrays
    uv_idx = np.array([i for i, f in enumerate(frame_ids) if f in obs_uv], dtype=np.int32)
    uv_tgt = np.array([obs_uv[frame_ids[i]] for i in uv_idx], dtype=np.float64)

    miss_idx = np.array([i for i, f in enumerate(frame_ids) if f in missed_obs], dtype=np.int32)
    miss_uv = np.array([missed_obs[frame_ids[i]][:2] for i in miss_idx], dtype=np.float64) if len(miss_idx) else np.zeros((0, 2))
    miss_z = np.array([missed_obs[frame_ids[i]][2] for i in miss_idx], dtype=np.float64) if len(miss_idx) else np.zeros((0,))
    miss_z_sigma = np.array(
        [
            0.35 if (frame_ids[i] in kick_fids or frame_ids[i] in bounce_fids or not use_fitg) else 2.2
            for i in miss_idx
        ],
        dtype=np.float64,
    ) if len(miss_idx) else np.zeros((0,))

    h_idx = np.array([i for i, f in enumerate(frame_ids) if f in obs_h], dtype=np.int32)
    h_tgt = np.array([obs_h[frame_ids[i]] for i in h_idx], dtype=np.float64)

    # The contact prior already uses the height observations once.
    unanchored = fallback - contact_xyz.keys()
    height_sigma = np.array([0.45 if frame_ids[i] in unanchored else 0.90 for i in h_idx])
    # Explicitly released rolls have no metric Fit-g reference. Use the same robust
    # height loss as the independent no-Fit-g solver there, still sharing the endpoints
    # and motion regularizer. Do not extend that policy to merely flagged rolls.
    released = {f for a, b in plan.get("uncertain_height_ranges", []) for f in range(a, b + 1)}
    released.difference_update(fitg_map, micro_xyz, bounce_fids, kick_fids, airborne_fids)
    single_ref = np.array([frame_ids[i] in released or not use_fitg for i in h_idx], dtype=bool)
    height_sigma[single_ref] = 0.38
    height_delta = np.where(single_ref, 2.5, 0.70)
    trusted_rolls = set()
    fg_idx_l, fg_xyz_l, fg_wz_l, fg_wxy_l = [], [], [], []
    if use_fitg:
        for i, fid in enumerate(frame_ids):
            if fid in fitg_map:
                bp = fitg_map[fid]
                sid_str = str(bp.get("segment_id", ""))
                ov = seg_overrides.get(sid_str) or {}
                trust = float(ov.get("trust_scale", 1.0))
                rmse = segment_rmse(bp, 4.0)
                mtype = str(bp.get("motion_type", "arc"))
                gfit = bp.get("g_fit")
                q_rep = 1.0 / math.sqrt(1.0 + (rmse / 3.0) ** 2)
                if mtype == "arc" and gfit is not None:
                    q_g = 1.0 / (1.0 + abs(float(gfit) - 9.81) / 4.5)
                    if ov.get("allow_lateral_spin"):
                        trust = min(trust, 0.45)
                    sigma_z = 0.08 / max(0.20, q_rep * q_g * trust)
                    sigma_xy = 0.35 / max(0.25, q_rep * trust)
                else:
                    sigma_z = 0.04 / max(0.35, q_rep * trust)
                    sigma_xy = 0.45 / max(0.35, q_rep * trust)
                    if fid in visual and mtype == "straight" and fid in roll_fids and rmse <= 2.5 and trust >= 0.9:
                        trusted_rolls.add(fid)
                        sigma_z *= 0.5
                        sigma_xy *= 0.5
                fg_idx_l.append(i)
                fg_xyz_l.append(bp["xyz_m"])
                fg_wz_l.append(1.0 / sigma_z)
                fg_wxy_l.append(1.0 / sigma_xy)
            elif fid in micro_xyz:
                fg_idx_l.append(i)
                fg_xyz_l.append(micro_xyz[fid].tolist())
                fg_wz_l.append(1.0 / 0.035)
                fg_wxy_l.append(1.0 / 0.25)
            elif fid in contact_xyz:
                # Soft pseudo-observations only. Leave rejected ball_physics empty.
                fg_idx_l.append(i)
                fg_xyz_l.append(contact_xyz[fid])
                fg_wz_l.append(1.0 / 0.20)
                fg_wxy_l.append(1.0 / 0.45)

    fg_idx = np.array(fg_idx_l, dtype=np.int32)
    fg_xyz = np.array(fg_xyz_l, dtype=np.float64) if fg_xyz_l else np.zeros((0, 3))
    fg_wz = np.array(fg_wz_l, dtype=np.float64)
    fg_wxy = np.array(fg_wxy_l, dtype=np.float64)

    b_idx = np.array([fid_to_i[f] for f in sorted(bounce_fids)], dtype=np.int32) if bounce_fids else np.zeros((0,), dtype=np.int32)
    k_idx = np.array([fid_to_i[f] for f in sorted(kick_fids)], dtype=np.int32) if kick_fids else np.zeros((0,), dtype=np.int32)
    k_z = np.array([kick_fids[frame_ids[i]] for i in k_idx], dtype=np.float64) if len(k_idx) else np.zeros((0,))
    fg_arc_fids = {fid for fid, bp in fitg_map.items() if str(bp.get("motion_type", "")) == "arc"}
    roll_clean = sorted(roll_fids - fg_arc_fids - set(micro_xyz.keys()))
    roll_idx = np.array([fid_to_i[f] for f in roll_clean], dtype=np.int32) if roll_clean else np.zeros((0,), dtype=np.int32)
    roll_sigma = np.array([0.025 if fid in trusted_rolls else 0.05 for fid in roll_clean])
    vis_idx = np.array([fid_to_i[f] for f in visual], dtype=np.int32)
    vis_target = np.asarray(list(visual.values()), dtype=float).reshape(-1, 3)
    vis_sigma_z = 0.12 + 0.16 * vis_target[:, 2]
    # A corrected center is already included in the pixel residual once.
    vis_uv_weight = np.array([0.0 if recs[i].get("visual_ball_replacement") and frame_ids[i] in obs_uv
                              else 1.0 / 3.0 for i in vis_idx])

    # Pre-stack camera arrays for vectorized projection across moving OR static cameras (with radial k1)!
    K_all = np.stack([c[0] for c in cams], axis=0)
    R_all = np.stack([c[1] for c in cams], axis=0)
    C_all = np.stack([c[2] for c in cams], axis=0)
    has_k1 = bool(np.any(np.abs(k1_arr) > 1e-10))

    def proj_batch(pts: np.ndarray, idxs: np.ndarray) -> np.ndarray:
        rel = pts - C_all[idxs]
        xc = np.einsum("nij,nj->ni", R_all[idxs], rel)
        z = np.maximum(xc[:, 2], 0.5)
        xn = xc[:, 0] / z
        yn = xc[:, 1] / z
        if has_k1:
            fac = 1.0 + k1_arr[idxs] * (xn * xn + yn * yn)
            xn = xn * fac
            yn = yn * fac
        u = K_all[idxs, 0, 0] * xn + K_all[idxs, 0, 2]
        v = K_all[idxs, 1, 1] * yn + K_all[idxs, 1, 2]
        return np.column_stack([u, v])

    # Precompute smoothness acceleration weights & exact banded sparse Jacobian (scales O(N) to 10s-30s+ clips!)
    if N >= 3:
        w_ax = np.full(N - 2, 1.0 / 3.5, dtype=np.float64)
        w_ay = np.full(N - 2, 1.0 / 3.5, dtype=np.float64)
        w_az = np.full(N - 2, 1.0 / 4.0, dtype=np.float64)
        az_t = np.zeros(N - 2, dtype=np.float64)
        seg_at = [int(fitg_map[f]["segment_id"]) if (use_fitg and f in fitg_map and fitg_map[f].get("segment_id") is not None) else -1 for f in frame_ids]
        for j in range(N - 2):
            # Break second-order acceleration stencil across broadcast video frame-drop / camera jumps
            ang_l = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_all[j].T @ R_all[j + 1]).as_rotvec())))
            ang_r = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_all[j + 1].T @ R_all[j + 2]).as_rotvec())))
            if ang_l > 2.5 or ang_r > 2.5:
                w_ax[j] = 0.0; w_ay[j] = 0.0; w_az[j] = 0.0
                continue
            fid = frame_ids[j + 1]
            # Relax stencil when straddling a kick or a boundary between two distinct Fit-g segments
            cross_seg = (
                (seg_at[j] >= 0 and seg_at[j + 1] >= 0 and seg_at[j] != seg_at[j + 1])
                or (seg_at[j + 1] >= 0 and seg_at[j + 2] >= 0 and seg_at[j + 1] != seg_at[j + 2])
            )
            if fid in kick_fids or cross_seg:
                w_ax[j] = 1.0 / 60.0; w_ay[j] = 1.0 / 60.0; w_az[j] = 1.0 / 60.0
            elif use_fitg and fid in bounce_fids:
                w_ax[j] = 1.0 / 25.0; w_ay[j] = 1.0 / 25.0; w_az[j] = 1.0 / 120.0
            elif use_fitg and fid in micro_xyz:
                az_t[j] = -9.806
                w_az[j] = 1.0 / 1.5
            elif use_fitg and fid in fallback:
                # Accommodate drag and curve rather than preferring near-constant horizontal
                # velocity over the metric height cues on a fast, unanchored flight.
                w_ax[j] = w_ay[j] = 1.0 / 9.0
                az_t[j] = -9.81
                w_az[j] = 1.0 / 5.0
            elif use_fitg and fid in airborne_fids:
                az_t[j] = -9.81
                w_az[j] = 1.0 / 4.0
            elif use_fitg and fid in roll_fids:
                az_t[j] = 0.0
                w_az[j] = 1.0 / 1.5
    else:
        w_ax = w_ay = w_az = az_t = np.zeros((0,), dtype=np.float64)

    if fallback:
        for i in k_idx:
            if frame_ids[i] in fallback:
                # Event timing can be off by a frame. Let the departure velocity change
                # near the contact without carrying a large acceleration through the shot.
                for j in (i - 2, i):
                    if 0 <= j < N - 2 and frame_ids[j + 1] in fallback:
                        w_ax[j] = w_ay[j] = w_az[j] = 1.0 / 30.0
    kick_sigma = np.array([0.15 if frame_ids[i] in fallback else 0.35 for i in k_idx])
    use_roll_term = bool(use_fitg and len(roll_idx))
    n_res = (
        2 * len(uv_idx)
        + 3 * len(miss_idx)
        + len(h_idx)
        + (3 * len(fg_idx) if (use_fitg and len(fg_idx)) else 0)
        + (len(b_idx) if (use_fitg and len(b_idx)) else 0)
        + (len(k_idx) if (use_fitg and len(k_idx)) else 0)
        + (len(roll_idx) if use_roll_term else 0)
        + 3 * len(vis_idx)
        + (3 * (N - 2) if N >= 3 else 0)
    )
    J_sp = lil_matrix((n_res, 3 * N), dtype=np.int8)
    row_c = 0
    if len(uv_idx):
        for k, i in enumerate(uv_idx):
            J_sp[row_c + 2 * k, 3 * i : 3 * i + 3] = 1
            J_sp[row_c + 2 * k + 1, 3 * i : 3 * i + 3] = 1
        row_c += 2 * len(uv_idx)
    if len(miss_idx):
        for k, i in enumerate(miss_idx):
            J_sp[row_c + 2 * k, 3 * i : 3 * i + 3] = 1
            J_sp[row_c + 2 * k + 1, 3 * i : 3 * i + 3] = 1
        row_c += 2 * len(miss_idx)
        for k, i in enumerate(miss_idx):
            J_sp[row_c + k, 3 * i + 2] = 1
        row_c += len(miss_idx)
    if len(h_idx):
        for k, i in enumerate(h_idx):
            J_sp[row_c + k, 3 * i + 2] = 1
        row_c += len(h_idx)
    if use_fitg and len(fg_idx):
        for k, i in enumerate(fg_idx):
            J_sp[row_c + k, 3 * i + 2] = 1
        row_c += len(fg_idx)
        for k, i in enumerate(fg_idx):
            J_sp[row_c + 2 * k, 3 * i] = 1
            J_sp[row_c + 2 * k + 1, 3 * i + 1] = 1
        row_c += 2 * len(fg_idx)
    if use_fitg and len(b_idx):
        for k, i in enumerate(b_idx):
            J_sp[row_c + k, 3 * i + 2] = 1
        row_c += len(b_idx)
    if use_fitg and len(k_idx):
        for k, i in enumerate(k_idx):
            J_sp[row_c + k, 3 * i + 2] = 1
        row_c += len(k_idx)
    if use_roll_term:
        for k, i in enumerate(roll_idx):
            J_sp[row_c + k, 3 * i + 2] = 1
        row_c += len(roll_idx)
    for k, i in enumerate(vis_idx):
        J_sp[row_c + 3*k:row_c + 3*k + 3, 3*i:3*i + 3] = 1
    row_c += 3 * len(vis_idx)
    if N >= 3:
        for d in range(3):
            for j in range(N - 2):
                J_sp[row_c + j, 3 * j + d] = 1
                J_sp[row_c + j, 3 * (j + 1) + d] = 1
                J_sp[row_c + j, 3 * (j + 2) + d] = 1
            row_c += N - 2

    def residuals(x: np.ndarray) -> np.ndarray:
        P = x.reshape(N, 3)
        res = []
        if len(uv_idx):
            uv_p = proj_batch(P[uv_idx], uv_idx)
            res.append(_huber_scale(((uv_p - uv_tgt).reshape(-1)) / 1.5, 2.2))
        if len(miss_idx):
            uv_m = proj_batch(P[miss_idx], miss_idx)
            res.append(((uv_m - miss_uv).reshape(-1)) / 6.0)
            res.append((P[miss_idx, 2] - miss_z) / miss_z_sigma)
        if len(h_idx):
            res.append(_huber_scale((P[h_idx, 2] - h_tgt) / height_sigma, height_delta))
        if use_fitg and len(fg_idx):
            res.append(_huber_scale((P[fg_idx, 2] - fg_xyz[:, 2]) * fg_wz, 3.0))
            res.append(_huber_scale(((P[fg_idx, :2] - fg_xyz[:, :2]) * fg_wxy[:, None]).reshape(-1), 3.0))
        if use_fitg and len(b_idx):
            res.append((P[b_idx, 2] - BALL_R) / 0.03)
        if use_fitg and len(k_idx):
            res.append((P[k_idx, 2] - k_z) / kick_sigma)
        if use_roll_term:
            res.append((P[roll_idx, 2] - BALL_R) / roll_sigma)
        if len(vis_idx):
            duv = proj_batch(P[vis_idx], vis_idx) - vis_target[:, :2]
            dz = (P[vis_idx, 2] - vis_target[:, 2]) / vis_sigma_z
            res.append(_huber_scale(np.column_stack((duv * vis_uv_weight[:, None], dz)).ravel(), 2.0))

        if N >= 3:
            acc = (P[2:] - 2.0 * P[1:-1] + P[:-2]) / (dt * dt)
            res.append(acc[:, 0] * w_ax)
            res.append(acc[:, 1] * w_ay)
            res.append((acc[:, 2] - az_t) * w_az)
        return np.concatenate(res)

    lb = np.full(3 * N, -np.inf, dtype=np.float64)
    ub = np.full(3 * N, np.inf, dtype=np.float64)
    lb[2::3] = BALL_R
    ub[2::3] = 20.0
    x0 = np.nan_to_num(P0.reshape(-1).astype(np.float64, copy=True), nan=0.0, posinf=20.0, neginf=BALL_R)
    x0 = np.clip(x0, lb, ub)
    if N >= 250 or max(np.diff([-1, *init_valid, N])) - 1 > 2 * fps:
        x0 = _warm_start_long_trajectory(residuals, x0, lb, ub, J_sp)
    sol = least_squares(
        residuals, x0, bounds=(lb, ub), jac_sparsity=J_sp,
        method="trf", max_nfev=350, ftol=1e-7, xtol=1e-7,
    )
    return sol.x.reshape(N, 3)


# ---------------------------------------------------------------------------
# Stage 4: Dynamic Solution 2 PBR Kits, Pitch Mosaic, SMPL-X Anim & WebGL2 App
# ---------------------------------------------------------------------------
def _generate_pbr_kits(out_dir: Path, kits_spec: Dict[str, Any]) -> None:
    tmpl = Image.open((WORKSPACE / "assets/appearance/kit_template.png" if (WORKSPACE / "assets/appearance/kit_template.png").exists() else WEB_TEMPLATE_DIR / "kit_template.png")).convert("RGBA")
    for kname in ("home", "away", "gk", "referee"):
        sp = kits_spec[kname]
        shirt = tuple(int(c) for c in sp["shirt_rgb"])
        stripe = tuple(int(c) for c in sp["stripe_rgb"])
        shorts = tuple(int(c) for c in sp["shorts_rgb"])
        socks = tuple(int(c) for c in sp["socks_rgb"])
        style = str(sp.get("stripe_style", "none"))
        is_light = sum(shirt) > 420
        collar = stripe if style != "none" else ((28, 30, 36) if is_light else (240, 242, 245))

        img = tmpl.copy()
        draw = ImageDraw.Draw(img)
        draw.rectangle((16, 20, 252, 492), fill=shirt)
        draw.rectangle((260, 20, 498, 492), fill=shirt)

        if style == "vertical":
            for bx0, bx1, is_back in [(16, 252, False), (260, 498, True)]:
                sw = (bx1 - bx0) / 9.0
                for s in range(9):
                    if s % 2 == 1:
                        draw.rectangle((int(bx0 + s * sw), 20, int(bx0 + (s + 1) * sw), 492), fill=stripe)
                if is_back:
                    draw.rectangle((bx0 + 26, 70, bx1 - 26, 360), fill=shirt)
        elif style == "chest_band":
            draw.rectangle((16, 155, 252, 225), fill=stripe)
            draw.rectangle((260, 155, 498, 210), fill=stripe)
            draw.rectangle((16, 20, 252, 54), fill=stripe)
            draw.rectangle((260, 20, 498, 54), fill=stripe)
        elif style == "shoulders":
            for b0, b1 in [(16, 74), (194, 252), (260, 318), (440, 498)]:
                draw.rectangle((b0, 20, b1, 155), fill=stripe)

        draw.pieslice((86, 42, 182, 110), 0, 180, fill=collar, outline=(25, 25, 25), width=3)
        draw.pieslice((332, 24, 426, 74), 0, 180, fill=collar, outline=(25, 25, 25), width=3)
        draw.ellipse((158, 132, 186, 166), fill=stripe if not is_light else (30, 32, 38), outline=(245, 245, 245), width=2)

        for sx0, sx1 in [(534, 756), (778, 1004)]:
            draw.rectangle((sx0, 22, sx1, 246), fill=shirt)
            draw.rectangle((sx0, 22, sx1, 96), fill=stripe if style != "none" else collar)
            draw.rectangle((sx1 - 44, 22, sx1, 246), fill=collar)
        draw.rectangle((534, 266, 1004, 492), fill=shorts)
        draw.rectangle((534, 266, 588, 492), fill=stripe)
        draw.rectangle((950, 266, 1004, 492), fill=stripe)
        draw.rectangle((22, 534, 494, 756), fill=socks)
        draw.rectangle((22, 558, 494, 580), fill=stripe)
        draw.rectangle((22, 586, 494, 600), fill=collar)
        img.save(out_dir / f"kit_{kname}.png")


def _build_players_pbr_anim(
    out_dir: Path,
    raw_dir: Path,
    recs: List[Dict[str, Any]],
    cams: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    kits_spec: Dict[str, Any],
    fps: float,
    ball_xyz_all: Optional[np.ndarray] = None,
    pose_overrides: Optional[Dict[str, Any]] = None,
    qa_pose_mesh_path: Optional[Path] = None,
    k1s: Optional[np.ndarray] = None,
) -> Tuple[List[List[dict]], List[dict], List[dict], List[List[dict]]]:
    """Track actors (shared IDs with Stage 0 pose audit), assign kits, and reconstruct smooth grounded 3D mesh poses."""
    N = len(recs)
    frame_ids = [int(r["frame_id"]) for r in recs]

    ball_uvs = np.full((N, 2), np.nan, dtype=np.float64)
    for i, r in enumerate(recs):
        b2 = parse_frame_ball_2d(r)
        if b2 is not None:
            ball_uvs[i] = [b2[0], b2[1]]
    valid_tracks = track_scene_actors(recs, cams, raw_dir, fps=fps, ball_uvs=ball_uvs)

    # Assign kits cleanly by RGB distance to VLM kit palette + YOLO class/position cues
    kit_rgbs = {k: np.asarray(kits_spec[k]["shirt_rgb"], dtype=np.float64) for k in ("home", "away", "gk", "referee")}
    skin_pal = [[0.86, 0.65, 0.49], [0.80, 0.58, 0.42], [0.72, 0.51, 0.36], [0.54, 0.36, 0.24]]
    hair_pal = [[0.14, 0.11, 0.09], [0.24, 0.17, 0.12], [0.10, 0.09, 0.09], [0.34, 0.25, 0.17]]
    boot_pal = [([0.14, 0.15, 0.17], [0.94, 0.95, 0.96]), ([0.92, 0.94, 0.96], [0.16, 0.18, 0.22]), ([0.15, 0.16, 0.18], [0.92, 0.78, 0.16])]

    actors_meta = []
    kit_cnt = {"home": 0, "away": 0, "gk": 0, "referee": 0}
    po_map = pose_overrides if isinstance(pose_overrides, dict) else {}
    for a_idx, tr in enumerate(valid_tracks):
        olist = list(tr["obs"].values())
        rgb_m = np.median([o["rgb_med"] for o in olist], axis=0)
        mean_xy = np.mean([o["xy"] for o in olist], axis=0)
        gk_v = sum(1 for o in olist if o["cls"] == "goalkeeper")
        ref_v = sum(1 for o in olist if o["cls"] == "referee")
        d_home = float(np.linalg.norm(rgb_m - kit_rgbs["home"]))
        d_away = float(np.linalg.norm(rgb_m - kit_rgbs["away"]))
        d_ref = float(np.linalg.norm(rgb_m - kit_rgbs["referee"]))
        # A throw-in taker can spend a whole track on the touchline.
        d_gk = float(np.linalg.norm(rgb_m - kit_rgbs["gk"]))
        near_line = abs(mean_xy[1]) > 31.0
        if ref_v >= len(olist) * 0.35:
            kit = "referee"
        elif gk_v >= len(olist) * 0.25 or (abs(mean_xy[0]) > 42.5 and abs(mean_xy[1]) < 15.0 and d_gk < min(d_away, d_home)):
            kit = "gk"
        elif d_ref < min(d_home, d_away) * (1.0 if near_line else 0.72):
            kit = "referee"
        else:
            kit = "home" if d_home <= d_away else "away"
        events = pose_events(po_map.get(tr["id"]))
        observed_ids = {frame_ids[fi] for fi in tr["span"]}
        roles = set()
        for event in events:
            if "event_frame" in event and event["event_frame"] not in observed_ids:
                continue
            if event.get("end", frame_ids[-1]) < min(observed_ids) or event.get("start", frame_ids[0]) > max(observed_ids):
                continue
            action = event.get("action", "")
            if event.get("role") == "goalkeeper" or action in ("gk_ready", "gk_rush", "gk_catch", "gk_dive_left", "gk_dive_right"):
                roles.add("gk")
            if event.get("role") == "referee" or action in ("referee_run", "linesman_flag"):
                roles.add("referee")
        if len(roles) == 1:
            kit = roles.pop()
        kit_cnt[kit] += 1
        tr["kit"] = kit
        tr["label"] = f"{kits_spec[kit]['label']} #{kit_cnt[kit]}"
        bc, ba = boot_pal[a_idx % len(boot_pal)]
        actors_meta.append(
            {"actorIdx": a_idx, "id": tr["id"], "kit": kit, "skin": skin_pal[a_idx % len(skin_pal)], "hair": hair_pal[a_idx % len(hair_pal)], "boot": bc, "bootAccent": ba, "gloves": kit == "gk"}
        )

    j_rest, parents, sole_drop = load_canonical_smplx_rig()
    smplx_named = {
        "pelvis": 0, "leftHip": 1, "rightHip": 2, "leftKnee": 4, "rightKnee": 5,
        "leftAnkle": 7, "rightAnkle": 8, "leftToe": 10, "rightToe": 11,
        "neck": 12, "head": 15, "leftShoulder": 16, "rightShoulder": 17,
        "leftElbow": 18, "rightElbow": 19, "leftWrist": 20, "rightWrist": 21,
    }
    frame_players: List[List[dict]] = [[] for _ in range(N)]
    frame_anim: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(N)]
    motion_frames: List[List[dict]] = [[] for _ in range(N)]
    pose_report: List[dict] = []
    actor_mesh_viz: List[Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, Dict[str, Any]]] = []
    for tr in valid_tracks:
        a_idx = tr["actorIdx"]
        span = tr["span"]
        ov = po_map.get(tr["id"])
        frame_actions = {}
        R_root, R_body, xy_refined, z_pelvis_refined, pose_src, action_zh, mesh_stats = fuse_actor_pose_sequence(
            tr=tr,
            frame_ids=frame_ids,
            cams=cams,
            fps=fps,
            ball_xyz_all=ball_xyz_all,
            override=ov,
            frame_actions=frame_actions,
            k1s=k1s,
        )
        actor_mesh_viz.append((tr, R_root, R_body, xy_refined, z_pelvis_refined, pose_src, mesh_stats))
        pose_report.append(
            {
                "id": tr["id"],
                "label": tr["label"],
                "anom_score": tr["audit"]["anom_score"],
                "issues": tr["audit"]["issues"],
                "pose_source": pose_src,
                "action": action_zh,
                "mesh_stats": mesh_stats,
                "vlm_override": ov,
            }
        )
        note_str = (
            "直接基于 soccer_yolo 原始 3D Mesh 22 骨骼经分关节 SO(3) 异常尖峰剔除、测地线时序平滑与骨盆射线原图对齐接地 (Z=0)。"
            if pose_src == "mesh_3d_so3_smooth"
            else "缺少原始 3D Mesh 时的兜底姿态。"
        )

        for mi, fi in enumerate(span):
            jw, G = _fk_joints_world(
                R_root[mi], R_body[mi], xy_refined[mi], j_rest, parents, sole_drop,
                z_pelvis_override=float(z_pelvis_refined[mi]),
            )
            mats = np.zeros((22, 3, 4), dtype=np.float32)
            for j in range(22):
                mats[j, :, :3] = G[j, :3, :3].astype(np.float32)
                mats[j, :, 3] = (G[j, :3, 3] - G[j, :3, :3] @ j_rest[j]).astype(np.float32)
            frame_anim[fi].append((a_idx, mats))
            box = tr["obs"][fi]["box"] if fi in tr["obs"] else None
            frame_players[fi].append({"id": tr["id"], "team": tr["kit"], "label": tr["label"], "xy": [round(float(xy_refined[mi, 0]), 3), round(float(xy_refined[mi, 1]), 3)], "box": box})
            j_dict = {nm: np.round(jw[ji], 3).tolist() for nm, ji in smplx_named.items()}
            hd = round(float(math.atan2(R_root[mi, 1, 2], R_root[mi, 0, 2])), 3)
            role = "goalkeeper" if tr["kit"] == "gk" else ("referee" if tr["kit"] == "referee" else f"{tr['kit']}_player")
            default_action = "原始3D Mesh去噪平滑" if pose_src == "mesh_3d_so3_smooth" else "缺少 Mesh 时的兜底姿态"
            action = frame_actions.get(frame_ids[fi], default_action)
            motion_frames[fi].append({"id": tr["id"], "team": tr["kit"], "role": role, "label": tr["label"], "xy": [round(float(xy_refined[mi, 0]), 3), round(float(xy_refined[mi, 1]), 3)], "heading": hd, "box": box, "action": action, "note": note_str, "poseSource": pose_src, "joints": j_dict})

    offsets, aidxs, mats_all = [0], [], []
    for fi in range(N):
        for ai, m in frame_anim[fi]:
            aidxs.append(ai); mats_all.append(m)
        offsets.append(len(aidxs))
    tot_pf = len(aidxs)
    with (out_dir / "smplx_anim.bin").open("wb") as f:
        f.write(struct.pack("<2I", N, tot_pf))
        f.write(np.asarray(offsets, dtype=np.uint32).tobytes())
        f.write(np.asarray(aidxs, dtype=np.uint8).tobytes())
        pad = (4 - (tot_pf % 4)) % 4
        if pad:
            f.write(b"\x00" * pad)
        if mats_all:
            f.write(np.concatenate([m.reshape(-1) for m in mats_all], axis=0).astype(np.float32).tobytes())

    (out_dir / "players_appearance.json").write_text(json.dumps({"actors": actors_meta}, indent=2), encoding="utf-8")
    actors_sum = [
        {"id": tr["id"], "tid": a_idx + 1, "team": tr["kit"], "role": "goalkeeper" if tr["kit"] == "gk" else ("referee" if tr["kit"] == "referee" else f"{tr['kit']}_player"), "label": tr["label"], "firstFrame": frame_ids[min(tr["obs"])], "lastFrame": frame_ids[max(tr["obs"])]}
        for a_idx, tr in enumerate(valid_tracks)
    ]
    (out_dir / "motion.json").write_text(
        json.dumps({"meta": {"sequenceId": out_dir.name, "fps": fps, "actorCount": len(actors_sum), "actors": actors_sum}, "frames": [{"frameId": frame_ids[i], "players": motion_frames[i]} for i in range(N)]}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    if qa_pose_mesh_path is not None:
        build_pose_mesh_qa_sheet(
            out_path=qa_pose_mesh_path,
            raw_dir=raw_dir,
            recs=recs,
            cams=cams,
            actor_results=actor_mesh_viz,
            max_actors=6,
        )
    return frame_players, actors_meta, pose_report, motion_frames


def run_stage_reconstruct(
    *,
    work_dir: Path,
    plan: Dict[str, Any],
    fps: float = 25.0,
    run_fitg: bool = True,
    precomputed_fitg_reports: Optional[List[Dict[str, Any]]] = None,
    export_glb: bool = True,
    export_offline_html: bool = False,
    render_videos: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    work_dir = work_dir.resolve()
    raw_dir = work_dir / "raw_jsons"
    web_dir = work_dir / "web"
    frames_dir = web_dir / "frames"
    qa_dir = work_dir / "qa"
    web_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit-g physics stage
    if run_fitg:
        fitg_res = run_fitg_from_plan(work_dir, plan, fps=fps)
        plan_norm = fitg_res["plan_norm"]
        recs = fitg_res["recs"]
    else:
        _, recs = load_frame_records(raw_dir)
        frame_ids_tmp = [int(r["frame_id"]) for r in recs]
        plan_norm = validate_and_normalize_plan(plan, frame_start=frame_ids_tmp[0], frame_end=frame_ids_tmp[-1], fps=fps)
        fitg_res = {"segment_reports": precomputed_fitg_reports or [], "stats": {}}

    frame_ids = [int(r["frame_id"]) for r in recs]
    N = len(frame_ids)
    sm_cams = smooth_cameras_shot_aware(recs)
    k1s = parse_frame_k1_list(recs)
    valid_cam_idxs = [i_c for i_c, c in enumerate(sm_cams) if c is not None]
    if not valid_cam_idxs:
        raise RuntimeError("No valid cameras found after PnLCalib + Method 1 refinement")
    cams = [
        sm_cams[i_c] if sm_cams[i_c] is not None else sm_cams[min(valid_cam_idxs, key=lambda j: abs(j - i_c))]
        for i_c in range(len(sm_cams))
    ]

    # 2. Dual-Reference (with Fit-g + Micro-Bounce Cascade + Radial k1) + No-Fit-g 3D Ball Solving
    reports = fitg_res["segment_reports"]
    flights = fallback_flights(plan_norm, reports, fps)
    flight_reviews = []
    P_with = solve_dual_ref_ball(recs, cams, plan_norm, fps=fps, use_fitg=True, k1s=k1s,
                                 fallback_ranges=flights, flight_reports=flight_reviews)
    P_no = solve_dual_ref_ball(recs, cams, plan_norm, fps=fps, use_fitg=False, k1s=k1s)

    ball_obs_status, hidden_ball = _classify_ball_observations(recs, plan_norm, fps)
    depth_review, warnings = depth_diagnostics(frame_ids, ball_obs_status, P_with, P_no, reports, plan_norm, flights)
    depth_review["contact_flight_review"] = flight_reviews
    pose_balls = P_with.copy()
    for i, fid in enumerate(frame_ids):
        if fid in hidden_ball or fid in warnings:
            pose_balls[i] = np.nan

    # 3. Export compressed frames + PBR kits + pitch mosaic + grounded SMPL-X anim
    for r in recs:
        im = cv2.imread(str(raw_dir / r["image"]), cv2.IMREAD_COLOR)
        cv2.imwrite(str(frames_dir / r["image"]), cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA), [int(cv2.IMWRITE_JPEG_QUALITY), 82])

    build_ver = f"v{int(time.time())}"
    for fn in ("smplx_pbr_mesh.bin", "style.css", "motion-renderer.js", "webgl-renderer.js", "app.js"):
        dst = web_dir / fn
        src_f = (WORKSPACE / "assets/appearance" / fn) if (fn.endswith(".bin") and (WORKSPACE / "assets/appearance" / fn).exists()) else (WEB_TEMPLATE_DIR / fn)
        shutil.copy2(src_f, dst)
        if fn in ("webgl-renderer.js", "app.js", "motion-renderer.js"):
            txt = dst.read_text(encoding="utf-8").replace("issia3", build_ver)
            dst.write_text(txt, encoding="utf-8")
    _generate_pbr_kits(web_dir, plan_norm["kits"])
    pitch_status = _build_pitch_mosaic(web_dir, raw_dir, recs, cams, k1s=k1s)
    qa_pose_mesh_path = qa_dir / "qa_pose_mesh.jpg"
    frame_players, actors_meta, pose_report, motion_frames = _build_players_pbr_anim(
        web_dir, raw_dir, recs, cams, plan_norm["kits"], fps=fps,
        ball_xyz_all=pose_balls,
        pose_overrides=plan_norm.get("player_pose_overrides"),
        qa_pose_mesh_path=qa_pose_mesh_path,
        k1s=k1s,
    )

    # 4. Assemble data.json, trajectory.csv, tracks.csv, camera.json, scene.glb, and clean generic index.html
    frames_out = []
    reproj_errs = []
    csv_rows = []
    for i, r in enumerate(recs):
        fid = frame_ids[i]
        K, R, C = cams[i]
        k1_i = float(k1s[i])
        f_i = float(0.5 * (K[0, 0] + K[1, 1]))
        k_px2_i = float(k1_i / (f_i * f_i)) if f_i > 1.0 else 0.0
        uv_w = _proj_pt(P_with[i], K, R, C, k1=k1_i)
        uv_n = _proj_pt(P_no[i], K, R, C, k1=k1_i)
        bp = r.get("ball_physics")
        uv_fg = _proj_pt(np.asarray(bp["xyz_m"], float), K, R, C, k1=k1_i) if bp else None
        b = r.get("ball")
        b2 = parse_frame_ball_2d(r)
        if b and b2 is not None:
            bx = b["bbox_xyxy"]
            uv_obs = [round(b2[0], 2), round(b2[1], 2)]
            uv_raw = [round(0.5 * (bx[0] + bx[2]), 2), round(0.5 * (bx[1] + bx[3]), 2)]
            rep = round(float(math.hypot(uv_w[0] - uv_obs[0], uv_w[1] - uv_obs[1])), 2)
            if fid not in hidden_ball:
                reproj_errs.append(rep)
            ball_blk = {"box": [round(float(x), 1) for x in bx], "uv": uv_obs, "uvRaw": uv_raw, "score": round(float(b.get("score", 0.5)), 3)}
        else:
            uv_obs, rep, ball_blk = None, None, None
        height = parse_frame_ball_height(r)
        obs_st = ball_obs_status.get(fid, "visible")
        frames_out.append(
            {
                "frameId": fid,
                "ballVisible": obs_st != "offscreen",
                "ballObservation": obs_st,
                "depthWarnings": sorted(warnings.get(fid, ())),
                "time": round((fid - frame_ids[0]) / fps, 3),
                "image": f"frames/{r['image']}",
                "imageSize": r.get("image_wh", [1920, 1080]),
                "phase": "passive" if bp else "active_or_short",
                "event": plan_norm["clip_summary"],
                "visualNote": plan_norm["clip_summary"],
                "ball": ball_blk,
                "visualUv": uv_obs,
                "xyz": np.round(P_with[i], 3).tolist(),
                "reprojection": np.round(uv_w, 2).tolist(),
                "reprojectionError": rep,
                "noFitgXyz": np.round(P_no[i], 3).tolist(),
                "noFitgReprojection": np.round(uv_n, 2).tolist(),
                "fitgXyz": bp["xyz_m"] if bp else None,
                "fitgReprojection": np.round(uv_fg, 2).tolist() if uv_fg is not None else None,
                "fitgMeta": {"model": "ball3d_fitg", "segmentId": bp.get("segment_id"), "motionType": bp.get("motion_type"), "segRmsePx": segment_rmse(bp), "gFit": bp.get("g_fit")} if bp else None,
                "rawXyz": b.get("xyz_m") if (b and b.get("valid_3d")) else None,
                "heightPrior": round(height, 3) if height is not None else None,
                "camera": {
                    "originalValid": bool(r.get("camera_valid")),
                    "originalStatus": str(r.get("camera_status", "")),
                    "source": (r.get("camera_refined") or {}).get("source", "pnlcalib"),
                    "k1Source": (r.get("camera_refined") or {}).get("k1_source"),
                    "focal": round(float(K[0, 0]), 1),
                    "k1": round(k1_i, 6),
                    "k_per_pixel_squared": k_px2_i,
                    "K": np.round(K, 3).tolist(),
                    "R": np.round(R, 6).tolist(),
                    "C": np.round(C, 4).tolist(),
                },
                "players": frame_players[i],
            }
        )
        csv_rows.append([fid, round((fid - frame_ids[0]) / fps, 4), round(P_with[i, 0], 4), round(P_with[i, 1], 4), round(P_with[i, 2], 4), round(P_no[i, 0], 4), round(P_no[i, 1], 4), round(P_no[i, 2], 4), "" if not bp else bp["xyz_m"][0], "" if not bp else bp["xyz_m"][1], "" if not bp else bp["xyz_m"][2]])

    med_rep = round(float(np.median(reproj_errs)), 2) if reproj_errs else None
    obs_counts = {k: sum(1 for st in ball_obs_status.values() if st == k) for k in ("visible", "estimated", "offscreen")}
    meta = {
        "sequenceId": work_dir.name,
        "match": plan_norm["clip_summary"],
        "competition": "单目 3D 足球重建 (球场标定 + 轨迹复核 + 方案二 PBR)",
        "firstFrame": frame_ids[0],
        "lastFrame": frame_ids[-1],
        "frameCount": N,
        "fps": fps,
        "pitchMeters": [105.0, 68.0],
        "fixedCameraCenter": np.round(cams[0][2], 3).tolist(),
        "cameraK1": round(float(k1s[0]), 6),
        "hasGlb": bool(export_glb),
        "depthReview": depth_review,
        "pitchTextureVersion": pitch_status["version"],
        "ballObservationCounts": obs_counts,
        "medianReprojectionPx": med_rep,
        "reprojectionFrameCount": len(reproj_errs),
        "keyframes": plan_norm["keyframes"],
        "method": [
            "前置 Stage 0：soccer_yolo (含 SMPL-X 3D Mesh) + PnLCalib -> 方法一 1px 中心线脊精修与镜头径向畸变 k1 标定 -> 方法二亚像素球心。",
            "VLM 轻量视觉规划（对话与 API 双模式共用）：仅输入 4 张紧凑拼图与 1 份精简 JSON 简报，输出触球/弹地事件、被动弧段、遮挡状态与球队配色。",
            "物理双参考 + 微弹跳级联 + 方案二 PBR：长被动段走 ball3d Fit-g，短连跳（<0.38s）自动解析重力抛物线级联，同步导出 tracks.csv 与 camera.json。" + (" 同步生成 scene.glb。" if export_glb else ""),
        ],
        "fitgSegments": fitg_res.get("segment_reports", []),
    }
    pack_path = work_dir / "vlm_pack" / "pack_meta.json"
    if pack_path.is_file():
        pack = json.loads(pack_path.read_text(encoding="utf-8"))
        if pack.get("chunked") and pack.get("frame_range") == [frame_ids[0], frame_ids[-1]]:
            meta["chunks"] = [
                {"id": c["chunk_id"], "firstFrame": c["frame_range"][0], "lastFrame": c["frame_range"][1]}
                for c in pack["chunks"]
            ]
    (web_dir / "data.json").write_text(json.dumps({"meta": meta, "frames": frames_out}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    with (web_dir / "trajectory.csv").open("w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["frame_id", "time_s", "with_fitg_x", "with_fitg_y", "with_fitg_z", "no_fitg_x", "no_fitg_y", "no_fitg_z", "fitg_x", "fitg_y", "fitg_z"])
        w.writerows(csv_rows)

    # All clip labels are populated from data.json, using the same build token as the assets.
    html = (WEB_TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    (web_dir / "index.html").write_text(html.replace("issia3", build_ver), encoding="utf-8")

    # 4b. Unified deliverables: tracks.csv + camera.json + glTF 2.0 scene.glb + optional offline HTML & MP4s
    tracks_csv_path = export_tracks_csv(web_dir / "tracks.csv", frame_ids, fps, P_with, ball_obs_status, motion_frames, cams, k1s)
    camera_json_path = export_camera_json(web_dir / "camera.json", work_dir.name, recs, cams, k1s, fps)
    glb_path = (
        export_scene_glb(web_dir / "scene.glb", web_dir, frame_ids, fps, cams, P_with, ball_obs_status, motion_frames, actors_meta, plan_norm["kits"])
        if export_glb else None
    )
    if not export_glb:
        (web_dir / "scene.glb").unlink(missing_ok=True)
    if not export_offline_html:
        (web_dir / "offline_replay.html").unlink(missing_ok=True)
    offline_html_path = (
        export_offline_replay_html(web_dir / "offline_replay.html", web_dir, include_glb=glb_path is not None)
        if export_offline_html else None
    )
    video_paths = (
        export_preview_videos(web_dir, web_dir, frame_ids, fps, cams, k1s, P_with, ball_obs_status, motion_frames, plan_norm["kits"], source_wh=recs[0].get("image_wh"))
        if render_videos else {"orig_cam_mp4": None, "follow_mp4": None}
    )

    # 5. Render compact 4-panel qa_verify.jpg
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    t_s = np.array([(f - frame_ids[0]) / fps for f in frame_ids])
    visible = np.array([f["ballVisible"] for f in frames_out])
    qa_with = np.where(visible[:, None], P_with, np.nan)
    qa_no = np.where(visible[:, None], P_no, np.nan)
    for ax in (axes[0, 0], axes[0, 1]):
        ax.set_facecolor("#111827"); ax.tick_params(colors="#cbd5e1", labelsize=8); ax.grid(True, color="#1e293b", ls="--")
        ax.xaxis.label.set_color("#e2e8f0"); ax.yaxis.label.set_color("#e2e8f0"); ax.title.set_color("#f8fafc")
    axes[0, 0].plot(qa_with[:, 0], qa_with[:, 1], color="#c084fc", lw=2.3, label="Dual-Ref WITH Fit-g")
    axes[0, 0].plot(qa_no[:, 0], qa_no[:, 1], color="#facc15", lw=1.6, ls="--", label="No Fit-g")
    axes[0, 0].set_title(f"Top-Down X-Y ({work_dir.name})"); axes[0, 0].set_xlabel("X (m)"); axes[0, 0].set_ylabel("Y (m)")
    axes[0, 0].legend(fontsize=8, facecolor="#0f172a", labelcolor="#e2e8f0")

    axes[0, 1].plot(t_s, qa_with[:, 2], color="#c084fc", lw=2.3, label="Dual-Ref Z(t)")
    axes[0, 1].plot(t_s, qa_no[:, 2], color="#facc15", lw=1.6, ls="--", label="No Fit-g Z(t)")
    if N > 1:
        axes[0, 1].set_xlim(t_s[0], t_s[-1])
    fg_idxs = [i for i, r in enumerate(recs) if visible[i] and r.get("ball_physics")]
    fg_t = [t_s[i] for i in fg_idxs]
    fg_z = [recs[i]["ball_physics"]["xyz_m"][2] for i in fg_idxs]
    if fg_t:
        axes[0, 1].scatter(fg_t, fg_z, s=14, marker="x", color="#fb923c", label="Fit-g physics")
    rep_label = f"{med_rep:.2f} px" if med_rep is not None else "N/A"
    axes[0, 1].set_title(f"Height Z(t) | Med Reproj = {rep_label} (n={len(reproj_errs)})")
    axes[0, 1].set_xlabel("t (s)")
    axes[0, 1].set_ylabel("Z (m)")
    axes[0, 1].legend(fontsize=8, facecolor="#0f172a", labelcolor="#e2e8f0")

    observed = [i for i, f in enumerate(frames_out) if visible[i] and f["ball"]]
    candidates = observed or list(range(N))
    for col_i in range(2):
        idx = candidates[len(candidates) * (col_i + 1) // 3]
        im = cv2.imread(str(raw_dir / recs[idx]["image"]))[:, :, ::-1].copy()
        title = f"No ball detection f={frame_ids[idx]}"
        if observed:
            uv_p = _proj_pt(P_with[idx], *cams[idx], k1=float(k1s[idx]))
            cv2.drawMarker(im, (int(round(uv_p[0])), int(round(uv_p[1]))), (210, 140, 255), cv2.MARKER_CROSS, 24, 3)
            title = f"Reproj Check f={frame_ids[idx]} (Z={P_with[idx,2]:.2f}m)"
        axes[1, col_i].imshow(im)
        axes[1, col_i].set_title(title, color="#f8fafc", fontsize=9)
        axes[1, col_i].axis("off")

    plt.tight_layout()
    qa_path = qa_dir / "qa_verify.jpg"
    fig.savefig(qa_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)

    ms_rows = [p["mesh_stats"] for p in pose_report if isinstance(p.get("mesh_stats"), dict)]
    dp_vals = [m["med_joint_diff_cm"] for m in ms_rows if m.get("med_joint_diff_cm") is not None]
    lb_vals = [m["med_limb_deg"] for m in ms_rows if m.get("med_limb_deg") is not None]
    jr_vals = [m["raw_jitter_cm_f2"] for m in ms_rows if m.get("raw_jitter_cm_f2") is not None]
    js_vals = [m["smooth_jitter_cm_f2"] for m in ms_rows if m.get("smooth_jitter_cm_f2") is not None]
    p2_vals = [m["reproj_vs_native_px"] for m in ms_rows if m.get("reproj_vs_native_px") is not None]
    summary = {
        "work_dir": str(work_dir),
        "web_dir": str(web_dir),
        "qa_verify": str(qa_path),
        "qa_pose_mesh": str(qa_pose_mesh_path) if qa_pose_mesh_path.is_file() else None,
        "deliverables": {
            "tracks_csv": str(tracks_csv_path),
            "camera_json": str(camera_json_path),
            "scene_glb": str(glb_path) if glb_path else None,
            "offline_replay_html": str(offline_html_path) if offline_html_path else None,
            "orig_cam_mp4": video_paths.get("orig_cam_mp4"),
            "follow_mp4": video_paths.get("follow_mp4"),
        },
        "ball_observation_counts": obs_counts,
        "needs_reflection": any(map(needs_review, reports)),
        "fallback_flights": flights,
        "contact_flight_review": flight_reviews,
        "depth_review": depth_review,
        "camera_refinement": {k: (recs[0].get("camera_refined") or {}).get(k)
                              for k in ("cache_version", "k1_source", "radial_validation")},
        "camera_k1": round(float(k1s[0]), 6),
        "pitch_texture": pitch_status,
        "frame_range": [frame_ids[0], frame_ids[-1]],
        "n_frames": N,
        "n_actors": len(actors_meta),
        "pose_mesh_summary": {
            "total_actors": len(pose_report),
            "median_3d_joint_diff_cm": round(float(np.median(dp_vals)), 2) if dp_vals else None,
            "median_limb_angle_diff_deg": round(float(np.median(lb_vals)), 2) if lb_vals else None,
            "median_raw_jitter_cm_f2": round(float(np.median(jr_vals)), 2) if jr_vals else None,
            "median_smooth_jitter_cm_f2": round(float(np.median(js_vals)), 2) if js_vals else None,
            "median_reproj_vs_native_px": round(float(np.median(p2_vals)), 2) if p2_vals else None,
            "total_root_despiked": int(sum(int(m.get("n_root_despiked") or 0) for m in ms_rows)),
            "total_body_despiked": int(sum(int(m.get("n_body_despiked") or 0) for m in ms_rows)),
        },
        "player_pose_summary": pose_report,
        "median_reproj_px": med_rep,
        "reprojection_frame_count": len(reproj_errs),
        "fitg_segments": fitg_res.get("segment_reports", []),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (work_dir / "reconstruct_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2-4 deterministic Fit-g + Dual-Ref + Solution 2 PBR web builder.")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--plan", type=Path, default=None, help="Path to unified vlm_plan.json (omit with --merge-chunks).")
    ap.add_argument("--merge-chunks", action="store_true", help="Auto-merge vlm_plan_chunk_*.json in --work-dir into vlm_plan.json before running.")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--fitg-check", action="store_true", help="Write a compact motion review without building the viewer.")
    ap.add_argument("--reflection-reply", type=Path, help="Use a reviewed JSON patch, with the same safeguards as API mode.")
    ap.add_argument("--no-glb", action="store_true", help="Skip exporting glTF 2.0 scene.glb.")
    ap.add_argument("--export-offline-html", action="store_true", help="Also build self-contained zero-server web/offline_replay.html.")
    ap.add_argument("--render-videos", action="store_true", help="Also render web/orig_cam.mp4 and web/follow.mp4 via ffmpeg.")
    args = ap.parse_args()

    work_dir = args.work_dir.resolve()
    if args.merge_chunks or args.plan is None:
        pack_meta_p = work_dir / "vlm_pack/pack_meta.json"
        if not pack_meta_p.is_file():
            raise FileNotFoundError(f"Missing {pack_meta_p} required for --merge-chunks")
        pack_meta = json.loads(pack_meta_p.read_text(encoding="utf-8"))
        chunk_specs = pack_meta.get("chunks") or []
        chunk_files = [work_dir / f"vlm_plan_chunk_{int(c['chunk_id']):02d}.json" for c in chunk_specs]
        if not chunk_files:
            raise FileNotFoundError(f"No vlm_plan_chunk_*.json files found in {work_dir}")
        missing = [p.name for p in chunk_files if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing requested chunk plans: {missing}")
        chunk_plans = [json.loads(p.read_text(encoding="utf-8")) for p in chunk_files]
        f_s, f_e = int(pack_meta["frame_range"][0]), int(pack_meta["frame_range"][1])
        plan = merge_chunk_plans(chunk_plans, chunk_specs, frame_start=f_s, frame_end=f_e, fps=args.fps)
        merged_p = work_dir / "vlm_plan.json"
        merged_p.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[stage_reconstruct] Merged {len(chunk_files)} chunk plans -> {merged_p}", flush=True)
    else:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))

    if args.fitg_check or args.reflection_reply:
        result = run_fitg_from_plan(work_dir, plan, fps=args.fps)
        plan = result["plan_norm"]
        if args.reflection_reply:
            recs = result["recs"]
            reply = extract_json_object(args.reflection_reply.read_text(encoding="utf-8"))
            revised = apply_reflection(plan, reply, result["segment_reports"],
                                       frame_start=int(recs[0]["frame_id"]),
                                       frame_end=int(recs[-1]["frame_id"]), fps=args.fps)
            if revised != plan:
                (work_dir / "vlm_plan_before_review.json").write_text(
                    json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
                plan = revised
                (work_dir / "vlm_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
                result = run_fitg_from_plan(work_dir, plan, fps=args.fps)
        if args.fitg_check:
            payload = {key: result[key] for key in ("needs_reflection", "segment_reports", "stats")}
            payload["fallback_flights"] = fallback_flights(plan, result["segment_reports"], args.fps)
            text = json.dumps(payload, indent=2, ensure_ascii=False)
            (work_dir / "fitg_review.json").write_text(text, encoding="utf-8")
            print(text)
            return

    out = run_stage_reconstruct(
        work_dir=work_dir,
        run_fitg=not args.reflection_reply,
        precomputed_fitg_reports=result["segment_reports"] if args.reflection_reply else None,
        plan=plan,
        fps=args.fps,
        export_glb=not args.no_glb,
        export_offline_html=args.export_offline_html,
        render_videos=args.render_videos,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
