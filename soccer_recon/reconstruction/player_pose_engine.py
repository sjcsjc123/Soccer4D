#!/usr/bin/env python3
"""Shared actor tracking, pose audit, and event-aware SO(3) mesh smoothing.

Used identically by BOTH:
  - Stage 0 (`stage_preprocess.py`): deterministic actor IDs (`p1, p2, ...`), 3D-mesh-vs-image audit,
    and compact side-by-side `sheet_players_pose.jpg` (~765 tokens).
  - Stage 4 (`stage_reconstruct.py`): reconstructs smooth, grounded 3D player motion from
    `soccer_yolo`'s 3D mesh (`rotvec` + `transl_cam`) and the original calibrated broadcast images
    via per-joint SO(3) geodesic despiking, fps-invariant geodesic smoothing, and pelvis-ray grounding
    with optional time-local constraints on annotated poses and boot/ball contact.
"""
from __future__ import annotations

import math
import struct
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation, Slerp
import smplx
import torch

from soccer_recon.reconstruction.ball3d_physics_wrapper import distort_norm_xy, parse_frame_camera_k1, undistort_norm_xy
from soccer_recon.perception.geometry import DEFAULT_SMPLX_DIR

WORKSPACE = Path(__file__).resolve().parents[2]
WEB_TEMPLATE_DIR = WORKSPACE / "web_template"

SMPLX_22_EDGES = [
    (0, 1), (1, 4), (4, 7), (7, 10),        # left leg
    (0, 2), (2, 5), (5, 8), (8, 11),        # right leg
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),  # spine & head
    (9, 13), (13, 16), (16, 18), (18, 20),  # left arm
    (9, 14), (14, 17), (17, 19), (19, 21),  # right arm
]
LEFT_EDGES = {(0, 1), (1, 4), (4, 7), (7, 10), (9, 13), (13, 16), (16, 18), (18, 20)}
RIGHT_EDGES = {(0, 2), (2, 5), (5, 8), (8, 11), (9, 14), (14, 17), (17, 19), (19, 21)}


def _ray_at_z0(u: float, v: float, K: np.ndarray, R: np.ndarray, C: np.ndarray, k1: float = 0.0) -> np.ndarray:
    xu, yu = undistort_norm_xy((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], k1=k1)
    d_w = R.T @ np.array([xu, yu, 1.0], dtype=np.float64)
    t = (0.0 - C[2]) / (d_w[2] if abs(d_w[2]) > 1e-6 else -1e-6)
    p = C + t * d_w
    p[2] = 0.0
    return p


def _ray_at_z(u: float, v: float, z_plane: float, K: np.ndarray, R: np.ndarray, C: np.ndarray, k1: float = 0.0) -> np.ndarray:
    xu, yu = undistort_norm_xy((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], k1=k1)
    d_w = R.T @ np.array([xu, yu, 1.0], dtype=np.float64)
    t = (float(z_plane) - C[2]) / (d_w[2] if abs(d_w[2]) > 1e-6 else -1e-6)
    p = C + t * d_w
    return p[:2]


def _make_assumed_K(w: float, h: float) -> np.ndarray:
    f = float(max(w, h))
    return np.array([[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def _proj_pts(pts: np.ndarray, K: np.ndarray, R: np.ndarray, C: np.ndarray, k1: float = 0.0) -> np.ndarray:
    xc = (pts - C[None, :]) @ R.T
    z = np.maximum(xc[:, 2:3], 0.5)
    xn = xc[:, 0] / z[:, 0]
    yn = xc[:, 1] / z[:, 0]
    xn, yn = distort_norm_xy(xn, yn, k1=k1)
    return np.column_stack([K[0, 0] * xn + K[0, 2], K[1, 1] * yn + K[1, 2]])


@lru_cache(maxsize=1)
def load_canonical_smplx_rig() -> Tuple[np.ndarray, np.ndarray, float]:
    """Load pelvis-centered neutral SMPL-X 22 rest joints, parent indices, and PBR sole drop offset."""
    bm = smplx.create(str(DEFAULT_SMPLX_DIR), "smplx", gender="neutral", num_betas=10, use_pca=False, ext="npz")
    with torch.no_grad():
        out_r = bm(
            global_orient=torch.zeros(1, 3), body_pose=torch.zeros(1, 63), betas=torch.zeros(1, 10),
            transl=torch.zeros(1, 3), left_hand_pose=torch.zeros(1, 45), right_hand_pose=torch.zeros(1, 45),
            jaw_pose=torch.zeros(1, 3), leye_pose=torch.zeros(1, 3), reye_pose=torch.zeros(1, 3),
            expression=torch.zeros(1, 10),
        )
        j_rest = out_r.joints[0, :22].cpu().numpy().astype(np.float64)
        j_rest = j_rest - j_rest[0:1, :]
    parents = bm.parents[:22].cpu().numpy().astype(int)
    pbrm_path = (WORKSPACE / "assets/appearance/smplx_pbr_mesh.bin") if (WORKSPACE / "assets/appearance/smplx_pbr_mesh.bin").exists() else (WEB_TEMPLATE_DIR / "smplx_pbr_mesh.bin")
    with pbrm_path.open("rb") as f:
        V_pbr = struct.unpack("<4I", f.read(16))[1]
        v_pbr = np.frombuffer(f.read(V_pbr * 12), dtype=np.float32).reshape(V_pbr, 3)
        sole_drop = float(min(j_rest[10, 1], j_rest[11, 1]) - float(v_pbr[:, 1].min()))
    return j_rest, parents, sole_drop


def _fk_joints_world(
    R_root: np.ndarray,
    R_body: np.ndarray,
    xy_world: np.ndarray,
    j_rest: np.ndarray,
    parents: np.ndarray,
    sole_drop: float,
    z_pelvis_override: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute grounded 22-joint world coordinates `jw (22,3)` and global transforms `G (22,4,4)`."""
    G = np.zeros((22, 4, 4), dtype=np.float64)
    G[0] = np.eye(4)
    G[0, :3, :3] = R_root
    G[0, :3, 3] = j_rest[0]
    for j in range(1, 22):
        p = parents[j]
        rel = np.eye(4)
        rel[:3, :3] = R_body[j - 1]
        rel[:3, 3] = j_rest[j] - j_rest[p]
        G[j] = G[p] @ rel
    jp = G[:, :3, 3]
    if z_pelvis_override is not None:
        dz = float(z_pelvis_override) - jp[0, 2]
    else:
        min_fz = float(min(jp[7, 2], jp[8, 2], jp[10, 2], jp[11, 2]))
        min_all = float(np.min(jp[:, 2]))
        # Use boot sole drop when standing/running (feet lowest); use 8 cm body clearance
        # when diving, sliding, or lying so torso/head never sink into the pitch.
        if min_fz <= min_all + 0.03:
            dz = sole_drop - min_fz
        else:
            dz = 0.08 - min_all
    t_sh = np.array([xy_world[0] - jp[0, 0], xy_world[1] - jp[0, 1], dz], dtype=np.float64)
    G[:, :3, 3] += t_sh[None, :]
    return G[:, :3, 3].copy(), G


def _build_standing_root(yaw: float, lean_rad: float = 0.0, roll_rad: float = 0.0) -> np.ndarray:
    """World-up standing SMPL-X root rotation: +X=Left, +Y=Up, +Z=Forward(yaw)."""
    R_st = np.column_stack(
        [
            [-math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
            [math.cos(yaw), math.sin(yaw), 0.0],
        ]
    )
    if abs(lean_rad) > 1e-6 or abs(roll_rad) > 1e-6:
        R_st = R_st @ Rotation.from_rotvec([lean_rad, 0.0, roll_rad]).as_matrix()
    return R_st


def _audit_single_frame_mesh(
    rv22: np.ndarray,
    cam: Tuple[np.ndarray, np.ndarray, np.ndarray],
    xy_world: np.ndarray,
    vel_xy: np.ndarray,
    box_xyxy: Sequence[float],
    j_rest: np.ndarray,
    parents: np.ndarray,
    sole_drop: float,
) -> Tuple[float, List[str], np.ndarray]:
    """Audit raw predicted SMPL-X `rotvec (22,3)` against anatomy, motion velocity, and 2D image bbox.

    Returns `(anomaly_score in [0, 1], issue_tags, grounded_joints_world_22x3)`.
    """
    K, R_cam, C_cam = cam
    R_c = Rotation.from_rotvec(rv22[0]).as_matrix()
    R_w = R_cam.T @ R_c
    fwd = R_w[:, 2]
    yaw_mesh = math.atan2(fwd[1], fwd[0])
    # Use authentic unclamped soccer_yolo world orientation R_w directly (preserves true pitch/roll/yaw!)
    R_root = R_w
    R_body = np.stack([Rotation.from_rotvec(rv22[j]).as_matrix() for j in range(1, 22)], axis=0)
    jw, _ = _fk_joints_world(R_root, R_body, xy_world, j_rest, parents, sole_drop)

    issues: List[str] = []
    score = 0.0

    # 1. Skeleton vertical height collapse (normal adult standing/running ~1.45-1.65m in pelvis-to-head rig)
    skel_h = float(np.max(jw[:, 2]) - np.min(jw[:, 2]))
    if skel_h < 1.38:
        s_h = min(1.0, (1.38 - skel_h) / 0.30)
        score += 0.35 * s_h
        issues.append("collapsed")

    # 2. Torso hunch / spine pitch (normal athletic jog is ~6-16 deg; >22 deg looks visibly hunched)
    torso_v = jw[12] - jw[0]
    torso_len = max(float(np.linalg.norm(torso_v)), 1e-6)
    torso_tilt_deg = math.degrees(math.acos(float(np.clip(torso_v[2] / torso_len, -1.0, 1.0))))
    if torso_tilt_deg > 20.0:
        score += 0.40 * min(1.0, (torso_tilt_deg - 20.0) / 25.0)
        issues.append("hunched")

    # 3. Awkward / folded / crossed arms (wrists glued near chest/pelvis or huge arm rotvec)
    chest = jw[9]
    d_lw = float(np.linalg.norm(jw[20] - chest))
    d_rw = float(np.linalg.norm(jw[21] - chest))
    arm_mag = float(np.max([np.linalg.norm(rv22[j]) for j in (16, 17, 18, 19)]))
    if min(d_lw, d_rw) < 0.28 or arm_mag > 1.55:
        score += 0.25
        issues.append("arm_fold")

    # 4. Facing conflict vs ground running velocity
    spd = float(np.linalg.norm(vel_xy))
    if spd > 1.6:
        yaw_vel = math.atan2(vel_xy[1], vel_xy[0])
        ang_diff_deg = abs(math.degrees(math.atan2(math.sin(yaw_vel - yaw_mesh), math.cos(yaw_vel - yaw_mesh))))
        if ang_diff_deg > 65.0:
            score += 0.45 * min(1.0, (ang_diff_deg - 65.0) / 85.0)
            issues.append("facing_flip" if ang_diff_deg > 115.0 else "facing_off")

    # 5. Projected 2D skeleton height mismatch vs YOLO 2D person bbox height
    uv_j = _proj_pts(jw, K, R_cam, C_cam)
    bh_box = max(float(box_xyxy[3] - box_xyxy[1]), 1.0)
    bh_skel = float(np.max(uv_j[:, 1]) - np.min(uv_j[:, 1]))
    ratio = bh_skel / bh_box
    if ratio < 0.62 or ratio > 1.38:
        score += 0.25 * min(1.0, abs(ratio - 0.90) / 0.45)
        issues.append("proj_mismatch")

    return float(min(1.0, score)), issues, jw


def track_scene_actors(
    recs: List[Dict[str, Any]],
    cams: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    raw_dir: Path,
    fps: float,
    ball_uvs: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Deterministically track all scene actors (`p1, p2, ...`) and audit each actor's predicted 3D mesh.

    Guarantees 100% identical actor IDs between Stage 0 (`sheet_players_pose.jpg` + `llm_brief.json`)
    and Stage 4 (`stage_reconstruct.py` `player_pose_overrides`).
    """
    N = len(recs)
    per_frame_dets: List[List[dict]] = []
    for i, r in enumerate(recs):
        bgr = cv2.imread(str(raw_dir / r["image"]), cv2.IMREAD_COLOR)
        H_im, W_im = bgr.shape[:2]
        K, R, C = cams[i]
        k1_i = parse_frame_camera_k1(r)
        cam_ori = r.get("camera")
        K_mesh = (
            np.asarray(cam_ori["K"], dtype=np.float64)
            if (isinstance(cam_ori, dict) and cam_ori.get("K") is not None)
            else _make_assumed_K(float(W_im), float(H_im))
        )
        dets = []
        for o in r.get("objects") or []:
            if str(o.get("cls", "")).lower() == "ball" or not o.get("bbox_xyxy"):
                continue
            x1, y1, x2, y2 = [float(v) for v in o["bbox_xyxy"]]
            bw, bh = x2 - x1, y2 - y1
            conf = float(o.get("conf", o.get("score", 0.5)))
            if bh < 32 or bw < 10 or conf < 0.28:
                continue
            xy = _ray_at_z0(0.5 * (x1 + x2), y2 - 0.03 * bh, K, R, C, k1=k1_i)[:2]
            if abs(xy[0]) > 56.0 or abs(xy[1]) > 38.0:
                continue
            tx1, tx2 = max(0, int(x1 + 0.25 * bw)), min(W_im, int(x2 - 0.25 * bw))
            ty1, ty2 = max(0, int(y1 + 0.18 * bh)), min(H_im, int(y1 + 0.50 * bh))
            crop = bgr[ty1:ty2, tx1:tx2]
            if crop.size > 0:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                non_g = ~((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 86) & (hsv[:, :, 1] >= 55))
                px = crop[non_g] if np.sum(non_g) >= 8 else crop.reshape(-1, 3)
                rgb_med = np.median(px[:, ::-1], axis=0)
            else:
                rgb_med = np.array([128.0, 128.0, 128.0])
            m3 = o.get("mesh_3d") or {}
            rv = np.asarray(m3["rotvec"], dtype=np.float64) if m3.get("rotvec") is not None else None
            tc = np.asarray(m3["transl_cam"], dtype=np.float64) if m3.get("transl_cam") is not None else None
            pelvis_uv = None
            if tc is not None and tc.shape == (3,) and tc[2] > 0.5:
                pelvis_uv = (K_mesh @ tc)[:2] / float(tc[2])
            dets.append(
                {
                    "xy": xy,
                    "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "cls": str(o.get("cls", "player")),
                    "score": conf,
                    "rotvec": rv,
                    "transl_cam": tc,
                    "K_mesh": K_mesh,
                    "pelvis_uv": pelvis_uv,
                    "rgb_med": rgb_med,
                }
            )

        # Class-agnostic 2D NMS deduplication
        dets.sort(key=lambda d: -d["score"])
        kept = []
        for d in dets:
            bx = d["box"]
            dup = False
            for k in kept:
                kx = k["box"]
                inter = max(0.0, min(bx[2], kx[2]) - max(bx[0], kx[0])) * max(0.0, min(bx[3], kx[3]) - max(bx[1], kx[1]))
                a1 = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                a2 = max(1.0, (kx[2] - kx[0]) * (kx[3] - kx[1]))
                if inter / max(1.0, a1 + a2 - inter) > 0.40 or float(np.linalg.norm(d["xy"] - k["xy"])) < 0.75:
                    if d["cls"] in ("referee", "goalkeeper") and k["cls"] == "player":
                        k["cls"] = d["cls"]
                    dup = True
                    break
            if not dup:
                kept.append(d)
        per_frame_dets.append(kept)

    # Hungarian ground tracker
    tracks: List[dict] = []
    active: List[int] = []
    for i in range(N):
        dets = per_frame_dets[i]
        alive = [tid for tid in active if i - tracks[tid]["last_f"] <= 10]
        if alive and dets:
            cost = np.full((len(alive), len(dets)), 1e6, dtype=np.float64)
            for ai, tid in enumerate(alive):
                dt_f = i - tracks[tid]["last_f"]
                cost_r = 1.8 + 0.35 * dt_f
                for dj, d in enumerate(dets):
                    dist = float(np.linalg.norm(d["xy"] - tracks[tid]["last_xy"]))
                    if dist <= cost_r:
                        cost[ai, dj] = dist
            ri, cj = linear_sum_assignment(cost)
            matched = set()
            for r_k, c_k in zip(ri, cj):
                if cost[r_k, c_k] < 1e5:
                    tid = alive[r_k]
                    tracks[tid]["obs"][i] = dets[c_k]
                    tracks[tid]["last_f"] = i
                    tracks[tid]["last_xy"] = dets[c_k]["xy"].copy()
                    matched.add(c_k)
            for dj, d in enumerate(dets):
                if dj not in matched:
                    tid = len(tracks)
                    tracks.append({"tid": tid, "obs": {i: d}, "last_f": i, "last_xy": d["xy"].copy()})
                    alive.append(tid)
            active = alive
        else:
            for d in dets:
                tid = len(tracks)
                tracks.append({"tid": tid, "obs": {i: d}, "last_f": i, "last_xy": d["xy"].copy()})
                active.append(tid)

    min_obs = max(5, min(8, N // 8))
    valid_tracks = [t for t in tracks if len(t["obs"]) >= min_obs]
    valid_tracks.sort(key=lambda t: (-len(t["obs"]), min(t["obs"].keys())))

    for a_idx, tr in enumerate(valid_tracks):
        tr["actorIdx"] = a_idx
        tr["id"] = f"p{a_idx + 1}"
    return audit_scene_tracks(valid_tracks, recs, cams, fps, ball_uvs)


def audit_scene_tracks(valid_tracks, recs, cams, fps, ball_uvs):
    """Compute motion and pose audits over only the supplied observations, retaining global IDs."""
    frame_ids = [int(r["frame_id"]) for r in recs]
    j_rest, parents, sole_drop = load_canonical_smplx_rig()
    for tr in valid_tracks:
        f_keys = sorted(tr["obs"].keys())
        f0, f1 = f_keys[0], f_keys[-1]
        span = np.arange(f0, f1 + 1)
        M = len(span)
        xy_raw = np.array([tr["obs"][k]["xy"] for k in f_keys], dtype=np.float64)
        xy_span = np.column_stack([np.interp(span, f_keys, xy_raw[:, 0]), np.interp(span, f_keys, xy_raw[:, 1])])
        if M >= 5:
            xy_span[:, 0] = gaussian_filter1d(xy_span[:, 0], sigma=1.6, mode="nearest")
            xy_span[:, 1] = gaussian_filter1d(xy_span[:, 1], sigma=1.6, mode="nearest")
        vel = np.gradient(xy_span, 1.0 / fps, axis=0) if M >= 2 else np.zeros_like(xy_span)
        speed = np.linalg.norm(vel, axis=1)

        tr["f0"] = f0
        tr["f1"] = f1
        tr["span"] = span
        tr["xy_span"] = xy_span
        tr["vel"] = vel
        tr["speed"] = speed

        # Audit 3D mesh quality on sampled frames (every ~3rd obs frame for speed, <10ms total!)
        obs_rv = [k for k in f_keys if tr["obs"][k]["rotvec"] is not None]
        sample_k = obs_rv[:: max(1, len(obs_rv) // 16)] if obs_rv else []
        anom_scores: List[float] = []
        issue_counts: Dict[str, int] = {}
        worst_k = f_keys[len(f_keys) // 2]
        worst_score = -1.0
        worst_jw = None

        for k in sample_k:
            kl = k - f0
            sc, iss, jw = _audit_single_frame_mesh(
                tr["obs"][k]["rotvec"], cams[k], xy_span[kl], vel[kl], tr["obs"][k]["box"],
                j_rest, parents, sole_drop,
            )
            anom_scores.append(sc)
            for tg in iss:
                issue_counts[tg] = issue_counts.get(tg, 0) + 1
            if sc > worst_score:
                worst_score = sc
                worst_k = k
                worst_jw = jw

        mean_anom = float(np.mean(anom_scores)) if anom_scores else 0.75
        p80_anom = float(np.percentile(anom_scores, 80)) if anom_scores else 0.75
        anom_final = round(0.55 * p80_anom + 0.45 * mean_anom, 3)

        # Also check nearest distance to the ball (identifies key kickers / GK!)
        min_bd = 1e9
        near_ball_k = worst_k
        if ball_uvs is not None:
            for k in f_keys:
                if not np.isnan(ball_uvs[k, 0]):
                    bx = tr["obs"][k]["box"]
                    pcx, pcy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
                    d = float(math.hypot(ball_uvs[k, 0] - pcx, ball_uvs[k, 1] - pcy))
                    if d < min_bd:
                        min_bd = d
                        near_ball_k = k

        olist = list(tr["obs"].values())
        mean_xy = np.mean([o["xy"] for o in olist], axis=0)
        ref_v = sum(1 for o in olist if o["cls"] == "referee")
        gk_v = sum(1 for o in olist if o["cls"] == "goalkeeper")
        role_hint = "referee" if (ref_v >= len(olist) * 0.30 or abs(mean_xy[1]) > 31.0) else (
            "gk" if (gk_v >= len(olist) * 0.25 or (abs(mean_xy[0]) > 42.5 and abs(mean_xy[1]) < 15.0)) else "player"
        )
        # Note: edge / touchline referees suffer worst SMPL-X edge collapse -> boost audit priority slightly
        top_issues = [k for k, _ in sorted(issue_counts.items(), key=lambda x: -x[1])[:3]]
        # Automatic conservative mesh trust: healthy mesh (~0.85) -> broken mesh (~0.20)
        auto_trust = round(float(np.clip(0.92 - 0.85 * anom_final, 0.18, 0.90)), 2)

        tr["audit"] = {
            "id": tr["id"],
            "role_hint": role_hint,
            "anom_score": anom_final,
            "auto_mesh_trust": auto_trust,
            "issues": top_issues,
            "worst_idx": int(worst_k),
            "worst_frame": int(frame_ids[worst_k]),
            "near_ball_idx": int(near_ball_k),
            "near_ball_frame": int(frame_ids[near_ball_k]),
            "min_ball_px": round(min_bd, 0) if min_bd < 1e5 else None,
            "mean_speed_mps": round(float(np.mean(speed)), 1),
            "max_speed_mps": round(float(np.max(speed)), 1),
            "mean_xy": [round(float(mean_xy[0]), 1), round(float(mean_xy[1]), 1)],
            "frame_span": [int(frame_ids[f0]), int(frame_ids[f1])],
        }
        tr["_worst_jw"] = worst_jw
    return valid_tracks


def build_player_pose_sheet(
    *,
    out_path: Path,
    raw_dir: Path,
    recs: List[Dict[str, Any]],
    cams: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    actors: List[Dict[str, Any]],
    max_actors: int = 6,
) -> List[Dict[str, Any]]:
    """Render compact 3x2 side-by-side pose comparison sheet (`sheet_players_pose.jpg`, 1200x780).

    Each tile shows `[Original RGB Crop | Projected SMPL-X 3D Mesh Skeleton]` for the top anomalous
    actors + top ball-involved actors so the VLM can immediately spot mesh-vs-image pose conflicts.
    Returns compact audit metadata for `llm_brief.json`.
    """
    j_rest, parents, sole_drop = load_canonical_smplx_rig()
    frame_ids = [int(r["frame_id"]) for r in recs]

    # Select up to 6 actors with guaranteed coverage of:
    #   - Top-2 highest 3D-mesh anomaly actors
    #   - Top-2 closest-to-ball / key ball-action actors
    #   - Top-1 referee/linesman + Top-1 goalkeeper (if present, since edge officials & GKs suffer worst mesh failures!)
    by_anom = sorted(actors, key=lambda t: (-t["audit"]["anom_score"], -int(t["audit"]["role_hint"] in ("referee", "gk"))))
    by_ball = sorted(actors, key=lambda t: (t["audit"]["min_ball_px"] if t["audit"]["min_ball_px"] is not None else 9999.0))
    refs = [t for t in by_anom if t["audit"]["role_hint"] == "referee"]
    gks = [t for t in by_anom if t["audit"]["role_hint"] == "gk"]

    selected: List[Tuple[Dict[str, Any], int, str]] = []
    seen_ids: set[str] = set()

    def _pick(cands: List[Dict[str, Any]], limit: int, use_ball_idx: bool, tag: str) -> None:
        added = 0
        for tr in cands:
            if len(selected) >= max_actors or added >= limit:
                break
            if tr["id"] not in seen_ids:
                seen_ids.add(tr["id"])
                fi = tr["audit"]["near_ball_idx"] if use_ball_idx else tr["audit"]["worst_idx"]
                selected.append((tr, fi, tag))
                added += 1

    _pick(refs, 1, False, "ref_anom")
    _pick(gks, 1, True, "gk_key")
    _pick(by_ball, 2, True, "key_ball")
    _pick(by_anom, 2, False, "anom")
    _pick(by_anom, max_actors, False, "check")

    tile_w, tile_h = 600, 260
    half_w, body_h = 296, 228
    tiles: List[np.ndarray] = []

    for tr, fi, reason_tag in selected[:max_actors]:
        aud = tr["audit"]
        r = recs[fi]
        im = cv2.imread(str(raw_dir / r["image"]), cv2.IMREAD_COLOR)
        H_im, W_im = im.shape[:2]
        obs = tr["obs"].get(fi)
        if obs is None:
            fi = sorted(tr["obs"].keys())[0]
            obs = tr["obs"][fi]
            r = recs[fi]
            im = cv2.imread(str(raw_dir / r["image"]), cv2.IMREAD_COLOR)
            H_im, W_im = im.shape[:2]

        x1, y1, x2, y2 = obs["box"]
        bw, bh = max(20.0, x2 - x1), max(36.0, y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(bh * 1.65, bw * 2.1, 140.0)
        cw = int(round(side * (half_w / float(body_h))))
        ch = int(round(side))
        cx0 = max(0, min(W_im - cw, int(round(cx - cw / 2.0))))
        cy0 = max(0, min(H_im - ch, int(round(cy - ch / 2.0))))
        cw = min(cw, W_im - cx0)
        ch = min(ch, H_im - cy0)

        crop_rgb = im[cy0 : cy0 + ch, cx0 : cx0 + cw].copy()
        crop_skel = crop_rgb.copy()

        # Draw ground velocity arrow on LEFT (original RGB) crop so motion direction is obvious!
        kl = max(0, min(len(tr["vel"]) - 1, fi - tr["f0"]))
        vxy = tr["vel"][kl]
        spd = float(np.linalg.norm(vxy))
        K, R_cam, C_cam = cams[fi]
        if spd > 0.5:
            p0 = np.array([tr["xy_span"][kl, 0], tr["xy_span"][kl, 1], 0.15])
            p1 = p0 + np.array([vxy[0], vxy[1], 0.0]) * (1.2 / max(spd, 1.0))
            uv_a = _proj_pts(np.vstack([p0, p1]), K, R_cam, C_cam) - np.array([[cx0, cy0]])
            cv2.arrowedLine(
                crop_rgb,
                (int(round(uv_a[0, 0])), int(round(uv_a[0, 1]))),
                (int(round(uv_a[1, 0])), int(round(uv_a[1, 1]))),
                (60, 255, 100), 2, cv2.LINE_AA, tipLength=0.35,
            )

        # Draw projected raw soccer_yolo SMPL-X 3D mesh skeleton on RIGHT crop!
        rv = obs.get("rotvec")
        if rv is not None:
            _, _, jw = _audit_single_frame_mesh(
                rv, cams[fi], tr["xy_span"][kl], vxy, obs["box"], j_rest, parents, sole_drop
            )
            uv_j = _proj_pts(jw, K, R_cam, C_cam) - np.array([[cx0, cy0]])
            for a, b in SMPLX_22_EDGES:
                col = (255, 220, 40) if (a, b) in LEFT_EDGES else ((40, 165, 255) if (a, b) in RIGHT_EDGES else (245, 245, 245))
                pa = (int(round(uv_j[a, 0])), int(round(uv_j[a, 1])))
                pb = (int(round(uv_j[b, 0])), int(round(uv_j[b, 1])))
                cv2.line(crop_skel, pa, pb, col, 2, cv2.LINE_AA)
            for k_j in range(22):
                pk = (int(round(uv_j[k_j, 0])), int(round(uv_j[k_j, 1])))
                cv2.circle(crop_skel, pk, 2, (0, 255, 255), -1, cv2.LINE_AA)
            # Magenta forward-facing arrow from chest along raw mesh forward direction
            R_c = Rotation.from_rotvec(rv[0]).as_matrix()
            fwd_w = (R_cam.T @ R_c)[:, 2]
            fwd_h = np.array([fwd_w[0], fwd_w[1], 0.0])
            fn = float(np.linalg.norm(fwd_h))
            if fn > 1e-4:
                pf0 = jw[9]
                pf1 = pf0 + (fwd_h / fn) * 0.9
                uv_f = _proj_pts(np.vstack([pf0, pf1]), K, R_cam, C_cam) - np.array([[cx0, cy0]])
                cv2.arrowedLine(
                    crop_skel,
                    (int(round(uv_f[0, 0])), int(round(uv_f[0, 1]))),
                    (int(round(uv_f[1, 0])), int(round(uv_f[1, 1]))),
                    (255, 60, 230), 2, cv2.LINE_AA, tipLength=0.35,
                )

        left_img = cv2.resize(crop_rgb, (half_w, body_h), interpolation=cv2.INTER_CUBIC)
        right_img = cv2.resize(crop_skel, (half_w, body_h), interpolation=cv2.INTER_CUBIC)
        cv2.putText(left_img, "ORIGINAL IMAGE (green=vel)", (6, body_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 255, 190), 1, cv2.LINE_AA)
        cv2.putText(right_img, "RAW 3D MESH (pink=face)", (6, body_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 140, 255), 1, cv2.LINE_AA)

        tile = np.full((tile_h, tile_w, 3), 22, dtype=np.uint8)
        tile[30 : 30 + body_h, 2 : 2 + half_w] = left_img
        tile[30 : 30 + body_h, 4 + half_w : 4 + 2 * half_w] = right_img
        iss_s = ",".join(aud["issues"]) if aud["issues"] else "ok"
        hdr_col = (90, 110, 255) if aud["anom_score"] >= 0.35 else (235, 240, 248)
        hdr = f"{aud['id']} [{aud['role_hint']}|{reason_tag}] f={frame_ids[fi]} anom={aud['anom_score']:.2f} ({iss_s})"
        cv2.putText(tile, hdr, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, hdr_col, 1, cv2.LINE_AA)
        tiles.append(tile)

    while len(tiles) < max_actors:
        tiles.append(np.full((tile_h, tile_w, 3), 18, dtype=np.uint8))

    rows = [np.hstack(tiles[r_i : r_i + 2]) for r_i in range(0, max_actors, 2)]
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

    return [tr["audit"] for tr, _, _ in selected[:max_actors]]


# ---------------------------------------------------------------------------
# Biomechanical Action Basis (Empirically Verified SMPL-X Local Joint Axes)
# ---------------------------------------------------------------------------
def _arm_rot(side: str, drop_rad: float, swing_fwd_rad: float, abduct_rad: float = 0.0) -> np.ndarray:
    """Shoulder rotation matrix for SMPL-X (+X=Left, +Y=Up, +Z=Forward).

    - `drop_rad`: positive lowers arm downward from T-pose (0=horizontal T-pose, 1.25=relaxed side)
    - `swing_fwd_rad`: positive swings lowered arm FORWARD (+Z), negative swings BACKWARD (-Z)
    - `abduct_rad`: positive lifts arm outward away from torso
    """
    sgn = -1.0 if side == "L" else 1.0
    R_drop = Rotation.from_euler("z", sgn * (drop_rad - abduct_rad)).as_matrix()
    R_swing = Rotation.from_euler("x", -swing_fwd_rad).as_matrix()
    return R_swing @ R_drop


def _elbow_rot(side: str, flex_rad: float) -> np.ndarray:
    """Natural forward/upward elbow flexion (`flex_rad >= 0`, 0=straight, 1.4=bent ~80 deg)."""
    sgn = -1.0 if side == "L" else 1.0
    return Rotation.from_euler("y", sgn * max(0.0, flex_rad)).as_matrix()


def _pose_dict_to_mats(j_rots: Dict[int, np.ndarray]) -> np.ndarray:
    """Convert `{joint_idx (1..21): 3x3}` dict -> `(21, 3, 3)` body rotation array."""
    mats = np.repeat(np.eye(3, dtype=np.float64)[None], 21, axis=0)
    for jid, Rj in j_rots.items():
        if 1 <= jid <= 21:
            mats[jid - 1] = Rj
    return mats


def _biomechanical_frame_pose(
    *,
    action: str,
    speed_mps: float,
    gait_phase: float,
    upper_body: str = "natural",
    event_alpha: float = 0.0,
) -> Tuple[np.ndarray, float, float]:
    """Generate anatomically natural SMPL-X body pose `(21, 3, 3)` + `(root_lean_rad, root_roll_rad)`."""
    act = (action or "auto").lower().strip()
    ub = (upper_body or "natural").lower().strip()

    # Auto locomotion choice driven smoothly by speed
    if act in ("auto", "run", "jog", "walk", "sprint", "stand", "idle", "linesman_flag", "referee_run"):
        eff_spd = speed_mps
        if act in ("stand", "idle"):
            eff_spd = min(speed_mps, 0.3)
        elif act == "walk":
            eff_spd = max(0.8, min(speed_mps, 1.8))
        elif act in ("jog", "referee_run", "linesman_flag"):
            eff_spd = max(2.2, min(speed_mps if speed_mps > 0.6 else 2.8, 4.5))
        elif act == "run":
            eff_spd = max(3.5, min(speed_mps if speed_mps > 1.0 else 4.5, 6.2))
        elif act == "sprint":
            eff_spd = max(5.5, speed_mps)

        amp = float(np.clip((eff_spd - 0.25) / 5.5, 0.0, 1.0))
        s = math.sin(gait_phase)
        c = math.cos(gait_phase)

        # Legs: hip pitch (- is forward) + backward knee flexion (+ is bend)
        hip_amp = 0.14 + 0.68 * amp
        l_hip_rx = -hip_amp * s - 0.08 * amp
        r_hip_rx = +hip_amp * s - 0.08 * amp
        # Knee bends strongly during swing recovery (when hip swings back/forward transition)
        l_knee_rx = 0.12 + (0.28 + 0.85 * amp) * max(0.0, -c * 0.7 + 0.35 * (1.0 - s * 0.5))
        r_knee_rx = 0.12 + (0.28 + 0.85 * amp) * max(0.0, +c * 0.7 + 0.35 * (1.0 + s * 0.5))
        l_ank_rx = -0.10 * s * amp
        r_ank_rx = +0.10 * s * amp

        # Arms counter-swing contralateral to legs (left leg forward -> right arm forward!)
        arm_amp = 0.12 + 0.65 * amp
        l_arm_swing = -arm_amp * s + 0.12 * amp
        r_arm_swing = +arm_amp * s + 0.12 * amp
        arm_drop = 1.24 - 0.14 * amp
        l_elb_flex = 0.25 + 1.05 * amp + 0.18 * max(0.0, -s) * amp
        r_elb_flex = 0.25 + 1.05 * amp + 0.18 * max(0.0, +s) * amp

        # Athletic torso lean (upright for linesman/referee!)
        torso_lean = (0.04 + 0.16 * amp) if act not in ("linesman_flag", "referee_run") else (0.03 + 0.06 * amp)
        torso_twist = -0.14 * amp * s

        j_rots: Dict[int, np.ndarray] = {
            1: Rotation.from_euler("xyz", [l_hip_rx, 0.0, 0.04]).as_matrix(),
            2: Rotation.from_euler("xyz", [r_hip_rx, 0.0, -0.04]).as_matrix(),
            4: Rotation.from_euler("x", float(np.clip(l_knee_rx, 0.05, 1.55))).as_matrix(),
            5: Rotation.from_euler("x", float(np.clip(r_knee_rx, 0.05, 1.55))).as_matrix(),
            7: Rotation.from_euler("x", l_ank_rx).as_matrix(),
            8: Rotation.from_euler("x", r_ank_rx).as_matrix(),
            3: Rotation.from_euler("xy", [torso_lean * 0.45, torso_twist * 0.5]).as_matrix(),
            6: Rotation.from_euler("xy", [torso_lean * 0.35, torso_twist * 0.5]).as_matrix(),
            9: Rotation.from_euler("x", torso_lean * 0.20).as_matrix(),
            12: Rotation.from_euler("x", -torso_lean * 0.55).as_matrix(),
            15: Rotation.from_euler("x", -torso_lean * 0.35).as_matrix(),
            16: _arm_rot("L", arm_drop, l_arm_swing, 0.08 * amp),
            17: _arm_rot("R", arm_drop, r_arm_swing, 0.08 * amp),
            18: _elbow_rot("L", l_elb_flex),
            19: _elbow_rot("R", r_elb_flex),
        }

        if act == "linesman_flag":
            # Linesman holding flag in right hand naturally forward at waist level, torso upright
            j_rots[17] = _arm_rot("R", 1.16, 0.42, 0.10)
            j_rots[19] = _elbow_rot("R", 0.88)

        root_lean, root_roll = torso_lean * 0.35, 0.0

    elif act in ("gk_ready", "gk_rush", "gk_catch"):
        # Always drive legs dynamically with ground running speed so rushing GK NEVER slides with frozen legs!
        if speed_mps > 0.65 or act == "gk_rush":
            eff_spd = max(1.8, speed_mps) if act == "gk_rush" else speed_mps
            base_m, base_lean, base_roll = _biomechanical_frame_pose(
                action="jog" if eff_spd < 4.2 else "run",
                speed_mps=eff_spd,
                gait_phase=gait_phase,
                upper_body="natural",
            )
            # Blend slight athletic GK forward crouch & ready bent-elbow arms (NEVER horizontal T-pose!)
            s = math.sin(gait_phase)
            gk_arms: Dict[int, np.ndarray] = {
                3: Rotation.from_euler("x", 0.14).as_matrix(),
                6: Rotation.from_euler("x", 0.10).as_matrix(),
                12: Rotation.from_euler("x", -0.16).as_matrix(),
                16: _arm_rot("L", 1.06, 0.28 - 0.18 * s, 0.14),
                17: _arm_rot("R", 1.06, 0.28 + 0.18 * s, 0.14),
                18: _elbow_rot("L", 0.92),
                19: _elbow_rot("R", 0.92),
            }
            out_m = base_m.copy()
            for jid, Rj in gk_arms.items():
                out_m[jid - 1] = Rj
            # Apply modifier cleanly if requested (with natural bent-elbow athletic angles)
            if ub == "arms_out":
                out_m[15] = _arm_rot("L", 0.98, 0.24 - 0.12 * s, 0.20)
                out_m[16] = _arm_rot("R", 0.98, 0.24 + 0.12 * s, 0.20)
                out_m[17] = _elbow_rot("L", 0.72)
                out_m[18] = _elbow_rot("R", 0.72)
            return out_m, max(0.08, base_lean), base_roll

        # Stationary GK set stance: athletic squat with hands forward at waist/chest height
        crouch = 0.50 if act == "gk_ready" else 0.40
        j_rots = {
            1: Rotation.from_euler("xyz", [-crouch, 0.0, 0.12]).as_matrix(),
            2: Rotation.from_euler("xyz", [-crouch, 0.0, -0.12]).as_matrix(),
            4: Rotation.from_euler("x", crouch * 1.45).as_matrix(),
            5: Rotation.from_euler("x", crouch * 1.45).as_matrix(),
            3: Rotation.from_euler("x", 0.18).as_matrix(),
            6: Rotation.from_euler("x", 0.14).as_matrix(),
            12: Rotation.from_euler("x", -0.22).as_matrix(),
            16: _arm_rot("L", 1.08, 0.45, 0.14),
            17: _arm_rot("R", 1.08, 0.45, 0.14),
            18: _elbow_rot("L", 1.05),
            19: _elbow_rot("R", 1.05),
        }
        root_lean, root_roll = 0.10, 0.0

    elif act in ("gk_dive_left", "gk_dive_right"):
        sgn_d = 1.0 if act == "gk_dive_left" else -1.0
        j_rots = {
            1: Rotation.from_euler("x", -0.25).as_matrix(),
            2: Rotation.from_euler("x", 0.15).as_matrix(),
            4: Rotation.from_euler("x", 0.35).as_matrix(),
            5: Rotation.from_euler("x", 0.25).as_matrix(),
            16: _arm_rot("L", 0.35, 1.25, 0.15),
            17: _arm_rot("R", 0.35, 1.25, 0.15),
            18: _elbow_rot("L", 0.25),
            19: _elbow_rot("R", 0.25),
        }
        root_lean, root_roll = 0.15, sgn_d * 0.95

    elif act in ("kick_left", "kick_right", "volley_left", "volley_right", "pass_left", "pass_right"):
        # Base athletic run/jog smoothly blended with kick/volley pose via `event_alpha`
        base_m, base_lean, base_roll = _biomechanical_frame_pose(
            action="jog", speed_mps=speed_mps, gait_phase=gait_phase, upper_body="natural",
        )
        is_left = act.endswith("_left")
        is_volley = act.startswith("volley_")
        kick_hip = -1.28 if is_volley else -0.92
        kick_knee = 0.45 if is_volley else 0.32
        plant_hip = 0.16
        plant_knee = 0.28
        k_rots: Dict[int, np.ndarray] = {
            1: Rotation.from_euler("xyz", [kick_hip if is_left else plant_hip, 0.0, 0.18 if (is_left and is_volley) else 0.04]).as_matrix(),
            2: Rotation.from_euler("xyz", [plant_hip if is_left else kick_hip, 0.0, -0.18 if ((not is_left) and is_volley) else -0.04]).as_matrix(),
            4: Rotation.from_euler("x", kick_knee if is_left else plant_knee).as_matrix(),
            5: Rotation.from_euler("x", plant_knee if is_left else kick_knee).as_matrix(),
            3: Rotation.from_euler("xy", [-0.08 if is_volley else 0.06, -0.22 if is_left else 0.22]).as_matrix(),
            6: Rotation.from_euler("xy", [-0.06 if is_volley else 0.05, -0.18 if is_left else 0.18]).as_matrix(),
            16: _arm_rot("L", 0.98, -0.25 if is_left else 0.50, 0.22),
            17: _arm_rot("R", 0.98, 0.50 if is_left else -0.25, 0.22),
            18: _elbow_rot("L", 0.72),
            19: _elbow_rot("R", 0.72),
        }
        k_m = _pose_dict_to_mats(k_rots)
        a = float(np.clip(event_alpha, 0.0, 1.0))
        out_m = np.zeros_like(base_m)
        for j in range(21):
            out_m[j] = Slerp([0.0, 1.0], Rotation.from_matrix([base_m[j], k_m[j]]))(a).as_matrix()
        return out_m, base_lean * (1.0 - a) + (-0.06 if is_volley else 0.06) * a, base_roll

    elif act == "header":
        j_rots = {
            1: Rotation.from_euler("x", -0.25).as_matrix(),
            2: Rotation.from_euler("x", 0.20).as_matrix(),
            4: Rotation.from_euler("x", 0.45).as_matrix(),
            5: Rotation.from_euler("x", 0.35).as_matrix(),
            3: Rotation.from_euler("x", -0.14).as_matrix(),
            6: Rotation.from_euler("x", -0.12).as_matrix(),
            12: Rotation.from_euler("x", 0.18).as_matrix(),
            16: _arm_rot("L", 0.96, 0.20, 0.22),
            17: _arm_rot("R", 0.96, 0.20, 0.22),
            18: _elbow_rot("L", 0.85),
            19: _elbow_rot("R", 0.85),
        }
        root_lean, root_roll = -0.05, 0.0

    else:
        return _biomechanical_frame_pose(action="auto", speed_mps=speed_mps, gait_phase=gait_phase, upper_body=upper_body)

    # Apply composable upper-body modifiers (natural athletic angles, NEVER stiff horizontal T-pose!)
    if ub in ("upright", "upright_arm_right", "upright_arm_left"):
        j_rots[3] = Rotation.from_euler("x", 0.03).as_matrix()
        j_rots[6] = Rotation.from_euler("x", 0.02).as_matrix()
        j_rots[9] = np.eye(3)
        j_rots[12] = np.eye(3)
        root_lean = 0.02
    if ub in ("arm_raised_right", "upright_arm_right"):
        j_rots[17] = _arm_rot("R", 1.12, 0.45, 0.14)
        j_rots[19] = _elbow_rot("R", 0.85)
    elif ub in ("arm_raised_left", "upright_arm_left"):
        j_rots[16] = _arm_rot("L", 1.12, 0.45, 0.14)
        j_rots[18] = _elbow_rot("L", 0.85)
    elif ub == "arms_out":
        j_rots[16] = _arm_rot("L", 0.98, 0.25, 0.18)
        j_rots[17] = _arm_rot("R", 0.98, 0.25, 0.18)
        j_rots[18] = _elbow_rot("L", 0.72)
        j_rots[19] = _elbow_rot("R", 0.72)

    return _pose_dict_to_mats(j_rots), root_lean, root_roll


def _resolve_facing_yaw(
    facing: str,
    yaw_mesh: float,
    vel_xy: np.ndarray,
    xy_world: np.ndarray,
    ball_xy: Optional[np.ndarray],
    mesh_trust: float,
) -> float:
    """Resolve natural horizontal heading yaw (radians in world_up: +X=0, +Y=+pi/2)."""
    f = str(facing or "auto").lower().strip()
    spd = float(np.linalg.norm(vel_xy))
    yaw_vel = math.atan2(vel_xy[1], vel_xy[0]) if spd > 0.4 else yaw_mesh
    yaw_ball = math.atan2(ball_xy[1] - xy_world[1], ball_xy[0] - xy_world[0]) if ball_xy is not None else yaw_vel

    if f == "right":
        return 0.0
    if f == "left":
        return math.pi
    if f == "up":
        return 0.5 * math.pi
    if f == "down":
        return -0.5 * math.pi
    if f == "velocity":
        return yaw_vel
    if f == "ball":
        if ball_xy is not None:
            dist_b = float(np.linalg.norm(ball_xy - xy_world))
            if dist_b < 2.2 and spd > 0.6:
                # Smoothly blend toward velocity when ball is right at player's feet to avoid abrupt 180-deg spin
                w_b = float(np.clip((dist_b - 0.5) / 1.7, 0.0, 1.0))
                return yaw_vel + w_b * math.atan2(math.sin(yaw_ball - yaw_vel), math.cos(yaw_ball - yaw_vel))
        return yaw_ball
    if f == "mesh":
        return yaw_mesh
    try:
        return math.radians(float(f))
    except ValueError:
        pass

    # "auto": smoothly trust velocity when running or when mesh_trust is low; else blend with mesh yaw
    if spd > 1.8:
        w_vel = float(np.clip(0.55 + 0.40 * (1.0 - mesh_trust), 0.55, 0.95))
        return yaw_mesh + w_vel * math.atan2(math.sin(yaw_vel - yaw_mesh), math.cos(yaw_vel - yaw_mesh))
    if mesh_trust < 0.45 and ball_xy is not None:
        w_b = 1.0 - mesh_trust
        return yaw_mesh + w_b * math.atan2(math.sin(yaw_ball - yaw_mesh), math.cos(yaw_ball - yaw_mesh))
    return yaw_mesh


def _despike_rot_seq_so3(
    keys: List[int],
    R_arr: np.ndarray,
    thresh_deg: float,
    up_z_min: Optional[float] = None,
) -> Tuple[List[int], np.ndarray, int]:
    """Vectorized per-joint SO(3) outlier despiker catching 1/2/3-frame interior AND endpoint HMR glitches."""
    n = len(keys)
    if n < 4:
        return keys, R_arr, 0
    good = np.ones(n, dtype=bool)
    if up_z_min is not None:
        # Only reject brief (<= 3 frame) HMR upside-down/collapsed spikes flanked by upright frames;
        # NEVER discard sustained diving, sliding, or lying postures (e.g. goalkeeper dives).
        up_z = R_arr[:, 2, 1]
        low = up_z < float(up_z_min)
        i_run = 0
        while i_run < n:
            if not low[i_run]:
                i_run += 1
                continue
            j_run = i_run + 1
            while j_run < n and low[j_run]:
                j_run += 1
            run_len = j_run - i_run
            if run_len <= 3:
                flank_l = (i_run > 0 and up_z[i_run - 1] >= max(0.65, float(up_z_min) + 0.12))
                flank_r = (j_run < n and up_z[j_run] >= max(0.65, float(up_z_min) + 0.12))
                if (flank_l and flank_r) or (run_len <= 2 and float(np.min(up_z[i_run:j_run])) < -0.25 and (flank_l or flank_r)):
                    good[i_run:j_run] = False
            i_run = j_run

    # Interior 1-frame, 2-frame, and 3-frame glitch rejection against flanking geodesic midpoint
    for step, mult, add_d in ((1, 1.0, 8.0), (2, 1.15, 10.0), (3, 1.35, 12.0)):
        if n < 2 * step + 3:
            continue
        d_lr = Rotation.from_matrix(np.einsum("mji,mjk->mik", R_arr[:-2 * step], R_arr[2 * step:])).as_rotvec()
        ang_lr = np.degrees(np.linalg.norm(d_lr, axis=1))
        R_mid = np.einsum("mij,mjk->mik", R_arr[:-2 * step], Rotation.from_rotvec(0.5 * d_lr).as_matrix())
        ang_dev = np.degrees(
            np.linalg.norm(
                Rotation.from_matrix(np.einsum("mji,mjk->mik", R_mid, R_arr[step:-step])).as_rotvec(),
                axis=1,
            )
        )
        good[step:-step] &= ~(ang_dev > np.maximum(thresh_deg * mult, 0.72 * ang_lr + add_d))

    # Endpoint 1-frame spike rejection (catches first/last frame flips such as p8 f=318231)
    if n >= 4:
        ang_01 = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_arr[0].T @ R_arr[1]).as_rotvec())))
        ang_12 = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_arr[1].T @ R_arr[2]).as_rotvec())))
        if ang_01 > thresh_deg * 1.25 and ang_12 < thresh_deg * 0.75:
            good[0] = False
        ang_e1 = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_arr[-2].T @ R_arr[-1]).as_rotvec())))
        ang_e2 = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_arr[-3].T @ R_arr[-2]).as_rotvec())))
        if ang_e1 > thresh_deg * 1.25 and ang_e2 < thresh_deg * 0.75:
            good[-1] = False

    n_dropped = int(n - int(good.sum()))
    if int(good.sum()) < 2:
        return keys, R_arr, 0
    idx = np.where(good)[0]
    return [keys[int(i)] for i in idx], R_arr[idx], n_dropped


def _geodesic_smooth_rot_seq(R_seq: np.ndarray, n_passes: int = 6) -> np.ndarray:
    """Intrinsic wraparound-free SO(3) binomial/Gaussian smoothing (`[0.25, 0.5, 0.25]` per pass) on `(M, 3, 3)`."""
    M = len(R_seq)
    if M < 3 or n_passes <= 0:
        return R_seq.copy()
    cur = R_seq.copy()
    for _ in range(n_passes):
        nxt = cur.copy()
        d_prev = Rotation.from_matrix(np.einsum("mji,mjk->mik", cur[1:-1], cur[:-2])).as_rotvec()
        d_next = Rotation.from_matrix(np.einsum("mji,mjk->mik", cur[1:-1], cur[2:])).as_rotvec()
        step = 0.25 * (d_prev + d_next)
        nxt[1:-1] = np.einsum("mij,mjk->mik", cur[1:-1], Rotation.from_rotvec(step).as_matrix())
        cur = nxt
    return cur


def _fk_camera_joints_22(
    R_root_cam: np.ndarray,
    R_body: np.ndarray,
    transl_cam: np.ndarray,
    j_rest: np.ndarray,
    parents: np.ndarray,
) -> np.ndarray:
    """Exact camera-space 22-joint FK matching `soccer_yolo`'s native `rotvec + transl_cam`."""
    G = np.zeros((22, 4, 4), dtype=np.float64)
    G[0] = np.eye(4)
    G[0, :3, :3] = R_root_cam
    G[0, :3, 3] = transl_cam
    for j in range(1, 22):
        p = int(parents[j])
        rel = np.eye(4)
        rel[:3, :3] = R_body[j - 1]
        rel[:3, 3] = j_rest[j] - j_rest[p]
        G[j] = G[p] @ rel
    return G[:, :3, 3].copy()


_ACTION_ZH = {
    "stand": "站立", "walk": "步行", "jog": "慢跑", "run": "跑动", "sprint": "冲刺",
    "linesman_flag": "边裁持旗", "referee_run": "裁判跑动", "header": "头球",
    "volley_left": "左脚凌空垫传", "volley_right": "右脚凌空垫传",
    "kick_left": "左脚传射", "kick_right": "右脚传射",
    "pass_left": "左脚传球", "pass_right": "右脚传球",
    "gk_ready": "门将戒备站位", "gk_rush": "门将出击", "gk_catch": "门将接球",
    "gk_dive_left": "门将向左扑救", "gk_dive_right": "门将向右扑救",
}
_KICK_SIDE = {f"{act}_{side}": i for act in ("kick", "pass", "volley")
              for i, side in enumerate(("left", "right"))}


def _apply_leg_delta(root, body, xy, z, rig, side, delta):
    """Rotate only the designated hip, knee and ankle. Keep the original support height."""
    leg = [side, 3 + side, 6 + side]  # Body matrices start at SMPL-X joint 1.
    # Neighboring frames can have straighter knees than the contact frame.
    angle = Rotation.from_matrix(body[3 + side]).as_rotvec()[0]
    bend = np.clip(delta[3], min(0., -0.03 - angle), max(0., 2.45 - angle))
    rotations = Rotation.from_rotvec([delta[:3], [bend, 0., 0.], [delta[4], 0., 0.]]).as_matrix()
    candidate = body.copy()
    candidate[leg] = body[leg] @ rotations
    joints, _ = _fk_joints_world(root, candidate, xy, *rig, z_pelvis_override=z)
    return candidate, joints


def _safe_foot_height(joints, previous, sole):
    contact = [7, 8, 10, 11]
    old_min = float(previous[contact, 2].min())
    new_min = float(joints[contact, 2].min())
    return min(sole - 0.008, old_min) - 1e-8 <= new_min <= max(sole + 0.03, old_min + 0.03)


def _contact_delta(
    root, body, xy, z, rig, ball, side, trust, report,
) -> Optional[np.ndarray]:
    """Fit a small local rotation residual at contact. Never move the pelvis or plant leg."""
    if ball is None or not 0.05 <= ball[2] <= 1.75:
        report["skip_reason"] = "no_valid_ball"
        return None
    rest, _, sole = rig
    joints, transforms = _fk_joints_world(root, body, xy, *rig, z_pelvis_override=z)
    hip, knee, ankle, toe = (j + side for j in (1, 4, 7, 10))
    chain = np.diff(rest[[hip, knee, ankle, toe]], axis=0)
    # Leave room for the radius of the ball and the toe box of the boot.
    contact = 0.14
    dist = float(np.linalg.norm(joints[toe] - ball))
    report["toe_ball_before_m"] = round(dist, 4)
    reach = np.linalg.norm(chain, axis=1).sum() + contact
    if dist <= contact + 0.01:
        report["skip_reason"] = "already_in_contact"
        return None
    # A resting boot can be far from a reachable volley. Use the hip and the
    # player's leg length for reach, then verify the bounded rotation with FK.
    if not math.isfinite(dist) or np.linalg.norm(joints[hip] - ball) > reach + 0.10:
        report["skip_reason"] = "unreachable_ball"
        return None
    # Aim at the near surface rather than the center. X is the knee flexion axis.
    target = ball + (joints[toe] - ball) * (contact / dist)
    target = joints[toe] + (target - joints[toe]) * (1.0 - trust)
    knee_angle = Rotation.from_matrix(body[knee - 1]).as_rotvec()[0]
    limits = np.radians([36., 10., 16., 24., 12.])
    lower, upper = -limits, limits.copy()
    lower[3] = max(lower[3], min(-1e-6, -0.03 - knee_angle))
    upper[3] = min(upper[3], max(1e-6, 2.45 - knee_angle))

    def residual(d):
        h = transforms[hip, :3, :3] @ Rotation.from_rotvec(d[:3]).as_matrix()
        k = h @ body[knee - 1] @ Rotation.from_rotvec([d[3], 0, 0]).as_matrix()
        a = k @ body[ankle - 1] @ Rotation.from_rotvec([d[4], 0, 0]).as_matrix()
        foot = joints[hip] + h @ chain[0] + k @ chain[1]
        tip = foot + a @ chain[2]
        return np.r_[tip - target, 0.028 * d / limits, 5.0 * min(0., min(foot[2], tip[2]) - sole)]

    sol = least_squares(residual, np.zeros(5), bounds=(lower, upper), max_nfev=30)
    if not np.isfinite(sol.x).all() or sol.cost >= 0.5 * np.sum(residual(np.zeros(5)) ** 2):
        report["skip_reason"] = "no_improvement"
        return None
    # Verify the actual FK before applying the residual to any surrounding frame.
    for scale in (1., 0.5, 0.25, 0.125):
        delta = sol.x * scale
        _, trial = _apply_leg_delta(root, body, xy, z, rig, side, delta)
        after = float(np.linalg.norm(trial[toe] - ball))
        if _safe_foot_height(trial, joints, sole) and 0.11 <= after < dist - 0.002:
            return delta
    report["skip_reason"] = "no_safe_improvement"
    return None


def _adjust_upper_body(root, body, ov, strength, xy, vel, ball):
    """Bound upper-body residuals. Turning the spine keeps both hip anchors fixed."""

    def nudge(joint, goal, limit):
        cur = body[joint - 1]
        delta = Rotation.from_matrix(cur.T @ goal).as_rotvec()
        scale = strength * min(1., math.radians(limit) / max(1e-8, np.linalg.norm(delta)))
        cur[:] = cur @ Rotation.from_rotvec(scale * delta).as_matrix()

    upper = str(ov.get("upper_body") or "natural")
    if upper in ("upright", "upright_arm_left", "upright_arm_right"):
        for spine in (3, 6, 9):
            nudge(spine, np.eye(3), 6.)
    facing = ov.get("facing")
    if facing is not None and facing != "mesh" and root[2, 1] >= 0.65 and not (facing == "ball" and ball is None):
        torso = root @ body[2] @ body[5] @ body[8]
        yaw = math.atan2(torso[1, 2], torso[0, 2])
        target = _resolve_facing_yaw(str(facing), yaw, vel, xy, None if ball is None else ball[:2], 1. - strength)
        if math.isfinite(target):
            diff = math.remainder(target - yaw, math.tau)
            turn = strength * np.clip(diff, -math.radians(12), math.radians(12))
            body[2] = root.T @ Rotation.from_euler("z", turn).as_matrix() @ root @ body[2]
    for side, name in enumerate(("left", "right")):
        raised = upper in (f"arm_raised_{name}", f"upright_arm_{name}")
        if raised or upper == "arms_out":
            arm = "L" if side == 0 else "R"
            nudge(16 + side, _arm_rot(arm, 0.2 if raised else 0.5, 0.45 if raised else 0.1), 36.)
            nudge(18 + side, _elbow_rot(arm, 0.85 if raised else 0.40), 24.)


def _apply_pose_events(
    override, frame_ids, span, fps, roots, bodies, xy, z, vel, relative, rig, ball_xyz_all, frame_actions,
):
    """Use absolute source-frame IDs. Pick one event per frame, never sum overlapping corrections."""
    fids = np.asarray(frame_ids, dtype=int)[span]
    events = override if isinstance(override, list) else [override]
    reports, selected = [], {}
    balls = None if ball_xyz_all is None else np.asarray(ball_xyz_all, dtype=float)

    def ball_at(i):
        if balls is not None and balls.shape == (len(frame_ids), 3):
            point = balls[span[i]]
            if np.isfinite(point).all():
                return point
        return None

    for ov in events:
        if not isinstance(ov, dict) or not any(k in ov for k in ("action", "upper_body", "facing")):
            continue
        action = str(ov.get("action") or "auto").strip().lower()
        side = _KICK_SIDE.get(action)
        try:
            peak = int(ov["event_frame"]) if ov.get("event_frame") is not None else None
            start = int(ov["start"]) if ov.get("start") is not None else int(fids[0])
            end = int(ov["end"]) if ov.get("end") is not None else int(fids[-1])
            trust = float(ov.get("mesh_trust", 0.45))
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(trust) or start > end:
            continue
        trust = float(np.clip(trust, 0., 1.))
        radius = max(1, round(fps * (0.20 if side is not None else 0.32)))
        if peak is not None:
            if not start <= peak <= end or peak not in fids:
                continue
            start, end = max(start, peak - radius), min(end, peak + radius)
        indices = np.flatnonzero((fids >= start) & (fids <= end))
        if not len(indices):
            continue
        report = dict(action=action, event_frame=peak, start=int(fids[indices[0]]),
                      end=int(fids[indices[-1]]), n_adjusted_frames=0)
        reports.append(report)
        # Keep legacy unscoped actions in the actor summary only. Never infer
        # a contact time from proximity or label the whole track as kicking.
        if peak is None and ov.get("start") is None and ov.get("end") is None:
            report["skip_reason"] = "no_event_time"
            continue
        if peak is None and side is not None:
            report["skip_reason"] = "no_event_time"
        elif trust == 1.:
            report["skip_reason"] = "full_mesh_trust"
        delta = None
        if side is not None and "skip_reason" not in report:
            i = int(np.searchsorted(fids, peak))
            delta = _contact_delta(roots[i], bodies[i], xy[i], z[i], rig, ball_at(i), side, trust, report)

        for i in indices:
            fid = int(fids[i])
            if peak is not None:
                extent = peak - start if fid < peak else end - peak
                t = abs(fid - peak) / (extent + 1)
            else:
                fade = min(radius, max(1, (end - start + 2) // 2))
                t = max(0., 1. - min(fid - start + 1, end - fid + 1) / fade)
            alpha = 0.5 + 0.5 * math.cos(math.pi * t)
            priority = (peak is not None, alpha, delta is not None, -(end - start))
            if i not in selected or priority > selected[i][0]:
                selected[i] = (priority, report, ov, side, trust, delta)

    for i, ((_, alpha, _, _), report, ov, side, trust, delta) in selected.items():
        fid = int(fids[i])
        label = _ACTION_ZH.get(report["action"])
        if frame_actions is not None and label:
            frame_actions[fid] = label
        if "skip_reason" in report:
            continue
        if delta is None and ov.get("facing") in (None, "mesh") and ov.get("upper_body") in (None, "natural"):
            continue
        root, body = roots[i], bodies[i].copy()
        if delta is not None:
            # Apply the same local residual around the contact. Do not chase the ball
            # after the kick or change the supporting leg, joint lengths or root path.
            old = relative[i] + np.r_[xy[i], z[i]]
            for scale in (1., 0.5, 0.25, 0.125):
                body, joints = _apply_leg_delta(root, bodies[i], xy[i], z[i], rig, side, alpha * scale * delta)
                if not _safe_foot_height(joints, old, rig[2]):
                    continue
                if fid == report["event_frame"]:
                    dist = float(np.linalg.norm(joints[10 + side] - ball_at(i)))
                    report["toe_ball_after_m"] = round(dist, 4)
                break
            else:
                continue
        _adjust_upper_body(root, body, ov, alpha * (1. - trust), xy[i], vel[i], ball_at(i))
        if np.allclose(body, bodies[i]):
            continue
        bodies[i] = body
        joints, _ = _fk_joints_world(root, body, xy[i], *rig, z_pelvis_override=z[i])
        relative[i] = joints - joints[0]
        report["n_adjusted_frames"] += 1
    return reports


def fuse_actor_pose_sequence(
    *,
    tr: Dict[str, Any],
    frame_ids: List[int],
    cams: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    fps: float,
    ball_xyz_all: Optional[np.ndarray] = None,
    override: Optional[Dict[str, Any] | List[Dict[str, Any]]] = None,
    k1s: Optional[Sequence[float]] = None,
    frame_actions: Optional[Dict[int, str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, str, Dict[str, Any]]:
    """Reconstruct grounded `soccer_yolo` motion with optional time-scoped pose events.

    An override is one dict or a list. start/end are inclusive source frame IDs.
    event_frame anchors a local correction, required for boot/ball interaction.
    Pass an empty frame_actions dict to collect per-frame labels by source frame ID.

    ZERO YOLO11-Pose and ZERO procedural running-template overwrites:
      1. Authentic world orientation `R_w = R_cam^T @ R_c` & full 21 body rotations `rotvec[1..21]`.
      2. Vectorized per-joint SO(3) outlier despiking (catches 1/2/3-frame & endpoint single-frame HMR
         glitches per joint without discarding healthy joints on the same frame).
      3. FPS-invariant intrinsic SO(3) geodesic Gaussian/binomial smoothing (`sigma_rot = 35 ms`: 6 passes
         at 50 fps, 2 passes at 25 fps) — preserves real athletic poses (`<1 cm` median diff vs raw mesh)
         while cutting high-frequency pose jitter by ~9x.
      4. Pelvis-ray image-aligned grounding: casts the refined camera ray through `soccer_yolo`'s native
         `transl_cam` pelvis projection `(u_pelvis, v_pelvis)` onto the smooth grounded pelvis plane
         `Z = Z_pelvis(t)` (with XY outlier rejection + `sigma_xy = 60 ms` & `sigma_z = 40 ms` smoothing,
         feet never sinking below Z=0) — aligns grounded 3D mesh tightly to the original broadcast image
         (`~1.7 px` vs native camera-space mesh instead of `4.6 px` with bbox-bottom ray!).
    """
    span = tr["span"]
    M = len(span)
    xy_bbox_span = tr["xy_span"].copy()
    vel = tr["vel"]
    speed = tr["speed"]
    f_keys = sorted(tr["obs"].keys())
    rv_keys_raw = [k for k in f_keys if tr["obs"][k]["rotvec"] is not None]
    j_rest, parents, sole_drop = load_canonical_smplx_rig()

    fps_eff = max(float(fps), 1.0)
    # FPS-normalized thresholds: at 50 fps -> root 18 deg, body 26 deg; at 25 fps -> root 28 deg, body 38 deg
    fps_scale = float(np.clip(50.0 / fps_eff, 0.85, 1.65))
    root_thresh = 18.0 * fps_scale
    body_thresh = 26.0 * fps_scale
    # FPS-invariant geodesic smoothing passes: sigma_rot = 0.035 s -> n = 2 * (sigma * fps)^2 (6 at 50fps, 2 at 25fps)
    n_sm_passes = max(2, min(10, int(round(2.0 * ((0.035 * fps_eff) ** 2)))))
    sigma_xy = max(0.8, 0.060 * fps_eff)
    sigma_z = max(0.8, 0.040 * fps_eff)

    has_mesh = len(rv_keys_raw) >= 1
    R_root_out = np.zeros((M, 3, 3), dtype=np.float64)
    R_body_out = np.repeat(np.eye(3, dtype=np.float64)[None, None], M, axis=0).repeat(21, axis=1)
    n_root_despiked = 0
    n_body_despiked = 0
    raw_R_root_arr: Optional[np.ndarray] = None
    raw_R_body_arr: Optional[np.ndarray] = None
    raw_R_cam0_arr: Optional[np.ndarray] = None

    if len(rv_keys_raw) >= 2:
        rvs_all = np.stack([tr["obs"][k]["rotvec"] for k in rv_keys_raw], axis=0)  # (K, 22, 3)
        R_cam_all = Rotation.from_rotvec(rvs_all.reshape(-1, 3)).as_matrix().reshape(len(rv_keys_raw), 22, 3, 3)
        raw_R_cam0_arr = R_cam_all[:, 0]
        raw_R_root_arr = np.stack([cams[k][1].T @ R_cam_all[i, 0] for i, k in enumerate(rv_keys_raw)], axis=0)
        raw_R_body_arr = R_cam_all[:, 1:]

        # Per-joint despiking + SLERP bridging + intrinsic SO(3) geodesic smoothing
        k0_c, R0_c, n_root_despiked = _despike_rot_seq_so3(rv_keys_raw, raw_R_root_arr, root_thresh, up_z_min=0.50)
        t_eval0 = np.clip(span, k0_c[0], k0_c[-1])
        R_root_out = Slerp(k0_c, Rotation.from_matrix(R0_c))(t_eval0).as_matrix()
        R_root_out = _geodesic_smooth_rot_seq(R_root_out, n_passes=n_sm_passes)

        for j in range(21):
            kj_c, Rj_c, nd_j = _despike_rot_seq_so3(rv_keys_raw, raw_R_body_arr[:, j], body_thresh, up_z_min=None)
            n_body_despiked += nd_j
            t_eval_j = np.clip(span, kj_c[0], kj_c[-1])
            Rj_seq = Slerp(kj_c, Rotation.from_matrix(Rj_c))(t_eval_j).as_matrix()
            R_body_out[:, j] = _geodesic_smooth_rot_seq(Rj_seq, n_passes=n_sm_passes)
    elif len(rv_keys_raw) == 1:
        k0 = rv_keys_raw[0]
        rv0 = tr["obs"][k0]["rotvec"]
        R_c0 = Rotation.from_rotvec(rv0[0]).as_matrix()
        R_root_out[:] = cams[k0][1].T @ R_c0
        R_body_out[:] = np.stack([Rotation.from_rotvec(rv0[j]).as_matrix() for j in range(1, 22)], axis=0)[None]
    else:
        # Pure fallback ONLY when soccer_yolo produced zero mesh_3d predictions for this actor
        dt = 1.0 / fps_eff
        phase = (tr["actorIdx"] * 1.37) % (2.0 * math.pi)
        for mi in range(M):
            ym = math.atan2(vel[mi, 1], vel[mi, 0]) if speed[mi] > 0.3 else 0.0
            Rb_b, lb, rb = _biomechanical_frame_pose(action="auto", speed_mps=float(speed[mi]), gait_phase=phase)
            R_root_out[mi] = _build_standing_root(ym, lb, rb)
            R_body_out[mi] = Rb_b
            phase += 2.0 * math.pi * (0.95 + 0.24 * float(speed[mi])) * dt

    # Compute smooth grounded pelvis height Z_pelvis(t) and pelvis-ray image-aligned (X, Y)
    jw_rel_sm = np.zeros((M, 22, 3), dtype=np.float64)
    z_pelvis_raw = np.zeros(M, dtype=np.float64)
    for mi in range(M):
        jw_tmp, _ = _fk_joints_world(R_root_out[mi], R_body_out[mi], np.zeros(2), j_rest, parents, sole_drop)
        jw_rel_sm[mi] = jw_tmp - jw_tmp[0:1]
        z_pelvis_raw[mi] = jw_tmp[0, 2]

    if M >= 5:
        z_sm = gaussian_filter1d(z_pelvis_raw, sigma=sigma_z, mode="nearest")
        # Never allow feet to sink below the pitch (>8 mm tolerance) while removing foot-switch bobbing
        z_pelvis_out = np.maximum(z_sm, z_pelvis_raw - 0.008)
    else:
        z_pelvis_out = z_pelvis_raw.copy()

    # Pelvis-ray grounding directly aligned to soccer_yolo's native image pelvis (u_pelvis, v_pelvis)
    xy_obs_k: List[int] = []
    xy_obs_v: List[np.ndarray] = []
    for mi, fi in enumerate(span):
        if fi not in tr["obs"]:
            continue
        obs = tr["obs"][fi]
        puv = obs.get("pelvis_uv")
        if puv is not None:
            k1_fi = float(k1s[fi]) if k1s is not None else 0.0
            xy_p = _ray_at_z(float(puv[0]), float(puv[1]), float(z_pelvis_out[mi]), *cams[fi], k1=k1_fi)
            if abs(xy_p[0]) <= 58.0 and abs(xy_p[1]) <= 40.0:
                xy_obs_k.append(int(fi))
                xy_obs_v.append(xy_p)
                continue
        xy_obs_k.append(int(fi))
        xy_obs_v.append(np.asarray(obs["xy"], dtype=np.float64))

    if len(xy_obs_k) >= 2:
        xy_arr = np.asarray(xy_obs_v, dtype=np.float64)
        # Reject single-frame crossing/occlusion position jumps (>0.50 m from neighbor midpoint)
        good_xy = np.ones(len(xy_obs_k), dtype=bool)
        for idx in range(1, len(xy_obs_k) - 1):
            mid = 0.5 * (xy_arr[idx - 1] + xy_arr[idx + 1])
            if (
                float(np.linalg.norm(xy_arr[idx] - mid)) > 0.50
                and float(np.linalg.norm(xy_arr[idx + 1] - xy_arr[idx - 1])) < 0.85
            ):
                good_xy[idx] = False
        if int(good_xy.sum()) >= 2:
            xy_obs_k = [xy_obs_k[i] for i in range(len(xy_obs_k)) if good_xy[i]]
            xy_arr = xy_arr[good_xy]
        xy_out = np.column_stack(
            [np.interp(span, xy_obs_k, xy_arr[:, 0]), np.interp(span, xy_obs_k, xy_arr[:, 1])]
        )
        if M >= 5:
            # Break temporal XY smoothing at any broadcast camera step-jump (>2.5 deg) so players
            # are never smeared off their image silhouettes across dropped video frames.
            cut_starts = [0]
            for mi in range(1, M):
                fi_p, fi_c = int(span[mi - 1]), int(span[mi])
                ang_cam = float(np.degrees(np.linalg.norm(Rotation.from_matrix(cams[fi_p][1].T @ cams[fi_c][1]).as_rotvec())))
                if ang_cam > 2.5:
                    cut_starts.append(mi)
            cut_starts.append(M)
            for s_i, e_i in zip(cut_starts[:-1], cut_starts[1:]):
                if e_i - s_i >= 5:
                    xy_out[s_i:e_i, 0] = gaussian_filter1d(xy_out[s_i:e_i, 0], sigma=sigma_xy, mode="nearest")
                    xy_out[s_i:e_i, 1] = gaussian_filter1d(xy_out[s_i:e_i, 1], sigma=sigma_xy, mode="nearest")
    else:
        xy_out = xy_bbox_span

    events = _apply_pose_events(
        override, frame_ids, span, fps_eff, R_root_out, R_body_out, xy_out, z_pelvis_out, vel,
        jw_rel_sm, (j_rest, parents, sole_drop), ball_xyz_all, frame_actions,
    ) if override else []

    # Compute fidelity and smoothness after any event corrections.
    mesh_stats: Dict[str, Any] = {
        "mode": "pure_mesh_so3_smooth" if has_mesh else "fallback_bio",
        "n_root_despiked": int(n_root_despiked),
        "n_body_despiked": int(n_body_despiked),
        "n_smooth_passes": int(n_sm_passes),
    }
    if events:
        mesh_stats["pose_events"] = events
        if any(e["n_adjusted_frames"] for e in events):
            mesh_stats["mode"] = "mesh_so3_with_events" if has_mesh else "fallback_bio_with_events"
    if raw_R_root_arr is not None and raw_R_body_arr is not None and raw_R_cam0_arr is not None:
        dp_l, rdeg_l, ldeg_l, p2d_l = [], [], [], []
        pts_r_seq, pts_f_seq, pts_fw_seq, ks_seq = [], [], [], []
        for idx_k, k in enumerate(rv_keys_raw):
            mi = k - tr["f0"]
            jw_r, _ = _fk_joints_world(raw_R_root_arr[idx_k], raw_R_body_arr[idx_k], np.zeros(2), j_rest, parents, sole_drop)
            jr_rel = jw_r - jw_r[0:1]
            jf_rel = jw_rel_sm[mi]
            jw_f = jf_rel + np.array([xy_out[mi, 0], xy_out[mi, 1], z_pelvis_out[mi]])[None, :]
            dp_l.append(float(np.linalg.norm(jf_rel - jr_rel, axis=1).mean() * 100.0))
            rdeg_l.append(float(np.degrees(np.linalg.norm(Rotation.from_matrix(raw_R_root_arr[idx_k].T @ R_root_out[mi]).as_rotvec()))))
            la = [
                float(np.degrees(np.linalg.norm(Rotation.from_matrix(raw_R_body_arr[idx_k, j].T @ R_body_out[mi, j]).as_rotvec())))
                for j in (3, 4, 6, 7, 15, 16, 17, 18)
            ]
            ldeg_l.append(max(la))
            obs_k = tr["obs"][k]
            if obs_k.get("transl_cam") is not None and obs_k.get("K_mesh") is not None:
                jc = _fk_camera_joints_22(raw_R_cam0_arr[idx_k], raw_R_body_arr[idx_k], obs_k["transl_cam"], j_rest, parents)
                Km = obs_k["K_mesh"]
                uv_nat = (jc @ Km.T)[:, :2] / np.maximum(jc[:, 2:3], 0.5)
                uv_f = _proj_pts(jw_f, *cams[k], k1=float(k1s[k]) if k1s is not None else 0.0)
                p2d_l.append(float(np.linalg.norm(uv_f - uv_nat, axis=1).mean()))
            pts_r_seq.append(jr_rel)
            pts_f_seq.append(jf_rel)
            pts_fw_seq.append(jw_f)
            ks_seq.append(k)
        acc_r_l, acc_f_l, wacc_f_l = [], [], []
        for idx_s in range(1, len(ks_seq) - 1):
            if ks_seq[idx_s] - ks_seq[idx_s - 1] == 1 and ks_seq[idx_s + 1] - ks_seq[idx_s] == 1:
                acc_r_l.append(float(np.linalg.norm(pts_r_seq[idx_s + 1] - 2.0 * pts_r_seq[idx_s] + pts_r_seq[idx_s - 1], axis=1).mean() * 100.0))
                acc_f_l.append(float(np.linalg.norm(pts_f_seq[idx_s + 1] - 2.0 * pts_f_seq[idx_s] + pts_f_seq[idx_s - 1], axis=1).mean() * 100.0))
                wacc_f_l.append(float(np.linalg.norm(pts_fw_seq[idx_s + 1] - 2.0 * pts_fw_seq[idx_s] + pts_fw_seq[idx_s - 1], axis=1).mean() * 100.0))
        mesh_stats.update(
            {
                "med_joint_diff_cm": round(float(np.median(dp_l)), 2) if dp_l else None,
                "p95_joint_diff_cm": round(float(np.percentile(dp_l, 95)), 2) if dp_l else None,
                "max_joint_diff_cm": round(float(np.max(dp_l)), 2) if dp_l else None,
                "worst_div_fi": int(ks_seq[int(np.argmax(dp_l))]) if dp_l else None,
                "med_root_deg": round(float(np.median(rdeg_l)), 2) if rdeg_l else None,
                "med_limb_deg": round(float(np.median(ldeg_l)), 2) if ldeg_l else None,
                "raw_jitter_cm_f2": round(float(np.median(acc_r_l)), 2) if acc_r_l else None,
                "smooth_jitter_cm_f2": round(float(np.median(acc_f_l)), 2) if acc_f_l else None,
                "world_jitter_cm_f2": round(float(np.median(wacc_f_l)), 2) if wacc_f_l else None,
                "reproj_vs_native_px": round(float(np.median(p2d_l)), 2) if p2d_l else None,
            }
        )

    pose_src = "mesh_3d_so3_smooth" if has_mesh else "fallback_bio"
    labels = [_ACTION_ZH[e["action"]] for e in events if e["action"] in _ACTION_ZH]
    action_zh = "、".join(dict.fromkeys(labels)) or ("原始3D Mesh去噪平滑" if has_mesh else "缺少 Mesh 时的兜底姿态")
    return R_root_out, R_body_out, xy_out, z_pelvis_out, pose_src, action_zh, mesh_stats


def build_pose_mesh_qa_sheet(
    *,
    out_path: Path,
    raw_dir: Path,
    recs: List[Dict[str, Any]],
    cams: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    actor_results: List[Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, Dict[str, Any]]],
    max_actors: int = 6,
) -> None:
    """Render 3-column QA collage (`qa_pose_mesh.jpg`): [1. Original Image | 2. Raw soccer_yolo 3D Mesh | 3. Despiked & Grounded 3D Mesh]."""
    j_rest, parents, sole_drop = load_canonical_smplx_rig()
    frame_ids = [int(r["frame_id"]) for r in recs]

    # Prioritize large Raw-vs-Smoothed divergences (>12 cm) and key near-ball actors so QA catches pose drift
    ranked = sorted(
        actor_results,
        key=lambda item: (
            -int(float(item[6].get("max_joint_diff_cm") or 0.0) > 12.0),
            -int((item[0]["audit"].get("min_ball_px") or 999.0) < 90.0),
            -float(item[6].get("max_joint_diff_cm") or 0.0),
            -float((item[6].get("raw_jitter_cm_f2") or 0.0) - (item[6].get("smooth_jitter_cm_f2") or 0.0)),
        ),
    )
    chosen = ranked[:max_actors]
    if not chosen:
        return

    panel_w, body_h = 220, 210
    tile_w, tile_h = panel_w * 3 + 8, body_h + 32
    tiles: List[np.ndarray] = []

    def _draw_smplx_skel(canvas: np.ndarray, jw: np.ndarray, cam_f: Tuple[np.ndarray, np.ndarray, np.ndarray], cx0: int, cy0: int) -> None:
        uv_j = _proj_pts(jw, *cam_f) - np.array([[cx0, cy0]])
        for a, b in SMPLX_22_EDGES:
            col = (255, 220, 40) if (a, b) in LEFT_EDGES else ((40, 165, 255) if (a, b) in RIGHT_EDGES else (245, 245, 245))
            cv2.line(canvas, (int(round(uv_j[a, 0])), int(round(uv_j[a, 1]))), (int(round(uv_j[b, 0])), int(round(uv_j[b, 1]))), col, 2, cv2.LINE_AA)
        for kj in range(22):
            cv2.circle(canvas, (int(round(uv_j[kj, 0])), int(round(uv_j[kj, 1]))), 2, (0, 255, 255), -1, cv2.LINE_AA)

    for tr, R_root_f, R_body_f, xy_f, zp_f, pose_src, m_st in chosen:
        aud = tr["audit"]
        w_div = m_st.get("worst_div_fi")
        if w_div is not None and float(m_st.get("max_joint_diff_cm") or 0.0) > 12.0 and int(w_div) in tr["obs"]:
            fi = int(w_div)
        else:
            fi = aud["near_ball_idx"] if (aud.get("min_ball_px") is not None and aud["min_ball_px"] < 90.0) else aud["worst_idx"]
        if fi not in tr["obs"]:
            fi = sorted(tr["obs"].keys())[len(tr["obs"]) // 2]
        obs = tr["obs"][fi]
        r = recs[fi]
        im = cv2.imread(str(raw_dir / r["image"]), cv2.IMREAD_COLOR)
        if im is None:
            continue
        H_im, W_im = im.shape[:2]
        x1, y1, x2, y2 = obs["box"]
        bw, bh = max(20.0, x2 - x1), max(36.0, y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(bh * 1.65, bw * 2.1, 130.0)
        cw = int(round(side * (panel_w / float(body_h))))
        ch = int(round(side))
        cx0 = max(0, min(W_im - cw, int(round(cx - cw / 2.0))))
        cy0 = max(0, min(H_im - ch, int(round(cy - ch / 2.0))))
        cw, ch = min(cw, W_im - cx0), min(ch, H_im - cy0)

        p1_im = im[cy0 : cy0 + ch, cx0 : cx0 + cw].copy()
        p2_im = p1_im.copy()
        p3_im = p1_im.copy()

        # Col 1: Clean original broadcast crop with 2D detection box
        cv2.rectangle(p1_im, (int(round(x1 - cx0)), int(round(y1 - cy0))), (int(round(x2 - cx0)), int(round(y2 - cy0))), (100, 255, 160), 1, cv2.LINE_AA)

        # Col 2: Raw authentic soccer_yolo 3D Mesh (native camera-space projection when available)
        mi = max(0, min(len(tr["span"]) - 1, fi - tr["f0"]))
        rv = obs.get("rotvec")
        if rv is not None:
            if obs.get("transl_cam") is not None and obs.get("K_mesh") is not None:
                R_c0 = Rotation.from_rotvec(rv[0]).as_matrix()
                R_b0 = np.stack([Rotation.from_rotvec(rv[j]).as_matrix() for j in range(1, 22)], axis=0)
                jc = _fk_camera_joints_22(R_c0, R_b0, obs["transl_cam"], j_rest, parents)
                Km = obs["K_mesh"]
                uv_nat = (jc @ Km.T)[:, :2] / np.maximum(jc[:, 2:3], 0.5) - np.array([[cx0, cy0]])
                for a, b in SMPLX_22_EDGES:
                    col = (255, 220, 40) if (a, b) in LEFT_EDGES else ((40, 165, 255) if (a, b) in RIGHT_EDGES else (245, 245, 245))
                    cv2.line(p2_im, (int(round(uv_nat[a, 0])), int(round(uv_nat[a, 1]))), (int(round(uv_nat[b, 0])), int(round(uv_nat[b, 1]))), col, 2, cv2.LINE_AA)
                for kj in range(22):
                    cv2.circle(p2_im, (int(round(uv_nat[kj, 0])), int(round(uv_nat[kj, 1]))), 2, (0, 255, 255), -1, cv2.LINE_AA)
            else:
                _, _, jw_raw = _audit_single_frame_mesh(
                    rv, cams[fi], xy_f[mi], tr["vel"][mi], obs["box"], j_rest, parents, sole_drop
                )
                _draw_smplx_skel(p2_im, jw_raw, cams[fi], cx0, cy0)

        # Col 3: Final Despiked + SO(3)-Smoothed + Pelvis-Ray Grounded SMPL-X
        jw_sm, _ = _fk_joints_world(R_root_f[mi], R_body_f[mi], xy_f[mi], j_rest, parents, sole_drop, z_pelvis_override=float(zp_f[mi]))
        _draw_smplx_skel(p3_im, jw_sm, cams[fi], cx0, cy0)

        c1 = cv2.resize(p1_im, (panel_w, body_h), interpolation=cv2.INTER_CUBIC)
        c2 = cv2.resize(p2_im, (panel_w, body_h), interpolation=cv2.INTER_CUBIC)
        c3 = cv2.resize(p3_im, (panel_w, body_h), interpolation=cv2.INTER_CUBIC)
        cv2.putText(c1, "1. ORIGINAL IMAGE", (5, body_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(c2, "2. RAW 3D MESH", (5, body_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 180, 255), 1, cv2.LINE_AA)
        cv2.putText(c3, "3. SMOOTH GROUNDED", (5, body_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (110, 255, 140), 1, cv2.LINE_AA)

        tile = np.full((tile_h, tile_w, 3), 22, dtype=np.uint8)
        tile[30 : 30 + body_h, 2 : 2 + panel_w] = c1
        tile[30 : 30 + body_h, 4 + panel_w : 4 + 2 * panel_w] = c2
        tile[30 : 30 + body_h, 6 + 2 * panel_w : 6 + 3 * panel_w] = c3
        dp = m_st.get("med_joint_diff_cm")
        jr, js = m_st.get("raw_jitter_cm_f2"), m_st.get("smooth_jitter_cm_f2")
        p2 = m_st.get("reproj_vs_native_px")
        stat_tag = f" | d3D={dp}cm jit:{jr}->{js} 2d={p2}px" if dp is not None else ""
        hdr = f"{tr['id']} [{pose_src}] f={frame_ids[fi]}{stat_tag}"
        cv2.putText(tile, hdr, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (235, 245, 255), 1, cv2.LINE_AA)
        tiles.append(tile)

    while len(tiles) % 2 != 0:
        tiles.append(np.full((tile_h, tile_w, 3), 18, dtype=np.uint8))
    rows = [np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


# Backward-compatible alias
build_pose_ik_qa_sheet = build_pose_mesh_qa_sheet
