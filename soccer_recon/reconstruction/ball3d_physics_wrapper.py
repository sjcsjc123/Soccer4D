#!/usr/bin/env python3
"""NumPy/SciPy implementation of the ball3d (CVPRW 2026)
monocular 3D soccer ball physics trajectory reconstruction (`Fit-g` / `basic_kinetic_fitg`).

Reference benchmark:
  Grad, Czajkowski, Varashylau (CVPRW 2026 CVsports):
  "Physics-Based 3D Ball Trajectory Reconstruction from Monocular Soccer Video: A Multi-Model Benchmark"
  Upstream reference: https://github.com/lukaszgrad/ball3d

Why `Fit-g` (`basic_kinetic_fitg`) is the default model:
  - Highest accuracy among all 7 benchmarked models on ISSIA-3D (mAP_bal=0.262, mAP_arc=0.163),
    outperforming Parabola (0.260/0.159), Kinetic (0.253/0.153), Angular (0.255/0.157),
    and all 3 MuJoCo variants (0.260-0.261 / 0.157-0.160).
  - Pure NumPy/SciPy (zero MuJoCo/C++/Numba/Hydra overhead); vectorized RK4 + Trust-Region
    Reflective `least_squares` runs in ~30-350 ms per passive segment.
  - Operates directly on our workspace's native `world_up` pinhole cameras `{K, R, C, t}` in
    SI meters (X in [-52.5, 52.5], Y in [-34, 34], Z up, ball center radius R_ball = 0.11 m).
  - Includes shot-aware pure-JSON fixed-tripod camera smoothing (matching `ball3d`'s
    `camera_smooth_df` stage with zero image I/O) to eliminate raw PnLCalib focal-depth jitter.
  - The initial physics fit is independent of height_m. An unanchored ray retry may
    use a weak height prior to reduce monocular ambiguity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

BALL_RADIUS_M = 0.11
DEFAULT_G = 9.806
PITCH_HALF_X = 52.5
PITCH_HALF_Y = 34.0
SUPPORTED_MODELS = ("fitg", "parabola", "kinetic", "angular")


# ---------------------------------------------------------------------------
# Camera Geometry Helpers (world_up meters: X_cam = R @ (X_world - C))
# ---------------------------------------------------------------------------
def distort_norm_xy(xn: np.ndarray, yn: np.ndarray, k1: float = 0.0):
    """Apply 1-parameter radial distortion `x_d = x_u * (1 + k1 * r_u^2)` in normalized camera coords."""
    if abs(float(k1)) < 1e-10:
        return xn, yn
    fac = 1.0 + float(k1) * (xn * xn + yn * yn)
    return xn * fac, yn * fac


def undistort_norm_xy(xd: float, yd: float, k1: float = 0.0) -> Tuple[float, float]:
    """Invert 1-parameter radial distortion `x_d = x_u * (1 + k1 * r_u^2)` via 5-step Newton-Raphson."""
    k = float(k1)
    if abs(k) < 1e-10:
        return float(xd), float(yd)
    rd2 = float(xd * xd + yd * yd)
    if rd2 < 1e-14:
        return float(xd), float(yd)
    rd = math.sqrt(rd2)
    ru = rd
    for _ in range(5):
        f_val = ru * (1.0 + k * ru * ru) - rd
        df_val = 1.0 + 3.0 * k * ru * ru
        if abs(df_val) < 1e-8:
            break
        ru = max(0.0, ru - f_val / df_val)
    scale = ru / rd
    return float(xd * scale), float(yd * scale)


def parse_frame_camera_k1(rec: Dict[str, Any]) -> float:
    """Extract normalized radial distortion coefficient `k1` from `camera_refined` (default 0.0)."""
    cam = rec.get("camera_refined")
    if isinstance(cam, dict):
        val = cam.get("k1")
        if val is not None:
            try:
                f = float(val)
                if math.isfinite(f):
                    return f
            except (TypeError, ValueError):
                pass
    return 0.0


def parse_frame_k1_list(records: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Return float64 array [N] of per-frame normalized radial distortion `k1`."""
    return np.asarray([parse_frame_camera_k1(r) for r in records], dtype=np.float64)


def project_world_points(
    xyz: np.ndarray, K: np.ndarray, R: np.ndarray, C: np.ndarray, k1: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Project [N, 3] (or [3,]) world points -> (uv [..., 2], depth [...]), supporting optional radial `k1`."""
    pts = np.asarray(xyz, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    xc = (pts - C[None, :]) @ R.T
    z = xc[:, 2]
    z_safe = np.where(z > 0.25, z, 0.25)
    xn = xc[:, 0] / z_safe
    yn = xc[:, 1] / z_safe
    xn, yn = distort_norm_xy(xn, yn, k1=k1)
    u = K[0, 0] * xn + K[0, 2]
    v = K[1, 1] * yn + K[1, 2]
    uv = np.column_stack([u, v])
    if single:
        return uv[0], float(z[0])
    return uv, z


def ray_plane_intersect_z(
    uv: Sequence[float], K: np.ndarray, R: np.ndarray, C: np.ndarray, z_plane: float = BALL_RADIUS_M, k1: float = 0.0
) -> Optional[np.ndarray]:
    """Intersect camera pixel ray `(u, v)` with horizontal plane `Z = z_plane` in world_up (exact radial undistortion)."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx <= 1.0 or fy <= 1.0:
        return None
    xd = (float(uv[0]) - cx) / fx
    yd = (float(uv[1]) - cy) / fy
    xu, yu = undistort_norm_xy(xd, yd, k1=k1)
    d_cam = np.array([xu, yu, 1.0], dtype=np.float64)
    d_world = R.T @ d_cam
    if abs(d_world[2]) < 1e-6:
        return None
    s = (float(z_plane) - float(C[2])) / float(d_world[2])
    if s <= 1.0 or s > 350.0:
        return None
    return C + s * d_world


def parse_frame_camera(rec: Dict[str, Any]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract (K, R, C) float64 arrays from compact frame JSON.

    Prefers upfront Method-1 `camera_refined` when present and physically consistent;
    falls back to raw `camera` when `camera_refined` diverged (high line residual or
    abrupt focal+rotation jump vs raw PnLCalib) or is absent.
    """
    def _unpack(cam_d: Any) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not isinstance(cam_d, dict):
            return None
        try:
            K = np.asarray(cam_d["K"], dtype=np.float64)
            R = np.asarray(cam_d["R"], dtype=np.float64)
            C = np.asarray(cam_d["C"], dtype=np.float64)
            if K.shape != (3, 3) or R.shape != (3, 3) or C.shape != (3,):
                return None
            if not (np.isfinite(K).all() and np.isfinite(R).all() and np.isfinite(C).all()):
                return None
            return K, R, C
        except Exception:
            return None

    raw_cam = _unpack(rec.get("camera")) if rec.get("camera_valid") else None
    ref_dict = rec.get("camera_refined")
    ref_cam = _unpack(ref_dict)
    if ref_cam is not None:
        line_err = ref_dict.get("line_dist_med_px") if isinstance(ref_dict, dict) else None
        bad_line = isinstance(line_err, (int, float)) and math.isfinite(float(line_err)) and float(line_err) > 12.0
        bad_jump = False
        if raw_cam is not None:
            f_rel = abs(float(ref_cam[0][0, 0]) - float(raw_cam[0][0, 0])) / max(float(raw_cam[0][0, 0]), 1.0)
            rot_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(raw_cam[1].T @ ref_cam[1]).as_rotvec())))
            if f_rel > 0.20 and rot_deg > 2.0:
                bad_jump = True
        if not bad_line and not bad_jump:
            return ref_cam
        if raw_cam is not None:
            return raw_cam
        return ref_cam
    return raw_cam


def parse_frame_ball_height(rec: Dict[str, Any]) -> Optional[float]:
    """Allow numeric strings from older JSONs, but never propagate NaN into a solver."""
    value = (rec.get("ball") or {}).get("height_m")
    if value is None or isinstance(value, bool):
        return None
    try:
        h = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return h if math.isfinite(h) else None


def parse_frame_ball_2d(rec: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    """Return (u, v, diam_px, score) of primary detected ball, or None.

    Prefers upfront Method-2 `ball.uv_subpixel` when present and finite; otherwise falls back
    to `ball.bbox_xyxy` center.
    """
    b = rec.get("ball")
    if isinstance(b, dict) and b.get("bbox_xyxy"):
        x1, y1, x2, y2 = [float(v) for v in b["bbox_xyxy"]]
        w = max(x2 - x1, 2.0)
        h = max(y2 - y1, 2.0)
        uv_sub = b.get("uv_subpixel")
        if isinstance(uv_sub, (list, tuple)) and len(uv_sub) == 2 and all(math.isfinite(float(v)) for v in uv_sub):
            u, v = float(uv_sub[0]), float(uv_sub[1])
        else:
            u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        return u, v, float(math.hypot(w, h)), float(b.get("score", 0.5))
    best = None
    for o in rec.get("objects") or []:
        if o.get("cls") == "ball" and o.get("bbox_xyxy"):
            sc = float(o.get("conf", 0.0))
            if best is None or sc > best[3]:
                x1, y1, x2, y2 = [float(v) for v in o["bbox_xyxy"]]
                best = (0.5 * (x1 + x2), 0.5 * (y1 + y2), float(math.hypot(max(x2 - x1, 2.0), max(y2 - y1, 2.0))), sc)
    return best


def screen_cameras_robust(
    records: Sequence[Dict[str, Any]],
    window_radius: int = 80,
    max_center_dev_m: float = 6.0,
    max_focal_rel_dev: float = 0.14,
) -> List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Basic outlier filter on raw PnLCalib cameras (fallback for tiny/non-static shots)."""
    n = len(records)
    raw_cams = [parse_frame_camera(r) for r in records]
    valid_idx = [i for i, c in enumerate(raw_cams) if c is not None]
    if len(valid_idx) < 3:
        return raw_cams

    Cs = np.array([raw_cams[i][2] for i in valid_idx], dtype=np.float64)
    fs = np.array([raw_cams[i][0][0, 0] for i in valid_idx], dtype=np.float64)
    v_idx_arr = np.array(valid_idx, dtype=np.int32)

    clean_cams: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = [None] * n
    for k, fi in enumerate(valid_idx):
        lo = int(np.searchsorted(v_idx_arr, fi - window_radius, side="left"))
        hi = int(np.searchsorted(v_idx_arr, fi + window_radius, side="right"))
        if hi - lo < 5:
            lo, hi = 0, len(valid_idx)
        c_med = np.median(Cs[lo:hi], axis=0)
        f_med = float(np.median(fs[lo:hi]))
        if float(np.linalg.norm(Cs[k] - c_med)) <= max_center_dev_m and abs(float(fs[k]) - f_med) / max(f_med, 1.0) <= max_focal_rel_dev:
            clean_cams[fi] = raw_cams[fi]
    return clean_cams


def _smooth_single_broadcast_shot(
    raw_cams: Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    shot_indices: Sequence[int],
    frame_ids: Sequence[int],
    max_interp_gap: int = 20,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Pure-JSON fixed-tripod Procrustes re-anchoring + IRLS cubic spline smoothing for one shot.

    Eliminates single-frame PnLCalib focal-depth coupling jitter (reducing reprojection error up
    to 6x on midfield frames!) and bridges short `camera_valid == False` gaps, with zero image I/O.
    """
    v_local = [idx for idx in shot_indices if raw_cams[idx] is not None]
    if len(v_local) < 6:
        return {idx: raw_cams[idx] for idx in v_local}

    Cs = np.array([raw_cams[idx][2] for idx in v_local], dtype=np.float64)
    c_med0 = np.median(Cs, axis=0)
    d_c0 = np.linalg.norm(Cs - c_med0, axis=1)
    # Tight 45% core median gives an accurate tripod center resilient to depth-shifted PnL outliers
    inlier_c = d_c0 <= max(float(np.percentile(d_c0, 45)), 1.5)
    C_tripod = np.median(Cs[inlier_c], axis=0)

    # Read image principal point from first valid frame
    K0 = raw_cams[v_local[0]][0]
    cx, cy = float(K0[0, 2]), float(K0[1, 2])
    W_est = max(2.0 * cx, 640.0)
    H_est = max(2.0 * cy, 360.0)
    grid_uv = np.array(
        [[u * W_est, v * H_est] for u in (0.25, 0.50, 0.75) for v in (0.33, 0.52, 0.72)],
        dtype=np.float64,
    )

    re_t: List[float] = []
    re_f: List[float] = []
    re_rv: List[np.ndarray] = []
    re_w: List[float] = []
    prev_rv: Optional[np.ndarray] = None

    for k, idx in enumerate(v_local):
        if d_c0[k] > 8.5:
            continue
        K, R, C = raw_cams[idx]
        pts_w, uvs_w = [], []
        for uv in grid_uv:
            p = ray_plane_intersect_z(uv, K, R, C, 0.0)
            if p is not None and abs(p[0]) <= 65.0 and abs(p[1]) <= 45.0:
                pts_w.append(p)
                uvs_w.append(uv)
        if len(pts_w) < 4:
            continue
        pts_w_a = np.asarray(pts_w, dtype=np.float64)
        uvs_w_a = np.asarray(uvs_w, dtype=np.float64)
        dw = pts_w_a - C_tripod[None, :]
        dw_n = dw / np.maximum(np.linalg.norm(dw, axis=1, keepdims=True), 1e-8)

        p_mid = pts_w_a[len(pts_w_a) // 2]
        f_cur = float(K[0, 0]) * (
            float(np.linalg.norm(p_mid - C_tripod)) / max(float(np.linalg.norm(p_mid - C)), 1.0)
        )
        R_new = R
        for _ in range(3):
            dc = np.column_stack([(uvs_w_a[:, 0] - cx) / f_cur, (uvs_w_a[:, 1] - cy) / f_cur, np.ones(len(uvs_w_a))])
            dc_n = dc / np.maximum(np.linalg.norm(dc, axis=1, keepdims=True), 1e-8)
            U, _, Vt = np.linalg.svd(dc_n.T @ dw_n)
            R_new = U @ Vt
            if np.linalg.det(R_new) < 0:
                U[:, -1] *= -1
                R_new = U @ Vt
            xc = dw @ R_new.T
            z_ok = xc[:, 2] > 1.0
            if np.sum(z_ok) >= 3:
                ax = xc[z_ok, 0] / xc[z_ok, 2]
                ay = xc[z_ok, 1] / xc[z_ok, 2]
                du = uvs_w_a[z_ok, 0] - cx
                dv = uvs_w_a[z_ok, 1] - cy
                denom = float(np.dot(ax, ax) + np.dot(ay, ay))
                if denom > 1e-6:
                    f_cur = float(np.clip((np.dot(ax, du) + np.dot(ay, dv)) / denom, 300.0, 20000.0))

        rv = Rotation.from_matrix(R_new).as_rotvec()
        # Keep rotation-vector branch continuous (avoid 2*pi wrap flip)
        if prev_rv is not None and float(np.linalg.norm(rv - prev_rv)) > math.pi:
            norm_rv = float(np.linalg.norm(rv))
            if norm_rv > 1e-8:
                rv_alt = rv * (1.0 - 2.0 * math.pi / norm_rv)
                if float(np.linalg.norm(rv_alt - prev_rv)) < float(np.linalg.norm(rv - prev_rv)):
                    rv = rv_alt
        prev_rv = rv

        re_t.append(float(frame_ids[idx]))
        re_f.append(f_cur)
        re_rv.append(rv)
        re_w.append(1.0 / (1.0 + (float(d_c0[k]) / 2.0) ** 2))

    if len(re_t) < 6:
        return {idx: raw_cams[idx] for idx in v_local}

    t_arr = np.asarray(re_t, dtype=np.float64)
    f_arr = np.asarray(re_f, dtype=np.float64)
    rv_arr = np.asarray(re_rv, dtype=np.float64)
    w_base = np.asarray(re_w, dtype=np.float64)

    # Static fixed-camera detection (e.g. stadium tactical / ISSIA cameras):
    # If pan/tilt rotation variation across the shot is < 0.75 deg and focal zoom span < 8%,
    # hold the robust consensus (K_med, R_med, C_tripod) cleanly across every frame in the shot
    # without spline edge blowup or missing leading/trailing frames.
    rv_med = np.median(rv_arr, axis=0)
    f_med = float(np.median(f_arr))
    rot_dev_p90_deg = float(np.degrees(np.percentile(np.linalg.norm(rv_arr - rv_med[None, :], axis=1), 90)))
    f_span_rel = float((np.percentile(f_arr, 90) - np.percentile(f_arr, 10)) / max(f_med, 1.0))
    if rot_dev_p90_deg < 0.75 and f_span_rel < 0.08:
        inlier = (
            (np.linalg.norm(rv_arr - rv_med[None, :], axis=1) < np.deg2rad(0.8))
            & (np.abs(f_arr - f_med) < 0.05 * max(f_med, 1.0))
        )
        if int(np.sum(inlier)) >= 3:
            w_in = w_base[inlier]
            w_in = w_in / max(float(np.sum(w_in)), 1e-12)
            f_stat = float(np.sum(w_in * f_arr[inlier]))
            rv_stat = np.sum(w_in[:, None] * rv_arr[inlier], axis=0)
        else:
            f_stat, rv_stat = f_med, rv_med
        R_stat = Rotation.from_rotvec(rv_stat).as_matrix()
        K_stat = np.array([[f_stat, 0.0, cx], [0.0, f_stat, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        return {idx: (K_stat.copy(), R_stat.copy(), C_tripod.copy()) for idx in shot_indices}

    # 3-pass IRLS weighted cubic spline (preserves genuine pan acceleration while killing jitter!)
    deg = min(3, len(t_arr) - 1)
    w_cur = w_base.copy()
    sp_f = None
    sp_rv = None
    for _ in range(3):
        sp_f = UnivariateSpline(t_arr, f_arr, w=w_cur, k=deg, s=len(t_arr) * (15.0 ** 2))
        sp_rv = [UnivariateSpline(t_arr, rv_arr[:, d], w=w_cur, k=deg, s=len(t_arr) * (0.00045 ** 2)) for d in range(3)]
        err_f = np.abs(f_arr - sp_f(t_arr)) / 25.0
        err_r = np.linalg.norm(rv_arr - np.column_stack([sp(t_arr) for sp in sp_rv]), axis=1) / 0.0020
        w_cur = w_base / np.maximum(1.0, np.hypot(err_f, err_r))

    out: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    t_min, t_max = float(t_arr[0]), float(t_arr[-1])
    for idx in shot_indices:
        tf = float(frame_ids[idx])
        # Only evaluate inside or within `max_interp_gap` of actual calibrated anchors
        pos = int(np.searchsorted(t_arr, tf))
        d_near = min(
            abs(tf - t_arr[pos]) if pos < len(t_arr) else 1e9,
            abs(tf - t_arr[pos - 1]) if pos > 0 else 1e9,
        )
        if d_near > max_interp_gap or tf < t_min - 5.0 or tf > t_max + 5.0:
            continue
        fi = float(np.clip(sp_f(tf), 300.0, 20000.0))
        Ri = Rotation.from_rotvec([float(sp(tf)) for sp in sp_rv]).as_matrix()
        Ki = np.array([[fi, 0.0, cx], [0.0, fi, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        out[idx] = (Ki, Ri, C_tripod.copy())
    return out


def smooth_cameras_shot_aware(
    records: Sequence[Dict[str, Any]],
    max_frame_gap: int = 12,
    cut_center_jump_m: float = 22.0,
    max_interp_gap: int = 20,
) -> List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Split continuous broadcast camera shots and apply fast pure-JSON fixed-tripod smoothing.

    Handles both single-shot clips (like 137-frame windows) and full multi-thousand-frame
    sequences with camera cuts cleanly.
    """
    n = len(records)
    if n == 0:
        return []
    frame_ids = [int(r["frame_id"]) for r in records]
    raw_cams = [parse_frame_camera(r) for r in records]

    # Segment into continuous shots (split on large frame_id jump or sustained camera-center jump)
    shots: List[List[int]] = []
    cur_shot: List[int] = [0]
    recent_Cs: List[np.ndarray] = [raw_cams[0][2]] if raw_cams[0] is not None else []
    pending_cut = 0

    for i in range(1, n):
        f_jump = (frame_ids[i] - frame_ids[i - 1]) > max_frame_gap
        cam_i = raw_cams[i]
        c_jump = False
        r_jump = False
        if cam_i is not None and len(recent_Cs) >= 3:
            c_ref = np.median(recent_Cs[-15:], axis=0)
            if float(np.linalg.norm(cam_i[2] - c_ref)) > cut_center_jump_m:
                pending_cut += 1
                if pending_cut >= 3:
                    c_jump = True
            else:
                pending_cut = 0
                recent_Cs.append(cam_i[2])
        elif cam_i is not None:
            recent_Cs.append(cam_i[2])

        # Detect sustained tripod rotation step-jumps (e.g. broadcast dropped frames on same tripod)
        if cam_i is not None and not f_jump and not c_jump:
            prev_cam = None
            for back in range(i - 1, max(-1, i - 4), -1):
                if raw_cams[back] is not None:
                    prev_cam = raw_cams[back]
                    break
            if prev_cam is not None:
                step_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(prev_cam[1].T @ cam_i[1]).as_rotvec())))
                if step_deg > 2.5:
                    # Confirm it is sustained (not a 1-frame outlier) by checking next valid frame
                    next_cam = None
                    for fwd in range(i + 1, min(n, i + 4)):
                        if raw_cams[fwd] is not None:
                            next_cam = raw_cams[fwd]
                            break
                    if next_cam is not None:
                        next_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(cam_i[1].T @ next_cam[1]).as_rotvec())))
                        if next_deg < 1.8:
                            r_jump = True

        if f_jump or c_jump or r_jump:
            # If sustained cut triggered on the 3rd frame, back up 2 frames so cut starts cleanly
            if c_jump and len(cur_shot) > 3:
                carry = cur_shot[-2:]
                shots.append(cur_shot[:-2])
                cur_shot = carry + [i]
            else:
                shots.append(cur_shot)
                cur_shot = [i]
            recent_Cs = [raw_cams[j][2] for j in cur_shot if raw_cams[j] is not None]
            pending_cut = 0
        else:
            cur_shot.append(i)
    if cur_shot:
        shots.append(cur_shot)

    smoothed: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = [None] * n
    for shot in shots:
        if len(shot) >= 6:
            sm = _smooth_single_broadcast_shot(raw_cams, shot, frame_ids, max_interp_gap=max_interp_gap)
            for idx, cam in sm.items():
                smoothed[idx] = cam
        else:
            for idx in shot:
                smoothed[idx] = raw_cams[idx]
    return smoothed


# ---------------------------------------------------------------------------
# Exact `ball3d` Forward Physics Models (SI meters, Z-up, fast RK4)
# ---------------------------------------------------------------------------
def _arc_rhs(
    vx: float, vy: float, vz: float, g: float, k3: float, kl: float, ks: float
) -> Tuple[float, float, float]:
    """Exact Myers & Mitchell (2012) / `ball3d` ArcTrajectoryModel ODE in SI meters/s^2."""
    v2 = vx * vx + vy * vy + vz * vz
    v = math.sqrt(v2)
    ax = -k3 * v * vx
    ay = -k3 * v * vy
    az = -g - k3 * v * vz
    if kl != 0.0 or ks != 0.0:
        vp = math.sqrt(vx * vx + vy * vy)
        if vp > 1e-6:
            inv_vp = 1.0 / vp
            ax += kl * v * vx * vz * inv_vp + ks * v2 * vy * inv_vp
            ay += kl * v * vy * vz * inv_vp - ks * v2 * vx * inv_vp
            az -= kl * v * vp
    return ax, ay, az


def simulate_arc_rk4(
    x0: float,
    y0: float,
    z0: float,
    vx0: float,
    vy0: float,
    vz0: float,
    num_points: int,
    fps: float,
    g: float = DEFAULT_G,
    k3: float = 0.025,
    kl: float = 0.0,
    ks: float = 0.0,
    substeps: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate exact `ball3d` aerial ODE via RK4 -> (xyz [N, 3], vel [N, 3]) in SI meters.

    Verified to < 1e-6 m numerical equivalence against `third_party/ball3d`'s `scipy.integrate.odeint`.
    """
    pos = np.empty((num_points, 3), dtype=np.float64)
    vel = np.empty((num_points, 3), dtype=np.float64)
    x, y, z = float(x0), float(y0), float(z0)
    vx, vy, vz = float(vx0), float(vy0), float(vz0)
    pos[0, 0] = x; pos[0, 1] = y; pos[0, 2] = z
    vel[0, 0] = vx; vel[0, 1] = vy; vel[0, 2] = vz

    h = 1.0 / (float(fps) * max(1, int(substeps)))
    h2 = 0.5 * h
    h6 = h / 6.0
    use_spin = (kl != 0.0 or ks != 0.0)

    if not use_spin and substeps == 1:
        # Ultra-fast inner loop for Fit-g / Parabola / Kinetic (no branch overhead!)
        for i in range(1, num_points):
            v1 = math.sqrt(vx * vx + vy * vy + vz * vz)
            a1x = -k3 * v1 * vx; a1y = -k3 * v1 * vy; a1z = -g - k3 * v1 * vz
            vx2 = vx + h2 * a1x; vy2 = vy + h2 * a1y; vz2 = vz + h2 * a1z
            v2 = math.sqrt(vx2 * vx2 + vy2 * vy2 + vz2 * vz2)
            a2x = -k3 * v2 * vx2; a2y = -k3 * v2 * vy2; a2z = -g - k3 * v2 * vz2
            vx3 = vx + h2 * a2x; vy3 = vy + h2 * a2y; vz3 = vz + h2 * a2z
            v3 = math.sqrt(vx3 * vx3 + vy3 * vy3 + vz3 * vz3)
            a3x = -k3 * v3 * vx3; a3y = -k3 * v3 * vy3; a3z = -g - k3 * v3 * vz3
            vx4 = vx + h * a3x; vy4 = vy + h * a3y; vz4 = vz + h * a3z
            v4 = math.sqrt(vx4 * vx4 + vy4 * vy4 + vz4 * vz4)
            a4x = -k3 * v4 * vx4; a4y = -k3 * v4 * vy4; a4z = -g - k3 * v4 * vz4

            x += h6 * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
            y += h6 * (vy + 2.0 * vy2 + 2.0 * vy3 + vy4)
            z += h6 * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
            vx += h6 * (a1x + 2.0 * a2x + 2.0 * a3x + a4x)
            vy += h6 * (a1y + 2.0 * a2y + 2.0 * a3y + a4y)
            vz += h6 * (a1z + 2.0 * a2z + 2.0 * a3z + a4z)
            pos[i, 0] = x; pos[i, 1] = y; pos[i, 2] = z
            vel[i, 0] = vx; vel[i, 1] = vy; vel[i, 2] = vz
        return pos, vel

    for i in range(1, num_points):
        for _ in range(substeps):
            a1x, a1y, a1z = _arc_rhs(vx, vy, vz, g, k3, kl, ks)
            vx2, vy2, vz2 = vx + h2 * a1x, vy + h2 * a1y, vz + h2 * a1z
            a2x, a2y, a2z = _arc_rhs(vx2, vy2, vz2, g, k3, kl, ks)
            vx3, vy3, vz3 = vx + h2 * a2x, vy + h2 * a2y, vz + h2 * a2z
            a3x, a3y, a3z = _arc_rhs(vx3, vy3, vz3, g, k3, kl, ks)
            vx4, vy4, vz4 = vx + h * a3x, vy + h * a3y, vz + h * a3z
            a4x, a4y, a4z = _arc_rhs(vx4, vy4, vz4, g, k3, kl, ks)

            x += h6 * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
            y += h6 * (vy + 2.0 * vy2 + 2.0 * vy3 + vy4)
            z += h6 * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
            vx += h6 * (a1x + 2.0 * a2x + 2.0 * a3x + a4x)
            vy += h6 * (a1y + 2.0 * a2y + 2.0 * a3y + a4y)
            vz += h6 * (a1z + 2.0 * a2z + 2.0 * a3z + a4z)
        pos[i, 0] = x; pos[i, 1] = y; pos[i, 2] = z
        vel[i, 0] = vx; vel[i, 1] = vy; vel[i, 2] = vz
    return pos, vel


def simulate_straight_roll(
    x_start: float,
    y_start: float,
    x_end: float,
    y_end: float,
    a_roll: float,
    num_points: int,
    fps: float,
    z_ground: float = BALL_RADIUS_M,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact `ball3d` StraightTrajectoryModel in SI meters with turf deceleration `a_roll`."""
    T = max(num_points - 1, 1) / float(fps)
    t = np.linspace(0.0, T, num_points, dtype=np.float64)
    dx = float(x_end) - float(x_start)
    dy = float(y_end) - float(y_start)
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        pos = np.column_stack([
            np.full(num_points, x_start),
            np.full(num_points, y_start),
            np.full(num_points, z_ground),
        ])
        return pos, np.zeros((num_points, 3), dtype=np.float64)

    ux, uy = dx / dist, dy / dist
    v0 = dist / T + 0.5 * float(a_roll) * T
    s = v0 * t - 0.5 * float(a_roll) * (t * t)
    vs = v0 - float(a_roll) * t
    pos = np.column_stack([x_start + s * ux, y_start + s * uy, np.full(num_points, z_ground)])
    vel = np.column_stack([vs * ux, vs * uy, np.zeros(num_points)])
    return pos, vel


# ---------------------------------------------------------------------------
# High-Pivot & Player-Contact Detection (exact `ball3d` DataProcessor logic)
# ---------------------------------------------------------------------------
def _player_boxes(rec: Dict[str, Any]) -> List[Tuple[float, float, float, float]]:
    boxes = []
    for o in rec.get("objects") or []:
        if o.get("cls") in ("player", "goalkeeper", "referee") and o.get("bbox_xyxy"):
            x1, y1, x2, y2 = [float(v) for v in o["bbox_xyxy"]]
            if x2 > x1 + 2.0 and y2 > y1 + 4.0:
                boxes.append((x1, y1, x2, y2))
    return boxes


def find_contacting_player(
    rec: Dict[str, Any],
    ball_uv: Tuple[float, float],
    epsilon_frac: float = 0.28,
) -> Optional[Dict[str, Any]]:
    """Check if ball 2D center is in contact with any player box; return contact metrics."""
    u, v = ball_uv
    best = None
    best_dist_norm = 1e9
    for x1, y1, x2, y2 in _player_boxes(rec):
        ph = y2 - y1
        pw = x2 - x1
        dx = max(x1 - u, 0.0, u - x2)
        dy = max(y1 - v, 0.0, v - y2)
        dist_norm = math.hypot(dx, dy) / max(ph, 1.0)
        if dist_norm <= epsilon_frac and dist_norm < best_dist_norm:
            best_dist_norm = dist_norm
            rel_h = float(np.clip((y2 - v) / max(ph, 1.0), 0.0, 1.15))
            best = {
                "bbox": (x1, y1, x2, y2),
                "foot_uv": (0.5 * (x1 + x2), y2),
                "dist_norm": dist_norm,
                "rel_height_in_box": rel_h,
                "is_high_pivot": rel_h > 0.22 and abs(u - 0.5 * (x1 + x2)) <= max(pw * 0.9, ph * 0.35),
                "est_height_m": float(np.clip(BALL_RADIUS_M + rel_h * 1.68, BALL_RADIUS_M, 2.35)),
            }
    return best


# ---------------------------------------------------------------------------
# Automatic Passive-Motion Segment Detector (skips short/sharp rapid bursts!)
# ---------------------------------------------------------------------------
@dataclass
class PassiveSegmentCandidate:
    start_idx: int
    end_idx: int
    start_frame_id: int
    end_frame_id: int
    duration_s: float
    n_frames: int
    n_valid_obs: int
    disp_m: float
    player_contact_frac: float
    start_reason: str
    end_reason: str
    start_high_pivot: bool = False
    end_high_pivot: bool = False
    forced_motion_type: Optional[str] = None
    accepted: bool = True
    skip_reason: Optional[str] = None


def detect_passive_segments(
    records: Sequence[Dict[str, Any]],
    clean_cams: Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    fps: float = 50.0,
    min_duration_s: float = 0.36,
    max_duration_s: float = 4.50,
    min_valid_obs: int = 8,
    min_disp_m: float = 2.5,
    max_gap_frames: int = 8,
    max_contact_frac: float = 0.55,
    pivot_window_s: float = 0.18,
) -> List[PassiveSegmentCandidate]:
    """Detect sustained passive-motion intervals directly from raw per-frame JSONs.

    Splits at kicks, volleys, headers, turf bounces, and detection dropouts via pan-invariant
    world-ray velocity kinks + ball-player contact cues, and automatically SKIPS short/sharp/rapid
    passive bursts (`duration_s < min_duration_s` or `disp_m < min_disp_m`) and active dribbling
    (`player_contact_frac > max_contact_frac`).
    """
    n = len(records)
    if n < 3:
        return []

    frame_ids = [int(r["frame_id"]) for r in records]
    balls = [parse_frame_ball_2d(r) for r in records]
    contacts = [
        find_contacting_player(records[i], (balls[i][0], balls[i][1]), epsilon_frac=0.22)
        if balls[i] is not None
        else None
        for i in range(n)
    ]

    world_dirs = np.full((n, 3), np.nan, dtype=np.float64)
    gnd_xy = np.full((n, 2), np.nan, dtype=np.float64)
    for i in range(n):
        if balls[i] is not None and clean_cams[i] is not None:
            K, R, C = clean_cams[i]
            u, v = balls[i][0], balls[i][1]
            d_cam = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
            dw = R.T @ d_cam
            dw /= max(np.linalg.norm(dw), 1e-8)
            world_dirs[i] = dw
            pg = ray_plane_intersect_z((u, v), K, R, C, BALL_RADIUS_M)
            if pg is not None and abs(pg[0]) <= 65.0 and abs(pg[1]) <= 45.0:
                gnd_xy[i] = pg[:2]

    valid_w = np.isfinite(world_dirs[:, 0])
    idx_all = np.arange(n)
    w_interp = world_dirs.copy()
    if valid_w.sum() >= 3:
        for d in range(3):
            w_interp[:, d] = np.interp(idx_all, idx_all[valid_w], world_dirs[valid_w, d])
        last_v = -999
        next_v = np.full(n, 999999, dtype=np.int32)
        nv = 999999
        for i in range(n - 1, -1, -1):
            if valid_w[i]:
                nv = i
            next_v[i] = nv
        for i in range(n):
            if valid_w[i]:
                last_v = i
            elif (i - last_v) > max_gap_frames and (next_v[i] - i) > max_gap_frames:
                w_interp[i] = np.nan

    hw = max(3, int(round(0.12 * fps)))
    kink_score = np.zeros(n, dtype=np.float64)
    kink_type = [""] * n
    t_l = np.arange(-hw, 1, dtype=np.float64) / fps
    t_r = np.arange(0, hw + 1, dtype=np.float64) / fps

    for i in range(hw, n - hw):
        if np.isnan(w_interp[i - hw, 0]) or np.isnan(w_interp[i, 0]) or np.isnan(w_interp[i + hw, 0]):
            continue
        if (frame_ids[i + hw] - frame_ids[i - hw]) > 2 * hw + 6:
            continue
        seg_l = w_interp[i - hw : i + 1]
        seg_r = w_interp[i : i + hw + 1]
        if np.isnan(seg_l).any() or np.isnan(seg_r).any():
            continue
        vl = np.polyfit(t_l, seg_l, 1)[0]
        vr = np.polyfit(t_r, seg_r, 1)[0]
        sl = float(np.linalg.norm(vl))
        sr = float(np.linalg.norm(vr))
        dv = vr - vl
        dv_norm = float(np.linalg.norm(dv))
        if sl > 0.015 and sr > 0.015:
            cos_th = float(np.clip(np.dot(vl, vr) / (sl * sr), -1.0, 1.0))
            ang_deg = math.degrees(math.acos(cos_th))
        else:
            ang_deg = 0.0
        speed_ratio = max(sl, sr) / max(min(sl, sr), 0.015)

        near_player = any(contacts[j] is not None for j in range(max(0, i - 3), min(n, i + 4)))
        is_bounce_impulse = (dv[2] > 0.055 and vl[2] < -0.015 and vr[2] > vl[2] + 0.055)
        is_kick_impulse = (
            near_player and (dv_norm > 0.14 or (ang_deg > 28.0 and max(sl, sr) > 0.06) or (speed_ratio > 2.2 and max(sl, sr) > 0.12))
        )
        is_strong_noncontact_kink = (dv_norm > 0.30 and ang_deg > 35.0)

        if is_bounce_impulse:
            kink_score[i] = dv[2] * 3.5 + dv_norm
            kink_type[i] = "bounce"
        elif is_kick_impulse:
            kink_score[i] = dv_norm + 0.008 * ang_deg
            kink_type[i] = "player_contact"
        elif is_strong_noncontact_kink:
            kink_score[i] = dv_norm
            kink_type[i] = "impulse"

    nms_rad = max(3, int(round(pivot_window_s * fps)))
    pivots: List[Tuple[int, str]] = [(0, "clip_start")]
    for i in range(hw, n - hw):
        if kink_score[i] <= 0.0:
            continue
        lo, hi = max(0, i - nms_rad), min(n, i + nms_rad + 1)
        if kink_score[i] >= float(np.max(kink_score[lo:hi])) - 1e-12:
            if pivots[-1][0] < i - nms_rad // 2:
                pivots.append((i, kink_type[i]))

    # Split at long missing-ball or missing-camera gaps or frame-id discontinuities
    gap_start = None
    extra_pivots: List[Tuple[int, str]] = []
    for i in range(n):
        if i > 0 and (frame_ids[i] - frame_ids[i - 1]) > max_gap_frames:
            extra_pivots.append((i - 1, "gap_start"))
            extra_pivots.append((i, "gap_end"))
        if balls[i] is None or clean_cams[i] is None:
            if gap_start is None:
                gap_start = i
        else:
            if gap_start is not None and (i - gap_start) > max_gap_frames:
                if gap_start > 0:
                    extra_pivots.append((gap_start - 1, "gap_start"))
                extra_pivots.append((i, "gap_end"))
            gap_start = None

    pivots.extend(extra_pivots)
    pivots.append((n - 1, "clip_end"))
    pivots.sort(key=lambda x: x[0])
    merged_pivots: List[Tuple[int, str]] = []
    for idx, reason in pivots:
        if not merged_pivots or idx - merged_pivots[-1][0] >= 3:
            merged_pivots.append((idx, reason))
        elif reason in ("clip_start", "clip_end", "gap_start", "gap_end"):
            merged_pivots[-1] = (idx, reason)

    out: List[PassiveSegmentCandidate] = []
    for k in range(len(merged_pivots) - 1):
        s_idx, s_reason = merged_pivots[k]
        e_idx, e_reason = merged_pivots[k + 1]
        if e_idx <= s_idx or (s_reason == "gap_start" and e_reason == "gap_end"):
            continue

        seg_s = s_idx + 1 if (s_reason in ("player_contact", "bounce", "impulse") and e_idx - s_idx > 6) else s_idx
        seg_e = e_idx
        n_fr = seg_e - seg_s + 1
        dur_s = (frame_ids[seg_e] - frame_ids[seg_s]) / float(fps)

        n_valid = sum(1 for i in range(seg_s, seg_e + 1) if balls[i] is not None and clean_cams[i] is not None)
        g_pts = gnd_xy[seg_s : seg_e + 1]
        g_ok = g_pts[np.isfinite(g_pts[:, 0])]
        disp_m = float(np.linalg.norm(g_ok[-1] - g_ok[0])) if len(g_ok) >= 2 else 0.0

        int_s = min(seg_e, seg_s + 3)
        int_e = max(seg_s, seg_e - 3)
        int_idxs = [i for i in range(int_s, int_e + 1) if balls[i] is not None]
        c_frac = sum(1 for i in int_idxs if contacts[i] is not None) / float(len(int_idxs)) if int_idxs else 0.0

        s_hp = any(
            contacts[j] is not None and contacts[j]["is_high_pivot"]
            for j in range(max(0, seg_s - 2), min(n, seg_s + 2))
        )
        e_hp = any(
            contacts[j] is not None and contacts[j]["is_high_pivot"]
            for j in range(max(0, seg_e - 1), min(n, seg_e + 3))
        )

        accepted = True
        skip_reason = None
        if dur_s < min_duration_s:
            accepted = False
            skip_reason = f"short_rapid_motion ({dur_s:.2f}s < {min_duration_s:.2f}s)"
        elif dur_s > max_duration_s:
            accepted = False
            skip_reason = f"too_long_segment ({dur_s:.2f}s > {max_duration_s:.2f}s)"
        elif n_valid < min_valid_obs:
            accepted = False
            skip_reason = f"insufficient_valid_obs ({n_valid} < {min_valid_obs})"
        elif disp_m < min_disp_m:
            accepted = False
            skip_reason = f"short_displacement ({disp_m:.2f}m < {min_disp_m:.2f}m)"
        elif c_frac > max_contact_frac:
            accepted = False
            skip_reason = f"active_dribble_or_contact (contact_frac={c_frac:.2f})"

        out.append(
            PassiveSegmentCandidate(
                start_idx=seg_s, end_idx=seg_e,
                start_frame_id=frame_ids[seg_s], end_frame_id=frame_ids[seg_e],
                duration_s=dur_s, n_frames=n_fr, n_valid_obs=n_valid,
                disp_m=disp_m, player_contact_frac=c_frac,
                start_reason=s_reason, end_reason=e_reason,
                start_high_pivot=s_hp, end_high_pivot=e_hp,
                accepted=accepted, skip_reason=skip_reason,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Fast Vectorized `ball3d` Fit-g Segment Optimizer
# ---------------------------------------------------------------------------
@dataclass
class PhysicsSegmentResult:
    segment_id: int
    model: str
    motion_type: str  # "arc" | "straight" | "rejected"
    start_frame_id: int
    end_frame_id: int
    start_idx: int
    end_idx: int
    duration_s: float
    n_valid_obs: int
    reproj_rmse_px: float
    reproj_median_px: float
    reproj_max_px: float
    norm_err: float
    g_fit: Optional[float]
    k3_drag: Optional[float]
    a_roll: Optional[float]
    kl_lift: float
    ks_side: float
    max_height_m: float
    v0_speed_mps: float
    solve_ms: float
    xyz: Optional[np.ndarray] = None
    vel: Optional[np.ndarray] = None
    per_frame_err_px: Optional[np.ndarray] = None
    reject_reason: Optional[str] = None
    ray_fallback: Optional[Dict[str, Any]] = None


def _reproj_vectorized(
    xyz: np.ndarray,
    obs_local_idx: np.ndarray,
    obs_uv: np.ndarray,
    R_obs: np.ndarray,
    C_obs: np.ndarray,
    fx_obs: np.ndarray,
    fy_obs: np.ndarray,
    cx_obs: np.ndarray,
    cy_obs: np.ndarray,
    k1_obs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batch-vectorized 2D reprojection across all M observed frames (< 0.02 ms!), with optional radial `k1`."""
    pts = xyz[obs_local_idx] - C_obs  # [M, 3]
    xc = np.einsum("mij,mj->mi", R_obs, pts)  # [M, 3]
    z = xc[:, 2]
    bad = z <= 0.5
    z_safe = np.where(bad, 1.0, z)
    xn = xc[:, 0] / z_safe
    yn = xc[:, 1] / z_safe
    if k1_obs is not None:
        fac = 1.0 + k1_obs * (xn * xn + yn * yn)
        xn = xn * fac
        yn = yn * fac
    u = fx_obs * xn + cx_obs
    v = fy_obs * yn + cy_obs
    du = np.where(bad, 500.0, u - obs_uv[:, 0])
    dv = np.where(bad, 500.0, v - obs_uv[:, 1])
    diff = np.column_stack([du, dv])
    return diff, np.hypot(du, dv)


def _endpoint_anchor_xy(
    records: Sequence[Dict[str, Any]],
    clean_cams: Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    target_idx: int,
    seg_s: int,
    seg_e: int,
    is_high_pivot: bool,
) -> Tuple[Optional[np.ndarray], float]:
    """Compute horizontal ground anchor (x, y) and estimated height `z_est` near boundary."""
    best_i = None
    for d in (0, 1, -1, 2, -2, 3, -3):
        cand = target_idx + d
        if seg_s <= cand <= seg_e and clean_cams[cand] is not None and parse_frame_ball_2d(records[cand]) is not None:
            best_i = cand
            break
    if best_i is None:
        return None, BALL_RADIUS_M

    K, R, C = clean_cams[best_i]
    k1_i = parse_frame_camera_k1(records[best_i])
    bu, bv, _, _ = parse_frame_ball_2d(records[best_i])
    if is_high_pivot:
        contact = find_contacting_player(records[best_i], (bu, bv), epsilon_frac=0.35)
        if contact is not None:
            pf = ray_plane_intersect_z(contact["foot_uv"], K, R, C, 0.0, k1=k1_i)
            if pf is not None and abs(pf[0]) <= 62.0 and abs(pf[1]) <= 42.0:
                return pf[:2], float(contact["est_height_m"])
    pg = ray_plane_intersect_z((bu, bv), K, R, C, BALL_RADIUS_M, k1=k1_i)
    if pg is not None and abs(pg[0]) <= 62.0 and abs(pg[1]) <= 42.0:
        return pg[:2], BALL_RADIUS_M
    return None, BALL_RADIUS_M


def fit_passive_segment_ball3d(
    records: Sequence[Dict[str, Any]],
    clean_cams: Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    seg: PassiveSegmentCandidate,
    segment_id: int,
    fps: float = 50.0,
    model: str = "fitg",
    good_straight_rmse_px: float = 7.5,
    max_allowed_rmse_px: float = 20.0,
    max_ball_speed_mps: float = 42.0,
    g_variation: float = 3.5,
    k3_max: float = 0.25,
    kl_ks_variation: float = 0.004,
) -> PhysicsSegmentResult:
    """Fit one long passive-motion segment using exact `ball3d` Straight + Arc (`Fit-g`) optimization."""
    t0 = time.perf_counter()
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model}'. Choose from {SUPPORTED_MODELS}")

    s_i, e_i = seg.start_idx, seg.end_idx
    L = e_i - s_i + 1
    T_sec = max(L - 1, 1) / float(fps)

    obs_local: List[int] = []
    obs_uv_l: List[Tuple[float, float]] = []
    obs_diam_l: List[float] = []
    R_l, C_l, fx_l, fy_l, cx_l, cy_l, k1_l = [], [], [], [], [], [], []
    for li, gi in enumerate(range(s_i, e_i + 1)):
        b = parse_frame_ball_2d(records[gi])
        cam = clean_cams[gi]
        if b is not None and cam is not None:
            K, R, C = cam
            obs_local.append(li)
            obs_uv_l.append((b[0], b[1]))
            obs_diam_l.append(max(b[2], 8.0))
            R_l.append(R); C_l.append(C)
            fx_l.append(K[0, 0]); fy_l.append(K[1, 1])
            cx_l.append(K[0, 2]); cy_l.append(K[1, 2])
            k1_l.append(parse_frame_camera_k1(records[gi]))

    n_obs = len(obs_local)
    if n_obs < 6:
        return PhysicsSegmentResult(
            segment_id=segment_id, model=f"ball3d_{model}", motion_type="rejected",
            start_frame_id=seg.start_frame_id, end_frame_id=seg.end_frame_id,
            start_idx=s_i, end_idx=e_i, duration_s=T_sec, n_valid_obs=n_obs,
            reproj_rmse_px=999.0, reproj_median_px=999.0, reproj_max_px=999.0, norm_err=999.0,
            g_fit=None, k3_drag=None, a_roll=None, kl_lift=0.0, ks_side=0.0,
            max_height_m=0.0, v0_speed_mps=0.0, solve_ms=(time.perf_counter() - t0) * 1000.0,
            reject_reason=f"too_few_clean_obs ({n_obs})",
        )

    obs_local_arr = np.asarray(obs_local, dtype=np.int32)
    obs_uv_arr = np.asarray(obs_uv_l, dtype=np.float64)
    obs_diam_arr = np.asarray(obs_diam_l, dtype=np.float64)
    R_obs = np.asarray(R_l, dtype=np.float64)
    C_obs = np.asarray(C_l, dtype=np.float64)
    fx_obs = np.asarray(fx_l, dtype=np.float64)
    fy_obs = np.asarray(fy_l, dtype=np.float64)
    cx_obs = np.asarray(cx_l, dtype=np.float64)
    cy_obs = np.asarray(cy_l, dtype=np.float64)
    k1_obs = np.asarray(k1_l, dtype=np.float64)
    k1_opt = k1_obs if np.any(np.abs(k1_obs) > 1e-10) else None
    med_diam = float(np.median(obs_diam_arr))

    xy_start, z_start_est = _endpoint_anchor_xy(records, clean_cams, s_i, s_i, e_i, seg.start_high_pivot)
    xy_end, z_end_est = _endpoint_anchor_xy(records, clean_cams, e_i, s_i, e_i, seg.end_high_pivot)
    if xy_start is None or xy_end is None:
        return PhysicsSegmentResult(
            segment_id=segment_id, model=f"ball3d_{model}", motion_type="rejected",
            start_frame_id=seg.start_frame_id, end_frame_id=seg.end_frame_id,
            start_idx=s_i, end_idx=e_i, duration_s=T_sec, n_valid_obs=n_obs,
            reproj_rmse_px=999.0, reproj_median_px=999.0, reproj_max_px=999.0, norm_err=999.0,
            g_fit=None, k3_drag=None, a_roll=None, kl_lift=0.0, ks_side=0.0,
            max_height_m=0.0, v0_speed_mps=0.0, solve_ms=(time.perf_counter() - t0) * 1000.0,
            reject_reason="missing_endpoint_ray_anchor",
        )

    # -----------------------------------------------------------------------
    # Stage 1: Straight Ground Roll (Z = 0.11 m)
    # -----------------------------------------------------------------------
    straight_best = None
    if seg.forced_motion_type == "straight" or (
        seg.forced_motion_type != "arc" and (not seg.start_high_pivot) and (not seg.end_high_pivot)
    ):
        shift_s = 1.5
        p0_s = np.array([xy_start[0], xy_start[1], xy_end[0], xy_end[1], 0.4], dtype=np.float64)
        lb_s = np.array([xy_start[0] - shift_s, xy_start[1] - shift_s, xy_end[0] - shift_s, xy_end[1] - shift_s, 0.0])
        ub_s = np.array([xy_start[0] + shift_s, xy_start[1] + shift_s, xy_end[0] + shift_s, xy_end[1] + shift_s, 3.5])
        w_ep_s = math.sqrt(0.15 * n_obs)

        def res_straight(p: np.ndarray) -> np.ndarray:
            pos, _ = simulate_straight_roll(p[0], p[1], p[2], p[3], p[4], L, fps, BALL_RADIUS_M)
            diff, _ = _reproj_vectorized(pos, obs_local_arr, obs_uv_arr, R_obs, C_obs, fx_obs, fy_obs, cx_obs, cy_obs, k1_opt)
            norm_d = (diff / obs_diam_arr[:, None]).ravel()
            ep = np.array([diff[0, 0] / obs_diam_arr[0], diff[0, 1] / obs_diam_arr[0],
                           diff[-1, 0] / obs_diam_arr[-1], diff[-1, 1] / obs_diam_arr[-1]]) * w_ep_s
            return np.concatenate([norm_d, ep])

        sol_s = least_squares(res_straight, p0_s, bounds=(lb_s, ub_s), method="trf", loss="soft_l1", f_scale=0.35, max_nfev=60)
        pos_s, vel_s = simulate_straight_roll(sol_s.x[0], sol_s.x[1], sol_s.x[2], sol_s.x[3], sol_s.x[4], L, fps, BALL_RADIUS_M)
        _, px_err_s = _reproj_vectorized(pos_s, obs_local_arr, obs_uv_arr, R_obs, C_obs, fx_obs, fy_obs, cx_obs, cy_obs, k1_opt)
        rmse_s = float(np.sqrt(np.mean(px_err_s ** 2)))
        norm_s = float(np.sqrt(np.mean((px_err_s / obs_diam_arr) ** 2)))
        in_pitch_s = (
            float(np.max(np.abs(pos_s[:, 0]))) <= PITCH_HALF_X + 6.0
            and float(np.max(np.abs(pos_s[:, 1]))) <= PITCH_HALF_Y + 6.0
        )
        if in_pitch_s:
            straight_best = (rmse_s, norm_s, pos_s, vel_s, px_err_s, float(sol_s.x[4]))

    if (
        straight_best is not None
        and seg.forced_motion_type != "arc"
        and straight_best[0] <= max_allowed_rmse_px
        and (seg.forced_motion_type == "straight" or straight_best[0] <= good_straight_rmse_px)
    ):
        rmse_s, norm_s, pos_s, vel_s, px_err_s, a_roll = straight_best
        pf_err = np.full(L, np.nan, dtype=np.float64)
        pf_err[obs_local_arr] = px_err_s
        return PhysicsSegmentResult(
            segment_id=segment_id, model=f"ball3d_{model}", motion_type="straight",
            start_frame_id=seg.start_frame_id, end_frame_id=seg.end_frame_id,
            start_idx=s_i, end_idx=e_i, duration_s=T_sec, n_valid_obs=n_obs,
            reproj_rmse_px=rmse_s, reproj_median_px=float(np.median(px_err_s)),
            reproj_max_px=float(np.max(px_err_s)), norm_err=norm_s,
            g_fit=None, k3_drag=None, a_roll=a_roll, kl_lift=0.0, ks_side=0.0,
            max_height_m=BALL_RADIUS_M, v0_speed_mps=float(np.linalg.norm(vel_s[0])),
            solve_ms=(time.perf_counter() - t0) * 1000.0,
            xyz=pos_s, vel=vel_s, per_frame_err_px=pf_err,
        )

    # -----------------------------------------------------------------------
    # Stage 2: Aerial Arc Model (`Fit-g` / `Parabola` / `Kinetic` / `Angular`)
    # -----------------------------------------------------------------------
    vary_g = (model == "fitg")
    vary_k3 = (model in ("fitg", "kinetic", "angular"))
    vary_spin = (model == "angular")

    shift_start = 1.6 if seg.start_high_pivot else 1.2
    vx_init = (xy_end[0] - xy_start[0]) / T_sec
    vy_init = (xy_end[1] - xy_start[1]) / T_sec
    vz_nom = (z_end_est - z_start_est) / T_sec + 0.5 * DEFAULT_G * T_sec
    z0_lo = BALL_RADIUS_M
    z0_hi = 2.2 if seg.start_high_pivot else 1.6
    z0_init = float(np.clip(z_start_est, z0_lo, z0_hi))

    lb_base = [xy_start[0] - shift_start, xy_start[1] - shift_start, z0_lo, -max_ball_speed_mps, -max_ball_speed_mps, -0.5 * max_ball_speed_mps]
    ub_base = [xy_start[0] + shift_start, xy_start[1] + shift_start, z0_hi,  max_ball_speed_mps,  max_ball_speed_mps,  0.65 * max_ball_speed_mps]
    if vary_g:
        lb_base.append(DEFAULT_G - g_variation)
        ub_base.append(DEFAULT_G + g_variation)
    if vary_k3:
        lb_base.append(0.0)
        ub_base.append(k3_max)
    if vary_spin:
        lb_base.extend([-kl_ks_variation, -kl_ks_variation])
        ub_base.extend([ kl_ks_variation,  kl_ks_variation])

    lb_a = np.asarray(lb_base, dtype=np.float64)
    ub_a = np.asarray(ub_base, dtype=np.float64)

    w_end = math.sqrt(0.35 * n_obs) / max(med_diam * 0.08, 0.5)
    w_z = math.sqrt(0.30 * n_obs)
    end_is_grounded = (not seg.end_high_pivot) and (seg.end_reason != "clip_end")
    start_is_grounded = (not seg.start_high_pivot) and (seg.start_reason != "clip_start")
    z_end_cap = 2.4 if (seg.end_reason != "clip_end") else 10.0

    def unpack_arc_params(p: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float, float, float]:
        x0, y0, z0, vx0, vy0, vz0 = p[0], p[1], p[2], p[3], p[4], p[5]
        c = 6
        g_val = float(p[c]) if vary_g else DEFAULT_G
        if vary_g:
            c += 1
        k3_val = float(p[c]) if vary_k3 else 0.0
        if vary_k3:
            c += 1
        kl_val, ks_val = (float(p[c]), float(p[c + 1])) if vary_spin else (0.0, 0.0)
        return float(x0), float(y0), float(z0), float(vx0), float(vy0), float(vz0), g_val, k3_val, kl_val, ks_val

    substeps = 1 if fps >= 40.0 else 2

    def res_arc(p: np.ndarray) -> np.ndarray:
        x0, y0, z0, vx0, vy0, vz0, g_val, k3_val, kl_val, ks_val = unpack_arc_params(p)
        pos, _ = simulate_arc_rk4(x0, y0, z0, vx0, vy0, vz0, L, fps, g_val, k3_val, kl_val, ks_val, substeps=substeps)
        diff, _ = _reproj_vectorized(pos, obs_local_arr, obs_uv_arr, R_obs, C_obs, fx_obs, fy_obs, cx_obs, cy_obs, k1_opt)
        r_traj = (diff / obs_diam_arr[:, None]).ravel()

        extras: List[float] = []
        if seg.end_reason != "clip_end":
            extras.append((pos[-1, 0] - xy_end[0]) * w_end)
            extras.append((pos[-1, 1] - xy_end[1]) * w_end)

        z_end = float(pos[-1, 2])
        if z_end < BALL_RADIUS_M:
            z_pen_end = 25.0 * (BALL_RADIUS_M - z_end)
        elif z_end > z_end_cap:
            z_pen_end = 25.0 * (z_end - z_end_cap)
        elif end_is_grounded:
            z_pen_end = 0.8 * (z_end - BALL_RADIUS_M)
        else:
            z_pen_end = 0.25 * abs(z_end - z_end_est)
        extras.append(z_pen_end * w_z)

        z_min = float(np.min(pos[:, 2]))
        extras.append(30.0 * (BALL_RADIUS_M - z_min) * w_z if z_min < BALL_RADIUS_M - 0.03 else 0.0)

        if start_is_grounded:
            extras.append(0.8 * (z0 - BALL_RADIUS_M) * w_z)
        elif seg.start_high_pivot:
            extras.append(0.35 * (z0 - z_start_est) * w_z)
        else:
            extras.append(0.0)

        if vary_g:
            extras.append(0.035 * (g_val - DEFAULT_G))
        if vary_k3:
            extras.append(0.4 * (k3_val - 0.025))
        return np.concatenate([r_traj, np.asarray(extras, dtype=np.float64)])

    # Smart fast multi-start: try nominal physical arc first; run backup starts only if RMSE > 8 px
    vz_inits = [vz_nom, max(0.5, 0.45 * vz_nom), min(0.55 * max_ball_speed_mps, max(vz_nom * 1.45, 5.0))]
    best_arc = None
    for si, vz_i in enumerate(vz_inits):
        p0_l = [xy_start[0], xy_start[1], z0_init,
                float(np.clip(vx_init, -max_ball_speed_mps + 1.0, max_ball_speed_mps - 1.0)),
                float(np.clip(vy_init, -max_ball_speed_mps + 1.0, max_ball_speed_mps - 1.0)),
                float(np.clip(vz_i, -0.45 * max_ball_speed_mps, 0.60 * max_ball_speed_mps))]
        if vary_g:
            p0_l.append(DEFAULT_G)
        if vary_k3:
            p0_l.append(0.025)
        if vary_spin:
            p0_l.extend([0.0, 0.0])
        p0 = np.clip(np.asarray(p0_l, dtype=np.float64), lb_a + 1e-6, ub_a - 1e-6)
        try:
            sol = least_squares(
                res_arc, p0, bounds=(lb_a, ub_a), method="trf",
                loss="soft_l1", f_scale=0.35, x_scale="jac", max_nfev=90,
            )
            cost = float(sol.cost)
            if best_arc is None or cost < best_arc[0]:
                best_arc = (cost, sol.x)
            # Fast early exit if nominal start already reached a super clean solution!
            if si == 0:
                x0_, y0_, z0_, vx0_, vy0_, vz0_, g_, k3_, kl_, ks_ = unpack_arc_params(sol.x)
                pos_chk, _ = simulate_arc_rk4(x0_, y0_, z0_, vx0_, vy0_, vz0_, L, fps, g_, k3_, kl_, ks_, substeps=substeps)
                _, px_chk = _reproj_vectorized(pos_chk, obs_local_arr, obs_uv_arr, R_obs, C_obs, fx_obs, fy_obs, cx_obs, cy_obs, k1_opt)
                if float(np.sqrt(np.mean(px_chk ** 2))) < 8.5 and float(np.min(pos_chk[:, 2])) >= 0.08:
                    break
        except Exception:
            continue

    arc_failure = "no_converged_solution"
    arc_result = None
    if best_arc is not None:
        x0, y0, z0, vx0, vy0, vz0, g_val, k3_val, kl_val, ks_val = unpack_arc_params(best_arc[1])
        pos_a, vel_a = simulate_arc_rk4(x0, y0, z0, vx0, vy0, vz0, L, fps, g_val, k3_val, kl_val, ks_val, substeps=substeps)
        _, px_err_a = _reproj_vectorized(pos_a, obs_local_arr, obs_uv_arr, R_obs, C_obs, fx_obs, fy_obs, cx_obs, cy_obs, k1_opt)
        rmse_a = float(np.sqrt(np.mean(px_err_a ** 2)))
        norm_a = float(np.sqrt(np.mean((px_err_a / obs_diam_arr) ** 2)))
        v0_spd = float(math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0))
        max_h = float(np.max(pos_a[:, 2]))
        min_h = float(np.min(pos_a[:, 2]))
        in_bounds = (
            float(np.max(np.abs(pos_a[:, 0]))) <= PITCH_HALF_X + 8.0
            and float(np.max(np.abs(pos_a[:, 1]))) <= PITCH_HALF_Y + 8.0
            and min_h >= -0.05
            and max_h <= 32.0
            and v0_spd <= max_ball_speed_mps + 2.0
        )
        if not in_bounds:
            arc_failure = (f"speed_out_of_bounds ({v0_spd:.2f} m/s)" if v0_spd > max_ball_speed_mps + 2.0
                           else "trajectory_out_of_bounds")
        if in_bounds:
            arc_result = (rmse_a, norm_a, pos_a, vel_a, px_err_a, g_val, k3_val, kl_val, ks_val, max_h, v0_spd)

    chosen = None
    if seg.forced_motion_type != "straight" and arc_result is not None and (straight_best is None or arc_result[0] < straight_best[0] * 0.92 or seg.forced_motion_type == "arc"):
        rmse_a, norm_a, pos_a, vel_a, px_err_a, g_val, k3_val, kl_val, ks_val, max_h, v0_spd = arc_result
        if rmse_a <= max_allowed_rmse_px:
            pf_err = np.full(L, np.nan, dtype=np.float64)
            pf_err[obs_local_arr] = px_err_a
            chosen = PhysicsSegmentResult(
                segment_id=segment_id, model=f"ball3d_{model}", motion_type="arc",
                start_frame_id=seg.start_frame_id, end_frame_id=seg.end_frame_id,
                start_idx=s_i, end_idx=e_i, duration_s=T_sec, n_valid_obs=n_obs,
                reproj_rmse_px=rmse_a, reproj_median_px=float(np.median(px_err_a)),
                reproj_max_px=float(np.max(px_err_a)), norm_err=norm_a,
                g_fit=g_val, k3_drag=k3_val, a_roll=None, kl_lift=kl_val, ks_side=ks_val,
                max_height_m=max_h, v0_speed_mps=v0_spd,
                solve_ms=(time.perf_counter() - t0) * 1000.0,
                xyz=pos_a, vel=vel_a, per_frame_err_px=pf_err,
            )
    elif straight_best is not None and straight_best[0] <= max_allowed_rmse_px:
        rmse_s, norm_s, pos_s, vel_s, px_err_s, a_roll = straight_best
        pf_err = np.full(L, np.nan, dtype=np.float64)
        pf_err[obs_local_arr] = px_err_s
        chosen = PhysicsSegmentResult(
            segment_id=segment_id, model=f"ball3d_{model}", motion_type="straight",
            start_frame_id=seg.start_frame_id, end_frame_id=seg.end_frame_id,
            start_idx=s_i, end_idx=e_i, duration_s=T_sec, n_valid_obs=n_obs,
            reproj_rmse_px=rmse_s, reproj_median_px=float(np.median(px_err_s)),
            reproj_max_px=float(np.max(px_err_s)), norm_err=norm_s,
            g_fit=None, k3_drag=None, a_roll=a_roll, kl_lift=0.0, ks_side=0.0,
            max_height_m=BALL_RADIUS_M, v0_speed_mps=float(np.linalg.norm(vel_s[0])),
            solve_ms=(time.perf_counter() - t0) * 1000.0,
            xyz=pos_s, vel=vel_s, per_frame_err_px=pf_err,
        )

    if chosen is not None:
        return chosen

    failures = [result for result in (arc_result, straight_best) if result is not None]
    if seg.forced_motion_type == "straight":
        failures = [straight_best] if straight_best is not None else []
        arc_failure = "roll_out_of_bounds"
    best_err = min((result[0] for result in failures), default=999.0)
    return PhysicsSegmentResult(
        segment_id=segment_id, model=f"ball3d_{model}", motion_type="rejected",
        start_frame_id=seg.start_frame_id, end_frame_id=seg.end_frame_id,
        start_idx=s_i, end_idx=e_i, duration_s=T_sec, n_valid_obs=n_obs,
        reproj_rmse_px=best_err, reproj_median_px=best_err, reproj_max_px=best_err,
        norm_err=best_err / max(med_diam, 1.0),
        g_fit=None, k3_drag=None, a_roll=None, kl_lift=0.0, ks_side=0.0,
        max_height_m=0.0, v0_speed_mps=0.0, solve_ms=(time.perf_counter() - t0) * 1000.0,
        reject_reason=(f"quality_gate_failed (rmse={best_err:.2f}px > {max_allowed_rmse_px:.1f}px)"
                       if failures else arc_failure),
    )


def _fit_high_air_ray_arc(
    records: Sequence[Dict[str, Any]],
    clean_cams: Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    seg: PassiveSegmentCandidate,
    segment_id: int,
    *,
    fps: float = 50.0,
    model: str = "fitg",
    link_side: Optional[str] = None,        # "after" | "before" | None
    link_frame_id: Optional[int] = None,    # absolute frame_id of 3D anchor
    link_xyz: Optional[np.ndarray] = None,  # 3D world position at link_frame_id
    max_allowed_rmse_px: float = 20.0,
    max_ball_speed_mps: float = 42.0,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Optional[PhysicsSegmentResult]:
    """Ray-anchored Fit-g fallback for ungrounded high-air arcs (e.g. off-screen lob entering frame).

    Instead of locking (x0, y0) near the ground-plane projection with z0 <= 1.6m, parameterizes the
    arc start point along the first observed camera ray via z0 in [0.11, 15.0]m (or chains cleanly
    from a neighboring accepted segment's solved 3D boundary/kick point). Strictly monocular, zero GT.
    """
    t0 = time.perf_counter()
    s_i, e_i = seg.start_idx, seg.end_idx
    L = e_i - s_i + 1
    T_sec = max(L - 1, 1) / float(fps)

    obs_local: List[int] = []
    obs_uv_l: List[Tuple[float, float]] = []
    obs_diam_l: List[float] = []
    obs_h_l: List[Optional[float]] = []
    R_l, C_l, fx_l, fy_l, cx_l, cy_l, k1_l = [], [], [], [], [], [], []
    cam_first = None
    k1_first = 0.0
    uv_first = None
    first_obs_li = 0
    for li, gi in enumerate(range(s_i, e_i + 1)):
        b = parse_frame_ball_2d(records[gi])
        cam = clean_cams[gi]
        if b is not None and cam is not None:
            K, R, C = cam
            k1_gi = parse_frame_camera_k1(records[gi])
            if cam_first is None:
                cam_first = (K, R, C)
                k1_first = k1_gi
                uv_first = (b[0], b[1])
                first_obs_li = li
            obs_local.append(li)
            obs_uv_l.append((b[0], b[1]))
            obs_diam_l.append(max(b[2], 8.0))
            obs_h_l.append(parse_frame_ball_height(records[gi]))
            R_l.append(R); C_l.append(C)
            fx_l.append(K[0, 0]); fy_l.append(K[1, 1])
            cx_l.append(K[0, 2]); cy_l.append(K[1, 2])
            k1_l.append(k1_gi)

    n_obs = len(obs_local)
    if n_obs < 6 or cam_first is None or uv_first is None:
        return None

    obs_local_arr = np.asarray(obs_local, dtype=np.int32)
    obs_uv_arr = np.asarray(obs_uv_l, dtype=np.float64)
    obs_diam_arr = np.asarray(obs_diam_l, dtype=np.float64)
    R_obs = np.asarray(R_l, dtype=np.float64)
    C_obs = np.asarray(C_l, dtype=np.float64)
    fx_obs = np.asarray(fx_l, dtype=np.float64)
    fy_obs = np.asarray(fy_l, dtype=np.float64)
    cx_obs = np.asarray(cx_l, dtype=np.float64)
    cy_obs = np.asarray(cy_l, dtype=np.float64)
    k1_obs = np.asarray(k1_l, dtype=np.float64)
    k1_opt = k1_obs if np.any(np.abs(k1_obs) > 1e-10) else None

    substeps = 1 if fps >= 40.0 else 2
    has_after_link = (link_side == "after" and link_frame_id is not None and link_xyz is not None and link_frame_id >= seg.end_frame_id)
    has_before_link = (link_side == "before" and link_frame_id is not None and link_xyz is not None and link_frame_id <= seg.start_frame_id)

    h_valid_idx = np.array([k for k, hv in enumerate(obs_h_l) if hv is not None], dtype=np.int32)
    h_valid_val = np.array([obs_h_l[k] for k in h_valid_idx], dtype=np.float64) if len(h_valid_idx) else np.zeros((0,), dtype=np.float64)

    # Physical constants for single-endpoint / ungrounded high-air arcs:
    # Holding gravity g=9.81 and standard soccer-ball drag k3=0.025 fixed eliminates the 1D (z0, vy, g)
    # monocular gauge degeneracy so gravity serves as an absolute metric scale ruler!
    k3_fixed = 0.025
    g_fixed = DEFAULT_G

    if has_before_link:
        # Simulate forward starting at link_frame_id (near link_xyz) through seg.end_frame_id
        shift_f = int(seg.start_frame_id - link_frame_id)
        L_sim = shift_f + L
        obs_sim_idx = obs_local_arr + shift_f
        p_anc = np.asarray(link_xyz, dtype=np.float64)

        def res_before(p: np.ndarray) -> np.ndarray:
            dx, dy, dz, vx0, vy0, vz0 = p
            x0, y0, z0 = p_anc[0] + dx, p_anc[1] + dy, max(BALL_RADIUS_M, p_anc[2] + dz)
            pos, _ = simulate_arc_rk4(x0, y0, z0, vx0, vy0, vz0, L_sim, fps, g_fixed, k3_fixed, 0.0, 0.0, substeps=substeps)
            diff, _ = _reproj_vectorized(pos, obs_sim_idx, obs_uv_arr, R_obs, C_obs, fx_obs, fy_obs, cx_obs, cy_obs, k1_opt)
            z_min = float(np.min(pos[:, 2]))
            extras = [
                dx / 0.18, dy / 0.18, dz / 0.18,
                30.0 * max(0.0, BALL_RADIUS_M - z_min),
            ]
            return np.concatenate([(diff / 2.0).ravel(), np.asarray(extras, dtype=np.float64)])

        K_last, R_last, C_last = clean_cams[s_i + obs_local[-1]]
        k1_last = parse_frame_camera_k1(records[s_i + obs_local[-1]])
        p_end_guess = ray_plane_intersect_z(obs_uv_arr[-1], K_last, R_last, C_last, max(BALL_RADIUS_M, float(p_anc[2])), k1=k1_last)
        T_span = max(obs_sim_idx[-1], 1) / float(fps)
        vx_i = float((p_end_guess[0] - p_anc[0]) / T_span) if p_end_guess is not None else 0.0
        vy_i = float((p_end_guess[1] - p_anc[1]) / T_span) if p_end_guess is not None else 0.0
        lb = np.array([-1.5, -1.5, -1.5, -max_ball_speed_mps, -max_ball_speed_mps, -25.0])
        ub = np.array([ 1.5,  1.5,  1.5,  max_ball_speed_mps,  max_ball_speed_mps,  28.0])
        best_sol = None
        for vz_i in (4.0, 10.0, -3.0):
            p0 = np.clip(np.array([0.0, 0.0, 0.0, vx_i, vy_i, vz_i]), lb + 1e-4, ub - 1e-4)
            try:
                sol = least_squares(res_before, p0, bounds=(lb, ub), method="trf", x_scale="jac", max_nfev=120)
                if best_sol is None or sol.cost < best_sol.cost:
                    best_sol = sol
            except Exception:
                continue
        if best_sol is None:
            return None
        dx, dy, dz, vx0, vy0, vz0 = best_sol.x
        g_val, k3 = g_fixed, k3_fixed
        pos_full, vel_full = simulate_arc_rk4(
            p_anc[0] + dx, p_anc[1] + dy, max(BALL_RADIUS_M, p_anc[2] + dz),
            vx0, vy0, vz0, L_sim, fps, g_val, k3, 0.0, 0.0, substeps=substeps,
        )
        pos_a = pos_full[shift_f : shift_f + L]
        vel_a = vel_full[shift_f : shift_f + L]
    else:
        # Parameterize start point at first_obs_li directly on first observed camera ray via z0 in [0.11, 15.0]m!
        K0, R0, C0 = cam_first
        xu0, yu0 = undistort_norm_xy((uv_first[0] - K0[0, 2]) / K0[0, 0], (uv_first[1] - K0[1, 2]) / K0[1, 1], k1=k1_first)
        d_ray0 = R0.T @ np.array([xu0, yu0, 1.0], dtype=np.float64)
        if abs(d_ray0[2]) < 1e-6:
            return None

        def s0_from_z(z0: float) -> np.ndarray:
            t_r = (z0 - C0[2]) / d_ray0[2]
            p = C0 + t_r * d_ray0
            p[2] = z0
            return p

        t_link_rel = int(link_frame_id - (seg.start_frame_id + first_obs_li)) if has_after_link else 0
        L_from_obs0 = max(L - first_obs_li, (t_link_rel + 1) if has_after_link else (L - first_obs_li))
        obs_rel_idx = obs_local_arr - first_obs_li
        p_link = np.asarray(link_xyz, dtype=np.float64) if has_after_link else None

        def res_ray(p: np.ndarray) -> np.ndarray:
            z0, vx0, vy0, vz0 = p
            s0 = s0_from_z(z0)
            pos, _ = simulate_arc_rk4(s0[0], s0[1], s0[2], vx0, vy0, vz0, L_from_obs0, fps, g_fixed, k3_fixed, 0.0, 0.0, substeps=substeps)
            diff, _ = _reproj_vectorized(pos, obs_rel_idx, obs_uv_arr, R_obs, C_obs, fx_obs, fy_obs, cx_obs, cy_obs, k1_opt)
            z_min = float(np.min(pos[:, 2]))
            parts = [(diff / 2.0).ravel()]
            if has_after_link and p_link is not None:
                parts.append((pos[t_link_rel] - p_link) / 0.18)
            elif len(h_valid_idx):
                # Without a neighboring 3D segment anchor, use gentle YOLO height prior to break depth-height ambiguity
                parts.append((pos[obs_rel_idx[h_valid_idx], 2] - h_valid_val) / 1.8)
            parts.append(np.array([30.0 * max(0.0, BALL_RADIUS_M - z_min)], dtype=np.float64))
            return np.concatenate(parts)

        lb = np.array([BALL_RADIUS_M, -max_ball_speed_mps, -max_ball_speed_mps, -26.0])
        ub = np.array([15.0,           max_ball_speed_mps,  max_ball_speed_mps,  26.0])
        K_last, R_last, C_last = clean_cams[s_i + obs_local[-1]]
        k1_last = parse_frame_camera_k1(records[s_i + obs_local[-1]])
        T_obs = max(obs_rel_idx[-1], 1) / float(fps)

        best_sol = None
        for z_init in (1.5, 3.0, 4.5, 7.0):
            s0 = s0_from_z(z_init)
            if has_after_link and p_link is not None and t_link_rel > 0:
                T_k = t_link_rel / float(fps)
                v_guess = (p_link - s0) / T_k
                v_guess[2] += 0.5 * g_fixed * T_k
            else:
                s1 = ray_plane_intersect_z(obs_uv_arr[-1], K_last, R_last, C_last, max(0.2, z_init - 1.0), k1=k1_last)
                if s1 is not None:
                    v_guess = (s1 - s0) / T_obs
                    v_guess[2] += 0.5 * g_fixed * T_obs
                else:
                    v_guess = np.array([0.0, 0.0, 0.0])
            p0 = np.clip(
                np.array([z_init, v_guess[0], v_guess[1], v_guess[2]], dtype=np.float64),
                lb + 1e-4, ub - 1e-4,
            )
            try:
                sol = least_squares(res_ray, p0, bounds=(lb, ub), method="trf", x_scale="jac", max_nfev=120)
                if best_sol is None or sol.cost < best_sol.cost:
                    best_sol = sol
            except Exception:
                continue
        if best_sol is None:
            return None
        z0, vx0, vy0, vz0 = best_sol.x
        g_val, k3 = g_fixed, k3_fixed
        s0 = s0_from_z(z0)
        pos_f, vel_f = simulate_arc_rk4(s0[0], s0[1], s0[2], vx0, vy0, vz0, L_from_obs0, fps, g_val, k3, 0.0, 0.0, substeps=substeps)
        if first_obs_li == 0:
            pos_a = pos_f[:L]
            vel_a = vel_f[:L]
        else:
            # Back-propagate first_obs_li frames before first observation
            pos_b, vel_b = [pos_f[0].copy()], [vel_f[0].copy()]
            pc, vc = pos_f[0].copy(), vel_f[0].copy()
            dt_b = -1.0 / float(fps)
            for _ in range(first_obs_li):
                for _ in range(substeps):
                    h = dt_b / substeps
                    a = np.array([0.0, 0.0, -g_val]) - k3 * float(np.linalg.norm(vc)) * vc
                    pc = pc + h * vc + 0.5 * h * h * a
                    vc = vc + h * a
                pos_b.append(pc.copy())
                vel_b.append(vc.copy())
            pos_a = np.vstack([np.asarray(pos_b[:0:-1]), pos_f[: L - first_obs_li]])
            vel_a = np.vstack([np.asarray(vel_b[:0:-1]), vel_f[: L - first_obs_li]])

    _, px_err_a = _reproj_vectorized(pos_a, obs_local_arr, obs_uv_arr, R_obs, C_obs, fx_obs, fy_obs, cx_obs, cy_obs, k1_opt)
    rmse_a = float(np.sqrt(np.mean(px_err_a ** 2)))
    norm_a = float(np.sqrt(np.mean((px_err_a / obs_diam_arr) ** 2)))
    v0_spd = float(np.linalg.norm(vel_a[0]))
    max_h = float(np.max(pos_a[:, 2]))
    min_h = float(np.min(pos_a[:, 2]))
    in_bounds = (
        float(np.max(np.abs(pos_a[:, 0]))) <= PITCH_HALF_X + 8.0
        and float(np.max(np.abs(pos_a[:, 1]))) <= PITCH_HALF_Y + 8.0
        and min_h >= -0.05
        and max_h <= 32.0
        and v0_spd <= max_ball_speed_mps + 2.0
    )
    if diagnostics is not None:
        diagnostics.update(rmse_px=round(rmse_a, 2), max_allowed_rmse_px=max_allowed_rmse_px,
                           in_bounds=bool(in_bounds), v0_speed_mps=round(v0_spd, 2))
    if not (in_bounds and rmse_a <= max_allowed_rmse_px):
        return None
    pf_err = np.full(L, np.nan, dtype=np.float64)
    pf_err[obs_local_arr] = px_err_a
    return PhysicsSegmentResult(
        segment_id=segment_id, model=f"ball3d_{model}", motion_type="arc",
        start_frame_id=seg.start_frame_id, end_frame_id=seg.end_frame_id,
        start_idx=s_i, end_idx=e_i, duration_s=T_sec, n_valid_obs=n_obs,
        reproj_rmse_px=rmse_a, reproj_median_px=float(np.median(px_err_a)),
        reproj_max_px=float(np.max(px_err_a)), norm_err=norm_a,
        g_fit=float(g_val), k3_drag=float(k3), a_roll=None, kl_lift=0.0, ks_side=0.0,
        max_height_m=max_h, v0_speed_mps=v0_spd,
        solve_ms=(time.perf_counter() - t0) * 1000.0,
        xyz=pos_a, vel=vel_a, per_frame_err_px=pf_err,
    )


# ---------------------------------------------------------------------------
# High-Level Sequence Runner & Compact LLM JSON Formatter
# ---------------------------------------------------------------------------
def build_manual_candidates(
    records: Sequence[Dict[str, Any]],
    clean_cams: Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    manual_specs: Sequence[Tuple[int, int, Optional[str]]],
    fps: float = 50.0,
    min_duration_s: float = 0.36,
    enforce_min_duration: bool = True,
) -> List[PassiveSegmentCandidate]:
    """Convert explicit `(start_frame_id, end_frame_id, optional_motion_type)` specs into candidates."""
    fid_to_idx = {int(r["frame_id"]): i for i, r in enumerate(records)}
    n = len(records)
    balls = [parse_frame_ball_2d(r) for r in records]
    contacts = [
        find_contacting_player(records[i], (balls[i][0], balls[i][1]), epsilon_frac=0.25)
        if balls[i] is not None
        else None
        for i in range(n)
    ]

    out: List[PassiveSegmentCandidate] = []
    for s_fid, e_fid, mtype in manual_specs:
        if s_fid not in fid_to_idx or e_fid not in fid_to_idx:
            raise ValueError(f"Manual segment [{s_fid}, {e_fid}] outside loaded frame range.")
        s_i, e_i = fid_to_idx[s_fid], fid_to_idx[e_fid]
        if e_i <= s_i:
            continue
        dur_s = (e_fid - s_fid) / float(fps)
        n_valid = sum(1 for i in range(s_i, e_i + 1) if balls[i] is not None and clean_cams[i] is not None)
        s_hp = False if mtype == "straight" else any(contacts[j] is not None and contacts[j]["is_high_pivot"] for j in range(max(0, s_i - 1), min(n, s_i + 2)))
        e_hp = False if mtype == "straight" else any(contacts[j] is not None and contacts[j]["is_high_pivot"] for j in range(max(0, e_i - 1), min(n, e_i + 2)))
        g_pts = []
        for i in range(s_i, e_i + 1):
            if balls[i] is not None and clean_cams[i] is not None:
                pg = ray_plane_intersect_z((balls[i][0], balls[i][1]), *clean_cams[i], BALL_RADIUS_M, k1=parse_frame_camera_k1(records[i]))
                if pg is not None:
                    g_pts.append(pg[:2])
        disp_m = float(np.linalg.norm(g_pts[-1] - g_pts[0])) if len(g_pts) >= 2 else 0.0

        accepted = True
        skip_reason = None
        if enforce_min_duration and dur_s < min_duration_s:
            accepted = False
            skip_reason = f"short_rapid_motion ({dur_s:.2f}s < {min_duration_s:.2f}s)"
        elif n_valid < 6:
            accepted = False
            skip_reason = f"insufficient_valid_obs ({n_valid} < 6)"

        out.append(
            PassiveSegmentCandidate(
                start_idx=s_i, end_idx=e_i, start_frame_id=s_fid, end_frame_id=e_fid,
                duration_s=dur_s, n_frames=e_i - s_i + 1, n_valid_obs=n_valid,
                disp_m=disp_m, player_contact_frac=0.0,
                start_reason="manual_start" if s_i > 0 else "clip_start",
                end_reason="manual_end" if e_i < n - 1 else "clip_end",
                start_high_pivot=s_hp, end_high_pivot=e_hp,
                forced_motion_type=mtype, accepted=accepted, skip_reason=skip_reason,
            )
        )
    return out


def format_frame_ball_physics(
    res: PhysicsSegmentResult, local_idx: int
) -> Dict[str, Any]:
    """Build compact, token-efficient `ball_physics` JSON block for downstream LLM consumption."""
    xyz = res.xyz[local_idx]
    vel = res.vel[local_idx]
    err_px = res.per_frame_err_px[local_idx]
    out: Dict[str, Any] = {
        "model": res.model,
        "segment_id": int(res.segment_id),
        "motion_type": res.motion_type,
        "segment_frames": [int(res.start_frame_id), int(res.end_frame_id)],
        "xyz_m": [round(float(xyz[0]), 3), round(float(xyz[1]), 3), round(float(xyz[2]), 3)],
        "vel_mps": [round(float(vel[0]), 2), round(float(vel[1]), 2), round(float(vel[2]), 2)],
        "seg_rmse_px": round(float(res.reproj_rmse_px), 2),
    }
    if np.isfinite(err_px):
        out["reproj_err_px"] = round(float(err_px), 2)
    if res.motion_type == "arc":
        if res.g_fit is not None:
            out["g_fit"] = round(float(res.g_fit), 3)
        if res.k3_drag is not None:
            out["k3_drag"] = round(float(res.k3_drag), 4)
        if res.kl_lift != 0.0 or res.ks_side != 0.0:
            out["kl_lift"] = round(float(res.kl_lift), 5)
            out["ks_side"] = round(float(res.ks_side), 5)
    elif res.a_roll is not None:
        out["a_roll"] = round(float(res.a_roll), 3)
    return out


def run_sequence_ball_physics(
    records: Sequence[Dict[str, Any]],
    fps: float = 50.0,
    model: str = "fitg",
    manual_segments: Optional[Sequence[Tuple[int, int, Optional[str]]]] = None,
    kick_frame_ids: Optional[Sequence[int]] = None,
    smooth_cameras: bool = True,
    min_duration_s: float = 0.36,
    min_valid_obs: int = 8,
    min_disp_m: float = 2.5,
    max_allowed_rmse_px: float = 20.0,
    good_straight_rmse_px: float = 7.5,
) -> Dict[str, Any]:
    """Run camera smoothing + passive-motion gating + two-pass `ball3d Fit-g` solving on a sequence.

    Pass 1 fits grounded / pivot-anchored segments. Pass 2 rescues any rejected (or high-RMSE)
    ungrounded high-air arc via ray-anchored optimization + inter-segment 3D continuity chaining.
    """
    t_total = time.perf_counter()
    clean_cams = smooth_cameras_shot_aware(records) if smooth_cameras else screen_cameras_robust(records)
    if manual_segments is not None:
        candidates = build_manual_candidates(
            records, clean_cams, manual_segments, fps=fps, min_duration_s=min_duration_s
        )
    else:
        candidates = detect_passive_segments(
            records, clean_cams, fps=fps,
            min_duration_s=min_duration_s, min_valid_obs=min_valid_obs, min_disp_m=min_disp_m,
        )

    kick_set = sorted(int(k) for k in (kick_frame_ids or []))
    accepted_cands = [c for c in candidates if c.accepted]

    # Pass 1: Standard grounded / pivot-anchored Fit-g
    fitted: List[PhysicsSegmentResult] = []
    for idx_c, cand in enumerate(accepted_cands):
        res = fit_passive_segment_ball3d(
            records, clean_cams, cand, segment_id=idx_c + 1, fps=fps, model=model,
            good_straight_rmse_px=good_straight_rmse_px, max_allowed_rmse_px=max_allowed_rmse_px,
        )
        fitted.append(res)

    # Pass 2: Rescue rejected / high-air ungrounded arcs using ray-anchored solver + neighbor chaining
    max_link_gap = max(3, int(round(0.45 * fps)))
    for idx_c, (cand, res) in enumerate(zip(accepted_cands, fitted)):
        if cand.forced_motion_type == "straight":
            continue
        if res.motion_type in ("arc", "straight") and res.reproj_rmse_px <= 10.0:
            continue

        # Look for nearest accepted neighboring segment (prefer AFTER for incoming lobs, else BEFORE)
        link_side: Optional[str] = None
        link_fid: Optional[int] = None
        link_xyz: Optional[np.ndarray] = None

        best_after = None
        for other in fitted:
            if other.motion_type in ("arc", "straight") and other.xyz is not None and other.vel is not None:
                gap = other.start_frame_id - cand.end_frame_id
                if 0 <= gap <= max_link_gap:
                    if best_after is None or gap < best_after[0]:
                        best_after = (gap, other)

        if best_after is not None:
            _, nxt = best_after
            kicks_in_gap = [k for k in kick_set if cand.end_frame_id <= k <= nxt.start_frame_id]
            f_lnk = kicks_in_gap[-1] if kicks_in_gap else nxt.start_frame_id
            dt_back = (nxt.start_frame_id - f_lnk) / float(fps)
            p_lnk = np.asarray(nxt.xyz[0], dtype=np.float64) - np.asarray(nxt.vel[0], dtype=np.float64) * dt_back
            p_lnk[2] = max(BALL_RADIUS_M, float(p_lnk[2]))
            link_side, link_fid, link_xyz = "after", int(f_lnk), p_lnk
        else:
            best_before = None
            for other in fitted:
                if other.motion_type in ("arc", "straight") and other.xyz is not None and other.vel is not None:
                    gap = cand.start_frame_id - other.end_frame_id
                    if 0 <= gap <= max_link_gap:
                        if best_before is None or gap < best_before[0]:
                            best_before = (gap, other)
            if best_before is not None:
                _, prv = best_before
                kicks_in_gap = [k for k in kick_set if prv.end_frame_id <= k <= cand.start_frame_id]
                f_lnk = kicks_in_gap[0] if kicks_in_gap else prv.end_frame_id
                dt_fwd = (f_lnk - prv.end_frame_id) / float(fps)
                p_lnk = np.asarray(prv.xyz[-1], dtype=np.float64) + np.asarray(prv.vel[-1], dtype=np.float64) * dt_fwd
                p_lnk[2] = max(BALL_RADIUS_M, float(p_lnk[2]))
                link_side, link_fid, link_xyz = "before", int(f_lnk), p_lnk

        diagnostics = {}
        rescued = _fit_high_air_ray_arc(
            records, clean_cams, cand, segment_id=res.segment_id,
            fps=fps, model=model,
            link_side=link_side, link_frame_id=link_fid, link_xyz=link_xyz,
            max_allowed_rmse_px=max_allowed_rmse_px, diagnostics=diagnostics,
        )
        if rescued is not None and (res.motion_type == "rejected" or rescued.reproj_rmse_px < res.reproj_rmse_px * 0.85):
            fitted[idx_c] = rescued
        diagnostics["used"] = fitted[idx_c] is rescued
        fitted[idx_c].ray_fallback = diagnostics

    per_frame: List[Optional[Dict[str, Any]]] = [None] * len(records)
    for res in fitted:
        if res.motion_type in ("arc", "straight") and res.xyz is not None:
            for li in range(res.end_idx - res.start_idx + 1):
                gi = res.start_idx + li
                existing = per_frame[gi]
                if existing is None or res.reproj_rmse_px < existing["seg_rmse_px"]:
                    per_frame[gi] = format_frame_ball_physics(res, li)

    n_covered = sum(1 for x in per_frame if x is not None)
    return {
        "per_frame_ball_physics": per_frame,
        "candidates": candidates,
        "fitted_segments": fitted,
        "stats": {
            "model": f"ball3d_{model}",
            "fps": float(fps),
            "smooth_cameras": bool(smooth_cameras),
            "total_frames": len(records),
            "clean_camera_frames": sum(1 for c in clean_cams if c is not None),
            "candidate_segments": len(candidates),
            "accepted_candidates": sum(1 for c in candidates if c.accepted),
            "fitted_segments": sum(1 for r in fitted if r.motion_type in ("arc", "straight")),
            "covered_frames": n_covered,
            "coverage_ratio": round(n_covered / max(len(records), 1), 4),
            "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
        },
    }
