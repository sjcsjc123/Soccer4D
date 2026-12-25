#!/usr/bin/env python3
"""Method 1: Pitch White-Line Edge Refinement for Monocular PnLCalib Cameras.

Refines an initial monocular PnLCalib camera `(K, R, C)` using crisp real-image pitch chalk
lines (touchlines, goal lines, 18-yard box, 6-yard box, penalty arc, halfway line, center circle,
and goalposts) via oriented Chamfer / Distance-Transform Levenberg-Marquardt optimization.

Strictly monocular & zero GT leakage:
- Works on both static stadium cameras (clean temporal median background) and moving broadcast
  cameras (single-frame or player-masked grass view).
- Designed to be dropped directly upfront as a preprocessing stage right after PnLCalib.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


# Standard UEFA / FIFA 105m x 68m world_up pitch model (X in [-52.5, 52.5], Y in [-34, 34], Z up)
def build_standard_pitch_primitives(
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> Dict[str, Any]:
    """Return dense 3D sample points on standard pitch lines, arcs, penalty spots, and goal frames.

    Each sampled curve carries `(pts_3d [M,3], tangents_3d [M,3], group_name, weight)`.
    """
    hl = 0.5 * pitch_length  # 52.5
    hw = 0.5 * pitch_width   # 34.0
    box18_x = hl - 16.5      # 36.0
    box18_y = 20.16
    box6_x = hl - 5.5        # 47.0
    box6_y = 9.16
    pen_x = hl - 11.0        # 41.5
    goal_y = 3.66
    goal_h = 2.44
    arc_r = 9.15

    segments: List[Tuple[np.ndarray, np.ndarray, str, float]] = []

    def add_line(p0, p1, name: str, step_m: float = 0.45, weight: float = 1.0):
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        dist = float(np.linalg.norm(b - a))
        n = max(4, int(round(dist / step_m)) + 1)
        ts = np.linspace(0.0, 1.0, n)
        pts = a[None, :] * (1.0 - ts[:, None]) + b[None, :] * ts[:, None]
        tang = np.broadcast_to((b - a) / max(dist, 1e-8), pts.shape).copy()
        segments.append((pts, tang, name, weight))

    # Outer pitch lines & halfway line
    add_line([-hl, -hw, 0], [hl, -hw, 0], "touchline_near", 0.6, 0.85)
    add_line([-hl,  hw, 0], [hl,  hw, 0], "touchline_far",  0.6, 0.90)
    add_line([-hl, -hw, 0], [-hl, hw, 0], "goalline_left",  0.5, 1.00)
    add_line([ hl, -hw, 0], [ hl, hw, 0], "goalline_right", 0.5, 1.00)
    add_line([0.0, -hw, 0], [0.0, hw, 0], "halfway",        0.5, 1.00)

    # Both penalty boxes, 6-yard boxes, penalty arcs, and goal frames
    for side, sgn in [("right", 1.0), ("left", -1.0)]:
        # 18-yard box (high weight: crispest landmarks in penalty-area views!)
        add_line([sgn * box18_x, -box18_y, 0], [sgn * hl,      -box18_y, 0], f"box18_near_{side}",  0.40, 1.35)
        add_line([sgn * box18_x,  box18_y, 0], [sgn * hl,       box18_y, 0], f"box18_far_{side}",   0.40, 1.35)
        add_line([sgn * box18_x, -box18_y, 0], [sgn * box18_x,  box18_y, 0], f"box18_front_{side}", 0.40, 1.45)

        # 6-yard box
        add_line([sgn * box6_x, -box6_y, 0], [sgn * hl,     -box6_y, 0], f"box6_near_{side}",  0.35, 1.25)
        add_line([sgn * box6_x,  box6_y, 0], [sgn * hl,      box6_y, 0], f"box6_far_{side}",   0.35, 1.25)
        add_line([sgn * box6_x, -box6_y, 0], [sgn * box6_x,  box6_y, 0], f"box6_front_{side}", 0.35, 1.35)

        # Penalty arc (curved constraint breaks focal-depth degeneracy strongly!)
        d_ang = math.acos(5.5 / arc_r)
        if sgn > 0:
            angs = np.linspace(math.pi - d_ang + 0.04, math.pi + d_ang - 0.04, 34)
        else:
            angs = np.linspace(-d_ang + 0.04, d_ang - 0.04, 34)
        ax = sgn * pen_x + arc_r * np.cos(angs)
        ay = arc_r * np.sin(angs)
        pts_arc = np.column_stack([ax, ay, np.zeros_like(ax)])
        tang_arc = np.column_stack([-np.sin(angs), np.cos(angs), np.zeros_like(ax)])
        segments.append((pts_arc, tang_arc, f"pen_arc_{side}", 1.35))

        # Goalposts & crossbar (3D vertical Z constraint breaks camera height C_z / tilt coupling!)
        add_line([sgn * hl, -goal_y, 0.0],    [sgn * hl, -goal_y, goal_h], f"goal_post_near_{side}", 0.20, 1.25)
        add_line([sgn * hl,  goal_y, 0.0],    [sgn * hl,  goal_y, goal_h], f"goal_post_far_{side}",  0.20, 1.25)
        add_line([sgn * hl, -goal_y, goal_h], [sgn * hl,  goal_y, goal_h], f"goal_crossbar_{side}",  0.25, 1.10)

    # Center circle
    angs_c = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    pts_c = np.column_stack([arc_r * np.cos(angs_c), arc_r * np.sin(angs_c), np.zeros_like(angs_c)])
    tang_c = np.column_stack([-np.sin(angs_c), np.cos(angs_c), np.zeros_like(angs_c)])
    segments.append((pts_c, tang_c, "center_circle", 1.15))

    pts_all = np.vstack([s[0] for s in segments])
    tang_all = np.vstack([s[1] for s in segments])
    w_all = np.concatenate([np.full(len(s[0]), s[3], dtype=np.float64) for s in segments])
    is_3d = np.concatenate([np.full(len(s[0]), s[2].startswith("goal_"), dtype=bool) for s in segments])
    spots = np.array([[pen_x, 0.0, 0.0], [-pen_x, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    return {
        "pts": pts_all,
        "tangents": tang_all,
        "weights": w_all,
        "is_goal": is_3d,
        "spots": spots,
        "segments": segments,
    }


def extract_pitch_white_line_features(
    bg_bgr: np.ndarray,
    exclude_boxes_xyxy: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Extract clean chalk-line binary mask, distance transforms (oriented + isotropic), and turf mask.

    Uses pure image-space grass-vs-chalk local contrast so ad boards, stands, and shadows are cleanly
    rejected without touching any camera GT.
    """
    H, W = bg_bgr.shape[:2]
    b, g, r = cv2.split(bg_bgr.astype(np.float32))
    hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0].astype(np.float32)
    s_ch = hsv[:, :, 1].astype(np.float32)
    v_ch = hsv[:, :, 2].astype(np.float32)

    # 1. Identify green grass turf region cleanly (ExG + HSV green hue)
    exg = 2.0 * g - r - b
    green_raw = ((h_ch >= 28) & (h_ch <= 86) & (s_ch >= 38) & (v_ch >= 32) & (exg > 12.0)).astype(np.uint8)
    # Close holes (white pitch lines & players inside the pitch) so turf_mask covers the full pitch interior
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    turf = cv2.morphologyEx(green_raw, cv2.MORPH_OPEN, k_open)
    turf = cv2.morphologyEx(turf, cv2.MORPH_CLOSE, k_close)
    # Keep largest connected grass component (eliminates stray green ad-board patches!)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(turf, connectivity=8)
    if n_lbl > 1:
        best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        turf = (labels == best_lbl).astype(np.uint8)
    # Slightly erode top boundary by 6 px so bright white ad-board base strip cannot leak into far touchline!
    turf_eroded = cv2.erode(turf, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 9)))

    # Optional exclusion mask for moving players (single-frame broadcast mode)
    valid_area = turf_eroded.copy()
    if exclude_boxes_xyxy:
        for bx in exclude_boxes_xyxy:
            x1, y1, x2, y2 = [int(round(v)) for v in bx]
            cv2.rectangle(valid_area, (max(0, x1 - 4), max(0, y1 - 4)), (min(W - 1, x2 + 4), min(H - 1, y2 + 4)), 0, -1)

    # 2. Extract bright white chalk lines relative to local turf luminance (multi-scale white top-hat!)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    local_bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=11.0, sigmaY=11.0)
    diff = gray - local_bg
    # Chalk lines are neutrally bright (low saturation or high luminance lift above surrounding green)
    # and have balanced R/B lift relative to local turf
    local_r = cv2.GaussianBlur(r, (0, 0), sigmaX=11.0, sigmaY=11.0)
    local_b = cv2.GaussianBlur(b, (0, 0), sigmaX=11.0, sigmaY=11.0)
    rb_lift = np.minimum(r - local_r, b - local_b)

    # Threshold tuned for crisp & distant thin (1.5px) pitch chalk lines (rejects mow stripes < 6)
    line_score = np.minimum(diff, rb_lift * 1.25)
    # Also compute adaptive quantile threshold inside turf so it generalizes across bright & dark stadiums
    turf_scores = line_score[valid_area > 0]
    thr = max(9.5, float(np.percentile(turf_scores, 97.5)) * 0.48) if turf_scores.size > 1000 else 11.0
    line_mask = ((line_score > thr) & (valid_area > 0) & (gray > 70.0)).astype(np.uint8)

    # Clean tiny isolated noise speckles while preserving thin 2px lines & penalty spot
    n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(line_mask, connectivity=8)
    clean_lines = np.zeros_like(line_mask)
    for c_i in range(1, n_c):
        area = int(st_c[c_i, cv2.CC_STAT_AREA])
        bw = int(st_c[c_i, cv2.CC_STAT_WIDTH])
        bh = int(st_c[c_i, cv2.CC_STAT_HEIGHT])
        # Keep lines (elongated or large) and compact penalty spots (area >= 12)
        if area >= 24 or max(bw, bh) >= 14:
            clean_lines[lbl_c == c_i] = 1

    # 3. Compute local line orientation (via structure tensor on line_score) to build
    #    both isotropic/oriented distance transforms AND 1-px ridge-thinned centerline distance transforms!
    gx = cv2.Sobel(line_score, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(line_score, cv2.CV_32F, 0, 1, ksize=3)
    # Structure tensor averaged over small 7x7 neighborhood gives dominant edge normal direction
    Jxx = cv2.GaussianBlur(gx * gx, (7, 7), 1.5)
    Jyy = cv2.GaussianBlur(gy * gy, (7, 7), 1.5)
    Jxy = cv2.GaussianBlur(gx * gy, (7, 7), 1.5)
    # Normal angle phi satisfies tan(2*phi) = 2*Jxy / (Jxx - Jyy); line tangent is phi + pi/2
    # For a horizontal line (tangent along u), normal is along v (Jyy > Jxx)!
    # For a vertical line (tangent along v), normal is along u (Jxx > Jyy)!
    coherence = np.hypot(Jxx - Jyy, 2.0 * Jxy) / np.maximum(Jxx + Jyy, 1e-3)
    horiz_lines = ((clean_lines > 0) & (Jyy >= Jxx * 0.75) & (coherence > 0.15)).astype(np.uint8)
    vert_lines = ((clean_lines > 0) & (Jxx >= Jyy * 0.75) & (coherence > 0.15)).astype(np.uint8)

    # Symmetric 1-px ridge thinning (zero half-pixel directional bias!)
    # Eliminates the 4-6 px flat zero-distance valley of wide chalk stripes so Stage 2/3 locks to sub-pixel centerlines!
    ls_sm = cv2.GaussianBlur(line_score, (3, 3), 0.75)
    r_pad = np.pad(ls_sm, 1, mode="edge")
    # Vertical normal (horizontal lines): symmetric local maximum across top & bottom neighbors
    nms_v = (ls_sm >= r_pad[:-2, 1:-1]) & (ls_sm >= r_pad[2:, 1:-1]) & ((ls_sm > r_pad[:-2, 1:-1]) | (ls_sm > r_pad[2:, 1:-1]))
    # Horizontal normal (vertical lines): symmetric local maximum across left & right neighbors
    nms_h = (ls_sm >= r_pad[1:-1, :-2]) & (ls_sm >= r_pad[1:-1, 2:]) & ((ls_sm > r_pad[1:-1, :-2]) | (ls_sm > r_pad[1:-1, 2:]))
    # Diagonal normals (penalty arc / center circle)
    nms_d1 = (ls_sm >= r_pad[:-2, :-2]) & (ls_sm >= r_pad[2:, 2:]) & ((ls_sm > r_pad[:-2, :-2]) | (ls_sm > r_pad[2:, 2:]))
    nms_d2 = (ls_sm >= r_pad[:-2, 2:]) & (ls_sm >= r_pad[2:, :-2]) & ((ls_sm > r_pad[:-2, 2:]) | (ls_sm > r_pad[2:, :-2]))

    ridge_horiz = ((horiz_lines > 0) & nms_v).astype(np.uint8)
    ridge_vert = ((vert_lines > 0) & nms_h).astype(np.uint8)
    # Pick normal direction per pixel from structure tensor angle phi in [-pi/2, pi/2]
    phi = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy)
    abs_phi = np.abs(phi)
    ridge_diag = np.where(
        abs_phi < math.pi / 8.0,
        nms_h,
        np.where(
            abs_phi > 3.0 * math.pi / 8.0,
            nms_v,
            np.where(phi >= 0.0, nms_d1, nms_d2),
        ),
    )
    ridge_all = ((clean_lines > 0) & (ridge_diag | (ridge_horiz > 0) | (ridge_vert > 0))).astype(np.uint8)
    if int(ridge_horiz.sum()) < 30:
        ridge_horiz = horiz_lines
    if int(ridge_vert.sum()) < 30:
        ridge_vert = vert_lines
    if int(ridge_all.sum()) < 60:
        ridge_all = clean_lines

    # Also allow goalposts slightly outside eroded turf (bright white vertical posts above goal line!)
    white_non_turf = ((s_ch < 48) & (v_ch > 155) & (diff > 18.0)).astype(np.uint8)
    # Keep only near the pitch border (dilated turf minus eroded turf) so crowd/ad-boards aren't included
    border_band = cv2.dilate(turf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (95, 95)))
    goal_candidates = (white_non_turf & border_band).astype(np.uint8)
    lines_with_goal = np.clip(clean_lines | goal_candidates, 0, 1).astype(np.uint8)
    # IMPORTANT: Keep intact `goal_candidates` for goalposts (above turf, grass `line_score` NMS does not apply!)
    ridge_with_goal = np.clip(ridge_all | goal_candidates, 0, 1).astype(np.uint8)

    # Distance transforms (float32, pixel distance to nearest white line pixel)
    dt_all = cv2.distanceTransform(1 - clean_lines, cv2.DIST_L2, 5)
    dt_horiz = cv2.distanceTransform(1 - horiz_lines, cv2.DIST_L2, 5) if np.any(horiz_lines) else dt_all
    dt_vert = cv2.distanceTransform(1 - vert_lines, cv2.DIST_L2, 5) if np.any(vert_lines) else dt_all
    dt_goal = cv2.distanceTransform(1 - lines_with_goal, cv2.DIST_L2, 5)

    dt_ridge_all = cv2.distanceTransform(1 - ridge_all, cv2.DIST_L2, 5)
    dt_ridge_horiz = cv2.distanceTransform(1 - ridge_horiz, cv2.DIST_L2, 5) if np.any(ridge_horiz) else dt_ridge_all
    dt_ridge_vert = cv2.distanceTransform(1 - ridge_vert, cv2.DIST_L2, 5) if np.any(ridge_vert) else dt_ridge_all
    dt_ridge_goal = cv2.distanceTransform(1 - ridge_with_goal, cv2.DIST_L2, 5)

    return {
        "hw": (H, W),
        "turf_mask": turf,
        "valid_area": valid_area,
        "clean_lines": clean_lines,
        "horiz_lines": horiz_lines,
        "vert_lines": vert_lines,
        "dt_all": dt_all,
        "dt_horiz": dt_horiz,
        "dt_vert": dt_vert,
        "dt_goal": dt_goal,
        "dt_ridge_all": dt_ridge_all,
        "dt_ridge_horiz": dt_ridge_horiz,
        "dt_ridge_vert": dt_ridge_vert,
        "dt_ridge_goal": dt_ridge_goal,
        "thr": thr,
    }


def _bilinear_sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Fast exact bilinear interpolation of 2D float32 array `img` at continuous pixel coords `(u, v)`."""
    H, W = img.shape
    u_c = np.clip(u, 0.0, W - 1.001)
    v_c = np.clip(v, 0.0, H - 1.001)
    x0 = np.floor(u_c).astype(np.int32)
    y0 = np.floor(v_c).astype(np.int32)
    dx = u_c - x0
    dy = v_c - y0
    v00 = img[y0, x0]
    v10 = img[y0, x0 + 1]
    v01 = img[y0 + 1, x0]
    v11 = img[y0 + 1, x0 + 1]
    return (
        v00 * (1.0 - dx) * (1.0 - dy)
        + v10 * dx * (1.0 - dy)
        + v01 * (1.0 - dx) * dy
        + v11 * dx * dy
    )


def _chalk_holdout(u, v, width, height, ground):
    """Reserve whole image tiles, including the periphery, before fitting either model."""
    x, y = u / width, v / height
    edge = np.maximum(abs(x - 0.5), abs(y - 0.5)) >= 0.35
    # Keep intersections together. Pick the fold closest to 25% coverage of both
    # zones, using only initial projections, never observed distances or fit errors.
    fold = (np.floor(8 * x) + 2 * np.floor(6 * y)) % 4
    def imbalance(i):
        return sum(abs(np.sum((fold == i) & zone) / max(1, zone.sum()) - 0.25)
                   for zone in (ground & edge, ground & ~edge))
    return fold == min(range(4), key=imbalance), edge


def _ridge_comparison(pin, radial, mask, edge):
    """Score both cameras on identical chalk samples, counting losses as well as gains."""
    supported = mask & ((pin < 6.0) | (radial < 6.0))
    result = {}
    for name, zone in (("all", supported), ("edge", supported & edge)):
        count = int(zone.sum())
        def rmse(d):
            return float(np.sqrt(np.mean(np.minimum(d[zone], 8.0) ** 2))) if count else None
        result[name] = {"n": count, "pinhole_rmse_px": rmse(pin), "radial_rmse_px": rmse(radial)}
    return result


def _radial_gate(score, *, held_out):
    """Reject weak support and improvements in the middle that damage the image boundary."""
    total, edge = score["all"], score["edge"]
    if total["n"] < (12 if held_out else 40) or edge["n"] < (5 if held_out else 10):
        return "insufficient_chalk"
    if edge["radial_rmse_px"] > edge["pinhole_rmse_px"] + 0.05:
        return "edge_regression"
    # Demand the original 3% improvement independently on held-out data.
    if total["radial_rmse_px"] >= total["pinhole_rmse_px"] * 0.97:
        return "no_improvement"
    return "passed"


def refine_camera_with_pitch_lines(
    bg_bgr: np.ndarray,
    K_init: np.ndarray,
    R_init: np.ndarray,
    C_init: np.ndarray,
    *,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    exclude_boxes_xyxy: Optional[Sequence[Sequence[float]]] = None,
    refine_distortion: bool = False,
    fix_camera_center: bool = False,
) -> Dict[str, Any]:
    """Refine monocular PnLCalib `(K, R, C)` by aligning projected 3D pitch lines to real image chalk lines.

    Two-stage coarse-to-fine Levenberg-Marquardt (Huber loss on oriented Distance Transform):
      - Stage 1 (capture radius ~45 px): Broad Huber `f_scale = 20 px` pulls shifted box edges (e.g. 40 px)
        cleanly into the exact white-line basin while rejecting false lines via orientation gating.
      - Stage 2 (fine precision ~1 px): Tight Huber `f_scale = 4 px` locks `(f, R, C)` to sub-pixel
        chalk-line accuracy (preserving camera principal point `(cx, cy)` and physical bounds).
    """
    t0 = time.perf_counter()
    K0 = np.asarray(K_init, dtype=np.float64).copy()
    R0 = np.asarray(R_init, dtype=np.float64).copy()
    C0 = np.asarray(C_init, dtype=np.float64).copy()
    f0 = float(0.5 * (K0[0, 0] + K0[1, 1]))
    cx, cy = float(K0[0, 2]), float(K0[1, 2])
    rv0 = Rotation.from_matrix(R0).as_rotvec()

    feats = extract_pitch_white_line_features(bg_bgr, exclude_boxes_xyxy=exclude_boxes_xyxy)
    H, W = feats["hw"]
    prims = build_standard_pitch_primitives(pitch_length=pitch_length, pitch_width=pitch_width)

    pts_all = prims["pts"]
    tang_all = prims["tangents"]
    w_all = prims["weights"]
    is_goal_all = prims["is_goal"]

    # Determine visible pitch line samples under initial PnLCalib camera (with generous 50px margin inside image
    # and inside the detected grass turf / goal border so out-of-FOV lines are excluded cleanly!)
    def proj_all(pts, K, R, C, k1=0.0):
        xc = (pts - C[None, :]) @ R.T
        z = xc[:, 2]
        xn = xc[:, 0] / np.maximum(z, 0.5)
        yn = xc[:, 1] / np.maximum(z, 0.5)
        if abs(k1) > 1e-10:
            r2 = xn * xn + yn * yn
            fac = 1.0 + k1 * r2
            xn, yn = xn * fac, yn * fac
        u = K[0, 0] * xn + K[0, 2]
        v = K[1, 1] * yn + K[1, 2]
        return u, v, z

    u0, v0, z0 = proj_all(pts_all, K0, R0, C0)
    margin_x, margin_y = 24.0, 24.0
    in_img = (z0 > 2.0) & (u0 >= margin_x) & (u0 <= W - margin_x) & (v0 >= margin_y) & (v0 <= H - margin_y)

    # Filter ground-line points to those inside/near the detected green turf (excludes top ad-board overlap)
    turf_dil = cv2.dilate(feats["turf_mask"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    ui0 = np.clip(np.round(u0).astype(np.int32), 0, W - 1)
    vi0 = np.clip(np.round(v0).astype(np.int32), 0, H - 1)
    on_turf = turf_dil[vi0, ui0] > 0
    # Exclude far touchline if it sits right along the top ad-board border (< 55 px from top)
    keep = in_img & (on_turf | is_goal_all) & (~((v0 < 52.0) & (~is_goal_all)))

    # Project each kept sample's 3D tangent into 2D to classify as horizontal, vertical, or curved/diagonal!
    pts_k = pts_all[keep]
    tang_k = tang_all[keep]
    w_k = w_all[keep]
    is_goal_k = is_goal_all[keep]

    u_t, v_t, _ = proj_all(pts_k + 0.35 * tang_k, K0, R0, C0)
    du_t = u_t - u0[keep]
    dv_t = v_t - v0[keep]
    ang_2d = np.abs(np.arctan2(dv_t, du_t))  # 0 or pi -> horizontal; pi/2 -> vertical
    is_horiz_k = (~is_goal_k) & ((ang_2d < math.radians(22.0)) | (ang_2d > math.radians(158.0)))
    is_vert_k = (~is_goal_k) & (np.abs(ang_2d - math.pi / 2.0) < math.radians(28.0))
    is_diag_k = (~is_goal_k) & (~is_horiz_k) & (~is_vert_k)

    dt_all = feats["dt_all"]
    dt_horiz = feats["dt_horiz"]
    dt_vert = feats["dt_vert"]
    dt_goal = feats["dt_goal"]
    dt_r_all = feats["dt_ridge_all"]
    dt_r_horiz = feats["dt_ridge_horiz"]
    dt_r_vert = feats["dt_ridge_vert"]
    dt_r_goal = feats["dt_ridge_goal"]

    def eval_line_dists(K, R, C, k1=0.0, use_ridge: bool = False) -> np.ndarray:
        u, v, z = proj_all(pts_k, K, R, C, k1=k1)
        d = np.empty(len(pts_k), dtype=np.float64)
        da = dt_r_all if use_ridge else dt_all
        dh = dt_r_horiz if use_ridge else dt_horiz
        dv = dt_r_vert if use_ridge else dt_vert
        dg = dt_r_goal if use_ridge else dt_goal
        if np.any(is_horiz_k):
            d[is_horiz_k] = _bilinear_sample(dh, u[is_horiz_k], v[is_horiz_k])
        if np.any(is_vert_k):
            d[is_vert_k] = _bilinear_sample(dv, u[is_vert_k], v[is_vert_k])
        if np.any(is_diag_k):
            d[is_diag_k] = _bilinear_sample(da, u[is_diag_k], v[is_diag_k])
        if np.any(is_goal_k):
            d[is_goal_k] = _bilinear_sample(dg, u[is_goal_k], v[is_goal_k])
        # Penalize pushing visible anchors outside image
        oob = (
            np.maximum(0.0, 4.0 - u)
            + np.maximum(0.0, u - (W - 5.0))
            + np.maximum(0.0, 4.0 - v)
            + np.maximum(0.0, v - (H - 5.0))
        )
        return d + 3.0 * oob

    d_before = eval_line_dists(K0, R0, C0, use_ridge=False)

    def _solve_camera_variant(allow_k1: bool, x_init_pinhole: Optional[np.ndarray] = None, train=None):
        weights = w_k if train is None else np.where(train, w_k, 0.0)
        if fix_camera_center:
            scales = np.array([0.10, 0.05, 0.05, 0.05], dtype=np.float64)
            lb = np.array([-3.0, -2.5, -2.5, -2.5], dtype=np.float64)
            ub = np.array([ 3.0,  2.5,  2.5,  2.5], dtype=np.float64)
        else:
            scales = np.array([0.10, 0.05, 0.05, 0.05, 5.0, 10.0, 3.0], dtype=np.float64)
            lb = np.array([-3.0, -2.5, -2.5, -2.5, -3.5, -3.0, -3.0], dtype=np.float64)
            ub = np.array([ 3.0,  2.5,  2.5,  2.5,  3.5,  3.0,  3.0], dtype=np.float64)
        if allow_k1:
            # Allow k1 in [-0.45, +0.45] (covers both telephoto pincushion and wide-angle barrel lenses)
            scales = np.append(scales, 0.08)
            lb = np.append(lb, -5.625)
            ub = np.append(ub,  5.625)

        def unpack(x: np.ndarray):
            s = x * scales
            f = f0 * (1.0 + s[0])
            K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            R = Rotation.from_rotvec(rv0 + s[1:4]).as_matrix()
            C = C0.copy() if fix_camera_center else (C0 + s[4:7])
            k1 = float(s[-1]) if allow_k1 else 0.0
            return K, R, C, k1

        def make_res_fn(f_reg_prior: float, use_ridge: bool):
            def res(x: np.ndarray) -> np.ndarray:
                K, R, C, k1 = unpack(x)
                d = eval_line_dists(K, R, C, k1=k1, use_ridge=use_ridge)
                s = x * scales
                if fix_camera_center:
                    reg = np.array([s[0] / 0.25, s[1] / 0.06, s[2] / 0.06, s[3] / 0.06], dtype=np.float64) * f_reg_prior
                else:
                    reg = np.array(
                        [s[0] / 0.25, s[1] / 0.06, s[2] / 0.06, s[3] / 0.06, s[4] / 12.0, s[5] / 22.0, s[6] / 7.0],
                        dtype=np.float64,
                    ) * f_reg_prior
                if allow_k1:
                    reg = np.append(reg, s[-1] / 0.25 * f_reg_prior)
                return np.concatenate([d * weights, reg])
            return res

        if x_init_pinhole is not None:
            x_cur = np.append(x_init_pinhole, 0.0) if allow_k1 else x_init_pinhole.copy()
            x_cur = np.clip(x_cur, lb + 1e-6, ub - 1e-6)
        else:
            x_cur = np.zeros_like(scales)
            # Stage 1: Coarse capture on broad chalk mask (pulls 40px shifts cleanly into basin)
            sol1 = least_squares(
                make_res_fn(f_reg_prior=1.2, use_ridge=False),
                x_cur,
                bounds=(lb, ub),
                loss="soft_l1",
                f_scale=18.0,
                max_nfev=80,
                diff_step=1e-4,
            )
            x_cur = sol1.x

        # Stage 2: Fine precision lock on 1-px ridge centerline distance transform!
        sol2 = least_squares(
            make_res_fn(f_reg_prior=0.5, use_ridge=True),
            x_cur,
            bounds=(lb, ub),
            loss="soft_l1",
            f_scale=3.5,
            max_nfev=100,
            diff_step=5e-5,
        )

        # Stage 3: Ultra-clean inlier polish on 1-px ridge points within 10 px of real chalk centerlines
        K2, R2, C2, k1_2 = unpack(sol2.x)
        d_mid = eval_line_dists(K2, R2, C2, k1=k1_2, use_ridge=True)
        inlier_mask = (d_mid < 10.0) & (weights > 0)
        if int(np.sum(inlier_mask)) >= 40:
            w_in = np.where(inlier_mask, w_k, 0.0)

            def res_polish(x: np.ndarray) -> np.ndarray:
                K, R, C, k1 = unpack(x)
                d = eval_line_dists(K, R, C, k1=k1, use_ridge=True)
                s = x * scales
                if fix_camera_center:
                    reg = np.array([s[0] / 0.35, s[1] / 0.10, s[2] / 0.10, s[3] / 0.10], dtype=np.float64) * 0.06
                else:
                    reg = np.array([s[0]/0.35, s[1]/0.10, s[2]/0.10, s[3]/0.10, s[4]/18.0, s[5]/30.0, s[6]/10.0]) * 0.06
                if allow_k1:
                    reg = np.append(reg, s[-1] / 0.30 * 0.06)
                return np.concatenate([d * w_in, reg])

            sol3 = least_squares(
                res_polish,
                sol2.x,
                bounds=(lb, ub),
                loss="soft_l1",
                f_scale=1.8,
                max_nfev=90,
                diff_step=2e-5,
            )
            K_o, R_o, C_o, k1_o = unpack(sol3.x)
            x_best = sol3.x
        else:
            K_o, R_o, C_o, k1_o = K2, R2, C2, k1_2
            x_best = sol2.x
        d_r = eval_line_dists(K_o, R_o, C_o, k1=k1_o, use_ridge=True)
        d_b = eval_line_dists(K_o, R_o, C_o, k1=k1_o, use_ridge=False)
        return K_o, R_o, C_o, k1_o, d_b, d_r, x_best

    radial = {"accepted": False, "reason": "disabled"}
    has_lines = len(pts_k) >= 8 and bool(np.any(feats["clean_lines"]))
    if has_lines:
        K_ref, R_ref, C_ref, k1_ref, d_after, d_ridge_after, x_pin = _solve_camera_variant(False)
    else:
        # No visible anchors or a blank turf view. Never optimize a transform of an empty mask.
        K_ref, R_ref, C_ref, k1_ref = K0, R0, C0, 0.0
        d_after = d_ridge_after = d_before = np.empty(0)
        radial["reason"] = "insufficient_chalk"

    if refine_distortion and has_lines:
        holdout, edge = _chalk_holdout(u0[keep], v0[keep], W, H, ~is_goal_k)
        K_k, R_k, C_k, k1_k, d_b_k, d_r_k, _ = _solve_camera_variant(True, x_pin)
        full = _ridge_comparison(d_ridge_after, d_r_k, ~is_goal_k, edge)
        reason = _radial_gate(full, held_out=False)
        radial.update(candidate_k1=float(k1_k), full=full)
        f_ratio = float(K_k[0, 0]) / max(float(K_ref[0, 0]), 1.0)
        # For k1 < 0, r*(1 + k1*r²) has a finite maximum. The camera must
        # be invertible even at the most distant corner of the sensor.
        corner_r2 = (max(cx, W-cx)**2 + max(cy, H-cy)**2) / K_k[0, 0]**2
        if not (0.85 <= f_ratio <= 1.18 and abs(k1_k) <= 0.45 and k1_k * corner_r2 > -4/27):
            reason = "unsafe_intrinsics"
        elif np.median(d_b_k) > np.median(d_before) or np.median(d_b_k) >= 6.0:
            reason = "line_regression"
        if reason not in ("insufficient_chalk", "unsafe_intrinsics"):
            # Fit a separate pair from scratch. Even the pinhole initialization and
            # polish inlier selection must not use the held-out points.
            train = ~holdout
            pin_cv = _solve_camera_variant(False, train=train)
            rad_cv = _solve_camera_variant(True, pin_cv[-1], train=train)
            test = _ridge_comparison(pin_cv[5], rad_cv[5], holdout & ~is_goal_k, edge)
            radial.update(held_out=test, train_k1=float(rad_cv[3]), n_train=int(train.sum()))
            validation_reason = _radial_gate(test, held_out=True)
            radial["held_out_reason"] = validation_reason
            if reason == "passed":
                if validation_reason != "passed":
                    reason = "held_out_" + validation_reason
                elif k1_k * rad_cv[3] <= 0:
                    reason = "unstable_sign"
        if reason == "passed":
            K_ref, R_ref, C_ref, k1_ref, d_after, d_ridge_after = K_k, R_k, C_k, k1_k, d_b_k, d_r_k
        radial.update(accepted=reason == "passed", reason=reason)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    accepted = has_lines and np.median(d_after) <= np.median(d_before) and np.median(d_after) < 6.0
    if not accepted:
        K_ref, R_ref, C_ref, k1_ref = K0, R0, C0, 0.0
        d_after = d_before
        if has_lines:
            d_ridge_after = eval_line_dists(K0, R0, C0, k1=0.0, use_ridge=True)

    f_ref = float(0.5 * (K_ref[0, 0] + K_ref[1, 1]))
    k_px2 = float(k1_ref / (f_ref * f_ref)) if f_ref > 1.0 else 0.0
    inl_r = d_ridge_after[d_ridge_after < 10.0]

    def stats(d):
        if not d.size:
            return {"median": None, "mean": None, "p90": None}
        return {"median": round(float(np.median(d)), 2), "mean": round(float(np.mean(d)), 2),
                "p90": round(float(np.percentile(d, 90)), 2)}

    return {
        "accepted": bool(accepted),
        "K": K_ref,
        "R": R_ref,
        "C": C_ref,
        "k1": float(k1_ref),
        "k1_source": "held_out_pitch_lines" if radial["accepted"] else ("pinhole" if accepted else "unrefined"),
        "radial_validation": radial,
        "k_per_pixel_squared": k_px2,
        "n_line_samples": int(len(pts_k)),
        "n_inliers_12px": int(np.sum(d_after < 12.0)),
        "line_dist_before_px": stats(d_before),
        "line_dist_after_px": stats(d_after),
        "ridge_dist_after_px": {
            "inlier_median": round(float(np.median(inl_r)), 3) if inl_r.size else None,
            "inlier_rmse": round(float(np.sqrt(np.mean(inl_r ** 2))), 3) if inl_r.size else None,
            "n_inliers": int(inl_r.size),
        },
        "delta_f_px": round(float(K_ref[0, 0] - f0), 2),
        "delta_C_m": np.round(C_ref - C0, 3).tolist(),
        "delta_rot_deg": round(float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_ref @ R0.T).as_rotvec()))), 3),
        "elapsed_ms": round(elapsed_ms, 1),
        "features": feats,
    }


def compute_static_median_background(
    image_paths: Sequence[str],
    max_samples: int = 25,
) -> np.ndarray:
    """Compute a clean player-free temporal median BGR background from static camera frames."""
    n = len(image_paths)
    if n == 0:
        raise ValueError("image_paths is empty")
    idxs = np.linspace(0, n - 1, min(n, max_samples)).round().astype(int)
    stack = []
    for idx in idxs:
        im = cv2.imread(str(image_paths[idx]), cv2.IMREAD_COLOR)
        if im is not None:
            stack.append(im)
    if not stack:
        raise RuntimeError("Failed to read any images for median background")
    return np.median(np.stack(stack, axis=0), axis=0).astype(np.uint8)


def _step_tripod_camera_lk(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    boxes_a: Sequence[Sequence[float]],
    boxes_b: Sequence[Sequence[float]],
    K_a: np.ndarray,
    R_a: np.ndarray,
    C_a: np.ndarray,
    *,
    max_step_err_px: float = 3.5,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]], int, float]:
    """Propagate a fixed-tripod broadcast camera `(K, R, C)` one frame via 4-DOF rotation+zoom LK flow."""
    H, W = gray_a.shape[:2]
    mask = np.full((H, W), 255, dtype=np.uint8)
    for bx in list(boxes_a) + list(boxes_b):
        if len(bx) >= 4:
            x1, y1, x2, y2 = [int(round(float(v))) for v in bx[:4]]
            cv2.rectangle(
                mask,
                (max(0, x1 - 16), max(0, y1 - 16)),
                (min(W - 1, x2 + 16), min(H - 1, y2 + 16)),
                0,
                -1,
            )
    # Conservatively mask common top-left broadcast scoreboard corner
    mask[: int(0.11 * H), : int(0.28 * W)] = 0

    pts_a = cv2.goodFeaturesToTrack(
        gray_a, maxCorners=500, qualityLevel=0.01, minDistance=14, mask=mask, blockSize=7
    )
    if pts_a is None or len(pts_a) < 20:
        return None, 0, 99.0

    lk_kw = dict(
        winSize=(25, 25),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    pts_b, st1, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, pts_a, None, **lk_kw)
    if pts_b is None or st1 is None:
        return None, 0, 99.0
    pts_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, pts_b, None, **lk_kw)
    if pts_back is None or st2 is None:
        return None, 0, 99.0

    fb_err = np.linalg.norm((pts_a - pts_back).reshape(-1, 2), axis=1)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 0.75)
    pa = pts_a.reshape(-1, 2)[ok]
    pb = pts_b.reshape(-1, 2)[ok]
    inb = (pb[:, 0] >= 4.0) & (pb[:, 0] <= W - 5.0) & (pb[:, 1] >= 4.0) & (pb[:, 1] <= H - 5.0)
    pa, pb = pa[inb], pb[inb]
    if len(pa) < 16:
        return None, int(len(pa)), 99.0

    # Reject static broadcast overlays (e.g. top-right logos) when scene is actively panning
    disp = np.linalg.norm(pb - pa, axis=1)
    if float(np.median(disp)) > 1.0:
        non_hud = disp > 0.15
        if int(np.sum(non_hud)) >= 16:
            pa, pb = pa[non_hud], pb[non_hud]

    Hm, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)
    if Hm is None or inl is None or int(inl.sum()) < 12:
        return None, 0, 99.0
    inl_b = inl.ravel().astype(bool)
    pa, pb = pa[inl_b], pb[inl_b]

    f_a = float(0.5 * (K_a[0, 0] + K_a[1, 1]))
    cx, cy = float(K_a[0, 2]), float(K_a[1, 2])
    rays_a = np.column_stack([(pa[:, 0] - cx) / f_a, (pa[:, 1] - cy) / f_a, np.ones(len(pa), dtype=np.float64)])

    def res(x: np.ndarray) -> np.ndarray:
        dR = Rotation.from_rotvec(x[:3]).as_matrix()
        f_b = f_a * math.exp(float(x[3]))
        rc = rays_a @ dR.T
        z = np.maximum(rc[:, 2], 0.1)
        u_p = f_b * (rc[:, 0] / z) + cx
        v_p = f_b * (rc[:, 1] / z) + cy
        return np.concatenate([u_p - pb[:, 0], v_p - pb[:, 1]])

    sol = least_squares(res, np.zeros(4, dtype=np.float64), loss="soft_l1", f_scale=1.5, max_nfev=40)
    err = np.hypot(sol.fun[: len(pa)], sol.fun[len(pa) :])
    med_err = float(np.median(err))
    if med_err > max_step_err_px or not np.isfinite(sol.x).all():
        return None, int(len(pa)), med_err

    dR = Rotation.from_rotvec(sol.x[:3]).as_matrix()
    f_b = float(np.clip(f_a * math.exp(float(sol.x[3])), 300.0, 20000.0))
    K_b = np.array([[f_b, 0.0, cx], [0.0, f_b, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_b = dR @ R_a
    return (K_b, R_b, C_a.copy()), int(len(pa)), med_err


def propagate_missing_cameras_tripod_lk(
    recs: Sequence[Dict[str, Any]],
    img_paths: Sequence[str],
    sm_cams: Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    refined_cams: List[Optional[Dict[str, Any]]],
    *,
    max_step_err_px: float = 3.5,
) -> Dict[str, Any]:
    """Fill missing broadcast cameras across midfield PnLCalib dropouts via 4-DOF fixed-tripod LK tracking.

    Strictly monocular & zero GT leakage:
      - Triggered only when a moving broadcast sequence has missing (`None`) frames in `sm_cams`.
      - Anchors on sharp chalk-line-verified PnLCalib frames (excluding degraded edge frames adjacent to
        dropouts when >= 5 sharp anchors exist) and propagates smoothly forward, backward, or two-sided
        with exact loop-closure drift distribution across interior gaps.
      - Automatically aborts across shot cuts (low inliers or high step error).
    """
    n = len(recs)
    missing_mask = [c is None for c in sm_cams]
    if not any(missing_mask) or all(missing_mask):
        return {"n_propagated_frames": 0, "prop_step_err_med_px": None}

    def _frame_boxes(rec: Dict[str, Any]) -> List[Sequence[float]]:
        bxs = [o["bbox_xyxy"] for o in rec.get("objects", []) if o.get("bbox_xyxy")]
        b = rec.get("ball")
        if isinstance(b, dict) and b.get("bbox_xyxy"):
            bxs.append(b["bbox_xyxy"])
        return bxs

    def _anchor_cam(idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rc = refined_cams[idx]
        if isinstance(rc, dict) and rc.get("K") is not None:
            return (
                np.asarray(rc["K"], dtype=np.float64),
                np.asarray(rc["R"], dtype=np.float64),
                np.asarray(rc["C"], dtype=np.float64),
            )
        c = sm_cams[idx]
        assert c is not None
        return c[0].copy(), c[1].copy(), c[2].copy()

    # Build trusted anchor mask: prefer sharp chalk-line anchors adjacent to dropouts
    sharp_mask = [False] * n
    for i in range(n):
        if sm_cams[i] is None or not recs[i].get("camera_valid"):
            continue
        rc = refined_cams[i]
        med_d = rc.get("line_dist_med_px") if isinstance(rc, dict) else None
        if med_d is None or float(med_d) <= 3.5:
            sharp_mask[i] = True

    use_sharp = sum(sharp_mask) >= 5
    anchor_mask = [sm_cams[i] is not None for i in range(n)]
    if use_sharp:
        # Mark degraded non-sharp edge frames touching any missing run as needing propagation
        visited = [False] * n
        q = [i for i in range(n) if missing_mask[i]]
        for i in q:
            visited[i] = True
            anchor_mask[i] = False
        head = 0
        while head < len(q):
            cur = q[head]
            head += 1
            for nb in (cur - 1, cur + 1):
                if 0 <= nb < n and not visited[nb] and not sharp_mask[nb]:
                    visited[nb] = True
                    anchor_mask[nb] = False
                    q.append(nb)

    if not any(anchor_mask):
        anchor_mask = [sm_cams[i] is not None for i in range(n)]

    # Find contiguous non-anchor spans to propagate
    spans: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if not anchor_mask[i]:
            j = i
            while j + 1 < n and not anchor_mask[j + 1]:
                j += 1
            spans.append((i, j))
            i = j + 1
        else:
            i += 1

    gray_cache: Dict[int, Optional[np.ndarray]] = {}

    def _get_gray(idx: int) -> Optional[np.ndarray]:
        if idx not in gray_cache:
            gray_cache[idx] = cv2.imread(img_paths[idx], cv2.IMREAD_GRAYSCALE)
        return gray_cache[idx]

    n_prop = 0
    step_errs: List[float] = []

    for s, e in spans:
        has_left = s > 0 and anchor_mask[s - 1]
        has_right = e < n - 1 and anchor_mask[e + 1]

        if has_left:
            K_cur, R_cur, C_cur = _anchor_cam(s - 1)
            g_prev = _get_gray(s - 1)
            b_prev = _frame_boxes(recs[s - 1])
            fwd_cams: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
            fwd_errs: List[float] = []
            ok_all = g_prev is not None
            for k in range(s, e + 1):
                g_cur = _get_gray(k)
                b_cur = _frame_boxes(recs[k])
                if not ok_all or g_cur is None:
                    fwd_cams.append(None)
                    fwd_errs.append(99.0)
                    ok_all = False
                    continue
                res_cam, _, me = _step_tripod_camera_lk(
                    g_prev, g_cur, b_prev, b_cur, K_cur, R_cur, C_cur, max_step_err_px=max_step_err_px
                )
                if res_cam is None:
                    fwd_cams.append(None)
                    fwd_errs.append(me)
                    ok_all = False
                else:
                    K_cur, R_cur, C_cur = res_cam
                    fwd_cams.append(res_cam)
                    fwd_errs.append(me)
                    g_prev, b_prev = g_cur, b_cur

            # Two-sided loop-closure drift correction across interior gaps
            if ok_all and has_right and g_prev is not None:
                g_end = _get_gray(e + 1)
                if g_end is not None:
                    res_end, _, me_end = _step_tripod_camera_lk(
                        g_prev, g_end, b_prev, _frame_boxes(recs[e + 1]), K_cur, R_cur, C_cur,
                        max_step_err_px=max_step_err_px,
                    )
                    if res_end is not None:
                        K_pred_end, R_pred_end, _ = res_end
                        K_tgt, R_tgt, _ = _anchor_cam(e + 1)
                        d_logf = math.log(max(float(K_tgt[0, 0]), 1.0) / max(float(K_pred_end[0, 0]), 1.0))
                        d_rv = Rotation.from_matrix(R_tgt @ R_pred_end.T).as_rotvec()
                        total_steps = float(e - s + 2)
                        for idx_off, cam_k in enumerate(fwd_cams):
                            if cam_k is None:
                                continue
                            alpha = float(idx_off + 1) / total_steps
                            K_k, R_k, C_k = cam_k
                            f_adj = float(np.clip(K_k[0, 0] * math.exp(alpha * d_logf), 300.0, 20000.0))
                            K_adj = np.array([[f_adj, 0.0, K_k[0, 2]], [0.0, f_adj, K_k[1, 2]], [0.0, 0.0, 1.0]])
                            R_adj = Rotation.from_rotvec(alpha * d_rv).as_matrix() @ R_k
                            fwd_cams[idx_off] = (K_adj, R_adj, C_k)
                        fwd_errs.append(me_end)

            for idx_off, cam_k in enumerate(fwd_cams):
                if cam_k is None:
                    continue
                k = s + idx_off
                K_k, R_k, C_k = cam_k
                refined_cams[k] = {
                    "K": np.round(K_k, 4).tolist(),
                    "R": np.round(R_k, 6).tolist(),
                    "C": np.round(C_k, 4).tolist(),
                    "source": "method1_tripod_lk_propagated",
                    "accepted": True,
                    "step_err_px": round(float(fwd_errs[idx_off]), 3),
                }
                n_prop += 1
                step_errs.append(float(fwd_errs[idx_off]))

        elif has_right:
            # Leading dropout: propagate backward from anchor `e + 1` down to `s`
            K_cur, R_cur, C_cur = _anchor_cam(e + 1)
            g_prev = _get_gray(e + 1)
            b_prev = _frame_boxes(recs[e + 1])
            if g_prev is None:
                continue
            for k in range(e, s - 1, -1):
                g_cur = _get_gray(k)
                b_cur = _frame_boxes(recs[k])
                if g_cur is None:
                    break
                res_cam, _, me = _step_tripod_camera_lk(
                    g_prev, g_cur, b_prev, b_cur, K_cur, R_cur, C_cur, max_step_err_px=max_step_err_px
                )
                if res_cam is None:
                    break
                K_cur, R_cur, C_cur = res_cam
                refined_cams[k] = {
                    "K": np.round(K_cur, 4).tolist(),
                    "R": np.round(R_cur, 6).tolist(),
                    "C": np.round(C_cur, 4).tolist(),
                    "source": "method1_tripod_lk_propagated",
                    "accepted": True,
                    "step_err_px": round(float(me), 3),
                }
                n_prop += 1
                step_errs.append(float(me))
                g_prev, b_prev = g_cur, b_cur

    return {
        "n_propagated_frames": n_prop,
        "prop_step_err_med_px": round(float(np.median(step_errs)), 3) if step_errs else None,
    }
