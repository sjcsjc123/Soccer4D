#!/usr/bin/env python3
"""Method 2: Subpixel Ball Center Refinement (Background-Subtraction & Turf-Contrast Modes).

Refines coarse YOLO 2D ball bounding-box centers `(u, v)` to subpixel precision (`~0.2-0.4 px`),
eliminating integer-grid quantization, motion-blur box skew, and dark ground-shadow pull that
otherwise get amplified by `cot(theta) ~ 4x` into horizontal pitch depth error `dY`.

Strictly monocular & zero GT leakage:
- Static camera mode (`bg_bgr` provided): positive foreground subtraction (`frame - median_bg`)
  cleanly isolates the bright ball core while automatically rejecting dark grass shadows and
  even white chalk lines underneath the ball!
- General moving broadcast camera mode (`bg_bgr is None`): local turf-color suppression +
  connected bright-blob centroiding around the YOLO box center.
- Built-in safety gates automatically fall back to the raw YOLO center whenever the ball overlaps
  a player jersey or lacks clear foreground SNR.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def refine_ball_center_subpixel(
    frame_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    *,
    bg_bgr: Optional[np.ndarray] = None,
    player_boxes_xyxy: Optional[Sequence[Sequence[float]]] = None,
    max_shift_px: float = 12.0,
) -> Dict[str, Any]:
    """Refine a single frame's 2D ball center from `bbox_xyxy` to subpixel coordinates.

    Returns dict with:
      `uv_raw`, `uv_refined`, `shift_px`, `accepted`, `mode`, `peak_snr`, `blob_area`, `reason`.
    """
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    u0 = 0.5 * (x1 + x2)
    v0 = 0.5 * (y1 + y2)

    out_fallback = {
        "uv_raw": [round(u0, 3), round(v0, 3)],
        "uv_refined": [round(u0, 3), round(v0, 3)],
        "shift_px": [0.0, 0.0],
        "shift_norm_px": 0.0,
        "accepted": False,
        "mode": "static_bg_sub" if bg_bgr is not None else "local_turf_contrast",
        "peak_snr": 0.0,
        "blob_area": 0,
        "reason": "fallback",
    }

    # Check if ball center lies deeply inside a player bbox (jersey pixels can corrupt bright-blob centroid)
    near_player = False
    if player_boxes_xyxy:
        for pb in player_boxes_xyxy:
            px1, py1, px2, py2 = [float(v) for v in pb]
            if (px1 - 2.0) <= u0 <= (px2 + 2.0) and (py1 - 2.0) <= v0 <= (py2 + 2.0):
                near_player = True
                break

    rad = int(max(14, min(32, round(max(bw, bh) * 1.25))))
    cx_i, cy_i = int(round(u0)), int(round(v0))
    px0, py0 = max(0, cx_i - rad), max(0, cy_i - rad)
    px1, py1 = min(W, cx_i + rad + 1), min(H, cy_i + rad + 1)
    if (px1 - px0) < 9 or (py1 - py0) < 9:
        out_fallback["reason"] = "near_image_border"
        return out_fallback

    patch = frame_bgr[py0:py1, px0:px1].astype(np.float32)
    ph, pw = patch.shape[:2]
    lu0, lv0 = u0 - px0, v0 - py0

    if bg_bgr is not None:
        bg_patch = bg_bgr[py0:py1, px0:px1].astype(np.float32)
        # Positive foreground lift: automatically rejects dark shadows (< 0) AND static white pitch lines (~ 0)!
        diff = np.maximum(0.0, patch - bg_patch)
        dB, dG, dR = diff[:, :, 0], diff[:, :, 1], diff[:, :, 2]
        dL = 0.299 * dR + 0.587 * dG + 0.114 * dB
        fg = 0.55 * dL + 0.45 * np.minimum(dR, np.minimum(dG, dB))

        # Chalk-line crossing correction: if a bright white pitch line runs directly behind the ball
        # in `bg_patch`, `patch - bg_patch` drops to ~0 on the overlapping half of the ball, which
        # would bias the centroid toward the non-chalk crescent. Detect chalk pixels in `bg_patch`
        # and restore ball luminance relative to local green turf within a tight 1-ball neighborhood
        # of the foreground signal!
        bg_gray = 0.299 * bg_patch[:, :, 2] + 0.587 * bg_patch[:, :, 1] + 0.114 * bg_patch[:, :, 0]
        turf_g = float(np.percentile(bg_gray, 35))
        chalk_bg = (bg_gray - turf_g) > 18.0
        if np.any(chalk_bg) and float(np.max(fg)) > 25.0:
            # Dilate the active foreground ball crescent by 1 ball radius (~9px) to cover the chalk-occluded half
            fg_seed = (fg > max(20.0, 0.30 * float(np.max(fg)))).astype(np.uint8)
            near_fg = cv2.dilate(fg_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
            p_gray = 0.299 * patch[:, :, 2] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 0]
            # Bright ball core over chalk is significantly brighter than the thin chalk line itself or turf
            p_lift = np.maximum(0.0, p_gray - turf_g)
            # Only restore chalk pixels that are brightly lit AND inside the compact ball halo (not long line!)
            fg_boost = np.where(chalk_bg & near_fg & (p_lift > 0.68 * float(np.max(fg))), p_lift * 0.90, 0.0)
            fg = np.maximum(fg, fg_boost)

        # Mild Gaussian denoising (sigma=0.6 px) stabilizes subpixel peak without biasing centroid
        fg_s = cv2.GaussianBlur(fg, (3, 3), 0.6)
        min_peak = 22.0
    else:
        # Moving broadcast camera mode: estimate local green turf from outer border ring of patch
        B, G, R = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
        ring = np.ones((ph, pw), dtype=bool)
        ring[3:-3, 3:-3] = False
        green_ring = ring & (G > R + 6.0) & (G > B + 6.0)
        ref_mask = green_ring if int(np.sum(green_ring)) >= 12 else ring
        ref_b = float(np.median(B[ref_mask]))
        ref_g = float(np.median(G[ref_mask]))
        ref_r = float(np.median(R[ref_mask]))
        dB = np.maximum(0.0, B - ref_b)
        dG = np.maximum(0.0, G - ref_g)
        dR = np.maximum(0.0, R - ref_r)
        # White ball has strong positive lift in BOTH R and B relative to green grass
        fg = 0.45 * (0.299 * dR + 0.587 * dG + 0.114 * dB) + 0.55 * np.minimum(dR, dB)
        fg_s = cv2.GaussianBlur(fg, (3, 3), 0.6)
        min_peak = 26.0

    # Restrict peak search around YOLO box center (generous enough to fix P2/P3 stride quantization!)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    dist2_c = (xx - lu0) ** 2 + (yy - lv0) ** 2
    search_r = max(6.5, min(max_shift_px, 0.85 * max(bw, bh)))
    search_mask = dist2_c <= (search_r ** 2)
    if not np.any(search_mask):
        out_fallback["reason"] = "empty_search"
        return out_fallback

    fg_search = np.where(search_mask, fg_s, -1.0)
    pk_flat = int(np.argmax(fg_search))
    pk_y, pk_x = divmod(pk_flat, pw)
    peak_val = float(fg_s[pk_y, pk_x])

    if peak_val < min_peak:
        out_fallback["peak_snr"] = round(peak_val, 2)
        out_fallback["reason"] = f"low_peak ({peak_val:.1f} < {min_peak:.1f})"
        return out_fallback

    # Segment connected bright core around the peak (at 38% of peak -> cleanly cuts out soft shadow halos)
    core_thr = max(min_peak * 0.65, 0.38 * peak_val)
    bin_core = (fg_s >= core_thr).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_core, connectivity=8)
    pk_lbl = int(labels[pk_y, pk_x])
    if pk_lbl <= 0:
        out_fallback["reason"] = "no_component"
        return out_fallback

    blob_mask = labels == pk_lbl
    area = int(stats[pk_lbl, cv2.CC_STAT_AREA])
    comp_w = int(stats[pk_lbl, cv2.CC_STAT_WIDTH])
    comp_h = int(stats[pk_lbl, cv2.CC_STAT_HEIGHT])
    expected_max_area = int(max(180, math.pi * (0.65 * max(bw, bh) + 3.0) ** 2))
    aspect = max(comp_w, comp_h) / max(1.0, min(comp_w, comp_h))

    if area < 3:
        out_fallback["blob_area"] = area
        out_fallback["reason"] = "tiny_blob"
        return out_fallback
    if area > expected_max_area or (near_player and (area > expected_max_area * 0.55 or aspect > 2.6)):
        out_fallback["blob_area"] = area
        out_fallback["peak_snr"] = round(peak_val, 2)
        out_fallback["reason"] = f"player_or_large_blob (area={area}, near_player={near_player})"
        return out_fallback
    if aspect > 4.0:
        out_fallback["blob_area"] = area
        out_fallback["reason"] = f"elongated_artifact (aspect={aspect:.1f})"
        return out_fallback

    # Weighted subpixel centroid inside the connected ball core
    # Using `(fg - base)^1.5` strongly concentrates weight on the crisp ball disk center!
    w_map = np.where(blob_mask, np.maximum(0.0, fg - 0.25 * peak_val) ** 1.5, 0.0)
    w_sum = float(np.sum(w_map))
    if w_sum <= 1e-6:
        out_fallback["reason"] = "zero_weight"
        return out_fallback

    u_ref = float(px0 + np.sum(w_map * xx) / w_sum)
    v_ref = float(py0 + np.sum(w_map * yy) / w_sum)
    du = u_ref - u0
    dv = v_ref - v0
    dnorm = math.hypot(du, dv)
    # Tighter shift cap when near a player or low SNR; allow up to max_shift_px (12px) on crisp isolated balls
    eff_cap = 6.5 if (near_player or peak_val < 50.0) else max_shift_px
    if dnorm > eff_cap:
        out_fallback["peak_snr"] = round(peak_val, 2)
        out_fallback["blob_area"] = area
        out_fallback["reason"] = f"shift_exceeds_cap ({dnorm:.2f} > {eff_cap})"
        return out_fallback

    return {
        "uv_raw": [round(u0, 3), round(v0, 3)],
        "uv_refined": [round(u_ref, 3), round(v_ref, 3)],
        "shift_px": [round(du, 3), round(dv, 3)],
        "shift_norm_px": round(dnorm, 3),
        "accepted": True,
        "mode": "static_bg_sub" if bg_bgr is not None else "local_turf_contrast",
        "peak_snr": round(peak_val, 2),
        "blob_area": area,
        "reason": "ok",
    }


def refine_sequence_ball_centers(
    records: Sequence[Dict[str, Any]],
    image_paths: Sequence[str],
    *,
    bg_bgr: Optional[np.ndarray] = None,
    max_shift_px: float = 12.0,
) -> Dict[str, Any]:
    """Run Method 2 subpixel ball center refinement across an entire frame sequence."""
    t0 = time.perf_counter()
    per_frame: Dict[int, Dict[str, Any]] = {}
    shifts_u: List[float] = []
    shifts_v: List[float] = []
    n_det = 0
    n_acc = 0

    for rec, img_p in zip(records, image_paths):
        fid = int(rec["frame_id"])
        b = rec.get("ball")
        if not b or not b.get("bbox_xyxy"):
            continue
        n_det += 1
        im = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        # IMPORTANT: Only treat person detections (player/goalkeeper/referee) as player_boxes, NEVER ball itself!
        p_boxes = [
            o["bbox_xyxy"] for o in rec.get("objects", [])
            if o.get("bbox_xyxy") and str(o.get("cls", "")).lower() != "ball"
        ]
        r = refine_ball_center_subpixel(
            im,
            b["bbox_xyxy"],
            bg_bgr=bg_bgr,
            player_boxes_xyxy=p_boxes,
            max_shift_px=max_shift_px,
        )
        per_frame[fid] = r
        if r["accepted"]:
            n_acc += 1
            shifts_u.append(r["shift_px"][0])
            shifts_v.append(r["shift_px"][1])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    su = np.asarray(shifts_u, dtype=np.float64) if shifts_u else np.zeros(1)
    sv = np.asarray(shifts_v, dtype=np.float64) if shifts_v else np.zeros(1)
    sn = np.hypot(su, sv)
    return {
        "n_detected": n_det,
        "n_accepted": n_acc,
        "accept_rate": round(n_acc / max(1, n_det), 3),
        "shift_u_mean_px": round(float(np.mean(su)), 3),
        "shift_v_mean_px": round(float(np.mean(sv)), 3),
        "shift_norm_median_px": round(float(np.median(sn)), 3),
        "shift_norm_p90_px": round(float(np.percentile(sn, 90)), 3),
        "shift_norm_max_px": round(float(np.max(sn)), 3),
        "elapsed_ms": round(elapsed_ms, 1),
        "per_frame": per_frame,
    }
