#!/usr/bin/env python3
"""Upfront Preprocessing CLI: Method 1 (Pitch-Line Camera Refinement) + Method 2 (Subpixel Ball Center).

Designed to run right after `soccer_recon.perception.infer_unified` + `PnLCalib` and BEFORE
`soccer_recon.reconstruction.stage_reconstruct` (Fit-g):
  1. Method 1 (`soccer_recon.calibration.pitch_line_refiner`): refines monocular PnLCalib camera(s) against real
     white pitch chalk lines (writes `camera_refined` into each frame JSON).
  2. Method 2 (`soccer_recon.perception.ball_subpixel_refiner`): refines YOLO 2D ball box centers to subpixel
     precision via positive foreground subtraction / local turf contrast (writes `ball.uv_subpixel`).
  3. Downstream `ball3d_physics_wrapper.py` automatically consumes `camera_refined` and `ball.uv_subpixel`!

Usage:
  PYTHONPATH=. python -m soccer_recon.calibration.camera_ball_refiner \
      --sequence-dir outputs/reconstruction_issia_cam1_1192_1266/raw_jsons
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from soccer_recon.reconstruction.ball3d_physics_wrapper import parse_frame_camera, smooth_cameras_shot_aware
from soccer_recon.perception.ball_subpixel_refiner import refine_sequence_ball_centers
from soccer_recon.calibration.pitch_line_refiner import (
    compute_static_median_background,
    propagate_missing_cameras_tripod_lk,
    refine_camera_with_pitch_lines,
)

CAMERA_REFINEMENT_VERSION = "ridge-k1-holdout-v1"


def _camera_cache_key(recs, img_paths, pitch_length, pitch_width, refine_distortion):
    """Invalidate the whole shot if the median, camera seeds, or player masks may differ."""
    digest = hashlib.sha256()
    digest.update(json.dumps([float(pitch_length), float(pitch_width), refine_distortion]).encode())
    for r, path in zip(recs, img_paths):
        try:
            stat = Path(path).stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            stamp = None
        inputs = [r["frame_id"], r["image"], stamp, r.get("camera_valid"), r.get("camera"),
                  [o.get("bbox_xyxy") for o in r.get("objects") or []], (r.get("ball") or {}).get("bbox_xyxy")]
        digest.update(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()


def _current_camera(r, cache_key):
    cam = r.get("camera_refined")
    if not isinstance(cam, dict) or cam.get("cache_version") != CAMERA_REFINEMENT_VERSION:
        return False
    if cam.get("cache_key") != cache_key or not cam.get("k1_source") or parse_frame_camera(r) is None:
        return False
    source = cam.get("source")
    if source not in ("method1_pitch_line_refiner_static", "method1_pitch_line_refiner_frame", "method1_tripod_lk_propagated"):
        return False
    try:
        k1, kpx = float(cam["k1"]), float(cam["k_per_pixel_squared"])
        fx, fy = float(cam["K"][0][0]), float(cam["K"][1][1])
        if min(fx, fy) <= 1 or not abs(k1) <= 0.45 or not math.isclose(kpx, k1 / ((fx + fy) * 0.5)**2):
            return False
    except (KeyError, TypeError, ValueError):
        return False
    if source != "method1_pitch_line_refiner_static":
        return k1 == 0.0 and cam["k1_source"] in ("tripod_lk_pinhole", "moving_pinhole")
    validation = cam.get("radial_validation")
    if not isinstance(validation, dict) or bool(validation.get("accepted")) != bool(k1):
        return False
    if not k1:
        return cam["k1_source"] in ("pinhole", "unrefined")
    return bool(cam.get("accepted") and validation.get("held_out_reason") == "passed"
                and cam["k1_source"] == "held_out_pitch_lines")


def load_frame_records(seq_dir: Path):
    """Read once and order by absolute frame ID. JSON names may lack zero padding."""
    pairs = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in seq_dir.glob("*.json")]
    if not pairs:
        raise FileNotFoundError(f"No frame JSON files found in {seq_dir}")
    pairs.sort(key=lambda pair: int(pair[1]["frame_id"]))
    if any(int(a[1]["frame_id"]) == int(b[1]["frame_id"]) for a, b in zip(pairs, pairs[1:])):
        raise ValueError(f"Duplicate source frame IDs in {seq_dir}")
    return [p for p, _ in pairs], [r for _, r in pairs]


def camera_cache_is_current(seq_dir: Path, expected_key: str) -> bool:
    """Check the API's default 105 x 68 m, radial-enabled cache against current inputs."""
    if not expected_key:
        return False
    try:
        _, recs = load_frame_records(seq_dir)
        if not recs or not all(_current_camera(r, expected_key) for r in recs):
            return False
        paths = [str(seq_dir / r["image"]) for r in recs]
        return _camera_cache_key(recs, paths, 105.0, 68.0, True) == expected_key
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        # Missing, partial or malformed caches must go through preprocessing again.
        return False


def _is_static_shot(sm_cams: List[Optional[tuple]]) -> bool:
    valid = [c for c in sm_cams if c is not None]
    if len(valid) < 2:
        return True
    rvs = np.array([Rotation.from_matrix(c[1]).as_rotvec() for c in valid])
    fs = np.array([c[0][0, 0] for c in valid])
    rot_span_deg = float(np.degrees(np.max(np.linalg.norm(rvs - rvs[0:1], axis=1))))
    f_span_rel = float((fs.max() - fs.min()) / max(float(np.median(fs)), 1.0))
    return rot_span_deg < 0.25 and f_span_rel < 0.02


def refine_sequence_dir(
    seq_dir: Path,
    *,
    enable_method1: bool = True,
    enable_method2: bool = True,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    max_shift_px: float = 12.0,
    skip_if_present: bool = True,
    refine_distortion: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    json_paths, recs = load_frame_records(seq_dir)
    img_paths = [str(seq_dir / r["image"]) for r in recs]

    # A single legacy camera can poison smoothing over a whole shot. Require a complete match.
    key = _camera_cache_key(recs, img_paths, pitch_length, pitch_width, refine_distortion) if enable_method1 else None
    has_m1 = enable_method1 and skip_if_present and all(_current_camera(r, key) for r in recs)
    n_ball_det = sum(1 for r in recs if isinstance(r.get("ball"), dict) and r["ball"].get("bbox_xyxy"))
    n_ball_sub = sum(1 for r in recs if isinstance(r.get("ball"), dict) and r["ball"].get("uv_subpixel"))
    has_m2 = (n_ball_det == 0) or (n_ball_sub >= max(1, int(0.8 * n_ball_det)))

    run_m1 = enable_method1 and not has_m1
    run_m2 = enable_method2 and not (skip_if_present and has_m2)
    m1_summary = {"enabled": enable_method1, "reused_upfront": has_m1,
                  "cache_version": CAMERA_REFINEMENT_VERSION, "cache_key": key,
                  "refine_distortion": refine_distortion}
    if has_m1:
        first = recs[0]["camera_refined"]
        static = first["source"] == "method1_pitch_line_refiner_static"
        m1_summary.update(static_shot=static, line_dist_after_px={"median": first.get("line_dist_med_px")})
        if static:
            for field in ("accepted", "k1", "k_per_pixel_squared", "k1_source", "radial_validation"):
                m1_summary[field] = first.get(field)
        else:
            m1_summary.update(k1=0.0, k_per_pixel_squared=0.0, k1_source="moving_pinhole")
    m2_summary = {"enabled": enable_method2, "reused_upfront": enable_method2 and not run_m2,
                  "n_detected": n_ball_det, "n_accepted": n_ball_sub}
    if not run_m1 and not run_m2:
        return {
            "sequence_dir": str(seq_dir),
            "dry_run": dry_run,
            "method1": m1_summary,
            "method2": m2_summary,
        }

    # Strip old camera_refined only if re-running Method 1
    raw_recs = []
    for r in recs:
        rc = dict(r)
        if run_m1:
            rc.pop("camera_refined", None)
        raw_recs.append(rc)

    sm_cams = smooth_cameras_shot_aware(raw_recs)
    static_shot = _is_static_shot(sm_cams)
    bg_bgr = compute_static_median_background(img_paths, max_samples=25) if static_shot else None

    m1_summary.setdefault("static_shot", static_shot)
    refined_cams: List[Optional[Dict[str, Any]]] = [None] * len(recs)

    if run_m1:
        if static_shot and bg_bgr is not None:
            first_cam = next((c for c in sm_cams if c is not None), None)
            if first_cam is not None:
                K0, R0, C0 = first_cam
                m1 = refine_camera_with_pitch_lines(
                    bg_bgr, K0, R0, C0,
                    pitch_length=pitch_length,
                    pitch_width=pitch_width,
                    refine_distortion=refine_distortion,
                )
                cam_blk = {
                    "K": np.round(m1["K"], 4).tolist(),
                    "R": np.round(m1["R"], 6).tolist(),
                    "C": np.round(m1["C"], 4).tolist(),
                    "k1": float(m1["k1"]),
                    "k1_source": m1["k1_source"],
                    "radial_validation": m1["radial_validation"],
                    "source": "method1_pitch_line_refiner_static",
                    "accepted": bool(m1["accepted"]),
                    "line_dist_med_px": m1["line_dist_after_px"]["median"],
                    "ridge_dist_med_px": (m1.get("ridge_dist_after_px") or {}).get("inlier_median"),
                }
                # Derive the pixel coefficient from precisely the focal length being serialized.
                focal = 0.5 * (cam_blk["K"][0][0] + cam_blk["K"][1][1])
                cam_blk["k_per_pixel_squared"] = cam_blk["k1"] / (focal * focal)
                for i in range(len(recs)):
                    refined_cams[i] = cam_blk
                m1_summary.update(
                    {k: m1[k] for k in ["accepted", "k1", "k_per_pixel_squared", "line_dist_before_px", "line_dist_after_px", "ridge_dist_after_px", "delta_f_px", "delta_C_m", "delta_rot_deg", "elapsed_ms"]}
                )
                for field in ("k1_source", "radial_validation", "k_per_pixel_squared"):
                    m1_summary[field] = cam_blk[field]
            else:
                m1_summary.update(accepted=False, k1=0.0, k_per_pixel_squared=0.0, k1_source="missing_camera")
        else:
            # Moving broadcast camera: per-frame player-masked chalk-line refinement on keyframes / all frames
            n_acc = 0
            med_after_list = []
            for i, (r, ip, cam_i) in enumerate(zip(recs, img_paths, sm_cams)):
                if cam_i is None:
                    continue
                im = cv2.imread(ip, cv2.IMREAD_COLOR)
                if im is None:
                    continue
                p_boxes = [o["bbox_xyxy"] for o in r.get("objects", []) if o.get("bbox_xyxy")]
                m1 = refine_camera_with_pitch_lines(
                    im, cam_i[0], cam_i[1], cam_i[2],
                    pitch_length=pitch_length, pitch_width=pitch_width,
                    exclude_boxes_xyxy=p_boxes,
                    fix_camera_center=True,
                    refine_distortion=False,
                )
                if m1["accepted"]:
                    n_acc += 1
                    med_after_list.append(m1["line_dist_after_px"]["median"])
                refined_cams[i] = {
                    "K": np.round(m1["K"], 4).tolist(),
                    "R": np.round(m1["R"], 6).tolist(),
                    "C": np.round(m1["C"], 4).tolist(),
                    "source": "method1_pitch_line_refiner_frame",
                    "accepted": bool(m1["accepted"]),
                    "line_dist_med_px": m1["line_dist_after_px"]["median"],
                }
            # Track missing broadcast cameras across midfield PnLCalib dropouts via fixed-tripod LK flow
            prop_info = propagate_missing_cameras_tripod_lk(recs, img_paths, sm_cams, refined_cams)
            m1_summary.update(
                {
                    "n_refined_frames": n_acc,
                    "n_propagated_frames": int(prop_info["n_propagated_frames"]),
                    "prop_step_err_med_px": prop_info["prop_step_err_med_px"],
                    "k1": 0.0,
                    "k_per_pixel_squared": 0.0,
                    "k1_source": "moving_pinhole",
                    "total_frames": len(recs),
                    "line_dist_med_px": round(float(np.median(med_after_list)), 2) if med_after_list else None,
                }
            )

    uv_sub_map: Dict[int, List[float]] = {}
    if run_m2:
        m2 = refine_sequence_ball_centers(recs, img_paths, bg_bgr=bg_bgr, max_shift_px=max_shift_px)
        uv_sub_map = {fid: r["uv_refined"] for fid, r in m2["per_frame"].items() if r["accepted"]}
        m2_summary.update(
            {k: m2[k] for k in ["n_detected", "n_accepted", "accept_rate", "shift_u_mean_px", "shift_v_mean_px", "shift_norm_median_px", "elapsed_ms"]}
        )

    if not dry_run:
        for p_json, r, c_ref in zip(json_paths, recs, refined_cams):
            fid = int(r["frame_id"])
            if run_m1:
                if c_ref is None:
                    # A failed fresh estimate must never resurrect a legacy transform.
                    r.pop("camera_refined", None)
                else:
                    c_ref.update(cache_version=CAMERA_REFINEMENT_VERSION, cache_key=key)
                    if not static_shot:
                        source = "tripod_lk_pinhole" if "tripod_lk" in c_ref["source"] else "moving_pinhole"
                        c_ref.update(k1=0.0, k_per_pixel_squared=0.0, k1_source=source)
                    r["camera_refined"] = c_ref
            if run_m2 and isinstance(r.get("ball"), dict):
                if fid in uv_sub_map:
                    r["ball"]["uv_subpixel"] = [round(float(uv_sub_map[fid][0]), 3), round(float(uv_sub_map[fid][1]), 3)]
                else:
                    r["ball"].pop("uv_subpixel", None)
            p_json.write_text(json.dumps(r, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    return {"sequence_dir": str(seq_dir), "dry_run": dry_run, "method1": m1_summary, "method2": m2_summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Upfront Method 1 (pitch-line cam) + Method 2 (subpixel ball) refiner.")
    ap.add_argument("--sequence-dir", type=Path, required=True)
    ap.add_argument("--pitch-length", type=float, default=105.0)
    ap.add_argument("--pitch-width", type=float, default=68.0)
    ap.add_argument("--max-shift-px", type=float, default=12.0)
    ap.add_argument("--no-method1", action="store_true")
    ap.add_argument("--no-method2", action="store_true")
    ap.add_argument("--force", "--force-refine", action="store_true", help="Recompute even if camera_refined / uv_subpixel already exist.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = refine_sequence_dir(
        args.sequence_dir,
        enable_method1=not args.no_method1,
        enable_method2=not args.no_method2,
        pitch_length=args.pitch_length,
        pitch_width=args.pitch_width,
        max_shift_px=args.max_shift_px,
        skip_if_present=not args.force,
        dry_run=args.dry_run,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
