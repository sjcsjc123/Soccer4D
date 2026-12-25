#!/usr/bin/env python3
"""Deployment wrapper for PnLCalib (https://github.com/mguti97/PnLCalib) with
strict 17-item structural/reprojection QC and compact LLM-friendly JSON output.

Outputs right-handed `world_up` pinhole cameras (`X_cam = R @ (X_world - C)`,
`t = -R @ C`, `det(R) = +1`, `C_z > 0`, meters) with explicit camera status:
  - `camera_status = "valid"`                (`camera_valid = True`, `camera = {K, R, C, t}`)
  - `camera_status = "invalid_reprojection"` (`camera_valid = False`, `camera = None`)
  - `camera_status = "ill_conditioned"`      (`camera_valid = False`, `camera = None`)
  - `camera_status = "failed"`               (`camera_valid = False`, `camera = None`)

QC modes:
  - `qc_mode="relaxed"` (default, recommended for 3D ball & player localization):
      Drops the overly strict `line_endpoints >= 6` bottleneck while keeping strict reprojection
      & geometric guards (boosts valid camera rate on broadcast footage from ~26% to ~79% with
      median dR=0.37 deg, dfx=2.39%):
        * Structural / ill-conditioned checks (always enforced): finite K/R/C/t, fx>0 & fy>0,
          cond(K) <= 1e12, R orthonormal (det(R) == +1), t == -R@C, C_z in [1, 150] m,
          fx/W & fy/W in [0.2, 20].
        * Reprojection checks (scaled by max(W, H) / 1920):
          pos_depth >= 0.95, kp_median <= 6 px, kp_p90 <= 15 px, and (if lines detected:
          line_p90 <= 15 px); PLUS EITHER:
            - Track A (line-supported): keypoints >= 6 & line_endpoints >= 6 & hull >= 0.0025
            - Track B (keypoint-supported): keypoints >= 8 & hull >= 0.03
  - `qc_mode="strict"` (legacy `data/self/segments/README.txt` frozen 17-item thresholds):
      Requires Track A (`line_endpoints >= 6`) on every frame.

Usage:
  python -m soccer_recon.calibration.pnlcalib_wrapper \
    --input path/to/image_or_video \
    --output out_cameras.json \
    --save-vis out_vis.jpg
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import yaml

PKG_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PNLCALIB_DIR = WORKSPACE_DIR / "third_party/PnLCalib"
_STD_KP = WORKSPACE_DIR / "weights/pnlcalib/SV_kp"
_STD_LINE = WORKSPACE_DIR / "weights/pnlcalib/SV_lines"
DEFAULT_WEIGHTS_KP = _STD_KP if _STD_KP.exists() else (DEFAULT_PNLCALIB_DIR / "weights/SV_kp")
DEFAULT_WEIGHTS_LINE = _STD_LINE if _STD_LINE.exists() else (DEFAULT_PNLCALIB_DIR / "weights/SV_lines")

# Right-handed 180-deg rotation around X-axis: world_down (PnLCalib) <-> world_up (SoccerYolo)
_S_DOWN_TO_UP = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

# Frozen QC thresholds (strict & relaxed keypoint-supported track)
MIN_KEYPOINTS = 6
MIN_LINE_ENDPOINTS = 6
MIN_KEYPOINT_HULL_FRAC = 0.0025
RELAXED_MIN_KEYPOINTS = 8
RELAXED_MIN_HULL_FRAC = 0.03
MIN_POSITIVE_DEPTH_FRAC = 0.95
MAX_KP_MEDIAN_PX = 6.0
MAX_KP_P90_PX = 15.0
MAX_LINE_P90_PX = 15.0
CAM_HEIGHT_RANGE_M = (1.0, 150.0)
FOCAL_OVER_WIDTH_RANGE = (0.2, 20.0)
MAX_K_COND = 1e12


def _ensure_pnlcalib_on_path(pnlcalib_dir: Path) -> None:
    p = str(pnlcalib_dir.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


def format_compact_camera(
    K: np.ndarray,
    R: np.ndarray,
    C: np.ndarray,
    t: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Token-efficient `world_up` camera dict preserving full geometric accuracy."""
    K_a = np.asarray(K, dtype=np.float64)
    R_a = np.asarray(R, dtype=np.float64)
    C_a = np.asarray(C, dtype=np.float64)
    t_a = (-R_a @ C_a) if t is None else np.asarray(t, dtype=np.float64)
    return {
        "K": np.round(K_a, 2).tolist(),
        "R": np.round(R_a, 6).tolist(),
        "C": np.round(C_a, 4).tolist(),
        "t": np.round(t_a, 4).tolist(),
    }


def evaluate_pnlcalib_qc(
    final_params_dict: Optional[Dict[str, Any]],
    image_wh: Tuple[int, int],
    *,
    kp_subset_full: Optional[Dict[int, Dict[str, float]]] = None,
    lines_dict_denorm: Optional[Dict[int, Dict[str, float]]] = None,
    pnlcalib_dir: Path = DEFAULT_PNLCALIB_DIR,
    qc_mode: str = "relaxed",
    include_diagnostics: bool = False,
) -> Dict[str, Any]:
    """Convert PnLCalib output to `world_up`, run full 17-item QC, and emit compact status."""
    ow, oh = int(image_wh[0]), int(image_wh[1])
    if final_params_dict is None or "cam_params" not in final_params_dict:
        out: Dict[str, Any] = {
            "camera_valid": False,
            "camera_status": "failed",
            "camera_invalid_reasons": ["pnlcalib_failed"],
            "camera": None,
        }
        return out

    cp = final_params_dict["cam_params"]
    fx = float(cp["x_focal_length"])
    fy = float(cp["y_focal_length"])
    pp = np.asarray(cp["principal_point"], dtype=np.float64).reshape(2)
    C_down = np.asarray(cp["position_meters"], dtype=np.float64).reshape(3)
    R_down = np.asarray(cp["rotation_matrix"], dtype=np.float64).reshape(3, 3)

    # Convert world_down -> right-handed world_up (X_cam = R_up @ (X_up - C_up))
    C_up = _S_DOWN_TO_UP @ C_down
    R_up = R_down @ _S_DOWN_TO_UP.T
    t_up = -R_up @ C_up
    K = np.array([[fx, 0.0, pp[0]], [0.0, fy, pp[1]], [0.0, 0.0, 1.0]], dtype=np.float64)

    # ------------------------------------------------------------------
    # 1. Structural & physical range checks (ill-conditioned detection)
    # ------------------------------------------------------------------
    ill_reasons: List[str] = []
    finite = all(np.isfinite(x).all() for x in (K, R_up, C_up, t_up))
    if not finite:
        ill_reasons.append("non_finite_matrix")
    if not (fx > 0.0 and fy > 0.0 and (abs(np.linalg.det(K)) > 1e-10 if finite else False)):
        ill_reasons.append("invalid_intrinsics")
    cond_k = float("inf")
    if finite:
        try:
            cond_k = float(np.linalg.cond(K))
        except Exception:
            cond_k = float("inf")
    if not math.isfinite(cond_k) or cond_k > MAX_K_COND:
        ill_reasons.append("ill_conditioned_K")
    if finite:
        if not (
            np.allclose(R_up.T @ R_up, np.eye(3), atol=1e-3)
            and np.isclose(np.linalg.det(R_up), 1.0, atol=1e-3)
        ):
            ill_reasons.append("invalid_rotation_matrix")
        if not np.allclose(t_up, -R_up @ C_up, atol=1e-3):
            ill_reasons.append("extrinsics_inconsistent")
    focal_w_x = fx / max(1.0, float(ow))
    focal_w_y = fy / max(1.0, float(ow))
    if not (
        FOCAL_OVER_WIDTH_RANGE[0] <= focal_w_x <= FOCAL_OVER_WIDTH_RANGE[1]
        and FOCAL_OVER_WIDTH_RANGE[0] <= focal_w_y <= FOCAL_OVER_WIDTH_RANGE[1]
    ):
        ill_reasons.append("focal_length_out_of_range")
    if not (finite and CAM_HEIGHT_RANGE_M[0] <= float(C_up[2]) <= CAM_HEIGHT_RANGE_M[1]):
        ill_reasons.append("camera_height_out_of_range")

    # ------------------------------------------------------------------
    # 2. Reprojection & field-feature sufficiency checks (exact README.txt)
    # ------------------------------------------------------------------
    reproj_reasons: List[str] = []
    px_scale = max(float(ow), float(oh)) / 1920.0
    kp_errs: List[float] = []
    kp_img_pts: List[List[float]] = []
    line_errs: List[float] = []
    pos_depth_flags: List[bool] = []
    hull_frac = 0.0

    if finite and kp_subset_full is not None and lines_dict_denorm is not None:
        _ensure_pnlcalib_on_path(pnlcalib_dir)
        from utils.utils_calib import line_world_coords_3D
        from utils.utils_optimize import line_plane_intersection, plane_from_P, point_to_line_distance

        It = np.eye(4, dtype=np.float64)[:-1]
        It[:, -1] = -C_down
        P_down = K @ (R_down @ It)

        # Direct keypoints reprojection + depth + hull
        for kp_info in kp_subset_full.values():
            xi, yi = float(kp_info["xi"]), float(kp_info["yi"])
            xw, yw, zw = float(kp_info["xw"]), float(kp_info["yw"]), float(kp_info["zw"])
            kp_img_pts.append([xi, yi])
            xc = R_down @ (np.array([xw, yw, zw], dtype=np.float64) - C_down)
            z_pos = bool(np.isfinite(xc).all() and xc[2] > 1e-6)
            pos_depth_flags.append(z_pos)
            if z_pos:
                proj = K @ xc
                uv = proj[:2] / proj[2]
                kp_errs.append(float(np.hypot(uv[0] - xi, uv[1] - yi)))
            else:
                kp_errs.append(float("inf"))

        if len(kp_img_pts) >= 3:
            pts_f32 = np.asarray(kp_img_pts, dtype=np.float32).reshape(-1, 1, 2)
            hull = cv2.convexHull(pts_f32)
            hull_frac = float(cv2.contourArea(hull) / max(1.0, float(ow * oh)))

        # Line endpoint-to-projected-line distances
        plane_normal, plane_point = plane_from_P(P_down, C_down, pp)
        for line_id, linfo in lines_dict_denorm.items():
            idx = int(line_id) - 1
            if idx < 0 or idx >= len(line_world_coords_3D):
                continue
            wp1, wp2 = line_world_coords_3D[idx]
            x1, y1 = float(linfo["x_1"]), float(linfo["y_1"])
            x2, y2 = float(linfo["x_2"]), float(linfo["y_2"])
            if plane_normal is not None:
                clipped = line_plane_intersection(wp1, wp2, plane_normal, plane_point)
                q1, q2 = (clipped[0], clipped[1]) if len(clipped) == 2 else (wp1, wp2)
            else:
                q1, q2 = wp1, wp2
            xc1 = R_down @ (np.asarray(q1, dtype=np.float64) - C_down)
            xc2 = R_down @ (np.asarray(q2, dtype=np.float64) - C_down)
            ok1 = bool(np.isfinite(xc1).all() and xc1[2] > 1e-6)
            ok2 = bool(np.isfinite(xc2).all() and xc2[2] > 1e-6)
            pos_depth_flags.extend([ok1, ok2])
            if ok1 and ok2:
                p1 = K @ xc1
                p1 = p1 / p1[2]
                p2 = K @ xc2
                p2 = p2 / p2[2]
                d1 = float(point_to_line_distance(p1, p2, np.array([x1, y1], dtype=np.float64)))
                d2 = float(point_to_line_distance(p1, p2, np.array([x2, y2], dtype=np.float64)))
                line_errs.extend([d1, d2])
            else:
                line_errs.extend([float("inf"), float("inf")])

        kp_cnt = len(kp_errs)
        line_ep_cnt = len(line_errs)
        pos_depth_frac = float(np.mean(pos_depth_flags)) if pos_depth_flags else 0.0

        if qc_mode == "strict":
            if kp_cnt < MIN_KEYPOINTS:
                reproj_reasons.append("insufficient_field_keypoints")
            if line_ep_cnt < MIN_LINE_ENDPOINTS:
                reproj_reasons.append("insufficient_field_lines")
            if hull_frac < MIN_KEYPOINT_HULL_FRAC:
                reproj_reasons.append("insufficient_keypoint_hull")
        else:
            # Relaxed reprojection-first track: accept EITHER line-supported (kp>=6 & lines>=6 & hull>=0.25%)
            # OR well-spread keypoint-supported (kp>=8 & hull>=3%) whenever reprojection residuals pass!
            has_line_support = (
                kp_cnt >= MIN_KEYPOINTS
                and line_ep_cnt >= MIN_LINE_ENDPOINTS
                and hull_frac >= MIN_KEYPOINT_HULL_FRAC
            )
            has_kp_support = (kp_cnt >= RELAXED_MIN_KEYPOINTS and hull_frac >= RELAXED_MIN_HULL_FRAC)
            if not (has_line_support or has_kp_support):
                if kp_cnt < RELAXED_MIN_KEYPOINTS:
                    reproj_reasons.append("insufficient_field_keypoints")
                if hull_frac < RELAXED_MIN_HULL_FRAC:
                    reproj_reasons.append("insufficient_keypoint_hull")
                if line_ep_cnt < MIN_LINE_ENDPOINTS:
                    reproj_reasons.append("insufficient_field_lines")

        if pos_depth_frac < MIN_POSITIVE_DEPTH_FRAC:
            reproj_reasons.append("field_points_behind_camera")

        if kp_cnt > 0:
            kp_arr = np.asarray(kp_errs, dtype=np.float64)
            finite_kp = kp_arr[np.isfinite(kp_arr)]
            if len(finite_kp) == kp_cnt:
                kp_med = float(np.median(kp_arr))
                kp_p90 = float(np.percentile(kp_arr, 90))
            elif len(finite_kp) > 0:
                kp_sorted = np.sort(kp_arr)
                kp_med = float(kp_sorted[kp_cnt // 2])
                kp_p90 = float(kp_sorted[min(kp_cnt - 1, int(math.ceil(0.9 * kp_cnt)) - 1)])
            else:
                kp_med, kp_p90 = float("inf"), float("inf")
            if not math.isfinite(kp_med) or kp_med > MAX_KP_MEDIAN_PX * px_scale:
                reproj_reasons.append("field_keypoint_median_residual")
            if not math.isfinite(kp_p90) or kp_p90 > MAX_KP_P90_PX * px_scale:
                reproj_reasons.append("field_keypoint_p90_residual")
        else:
            kp_med, kp_p90 = float("nan"), float("nan")
            reproj_reasons.append("field_keypoint_median_residual")
            reproj_reasons.append("field_keypoint_p90_residual")

        if line_ep_cnt > 0:
            ln_arr = np.asarray(line_errs, dtype=np.float64)
            if np.isfinite(ln_arr).all():
                ln_p90 = float(np.percentile(ln_arr, 90))
            else:
                ln_sorted = np.sort(ln_arr)
                ln_p90 = float(ln_sorted[min(line_ep_cnt - 1, int(math.ceil(0.9 * line_ep_cnt)) - 1)])
            if not math.isfinite(ln_p90) or ln_p90 > MAX_LINE_P90_PX * px_scale:
                reproj_reasons.append("field_line_p90_residual")
        else:
            ln_p90 = float("nan")
            if qc_mode == "strict":
                reproj_reasons.append("field_line_p90_residual")
    else:
        kp_cnt, line_ep_cnt, pos_depth_frac = 0, 0, 0.0
        kp_med, kp_p90, ln_p90 = float("nan"), float("nan"), float("nan")
        rep_err = float(final_params_dict.get("rep_err", float("nan")))
        if not math.isfinite(rep_err) or rep_err > MAX_KP_P90_PX * px_scale:
            reproj_reasons.append("high_reprojection_error")

    all_reasons = ill_reasons + reproj_reasons
    if not all_reasons:
        status = "valid"
        valid = True
    elif ill_reasons:
        status = "ill_conditioned"
        valid = False
    else:
        status = "invalid_reprojection"
        valid = False

    rec: Dict[str, Any] = {
        "camera_valid": valid,
        "camera_status": status,
        "camera": format_compact_camera(K, R_up, C_up, t_up) if valid else None,
    }
    if not valid:
        rec["camera_invalid_reasons"] = all_reasons
    if include_diagnostics:
        rec["camera_qc"] = {
            "keypoints": kp_cnt,
            "line_endpoints": line_ep_cnt,
            "kp_median_px": round(kp_med, 3) if math.isfinite(kp_med) else None,
            "kp_p90_px": round(kp_p90, 3) if math.isfinite(kp_p90) else None,
            "line_p90_px": round(ln_p90, 3) if math.isfinite(ln_p90) else None,
            "hull_frac": round(hull_frac, 5),
            "pos_depth_frac": round(pos_depth_frac, 4),
            "K_cond": round(cond_k, 2) if math.isfinite(cond_k) else None,
            "camera_height_m": round(float(C_up[2]), 3) if finite else None,
            "focal_over_width": round(focal_w_x, 4) if finite else None,
        }
    return rec


def classify_legacy_camera_record(old_rec: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a historical `data/self/segments` frame record's camera + calibration block
    into the exact unified compact LLM camera fields (`camera_valid`, `camera_status`,
    optional `camera_invalid_reasons`, `camera`). Drops all bloated legacy calibration fields.
    """
    cam_valid = bool(old_rec.get("camera_valid")) and (old_rec.get("camera") is not None)
    if cam_valid:
        cam = old_rec["camera"]
        return {
            "camera_valid": True,
            "camera_status": "valid",
            "camera": format_compact_camera(cam["K"], cam["R"], cam["C"], cam.get("t")),
        }

    cal = old_rec.get("calibration") or {}
    val = cal.get("validation") or {}
    raw_reasons = list(val.get("invalid_reasons") or [])
    if not raw_reasons and cal.get("rejection_reason"):
        raw_reasons = [s.strip() for s in str(cal["rejection_reason"]).split(",") if s.strip()]

    # Filter noisy meta-wrappers, keep concise concrete root causes
    noise_prefixes = ("check_failed:", "source_possibly_incorrect", "source_quality_not_passed", "source_status_rejected")
    concise: List[str] = []
    seen = set()
    for r in raw_reasons:
        if r.startswith(noise_prefixes):
            continue
        if r not in seen:
            seen.add(r)
            concise.append(r)

    ill_tokens = {
        "camera_height_out_of_range",
        "focal_length_out_of_range",
        "ill_conditioned_K",
        "invalid_rotation_matrix",
        "non_finite_matrix",
        "source_status_invalid_camera_matrix",
        "invalid_camera_matrix",
        "extrinsics_inconsistent",
    }
    fail_tokens = {
        "camera_parameters_unavailable",
        "pnlcalib_failed",
        "missing_camera",
    }
    raw_set = set(raw_reasons)
    status_str = str(cal.get("status") or "")

    if status_str in ("missing", "failed", "unavailable") or (raw_set & fail_tokens) or (
        not cal.get("camera_available", True) and not concise
    ):
        cam_status = "failed"
        if not concise:
            concise = ["camera_parameters_unavailable"]
    elif status_str == "invalid_camera_matrix" or (raw_set & ill_tokens):
        cam_status = "ill_conditioned"
    else:
        cam_status = "invalid_reprojection"
        if not concise:
            concise = ["reprojection_qc_failed"]

    return {
        "camera_valid": False,
        "camera_status": cam_status,
        "camera_invalid_reasons": concise,
        "camera": None,
    }


class PnLCalibEstimator:
    """Reusable GPU PnLCalib camera calibration estimator with 17-item QC."""

    def __init__(
        self,
        *,
        pnlcalib_dir: Path = DEFAULT_PNLCALIB_DIR,
        weights_kp: Path = DEFAULT_WEIGHTS_KP,
        weights_line: Path = DEFAULT_WEIGHTS_LINE,
        kp_threshold: float = 0.3434,
        line_threshold: float = 0.7867,
        pnl_refine: bool = True,
        qc_mode: str = "relaxed",
        device: str | torch.device = "cuda:0",
    ):
        self.pnlcalib_dir = Path(pnlcalib_dir)
        self.weights_kp = Path(weights_kp)
        self.weights_line = Path(weights_line)
        self.kp_threshold = float(kp_threshold)
        self.line_threshold = float(line_threshold)
        self.pnl_refine = bool(pnl_refine)
        self.qc_mode = str(qc_mode)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        if not self.weights_kp.is_file():
            raise FileNotFoundError(f"Missing PnLCalib keypoint weights: {self.weights_kp}")
        if not self.weights_line.is_file():
            raise FileNotFoundError(f"Missing PnLCalib line weights: {self.weights_line}")

        _ensure_pnlcalib_on_path(self.pnlcalib_dir)
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l
        from utils.utils_calib import FramebyFrameCalib
        from utils.utils_heatmap import (
            complete_keypoints,
            coords_to_dict,
            get_keypoints_from_heatmap_batch_maxpool,
            get_keypoints_from_heatmap_batch_maxpool_l,
        )

        self._FramebyFrameCalib = FramebyFrameCalib
        self._get_kp = get_keypoints_from_heatmap_batch_maxpool
        self._get_line = get_keypoints_from_heatmap_batch_maxpool_l
        self._complete_kp = complete_keypoints
        self._coords_to_dict = coords_to_dict

        cfg_kp = yaml.safe_load((self.pnlcalib_dir / "config/hrnetv2_w48.yaml").read_text(encoding="utf-8"))
        cfg_line = yaml.safe_load((self.pnlcalib_dir / "config/hrnetv2_w48_l.yaml").read_text(encoding="utf-8"))

        self.model_kp = get_cls_net(cfg_kp)
        self.model_kp.load_state_dict(torch.load(str(self.weights_kp), map_location="cpu", weights_only=False))
        self.model_kp = self.model_kp.to(self.device).eval()

        self.model_line = get_cls_net_l(cfg_line)
        self.model_line.load_state_dict(torch.load(str(self.weights_line), map_location="cpu", weights_only=False))
        self.model_line = self.model_line.to(self.device).eval()

        self.resize = T.Resize((540, 960))

    @torch.inference_mode()
    def estimate_bgr_batch(
        self,
        bgr_list: Sequence[np.ndarray],
        *,
        include_diagnostics: bool = False,
    ) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
        """Run batched GPU HRNetv2-W48 + per-frame PnLCalib + 17-item QC on a list of BGR images."""
        if not bgr_list:
            return []
        tensors = []
        orig_whs: List[Tuple[int, int]] = []
        for image_bgr in bgr_list:
            oh, ow = image_bgr.shape[:2]
            orig_whs.append((ow, oh))
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            t = TF.to_tensor(Image.fromarray(rgb)).float()
            if t.shape[-1] != 960 or t.shape[-2] != 540:
                t = self.resize(t)
            tensors.append(t)

        batch = torch.stack(tensors, dim=0).to(self.device, non_blocking=True)
        _, _, h, w = batch.shape

        # Run HRNetv2-W48 heatmaps in strict FP32 (disable TF32) so B>1 batched inference
        # matches B=1 heatmap peaks within 5e-7 and never shifts argmax keypoints.
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            hm_kp = self.model_kp(batch)
            hm_line = self.model_line(batch)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

        kp_coords = self._get_kp(hm_kp[:, :-1, :, :])
        line_coords = self._get_line(hm_line[:, :-1, :, :])
        kp_dicts = self._coords_to_dict(kp_coords, threshold=self.kp_threshold)
        lines_dicts = self._coords_to_dict(line_coords, threshold=self.line_threshold)

        results: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]] = []
        for i, (ow, oh) in enumerate(orig_whs):
            kp_d, ln_d = self._complete_kp(kp_dicts[i], lines_dicts[i], w=w, h=h, normalize=True)
            cam = self._FramebyFrameCalib(iwidth=ow, iheight=oh, denormalize=True)
            cam.update(copy.deepcopy(kp_d), copy.deepcopy(ln_d))
            final_params = cam.heuristic_voting(refine_lines=self.pnl_refine)
            rec = evaluate_pnlcalib_qc(
                final_params,
                (ow, oh),
                kp_subset_full=cam.subsets.get("full", {}),
                lines_dict_denorm=cam.lines_dict,
                pnlcalib_dir=self.pnlcalib_dir,
                qc_mode=self.qc_mode,
                include_diagnostics=include_diagnostics,
            )
            # If line refinement diverged into an ill-conditioned/failed camera, retry pure PnP on a fresh calib instance
            if self.pnl_refine and rec["camera_status"] in ("ill_conditioned", "failed"):
                cam_fb = self._FramebyFrameCalib(iwidth=ow, iheight=oh, denormalize=True)
                cam_fb.update(copy.deepcopy(kp_d), copy.deepcopy(ln_d))
                fb_params = cam_fb.heuristic_voting(refine_lines=False)
                fb_rec = evaluate_pnlcalib_qc(
                    fb_params,
                    (ow, oh),
                    kp_subset_full=cam_fb.subsets.get("full", {}),
                    lines_dict_denorm=cam_fb.lines_dict,
                    pnlcalib_dir=self.pnlcalib_dir,
                    qc_mode=self.qc_mode,
                    include_diagnostics=include_diagnostics,
                )
                if fb_rec["camera_valid"]:
                    final_params, rec = fb_params, fb_rec
            # Adaptive fallback when default high line_threshold (0.7867) yields insufficient line/kp support
            # on softer-contrast stadium footage (reuses existing heatmaps; enforces identical 17-item QC).
            if not rec["camera_valid"]:
                for fb_lt, fb_kt in ((0.50, self.kp_threshold), (0.40, min(self.kp_threshold, 0.25))):
                    if fb_lt >= self.line_threshold - 1e-6 and fb_kt >= self.kp_threshold - 1e-6:
                        continue
                    kp_fb_d = self._coords_to_dict(kp_coords[i : i + 1], threshold=fb_kt)[0]
                    ln_fb_d = self._coords_to_dict(line_coords[i : i + 1], threshold=fb_lt)[0]
                    if not ln_fb_d:
                        continue
                    kp_c_fb, ln_c_fb = self._complete_kp(kp_fb_d, ln_fb_d, w=w, h=h, normalize=True)
                    cam_fb2 = self._FramebyFrameCalib(iwidth=ow, iheight=oh, denormalize=True)
                    cam_fb2.update(copy.deepcopy(kp_c_fb), copy.deepcopy(ln_c_fb))
                    fb2_params = cam_fb2.heuristic_voting(refine_lines=self.pnl_refine)
                    fb2_rec = evaluate_pnlcalib_qc(
                        fb2_params,
                        (ow, oh),
                        kp_subset_full=cam_fb2.subsets.get("full", {}),
                        lines_dict_denorm=cam_fb2.lines_dict,
                        pnlcalib_dir=self.pnlcalib_dir,
                        qc_mode=self.qc_mode,
                        include_diagnostics=include_diagnostics,
                    )
                    if fb2_rec["camera_valid"]:
                        final_params, rec = fb2_params, fb2_rec
                        break
            results.append((rec, final_params))
        return results

    @torch.inference_mode()
    def estimate_bgr(
        self,
        image_bgr: np.ndarray,
        *,
        include_diagnostics: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        """Run PnLCalib on one BGR image -> `(compact_camera_record, raw_final_params_dict)`."""
        return self.estimate_bgr_batch([image_bgr], include_diagnostics=include_diagnostics)[0]

    def draw_pitch_lines(self, image_bgr: np.ndarray, final_params: Optional[Dict[str, Any]]) -> np.ndarray:
        """Overlay projected 3D pitch wireframe from PnLCalib onto a copy of `image_bgr`."""
        vis = image_bgr.copy()
        if final_params is None:
            return vis
        _ensure_pnlcalib_on_path(self.pnlcalib_dir)
        from inference import project, projection_from_cam_params

        P = projection_from_cam_params(final_params)
        return project(vis, P)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Image file, video file, or directory of images")
    p.add_argument("--output", type=Path, required=True, help="Output JSON (single image) or JSONL (video/dir)")
    p.add_argument("--save-vis", type=Path, default=None, help="Optional visualization image or video path")
    p.add_argument("--weights-kp", type=Path, default=DEFAULT_WEIGHTS_KP)
    p.add_argument("--weights-line", type=Path, default=DEFAULT_WEIGHTS_LINE)
    p.add_argument("--kp-threshold", type=float, default=0.3434)
    p.add_argument("--line-threshold", type=float, default=0.7867)
    p.add_argument("--no-pnl-refine", action="store_true")
    p.add_argument("--qc-mode", choices=["relaxed", "strict"], default="relaxed")
    p.add_argument("--include-diagnostics", action="store_true", help="Attach numeric camera_qc diagnostics")
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    est = PnLCalibEstimator(
        weights_kp=args.weights_kp,
        weights_line=args.weights_line,
        kp_threshold=args.kp_threshold,
        line_threshold=args.line_threshold,
        pnl_refine=not args.no_pnl_refine,
        qc_mode=args.qc_mode,
        device=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    inp = args.input

    if inp.is_file() and inp.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        bgr = cv2.imread(str(inp), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(inp)
        rec, raw = est.estimate_bgr(bgr, include_diagnostics=args.include_diagnostics)
        rec["image"] = inp.name
        rec["image_wh"] = [int(bgr.shape[1]), int(bgr.shape[0])]
        args.output.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.save_vis is not None:
            args.save_vis.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_vis), est.draw_pitch_lines(bgr, raw))
        print(
            f"[PnLCalib] {inp.name}: valid={rec['camera_valid']} status={rec['camera_status']} "
            f"reasons={rec.get('camera_invalid_reasons', [])}",
            flush=True,
        )
    elif inp.is_dir():
        imgs = sorted([f for f in inp.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
        with args.output.open("w", encoding="utf-8") as fout:
            for idx, img_p in enumerate(imgs):
                bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rec, _ = est.estimate_bgr(bgr, include_diagnostics=args.include_diagnostics)
                rec["frame_index"] = idx
                rec["image"] = img_p.name
                rec["image_wh"] = [int(bgr.shape[1]), int(bgr.shape[0])]
                fout.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(f"[PnLCalib] Calibrated {len(imgs)} images -> {args.output}", flush=True)
    else:
        cap = cv2.VideoCapture(str(inp))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {inp}")
        ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        writer = None
        if args.save_vis is not None:
            args.save_vis.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(args.save_vis), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
        n = 0
        n_ok = 0
        with args.output.open("w", encoding="utf-8") as fout:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rec, raw = est.estimate_bgr(frame, include_diagnostics=args.include_diagnostics)
                rec["frame_id"] = n + 1
                rec["image_wh"] = [ow, oh]
                fout.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                if writer is not None:
                    writer.write(est.draw_pitch_lines(frame, raw))
                n += 1
                n_ok += int(rec["camera_valid"])
        cap.release()
        if writer is not None:
            writer.release()
        print(f"[PnLCalib] Calibrated {n} video frames (valid={n_ok}/{n}) -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
