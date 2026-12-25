"""YOLOH-V3-aligned causal monocular ball-height head and geometry utilities for soccer_yolo.

Aligns architecture, feature construction, ray geometry, loss, and metrics with:
  football-petr-broadcast184140-20261107/run_yoloh_v3.py
  (experiments/yolo_hight_full/v3/models_residual.py, v2/model_v2.py,
   v2/features_v2.py, v2/metrics_v2.py, v2/predict_v2.py)

Key design for frozen SoccerYolo (`last.pt`):
- The SoccerYolo detector (YOLO11x-P2/4..P5/32) and 3D human mesh_head stay 100% FROZEN.
- `extract_ball_frame_features()` deterministically extracts top-K=3 ball candidates and
  multi-scale RoIAlign FPN descriptors (P2 tight 1x1, P2 4x-expanded 3x3 shadow/context grid,
  P3 expanded 1x1, P4 expanded 1x1, and P5 global scene GAP) — zero trainable weights, so
  per-frame features can be cached once and reused across epochs/seeds/ablations.
- `BallHeightHead` contains:
    1) A compact factorized trainable visual stem mapping raw frozen FPN RoI tensors to
       256-dim ball-local & 256-dim scene tokens (preserving exact 3x3 spatial shadow layout
       around the ball while sharing channel projection across the 9 grid cells).
    2) The exact YOLOH-V3 residual temporal head (`HeightV2` + `models_residual.HeightModel`):
       LayerNorm(518)->MLP visual branch, explicit current world-ray geometry MLP (6->32->32),
       2-layer causal GRU over 25 frames (25 Hz, 0.96 s span) combining visual tokens (32-dim)
       + causal track/geometry features (23-dim), training history/geometry dropout with pair
       masking, `history_geometry=False` / `fresh=True` clean V3 options, and zero-initialized
       inverse-softplus residual height output.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, roi_align

GEOMETRY_NAMES: List[str] = [
    "q_x/60",
    "q_y/40",
    "a_x/5",
    "a_y/5",
    "camera_z/30",
    "geometry_valid",
]

HISTORY_NAMES: List[str] = GEOMETRY_NAMES + [
    "relative_q_x/20",
    "relative_q_y/20",
    "dq_x_dt/50",
    "dq_y_dt/50",
    "da_x_dt/5",
    "da_y_dt/5",
    "uv_x/W",
    "uv_y/H",
    "du_dt",
    "dv_dt",
    "score",
    "prior_height/5",
    "relative_time",
    "previous_gap",
    "pair_geometry_valid",
    "pair_visual_valid",
    "candidate_valid",
]


SCALE_FEATURE_NAMES: Tuple[str, ...] = (
    "fx/W",
    "fy/H",
    "cx/W",
    "cy/H",
    "camera_z/30",
    "ground_camera_depth/200",
    "ground_expected_width_px/20",
    "ground_expected_height_px/20",
    "observed_width_px/20",
    "observed_height_px/20",
    "log_width_observed_over_expected",
    "log_height_observed_over_expected",
    "bbox_elongation",
    "score",
    "camera_valid",
    "scale_valid",
)
SCALE_FEATURE_DIM: int = len(SCALE_FEATURE_NAMES)
BALL_DIAMETER_M: float = 0.22
DEFAULT_CROP_SIZES: Tuple[int, int] = (96, 384)
DEFAULT_CROP_OUTPUT_SIZE: int = 96
DEFAULT_CROP_FPN_INPUT_SIZE: int = 256
DEFAULT_CROP_PADDING_BGR: Tuple[int, int, int] = (114, 114, 114)


def default_ball_height_config() -> Dict[str, Any]:
    """YOLOH-V3-aligned (`clean_temporal_fresh25`) default config with crop bypass."""
    return {
        "input_shape": [736, 1280],
        "fps": 25.0,
        "window_frames": 25,
        "candidates": 3,
        "candidate_score": 0.02,
        "candidate_nms_iou": 0.50,
        "detection_score": 0.10,
        "match_center_px": 8.0,
        "minimum_ray_vertical": 0.01,
        "missing_prediction_penalty_m": 20.0,
        "model": "residual",
        "variant": "temporal",
        "use_temporal": True,
        "loss": "mae3d",
        "history_geometry": False,
        "fresh": True,
        "hidden_dim": 128,
        "embed_dim": 256,
        "dropout": 0.2,
        "history_dropout": 0.1,
        "geometry_dropout": 0.1,
        "use_crop_bypass": True,
        "crop_mode": "frozen_fpn",
        "crop_sizes": list(DEFAULT_CROP_SIZES),
        "crop_output_size": DEFAULT_CROP_FPN_INPUT_SIZE,
        "crop_embed_dim": 64,
        "crop_dropout": 0.20,
        "crop_aug": True,
        "use_scale_features": True,
        "epochs": 65,
        "patience": 15,
        "batch_size": 512,
        "lr": 5e-4,
        "weight_decay": 5e-3,
        "clip_grad_norm": 10.0,
        "prior_init_m": 0.2,
    }


def crop_fpn_spec(fpn_channels: Sequence[int]) -> Tuple[int, int, int, int, int]:
    """Return `(c0, c1, c2, c_last, raw_crop_fpn_dim)` per crop scale for frozen SoccerYolo FPN."""
    ch = [int(c) for c in fpn_channels]
    assert len(ch) >= 3, f"Expected >= 3 FPN levels, got {ch}"
    c0, c1, c2, c_last = ch[0], ch[1], ch[2], ch[-1]
    # p2_center_3x3 (9*c0) + p2_tight (c0) + p2_global (c0)
    # + p3_vert_4 (4*c1) + p3_center_half (c1) + p3_global (c1)
    # + p4_center_half (c2) + p4_global (c2) + p5_global (c_last)
    raw_crop_dim = 11 * c0 + 6 * c1 + 2 * c2 + c_last
    return c0, c1, c2, c_last, raw_crop_dim


@torch.no_grad()
def extract_ball_crop_features(
    fpn_feats: Sequence[torch.Tensor],
    num_scales: int = 2,
) -> torch.Tensor:
    """Pool frozen SoccerYolo FPN pyramids on multi-scale ball crops -> `[B, num_scales, D]`.

    Aligned with YOLOH V3 `cache_crops.py:extract_crop_descriptors` and enhanced with a
    4-row vertical strip pool on P3 (`above / ball / near-below / far-below`) to capture
    detached airborne shadows and player/pitch-horizon reference across unseen stadiums.
    """
    p0 = fpn_feats[0].float()
    p1 = fpn_feats[1].float()
    p2 = fpn_feats[2].float()
    p_last = fpn_feats[-1].float()
    bs_s = p0.shape[0]
    assert bs_s % num_scales == 0, f"Expected batch multiple of {num_scales}, got {bs_s}"
    b = bs_s // num_scales

    def _center(feat: torch.Tensor, frac: float) -> torch.Tensor:
        fh, fw = feat.shape[-2:]
        rh = max(1, int(round(fh * frac * 0.5)))
        rw = max(1, int(round(fw * frac * 0.5)))
        return feat[..., fh // 2 - rh : fh // 2 + rh, fw // 2 - rw : fw // 2 + rw]

    blocks = [
        F.adaptive_avg_pool2d(_center(p0, 0.5), (3, 3)).flatten(1),
        _center(p0, 0.125).mean(dim=(-2, -1)),
        p0.mean(dim=(-2, -1)),
        F.adaptive_avg_pool2d(p1, (4, 1)).flatten(1),
        _center(p1, 0.5).mean(dim=(-2, -1)),
        p1.mean(dim=(-2, -1)),
        _center(p2, 0.5).mean(dim=(-2, -1)),
        p2.mean(dim=(-2, -1)),
        p_last.mean(dim=(-2, -1)),
    ]
    return torch.cat(blocks, dim=-1).reshape(b, num_scales, -1)


def raw_local_spec(fpn_channels: Sequence[int]) -> Tuple[int, int, int, int, int]:
    """Return `(c0, c1, c2, c_last, raw_local_dim)` for 4-level P2 or 3-level P3 FPN."""
    ch = [int(c) for c in fpn_channels]
    assert len(ch) >= 3, f"Expected >= 3 FPN levels, got {ch}"
    c0, c1, c2, c_last = ch[0], ch[1], ch[2], ch[-1]
    raw_local_dim = c0 + 9 * c0 + c1 + c2
    return c0, c1, c2, c_last, raw_local_dim


def scene_descriptor(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Conservative visual descriptor (64x36 thumbnail + 16x8 L1-normalized HSV hist)."""
    small = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
    return small.astype(np.uint8), hist.reshape(-1).astype(np.float32)


def make_ball_crops(
    image_bgr: np.ndarray,
    centre_xy: Sequence[float],
    *,
    sizes: Sequence[int] = DEFAULT_CROP_SIZES,
    output_size: int = DEFAULT_CROP_OUTPUT_SIZE,
    padding_bgr: Tuple[int, int, int] = DEFAULT_CROP_PADDING_BGR,
) -> np.ndarray:
    """Extract multi-scale original-pixel square crops centered on predicted ball `(cx, cy)`.

    Maps subpixel `(cx, cy)` exactly to output pixel center `(output_size - 1) / 2` with
    constant boundary padding (aligned with YOLOH V3 `cache_crops.py:make_ball_crops`, zero
    GT leakage). Uses `INTER_AREA` when downsampling (prevents aliasing of faint shadows on
    turf) and `INTER_LINEAR` otherwise.

    Returns contiguous `[len(sizes), 3, output_size, output_size]` uint8 RGB array.
    """
    out_sz = int(output_size)
    cx, cy = float(centre_xy[0]), float(centre_xy[1])
    if not (np.isfinite(cx) and np.isfinite(cy)):
        return np.full((len(sizes), 3, out_sz, out_sz), int(padding_bgr[0]), dtype=np.uint8)

    crops: List[np.ndarray] = []
    mid = 0.5 * (out_sz - 1)
    for size in sizes:
        scale = float(out_sz) / float(size)
        mat = np.array(
            [[scale, 0.0, mid - scale * cx], [0.0, scale, mid - scale * cy]],
            dtype=np.float32,
        )
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        crop_bgr = cv2.warpAffine(
            image_bgr,
            mat,
            (out_sz, out_sz),
            flags=interp,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=padding_bgr,
        )
        crop_rgb = crop_bgr[:, :, ::-1]
        crops.append(np.ascontiguousarray(crop_rgb.transpose(2, 0, 1)))
    return np.ascontiguousarray(np.stack(crops, axis=0), dtype=np.uint8)


def compute_scale_features(
    boxes_xyxy: np.ndarray,
    image_wh: np.ndarray,
    scores: np.ndarray,
    camera_valid: np.ndarray,
    K: Optional[np.ndarray] = None,
    R: Optional[np.ndarray] = None,
    C: Optional[np.ndarray] = None,
    *,
    q: Optional[np.ndarray] = None,
    candidate_valid: Optional[np.ndarray] = None,
    geometry_valid: Optional[np.ndarray] = None,
    minimum_ray_vertical: float = 0.01,
) -> np.ndarray:
    """Exact port of YOLOH V3 `scale_features.py`: 16-dim analytic camera/ball scale cues.

    Strictly isolates rejected cameras: rows with `camera_valid=False` never read `K/R/C/q`
    and receive exact zeros in all camera-dependent columns and validity flags.
    """
    box = np.asarray(boxes_xyxy, dtype=np.float64)
    if box.ndim < 1 or box.shape[-1] != 4:
        raise ValueError("boxes_xyxy must end in 4 original-pixel coordinates")
    shape = box.shape[:-1]
    n = int(np.prod(shape)) if shape else 1
    box = box.reshape(n, 4)

    def _bc(val: Any, suffix: Tuple[int, ...] = (), dtype: Any = np.float64) -> np.ndarray:
        return np.broadcast_to(np.asarray(val, dtype=dtype), shape + suffix).reshape((n,) + suffix)

    wh = _bc(image_wh, (2,))
    score = _bc(scores)
    passed = _bc(camera_valid, dtype=bool)
    cand = np.ones(n, dtype=bool) if candidate_valid is None else _bc(candidate_valid, dtype=bool)
    widths = box[:, 2:] - box[:, :2]
    image_ok = np.isfinite(wh).all(-1) & (wh > 0).all(-1)
    observed = cand & image_ok & np.isfinite(box).all(-1) & (widths > 0).all(-1)

    out = np.zeros((n, SCALE_FEATURE_DIM), dtype=np.float32)
    ids = np.flatnonzero(observed)
    if len(ids):
        out[ids, 8:10] = (widths[ids] / 20.0).astype(np.float32)
        out[ids, 12] = np.clip(widths[ids].max(-1) / widths[ids].min(-1), 1.0, 20.0).astype(np.float32)
    score_ok = cand & np.isfinite(score)
    out[score_ok, 13] = np.clip(score[score_ok], 0.0, 1.0).astype(np.float32)

    cam_ids = np.flatnonzero(passed & image_ok)
    if not len(cam_ids):
        return out.reshape(shape + (SCALE_FEATURE_DIM,))
    if K is None or R is None or C is None:
        raise ValueError("QC-passed cameras require K, R, and C")

    ks = _bc(K, (3, 3))[cam_ids]
    rs = _bc(R, (3, 3))[cam_ids]
    cs = _bc(C, (3,))[cam_ids]
    finite = np.isfinite(ks).all((1, 2)) & np.isfinite(rs).all((1, 2)) & np.isfinite(cs).all(-1)
    structural = np.zeros(len(cam_ids), dtype=bool)
    good = np.flatnonzero(finite)
    if len(good):
        structural[good] = (
            (ks[good, 0, 0] > 0) & (ks[good, 1, 1] > 0) & (np.abs(np.linalg.det(ks[good])) > 1e-12)
        )
    cam_ids, ks, rs, cs = cam_ids[structural], ks[structural], rs[structural], cs[structural]
    if not len(cam_ids):
        return out.reshape(shape + (SCALE_FEATURE_DIM,))

    out[cam_ids, :4] = np.column_stack(
        (
            ks[:, 0, 0] / wh[cam_ids, 0],
            ks[:, 1, 1] / wh[cam_ids, 1],
            ks[:, 0, 2] / wh[cam_ids, 0],
            ks[:, 1, 2] / wh[cam_ids, 1],
        )
    ).astype(np.float32)
    out[cam_ids, 4] = (cs[:, 2] / 30.0).astype(np.float32)
    out[cam_ids, 14] = 1.0

    take = observed[cam_ids]
    cam_ids, ks, rs, cs = cam_ids[take], ks[take], rs[take], cs[take]
    if len(cam_ids):
        centres = 0.5 * (box[cam_ids, :2] + box[cam_ids, 2:])
        pixels = np.column_stack((centres, np.ones(len(cam_ids), dtype=np.float64)))
        camera_rays = np.linalg.solve(ks, pixels[..., None])[..., 0]
        rays = np.einsum("ni,nij->nj", camera_rays, rs)
        dz = rays[:, 2]
        ok = np.isfinite(rays).all(-1) & (
            np.abs(dz) / np.maximum(np.linalg.norm(rays, axis=-1), 1e-8) >= minimum_ray_vertical
        )
        if geometry_valid is not None:
            ok &= _bc(geometry_valid, dtype=bool)[cam_ids]
        if q is None:
            safe_dz = np.where(ok, dz, 1.0)
            ground_xy = (cs[:, :2] - cs[:, 2:3] * rays[:, :2] / safe_dz[:, None]).astype(np.float32).astype(np.float64)
        else:
            ground_xy = _bc(q, (2,))[cam_ids]
        ok &= np.isfinite(ground_xy).all(-1)
        ground = np.column_stack((np.where(ok[:, None], ground_xy, 0.0), np.zeros(len(cam_ids), dtype=np.float64)))
        depth = np.einsum("ni,ni->n", rs[:, 2, :], ground - cs)
        ok &= np.isfinite(depth) & (depth > 1e-6) & (cs[:, 2] > 0)
        good_ix = np.flatnonzero(ok)
        if len(good_ix):
            sel = cam_ids[good_ix]
            expected = BALL_DIAMETER_M * np.column_stack((ks[good_ix, 0, 0], ks[good_ix, 1, 1])) / depth[good_ix, None]
            out[sel, 5] = (depth[good_ix] / 200.0).astype(np.float32)
            out[sel, 6:8] = (expected / 20.0).astype(np.float32)
            out[sel, 10:12] = np.clip(np.log(widths[sel] / expected), -8.0, 8.0).astype(np.float32)
            out[sel, 15] = 1.0
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite scale feature computed")
    return out.reshape(shape + (SCALE_FEATURE_DIM,))


def camera_is_usable(record: Dict[str, Any]) -> bool:
    """Strict V2/V3 camera gate: rejects missing, unpassed, or ill-conditioned K/R/C."""
    if not record:
        return False
    # Support both YOLOH camera JSONL schema and data/self segment JSON schema
    if "camera_valid" in record:
        if not record.get("camera_valid") or record.get("camera") is None:
            return False
    else:
        if not record.get("camera_available") or not record.get("quality_passed") or record.get("camera") is None:
            return False
    cam = record["camera"]
    try:
        k, r, c = (np.asarray(cam[name], dtype=np.float64) for name in ("K", "R", "C"))
        return bool(
            k.shape == (3, 3)
            and r.shape == (3, 3)
            and c.shape == (3,)
            and all(np.isfinite(x).all() for x in (k, r, c))
            and k[0, 0] > 0
            and k[1, 1] > 0
            and abs(np.linalg.det(k)) > 1e-10
            and np.allclose(r.T @ r, np.eye(3), atol=1e-4)
            and np.isclose(np.linalg.det(r), 1.0, atol=1e-4)
        )
    except (KeyError, TypeError, ValueError):
        return False


def canonical_rays(
    uv: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    C: np.ndarray,
    enabled: np.ndarray,
    minimum_vertical: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute world-up canonical ray parameters `X_xy(h) = q + h * a` in FP64 -> FP32.

    Matches `experiments/yolo_hight_full/v2/features_v2.py:canonical_rays` exactly.
    Convention: `X_cam = R @ (X_world - C)`, world Z-up (meters).
    Only enabled cameras enter matrix inversion.

    Args:
        uv: [N, K, 2] ball centers in original image pixels
        K: [N, 3, 3], R: [N, 3, 3], C: [N, 3]
        enabled: [N] bool camera usability mask
    """
    n, k = uv.shape[:2]
    q = np.zeros((n, k, 2), dtype=np.float32)
    a = np.zeros((n, k, 2), dtype=np.float32)
    dz = np.zeros((n, k), dtype=np.float32)
    valid = np.zeros((n, k), dtype=bool)
    ids = np.flatnonzero(enabled)
    if len(ids):
        pixels = np.concatenate([uv[ids], np.ones((*uv[ids].shape[:2], 1), dtype=np.float32)], axis=-1)
        rays = (
            np.linalg.solve(K[ids].astype(np.float64), pixels.transpose(0, 2, 1)).transpose(0, 2, 1)
            @ R[ids].astype(np.float64)
        )
        z = rays[..., 2]
        ok = np.isfinite(rays).all(-1) & (
            np.abs(z) / np.maximum(np.linalg.norm(rays, axis=-1), 1e-8) >= minimum_vertical
        )
        safez = np.where(ok, z, 1.0)
        aa = rays[..., :2] / safez[..., None]
        qq = C[ids, None, :2].astype(np.float64) - C[ids, None, 2:3].astype(np.float64) * aa
        ok &= np.isfinite(qq).all(-1)
        a[ids] = np.where(ok[..., None], aa, 0.0).astype(np.float32)
        q[ids] = np.where(ok[..., None], qq, 0.0).astype(np.float32)
        dz[ids] = np.where(ok, z, 0.0).astype(np.float32)
        valid[ids] = ok
    return q, a, dz, valid


def ball_world_position(
    height: torch.Tensor,
    q: torch.Tensor,
    a: torch.Tensor,
    dz: torch.Tensor,
    cz: torch.Tensor,
    geometry_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct 3D world ball position `[X, Y, Z]` and forward-ray validity from height `h`."""
    h = height.float()
    xy = q.float() + h[:, None] * a.float()
    xyz = torch.cat([xy, h[:, None]], dim=-1)
    safe_dz = torch.where(dz.abs() > 1e-8, dz.float(), torch.ones_like(dz, dtype=torch.float32))
    forward_ray = ((h - cz.float()) / safe_dz) > 0.0
    valid = geometry_valid.bool() & torch.isfinite(xyz).all(dim=-1) & (h >= 0.0) & forward_ray
    return xyz, valid


@torch.no_grad()
def select_ball_candidates(
    raw_pred: torch.Tensor,
    input_hw: Tuple[int, int],
    *,
    num_candidates: int = 3,
    candidate_score: float = 0.02,
    candidate_nms_iou: float = 0.50,
    ball_class_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select top-K ball candidates from SoccerYolo's decoded eval prediction `[B, 4+nc, A]`.

    Matches `YOLOHeightModel.candidates` in `experiments/yolo_hight_full/model.py`, generalized
    to SoccerYolo's 4 classes (`0=ball, 1=player, 2=goalkeeper, 3=referee`).
    """
    H_in, W_in = int(input_hw[0]), int(input_hw[1])
    B = raw_pred.shape[0]
    dev = raw_pred.device
    boxes = torch.zeros((B, num_candidates, 4), device=dev, dtype=torch.float32)
    boxes[..., 2:] = 1.0
    scores = torch.zeros((B, num_candidates), device=dev, dtype=torch.float32)
    valid = torch.zeros((B, num_candidates), device=dev, dtype=torch.bool)

    pred_f = raw_pred.float()
    for i in range(B):
        cls_probs = pred_f[i, 4:]  # [nc, A]
        ball_p = cls_probs[ball_class_id]
        if cls_probs.shape[0] > 1:
            other_mask = [c for c in range(cls_probs.shape[0]) if c != ball_class_id]
            other_max = cls_probs[other_mask].max(dim=0).values
            eligible = (ball_p >= candidate_score) & (ball_p >= other_max)
        else:
            eligible = ball_p >= candidate_score
        ids = torch.nonzero(eligible, as_tuple=False).flatten()
        if ids.numel() == 0:
            continue
        if ids.numel() > 300:
            topk = ball_p[ids].topk(300).indices
            ids = ids[topk]
        cx, cy, bw, bh = pred_f[i, 0, ids], pred_f[i, 1, ids], pred_f[i, 2, ids], pred_f[i, 3, ids]
        cand = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1)
        cand[:, 0::2].clamp_(0.0, float(W_in))
        cand[:, 1::2].clamp_(0.0, float(H_in))
        keep = (cand[:, 2:] - cand[:, :2]).amin(dim=-1) > 0.0
        if not bool(keep.any()):
            continue
        cand = cand[keep]
        conf = ball_p[ids][keep]
        take = nms(cand, conf, float(candidate_nms_iou))[:num_candidates]
        m = int(take.numel())
        boxes[i, :m] = cand[take]
        scores[i, :m] = conf[take]
        valid[i, :m] = True
    return boxes, scores, valid


@torch.no_grad()
def extract_ball_frame_features(
    fpn_feats: Sequence[torch.Tensor],
    raw_pred: torch.Tensor,
    input_hw: Tuple[int, int],
    *,
    num_candidates: int = 3,
    candidate_score: float = 0.02,
    candidate_nms_iou: float = 0.50,
    ball_class_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """Frozen deterministic per-frame ball candidate & multi-scale FPN RoI feature extraction.

    Returns dict of FP32 tensors:
      - `raw_local`: `[B, K, C0 + 9*C0 + C1 + C2]` (3072 for arch='p2')
      - `raw_scene`: `[B, C_last]` (768 for arch='p2')
      - `boxes`:     `[B, K, 4]` input-coord xyxy
      - `scores`:    `[B, K]` ball confidences
      - `candidate_valid`: `[B, K]` bool
    """
    H_in, W_in = int(input_hw[0]), int(input_hw[1])
    boxes, scores, valid = select_ball_candidates(
        raw_pred,
        input_hw=(H_in, W_in),
        num_candidates=num_candidates,
        candidate_score=candidate_score,
        candidate_nms_iou=candidate_nms_iou,
        ball_class_id=ball_class_id,
    )
    B, K = boxes.shape[:2]
    dev = boxes.device
    batch_ids = torch.arange(B, device=dev, dtype=torch.float32)[:, None].expand(B, K).reshape(-1, 1)
    centers = 0.5 * (boxes[..., :2] + boxes[..., 2:])
    size = (boxes[..., 2:] - boxes[..., :2]).clamp_min(2.0)
    expanded = torch.cat([centers - 2.0 * size, centers + 2.0 * size], dim=-1)

    f0 = fpn_feats[0].float()
    f1 = fpn_feats[1].float()
    f2 = fpn_feats[2].float()
    f_last = fpn_feats[-1].float()

    vecs: List[torch.Tensor] = []
    for feat, region, out_sz in (
        (f0, boxes, 1),
        (f0, expanded, 3),
        (f1, expanded, 1),
        (f2, expanded, 1),
    ):
        rois = torch.cat([batch_ids, region.reshape(-1, 4)], dim=1)
        scale = float(feat.shape[-1]) / float(W_in)
        pooled = roi_align(
            feat,
            rois,
            output_size=out_sz,
            spatial_scale=scale,
            sampling_ratio=2,
            aligned=True,
        )
        vecs.append(pooled.flatten(1))

    raw_local = torch.cat(vecs, dim=1).reshape(B, K, -1)
    raw_scene = f_last.mean(dim=(-2, -1))
    return {
        "raw_local": raw_local,
        "raw_scene": raw_scene,
        "boxes": boxes,
        "scores": scores,
        "candidate_valid": valid,
    }


def make_causal_ball_features(
    raw_local: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    candidate_valid: np.ndarray,
    prior: np.ndarray,
    q: np.ndarray,
    a: np.ndarray,
    dz: np.ndarray,
    C: np.ndarray,
    camera_valid: np.ndarray,
    frame_valid: np.ndarray,
    time_delta: np.ndarray,
    thumb: np.ndarray,
    hist: np.ndarray,
    input_shape: Sequence[int],
    *,
    c0: int = 192,
    c1: int = 384,
    fps: float = 25.0,
) -> Dict[str, np.ndarray]:
    """Exact label-free causal 2D tracking, shot-cut masking, and 23-dim history construction.

    Ported line-for-line from `experiments/yolo_hight_full/v2/features_v2.py:make_features`.
    Inputs are batched windows `[B, T, ...]` with index `-1` as the current frame.
    For visual appearance cosine similarity in backward tracking, uses the compact
    `(P2_tight [c0], P3_exp [c1])` slice of `raw_local` (fast & sharp).
    """
    b, t, k, _ = raw_local.shape
    rows = np.arange(b)
    good = frame_valid.copy()

    # Reset on detected shot cut, preserving only the suffix containing current frame.
    for j in range(1, t):
        bh = np.sqrt(np.maximum(hist[:, j - 1], 0.0) * np.maximum(hist[:, j], 0.0)).sum(-1)
        hd = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(bh, 1.0)))
        pd = np.abs(thumb[:, j].astype(np.float32) - thumb[:, j - 1].astype(np.float32)).mean((1, 2, 3)) / 255.0
        cut = good[:, j - 1] & good[:, j] & (hd > 0.65) & (pd > 0.22)
        good[cut, :j] = False

    wh = np.array([float(input_shape[1]), float(input_shape[0])], dtype=np.float32)
    uv = 0.5 * (boxes[..., :2] + boxes[..., 2:]) / wh  # [B, T, K, 2]

    # Compact appearance vector for backward cosine association: [p2_tight (c0), p3_exp (c1)]
    p3_start = 10 * c0
    p3_end = p3_start + c1

    def _app_vec(frame_feat: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [frame_feat[..., :c0].astype(np.float32), frame_feat[..., p3_start:p3_end].astype(np.float32)],
            axis=-1,
        )

    choices = np.zeros((b, t), dtype=np.int64)
    tracked = np.zeros((b, t), dtype=bool)
    tracked[:, -1] = good[:, -1] & candidate_valid[:, -1, 0]
    refuv = uv[:, -1, 0].copy()
    refvec = _app_vec(raw_local[:, -1, 0])
    reftime = time_delta[:, -1].copy()

    for j in range(t - 2, -1, -1):
        delta = np.linalg.norm(uv[:, j] - refuv[:, None], axis=-1)
        vec = _app_vec(raw_local[:, j])  # [B, K, c0+c1]
        denom = np.maximum(
            np.linalg.norm(vec, axis=-1) * np.linalg.norm(refvec, axis=-1)[:, None],
            1e-6,
        )
        cos = (vec * refvec[:, None]).sum(-1) / denom
        gap = np.maximum((reftime - time_delta[:, j]) * float(fps), 1.0)
        allowed = (
            candidate_valid[:, j]
            & (scores[:, j] >= 0.05)
            & (delta <= np.minimum(0.30, 0.06 + 0.025 * gap[:, None]))
            & good[:, j, None]
        )
        cost = delta + 0.08 * (1.0 - cos) - 0.025 * np.log(np.maximum(scores[:, j], 1e-6))
        cost = np.where(allowed, cost, 1e6)
        pick = cost.argmin(-1)
        ok = allowed[rows, pick]
        choices[:, j] = pick
        tracked[:, j] = ok
        refuv = np.where(ok[:, None], uv[rows, j, pick], refuv)
        refvec = np.where(ok[:, None], vec[rows, pick], refvec)
        reftime = np.where(ok, time_delta[:, j], reftime)

    def _take(arr: np.ndarray) -> np.ndarray:
        return np.take_along_axis(
            arr, choices.reshape(b, t, 1, *([1] * (arr.ndim - 3))), axis=2
        ).squeeze(2)

    uv_tr = _take(uv)
    boxes_tr = _take(boxes)
    score_tr = _take(scores)
    pr_tr = _take(prior)
    qq = _take(q)
    aa = _take(a)
    gv = _take(camera_valid) & tracked
    qq = np.where(gv[..., None], qq, 0.0)
    aa = np.where(gv[..., None], aa, 0.0)
    cz = np.where(gv, C[..., 2], 0.0)

    geo = np.concatenate(
        [qq / np.array([60.0, 40.0], np.float32), aa / 5.0, cz[..., None] / 30.0, gv[..., None]],
        axis=-1,
    ).astype(np.float32)
    relative = np.where((gv & gv[:, -1:])[..., None], (qq - qq[:, -1:]) / 20.0, 0.0)

    deltaq = np.zeros_like(qq)
    deltaa = np.zeros_like(aa)
    deltauv = np.zeros_like(uv_tr)
    dt = np.zeros((b, t), dtype=np.float32)
    pairgeo = np.zeros((b, t), dtype=bool)
    pairvis = np.zeros((b, t), dtype=bool)
    for j in range(1, t):
        gap = np.maximum(time_delta[:, j] - time_delta[:, j - 1], 1e-4)
        dt[:, j] = gap
        pairgeo[:, j] = gv[:, j] & gv[:, j - 1]
        pairvis[:, j] = tracked[:, j] & tracked[:, j - 1]
        deltaq[:, j] = np.where(pairgeo[:, j, None], (qq[:, j] - qq[:, j - 1]) / gap[:, None] / 50.0, 0.0)
        deltaa[:, j] = np.where(pairgeo[:, j, None], (aa[:, j] - aa[:, j - 1]) / gap[:, None] / 5.0, 0.0)
        deltauv[:, j] = np.where(pairvis[:, j, None], (uv_tr[:, j] - uv_tr[:, j - 1]) / gap[:, None], 0.0)

    hist_geo = np.concatenate(
        [
            geo,
            relative,
            deltaq,
            deltaa,
            np.where(tracked[..., None], uv_tr, 0.0),
            deltauv,
            np.where(tracked, score_tr, 0.0)[..., None],
            np.where(tracked, pr_tr, 0.0)[..., None] / 5.0,
            time_delta[..., None],
            dt[..., None],
            pairgeo[..., None],
            pairvis[..., None],
            tracked[..., None],
        ],
        axis=-1,
    ).astype(np.float32)

    norm_boxes = boxes_tr / np.tile(wh, 2).astype(np.float32)  # [B, T, 4]
    tracked_box_score = np.concatenate(
        [np.where(tracked[..., None], norm_boxes, 0.0), np.where(tracked, score_tr, 0.0)[..., None]],
        axis=-1,
    ).astype(np.float32)  # [B, T, 5]

    return {
        "choices": choices.astype(np.int8),
        "tracked_box_score": tracked_box_score,  # [B, T, 5]
        "geometry": geo[:, -1].astype(np.float32),  # [B, 6]
        "history_geo": hist_geo,  # [B, T, 23]
        "history_valid": tracked,  # [B, T]
        "prior": prior[:, -1, 0].astype(np.float32),  # [B]
        "q": q[:, -1, 0].astype(np.float32),  # [B, 2]
        "a": a[:, -1, 0].astype(np.float32),  # [B, 2]
        "dz": dz[:, -1, 0].astype(np.float32),  # [B]
        "cz": C[:, -1, 2].astype(np.float32),  # [B]
        "geometry_valid": gv[:, -1],  # [B]
        "score": scores[:, -1, 0].astype(np.float32),  # [B]
        "candidate_valid": candidate_valid[:, -1, 0],  # [B]
        "history_geometry_count": gv[:, :-1].sum(-1).astype(np.int16),
        "history_visual_count": tracked[:, :-1].sum(-1).astype(np.int16),
    }


class _CropResBlock(nn.Module):
    """GroupNorm residual block for batch-size-invariant lightweight crop encoding."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        g = 8 if out_ch % 8 == 0 else 4
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(g, out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class _SingleScaleCropNet(nn.Module):
    """Lightweight CoordConv + Vertical-Strip-Aware CNN (~265K params) for one ball crop scale.

    Designed specifically for monocular ball height estimation:
      - Appends normalized `(dx, dy)` CoordConv channels so conv filters directly measure
        vertical offset from the ball center (e.g. detached ground shadow below the ball).
      - Uses GroupNorm (zero BatchNorm drift; single-frame streaming matches batch eval).
      - Reads out global context + exact ball-center 2x2 + 6-row vertical strip profile
        (preserving vertical grass/shadow/stands layout from above to below the ball).
    """

    def __init__(self, input_size: int = 96, embed_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.input_size = int(input_size)
        ys = torch.linspace(-1.0, 1.0, self.input_size)
        xs = torch.linspace(-1.0, 1.0, self.input_size)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(5, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.GELU(),
        )
        self.stage1 = _CropResBlock(24, 48, stride=2)  # 96 -> 24
        self.stage2 = _CropResBlock(48, 64, stride=2)  # 24 -> 12
        self.stage3 = _CropResBlock(64, 96, stride=2)  # 12 -> 6
        self.vert_bins = 6
        self.vert_proj = nn.Sequential(nn.Linear(96, 16), nn.GELU())
        readout_dim = 96 + 96 + self.vert_bins * 16  # 288
        self.head = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Linear(readout_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Input `rgb_01`: `[B, 3, H, W]` float in `[0, 1]` -> `[B, embed_dim]`."""
        b, _, h, w = rgb_01.shape
        x = rgb_01 * 2.0 - 1.0
        coord = self.coord_grid.to(device=x.device, dtype=x.dtype)
        if coord.shape[-2:] != (h, w):
            coord = F.interpolate(coord, size=(h, w), mode="bilinear", align_corners=True)
        feat = self.stage3(self.stage2(self.stage1(self.stem(torch.cat([x, coord.expand(b, -1, -1, -1)], dim=1)))))
        fh, fw = feat.shape[-2:]
        g_avg = feat.mean(dim=(-2, -1))
        ch0, ch1 = max(0, fh // 2 - 1), min(fh, fh // 2 + 1)
        cw0, cw1 = max(0, fw // 2 - 1), min(fw, fw // 2 + 1)
        c_avg = feat[:, :, ch0:ch1, cw0:cw1].mean(dim=(-2, -1))
        # Vertical profile: pool across width and resize vertically to `vert_bins`
        v_strip = F.adaptive_avg_pool2d(feat, (self.vert_bins, 1)).squeeze(-1).transpose(1, 2)  # [B, 6, 96]
        v_emb = self.vert_proj(v_strip).flatten(1)  # [B, 96]
        return self.head(torch.cat([g_avg, c_avg, v_emb], dim=-1))


class LightweightCropBypass(nn.Module):
    """Dual-scale trainable crop bypass CNN with physics-preserving GPU augmentation.

    Processes original-pixel multi-scale crops centered on the predicted ball (`96px` fine
    ball+contact-shadow & `384px` context far-shadow/players/horizon) without touching the
    frozen SoccerYolo backbone or detector weights.
    """

    def __init__(
        self,
        num_scales: int = 2,
        input_size: int = 96,
        embed_dim: int = 64,
        dropout: float = 0.2,
        crop_aug: bool = True,
        crop_dropout: float = 0.15,
    ):
        super().__init__()
        self.num_scales = int(num_scales)
        self.input_size = int(input_size)
        self.embed_dim = int(embed_dim)
        self.out_dim = self.num_scales * self.embed_dim
        self.crop_aug = bool(crop_aug)
        self.crop_dropout = float(crop_dropout)
        self.branches = nn.ModuleList(
            [_SingleScaleCropNet(input_size=self.input_size, embed_dim=self.embed_dim, dropout=dropout) for _ in range(self.num_scales)]
        )

    def _augment(self, crops_01: torch.Tensor) -> torch.Tensor:
        """Physics-preserving GPU augmentation: shared h-flip, lighting jitter, small shift."""
        b, s, c, h, w = crops_01.shape
        dev = crops_01.device
        dt = crops_01.dtype
        x = crops_01

        # 1. Random horizontal flip (ball height z is strictly invariant to left-right flip)
        flip = torch.rand((b, 1, 1, 1, 1), device=dev) < 0.5
        x = torch.where(flip, x.flip(-1), x)

        # 2. Mild shared brightness/contrast/color jitter across scales
        gain = 1.0 + (torch.rand((b, 1, c, 1, 1), device=dev, dtype=dt) * 0.30 - 0.15)
        bias = torch.rand((b, 1, 1, 1, 1), device=dev, dtype=dt) * 0.10 - 0.05
        x = (x * gain + bias).clamp_(0.0, 1.0)

        # 3. Mild random translation jitter (±3 px at 96x96) for robustness to detector jitter
        max_shift = 3.0 / max(1.0, 0.5 * float(h))
        dx = (torch.rand((b, 1), device=dev, dtype=torch.float32) * 2.0 - 1.0) * max_shift
        dy = (torch.rand((b, 1), device=dev, dtype=torch.float32) * 2.0 - 1.0) * max_shift
        theta = torch.zeros((b, 2, 3), device=dev, dtype=torch.float32)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = dx.squeeze(1)
        theta[:, 1, 2] = dy.squeeze(1)
        theta = theta.unsqueeze(1).expand(b, s, 2, 3).reshape(b * s, 2, 3)
        grid = F.affine_grid(theta, size=(b * s, c, h, w), align_corners=False)
        x = F.grid_sample(
            x.reshape(b * s, c, h, w).float(),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).reshape(b, s, c, h, w).to(dt)
        return x

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        """Input `crops`: `[B, S, 3, H, W]` uint8 `[0..255]` or float `[0..1]` -> `[B, S*embed_dim]`."""
        x = crops.float()
        if crops.dtype == torch.uint8:
            x = x.div_(255.0)
        if self.training and self.crop_aug:
            x = self._augment(x)
        embs = [branch(x[:, i]) for i, branch in enumerate(self.branches)]
        out = torch.cat(embs, dim=-1)
        if self.training and self.crop_dropout > 0.0:
            keep = (torch.rand((out.shape[0], 1), device=out.device) >= self.crop_dropout).to(out.dtype)
            out = out * (keep / max(1e-6, 1.0 - self.crop_dropout))
        return out


class _SingleScaleFrozenFPNAdapter(nn.Module):
    """Compact factorized projection (~185K params) for one frozen SoccerYolo crop FPN descriptor."""

    def __init__(self, fpn_channels: Sequence[int], embed_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.c0, self.c1, self.c2, self.c_last, self.raw_dim = crop_fpn_spec(fpn_channels)
        self.p0_grid = nn.Sequential(nn.LayerNorm(self.c0), nn.Linear(self.c0, 16), nn.GELU())
        self.p0_sum = nn.Sequential(nn.LayerNorm(2 * self.c0), nn.Linear(2 * self.c0, 32), nn.GELU())
        self.p1_vert = nn.Sequential(nn.LayerNorm(self.c1), nn.Linear(self.c1, 24), nn.GELU())
        self.p1_sum = nn.Sequential(nn.LayerNorm(2 * self.c1), nn.Linear(2 * self.c1, 48), nn.GELU())
        self.p2_sum = nn.Sequential(nn.LayerNorm(2 * self.c2), nn.Linear(2 * self.c2, 48), nn.GELU())
        self.p_last_proj = nn.Sequential(nn.LayerNorm(self.c_last), nn.Linear(self.c_last, 32), nn.GELU())
        fused_in = 9 * 16 + 32 + 4 * 24 + 48 + 48 + 32  # 400
        self.fuse = nn.Sequential(
            nn.LayerNorm(fused_in),
            nn.Linear(fused_in, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c0, c1, c2, cl = self.c0, self.c1, self.c2, self.c_last
        xf = x.float()
        b = xf.shape[0]
        o0 = 0
        p0_g = self.p0_grid(xf[:, o0 : o0 + 9 * c0].reshape(b, 9, c0)).reshape(b, 9 * 16)
        o0 += 9 * c0
        p0_s = self.p0_sum(xf[:, o0 : o0 + 2 * c0])
        o0 += 2 * c0
        p1_v = self.p1_vert(xf[:, o0 : o0 + 4 * c1].reshape(b, 4, c1)).reshape(b, 4 * 24)
        o0 += 4 * c1
        p1_s = self.p1_sum(xf[:, o0 : o0 + 2 * c1])
        o0 += 2 * c1
        p2_s = self.p2_sum(xf[:, o0 : o0 + 2 * c2])
        o0 += 2 * c2
        pl = self.p_last_proj(xf[:, o0 : o0 + cl])
        return self.fuse(torch.cat([p0_g, p0_s, p1_v, p1_s, p2_s, pl], dim=-1))


class FrozenFPNCropBypass(nn.Module):
    """Domain-generalizable dual-scale crop bypass powered by frozen SoccerYolo FPN features.

    Reuses the already-frozen multi-dataset SoccerYolo (YOLO11x-P2) encoder on zoomed
    96px fine & 384px context crops (resized to 256x256), eliminating scratch-CNN stadium
    overfitting and adding zero extra backbone weights.
    """

    def __init__(
        self,
        fpn_channels: Sequence[int],
        num_scales: int = 2,
        embed_dim: int = 64,
        dropout: float = 0.25,
        crop_dropout: float = 0.20,
        feature_noise_std: float = 0.02,
    ):
        super().__init__()
        self.num_scales = int(num_scales)
        self.embed_dim = int(embed_dim)
        self.out_dim = self.num_scales * self.embed_dim
        self.crop_dropout = float(crop_dropout)
        self.feature_noise_std = float(feature_noise_std)
        self.branches = nn.ModuleList(
            [_SingleScaleFrozenFPNAdapter(fpn_channels, embed_dim=embed_dim, dropout=dropout) for _ in range(self.num_scales)]
        )

    def forward(self, crop_fpn: torch.Tensor) -> torch.Tensor:
        """Input `crop_fpn`: `[B, S, raw_crop_dim]` FP16/FP32 -> `[B, S * embed_dim]`."""
        x = crop_fpn.float()
        if self.training and self.feature_noise_std > 0.0:
            x = x + torch.randn_like(x) * self.feature_noise_std
        embs = [branch(x[:, i]) for i, branch in enumerate(self.branches)]
        out = torch.cat(embs, dim=-1)
        if self.training and self.crop_dropout > 0.0:
            keep = (torch.rand((out.shape[0], 1), device=out.device) >= self.crop_dropout).to(out.dtype)
            out = out * (keep / max(1e-6, 1.0 - self.crop_dropout))
        return out


class HybridCropBypass(nn.Module):
    """Combines frozen SoccerYolo FPN crop semantics with lightweight CoordConv pixel CNN."""

    def __init__(
        self,
        fpn_channels: Sequence[int],
        num_scales: int = 2,
        pixel_input_size: int = 96,
        embed_dim: int = 64,
        dropout: float = 0.25,
        crop_aug: bool = True,
        crop_dropout: float = 0.20,
    ):
        super().__init__()
        self.fpn_bypass = FrozenFPNCropBypass(
            fpn_channels=fpn_channels,
            num_scales=num_scales,
            embed_dim=embed_dim,
            dropout=dropout,
            crop_dropout=crop_dropout,
        )
        self.pixel_bypass = LightweightCropBypass(
            num_scales=num_scales,
            input_size=pixel_input_size,
            embed_dim=embed_dim,
            dropout=dropout,
            crop_aug=crop_aug,
            crop_dropout=crop_dropout,
        )
        self.out_dim = self.fpn_bypass.out_dim + self.pixel_bypass.out_dim

    def forward(self, crop_fpn: torch.Tensor, crops: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.fpn_bypass(crop_fpn), self.pixel_bypass(crops)], dim=-1)


class BallHeightHead(nn.Module):
    """YOLOH-V3-aligned causal residual ball-height head attached to frozen SoccerYolo FPN.

    Inputs dict `x`:
      - `raw_scene`:         `[B, c_last]` frozen P5 global scene GAP feature (current frame)
      - `history_raw_local`: `[B, T, raw_local_dim]` tracked ball RoI features across window
                             (for non-temporal variants, `[B, 1, raw_local_dim]` or `cur_raw_local`)
      - `tracked_box_score`: `[B, T, 5]` normalized `[x1/W, y1/H, x2/W, y2/H, score]`
      - `geometry`:          `[B, 6]` current world-ray geometry
      - `history_geo`:       `[B, T, 23]` causal 2D-track + ray geometry sequence (for temporal)
      - `history_valid`:     `[B, T]` bool validity mask (for temporal)
      - `prior`:             `[B]` height prior in meters (overridden to `0.2` when `fresh=True`)
      - `crops` (optional):  `[B, S, 3, Hc, Wc]` uint8/float original-pixel ball crops (when `use_crop_bypass=True`)
      - `scale_features` (optional): `[B, 16]` analytic camera/ball scale cues (when `use_scale_features=True`)
    """

    def __init__(
        self,
        fpn_channels: Sequence[int] = (192, 384, 768, 768),
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        cfg = default_ball_height_config()
        if config is not None:
            # Preserve strict backward compatibility with legacy checkpoints lacking crop/scale keys
            if "use_crop_bypass" not in config:
                cfg["use_crop_bypass"] = False
            if "use_scale_features" not in config:
                cfg["use_scale_features"] = False
            cfg.update(config)
        self.config: Dict[str, Any] = cfg
        self.variant: str = str(cfg.get("variant", "temporal"))
        assert self.variant in ("visual", "geometry", "temporal"), f"Unsupported variant: {self.variant}"

        self.fpn_channels: Tuple[int, ...] = tuple(int(c) for c in fpn_channels)
        self.c0, self.c1, self.c2, self.c_last, self.raw_local_dim = raw_local_spec(self.fpn_channels)
        embed_dim = int(cfg.get("embed_dim", 256))
        d = int(cfg.get("hidden_dim", 128))
        dropout = float(cfg.get("dropout", 0.2))
        self.use_crop_bypass: bool = bool(cfg.get("use_crop_bypass", False))
        self.crop_mode: str = str(cfg.get("crop_mode", "lightweight_cnn"))
        self.use_scale_features: bool = bool(cfg.get("use_scale_features", False))

        # 1. Compact factorized visual stem (replaces V1's frozen token projections)
        self.p0_tight_proj = nn.Sequential(nn.LayerNorm(self.c0), nn.Linear(self.c0, 64), nn.GELU())
        # Shared channel bottleneck across all 9 cells of the 3x3 expanded context grid (preserves shadow layout!)
        self.p0_exp_cell_proj = nn.Sequential(nn.LayerNorm(self.c0), nn.Linear(self.c0, 32), nn.GELU())
        self.p1_exp_proj = nn.Sequential(nn.LayerNorm(self.c1), nn.Linear(self.c1, 64), nn.GELU())
        self.p2_exp_proj = nn.Sequential(nn.LayerNorm(self.c2), nn.Linear(self.c2, 64), nn.GELU())
        fused_in = 64 + 9 * 32 + 64 + 64  # 480
        self.local_fuse = nn.Sequential(
            nn.LayerNorm(fused_in),
            nn.Linear(fused_in, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.box_proj = nn.Sequential(
            nn.Linear(5, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.scene_proj = nn.Sequential(
            nn.LayerNorm(self.c_last),
            nn.Linear(self.c_last, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 2. Exact YOLOH-V2 / V3 HeightModel core
        cur_dim = embed_dim + embed_dim + 6  # 256 + 256 + 4(box) + 1(score) + 1(prior/5) = 518
        self.visual = nn.Sequential(
            nn.LayerNorm(cur_dim),
            nn.Linear(cur_dim, d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        extra = 0
        if self.variant != "visual":
            self.geo = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 32))
            extra += 32
        if self.variant == "temporal":
            self.local_temporal = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 32), nn.GELU())
            self.temporal = nn.GRU(32 + 23, d, num_layers=2, batch_first=True, dropout=dropout)
            extra += d

        # 3. Optional crop bypass (frozen SoccerYolo FPN or lightweight pixel CNN) + camera scale cues
        if self.use_crop_bypass:
            crop_sizes = cfg.get("crop_sizes", list(DEFAULT_CROP_SIZES))
            if self.crop_mode == "frozen_fpn":
                self.crop_bypass = FrozenFPNCropBypass(
                    fpn_channels=self.fpn_channels,
                    num_scales=len(crop_sizes),
                    embed_dim=int(cfg.get("crop_embed_dim", 64)),
                    dropout=max(dropout, 0.25),
                    crop_dropout=float(cfg.get("crop_dropout", 0.20)),
                )
            elif self.crop_mode == "lightweight_cnn":
                self.crop_bypass = LightweightCropBypass(
                    num_scales=len(crop_sizes),
                    input_size=int(cfg.get("crop_output_size", DEFAULT_CROP_OUTPUT_SIZE)),
                    embed_dim=int(cfg.get("crop_embed_dim", 64)),
                    dropout=dropout,
                    crop_aug=bool(cfg.get("crop_aug", True)),
                    crop_dropout=float(cfg.get("crop_dropout", 0.15)),
                )
            elif self.crop_mode == "hybrid":
                self.crop_bypass = HybridCropBypass(
                    fpn_channels=self.fpn_channels,
                    num_scales=len(crop_sizes),
                    pixel_input_size=int(cfg.get("pixel_crop_output_size", DEFAULT_CROP_OUTPUT_SIZE)),
                    embed_dim=int(cfg.get("crop_embed_dim", 64)),
                    dropout=max(dropout, 0.25),
                    crop_aug=bool(cfg.get("crop_aug", True)),
                    crop_dropout=float(cfg.get("crop_dropout", 0.20)),
                )
            else:
                raise ValueError(f"Unsupported crop_mode: {self.crop_mode!r}")
            extra += self.crop_bypass.out_dim
        if self.use_scale_features:
            # Mask raw camera_z/30 (col 4) inside scale branch when frozen_fpn mode to avoid
            # duplicate OOD camera-height overfitting across stadiums (geometry branch has C_z)
            self.scale_mlp = nn.Sequential(
                nn.LayerNorm(SCALE_FEATURE_DIM),
                nn.Linear(SCALE_FEATURE_DIM, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, 32),
                nn.GELU(),
            )
            extra += 32

        self.residual = nn.Sequential(
            nn.Linear(d + extra, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, 1),
        )
        # Exact zero-initialization of final residual layer (matches HeightV2 line 17)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def encode_local(self, raw_local: torch.Tensor, box_score: torch.Tensor) -> torch.Tensor:
        """Project raw frozen multi-scale ball RoI features `[..., raw_local_dim]` -> `[..., 256]`."""
        c0, c1, c2 = self.c0, self.c1, self.c2
        x = raw_local.float()
        lead_shape = x.shape[:-1]
        p0_t = self.p0_tight_proj(x[..., :c0])
        p0_e_raw = x[..., c0 : 10 * c0].reshape(*lead_shape, 9, c0)
        p0_e = self.p0_exp_cell_proj(p0_e_raw).reshape(*lead_shape, 9 * 32)
        p1_e = self.p1_exp_proj(x[..., 10 * c0 : 10 * c0 + c1])
        p2_e = self.p2_exp_proj(x[..., 10 * c0 + c1 : 10 * c0 + c1 + c2])
        vis = self.local_fuse(torch.cat([p0_t, p0_e, p1_e, p2_e], dim=-1))
        return vis + self.box_proj(box_score.float())

    def forward(self, x: Dict[str, torch.Tensor], ablation: Optional[str] = None) -> Dict[str, torch.Tensor]:
        raw_scene = x["raw_scene"].float()  # [B, c_last]
        scene_emb = self.scene_proj(raw_scene)  # [B, 256]

        if "history_raw_local" in x:
            hist_raw = x["history_raw_local"]  # [B, T, raw_local_dim]
            hist_bs = x["tracked_box_score"]  # [B, T, 5]
            if self.variant == "temporal":
                local_seq = self.encode_local(hist_raw, hist_bs)  # [B, T, 256]
                cur_local = local_seq[:, -1]
            else:
                local_seq = None
                cur_local = self.encode_local(hist_raw[:, -1], hist_bs[:, -1])
            cur_bs = hist_bs[:, -1].float()  # [B, 5]
        else:
            local_seq = None
            cur_bs = x["cur_box_score"].float()
            cur_local = self.encode_local(x["cur_raw_local"], cur_bs)

        prior_init = float(self.config.get("prior_init_m", 0.2))
        if self.config.get("fresh", True):
            prior = torch.full((raw_scene.shape[0],), prior_init, device=raw_scene.device, dtype=torch.float32)
            prior_feat = torch.zeros((raw_scene.shape[0], 1), device=raw_scene.device, dtype=torch.float32)
        else:
            prior = x["prior"].float().clamp_min(1e-4)
            prior_feat = (prior / 5.0).unsqueeze(-1)

        current = torch.cat([cur_local, scene_emb, cur_bs, prior_feat], dim=-1)  # [B, 518]
        tokens: List[torch.Tensor] = [self.visual(current)]

        if self.variant != "visual":
            tokens.append(self.geo(x["geometry"].float()))

        if self.variant == "temporal":
            assert local_seq is not None, "Temporal variant requires history_raw_local"
            geo = x["history_geo"].float().clone()
            valid = x["history_valid"].bool().clone()

            # Exact V3 `clean_temporal_fresh25` masking (models_residual.py lines 11-17)
            if not self.config.get("history_geometry", False):
                geo[:, :-1, :12] = 0.0
                geo[:, :, 20] = 0.0
                geo[:, -1, 8:12] = 0.0
            if self.config.get("fresh", True):
                geo[:, :, 17] = 0.0

            if ablation == "no_history":
                valid[:, :-1] = False
                geo[:, :-1] = 0.0
                geo[:, -1, 8:12] = 0.0
                geo[:, -1, 14:16] = 0.0
                geo[:, -1, 20:22] = 0.0
            elif ablation == "no_history_geometry":
                geo[:, :-1, :12] = 0.0
                geo[:, :, 20] = 0.0
                geo[:, -1, 8:12] = 0.0
            elif ablation == "reverse_history":
                local_seq = local_seq.clone()
                local_seq[:, :-1] = local_seq[:, :-1].flip(1)
                geo[:, :-1] = geo[:, :-1].flip(1)
                valid[:, :-1] = valid[:, :-1].flip(1)

            if self.training:
                h_drop = float(self.config.get("history_dropout", 0.1))
                g_drop = float(self.config.get("geometry_dropout", 0.1))
                keep = torch.rand_like(valid.float()) >= h_drop
                keep[:, -1] = True
                valid = valid & keep
                gkeep = torch.rand_like(valid.float()) >= g_drop
                gkeep[:, -1] = True
                geo[:, :, :6] *= gkeep[:, :, None]
                pair = gkeep & valid
                pair[:, 1:] = pair[:, 1:] & gkeep[:, :-1] & valid[:, :-1]
                geo[:, :, 6:8] *= (gkeep & valid)[:, :, None]
                geo[:, :, 8:12] *= pair[:, :, None]
                geo[:, :, 20] *= pair
                vpair = valid.clone()
                vpair[:, 1:] = vpair[:, 1:] & valid[:, :-1]
                geo[:, :, 14:16] *= vpair[:, :, None]
                geo[:, :, 21] *= vpair

            v_f = valid.float()[:, :, None]
            geo = geo * v_f
            embedding = self.local_temporal(local_seq) * v_f
            sequence = torch.cat([embedding, geo], dim=-1)  # [B, T, 55]
            _, hidden = self.temporal(sequence)
            tokens.append(hidden[-1])

        if self.use_crop_bypass:
            if self.crop_mode == "frozen_fpn":
                if "crop_fpn" not in x:
                    raise KeyError("BallHeightHead(crop_mode='frozen_fpn') requires 'crop_fpn' in input batch")
                crop_tok = self.crop_bypass(x["crop_fpn"])
            elif self.crop_mode == "hybrid":
                if "crop_fpn" not in x or "crops" not in x:
                    raise KeyError("BallHeightHead(crop_mode='hybrid') requires both 'crop_fpn' and 'crops'")
                crop_tok = self.crop_bypass(x["crop_fpn"], x["crops"])
            else:
                if "crops" not in x:
                    raise KeyError("BallHeightHead(crop_mode='lightweight_cnn') requires 'crops' in input batch")
                crop_tok = self.crop_bypass(x["crops"])
            if ablation == "no_crop":
                crop_tok = torch.zeros_like(crop_tok)
            tokens.append(crop_tok)

        if self.use_scale_features:
            if "scale_features" not in x:
                raise KeyError("BallHeightHead(use_scale_features=True) requires 'scale_features' in input batch")
            sf = x["scale_features"].float()
            if self.crop_mode in ("frozen_fpn", "hybrid"):
                # Keep camera-height-invariant scale cues (drop raw fx/fy/cx/cy/camera_z OOD cols 0..4)
                sf = sf.clone()
                sf[:, :5] = 0.0
            scale_tok = self.scale_mlp(sf)
            if ablation == "no_scale":
                scale_tok = torch.zeros_like(scale_tok)
            tokens.append(scale_tok)

        residual = self.residual(torch.cat(tokens, dim=-1)).squeeze(-1).float()
        prior_safe = prior.clamp_min(1e-4)
        inverse_softplus = prior_safe + torch.log(-torch.expm1(-prior_safe))
        height = F.softplus(inverse_softplus + residual)
        return {"height": height}

    def compute_loss(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Exact YOLOH V3 loss (`models_residual.py` lines 19-25): mae3d / height_l1 / huber01."""
        h = out["height"].float()
        gt = batch["gt"].float()
        xyz = torch.cat([batch["q"].float() + h[:, None] * batch["a"].float(), h[:, None]], dim=-1)
        mode = str(self.config.get("loss", "mae3d"))
        if mode == "mae3d":
            return ((xyz - gt).square().sum(dim=-1) + 1e-6).sqrt().mean()
        if mode == "height_l1":
            return (h - gt[:, 2]).abs().mean()
        if mode == "huber01":
            return F.smooth_l1_loss(h, gt[:, 2], beta=0.1) + 0.1 * F.smooth_l1_loss(
                xyz[:, :2], gt[:, :2], beta=0.2, reduction="none"
            ).sum(dim=-1).mean()
        raise ValueError(f"Unsupported ball height loss mode: {mode!r}")


def _summary_stats(arr: np.ndarray) -> Dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    if len(a) == 0:
        return {"n": 0, "mean": None, "median": None, "p90": None, "p95": None, "max": None}
    return {
        "n": int(len(a)),
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
    }


def compute_ball_height_metrics(
    height: np.ndarray,
    data: Dict[str, np.ndarray],
    config: Dict[str, Any],
    sequences: np.ndarray,
) -> Dict[str, Any]:
    """Exact port of `experiments/yolo_hight_full/v2/metrics_v2.py:metrics`."""
    h = np.asarray(height, dtype=np.float64)
    gt = np.asarray(data["gt"], dtype=np.float64)
    q = np.asarray(data["q"], dtype=np.float64)
    a = np.asarray(data["a"], dtype=np.float64)
    dz = np.asarray(data["dz"], dtype=np.float64)
    cz = np.asarray(data["cz"], dtype=np.float64)
    gv = np.asarray(data["geometry_valid"], dtype=bool)
    score = np.asarray(data["score"], dtype=np.float64)
    cand_valid = np.asarray(data["candidate_valid"], dtype=bool)

    xyz = np.c_[q + h[:, None] * a, h]
    safe_dz = np.where(np.abs(dz) > 1e-8, dz, 1.0)
    geometry = gv & np.isfinite(xyz).all(axis=-1) & (h >= 0.0) & (((h - cz) / safe_dz) > 0.0)
    detected = cand_valid & (score >= float(config["detection_score"]))
    valid = geometry & detected

    error = np.linalg.norm(xyz - gt, axis=-1)
    air = gt[:, 2] > 0.5
    penalty = float(config["missing_prediction_penalty_m"])
    penalized = np.where(valid, error, penalty)

    bins: Dict[str, Any] = {}
    for label, lo, hi in (
        ("0_to_0.22", 0.0, 0.22),
        ("0.22_to_0.5", 0.22, 0.5),
        ("0.5_to_2", 0.5, 2.0),
        ("2_to_5", 2.0, 5.0),
        ("above_5", 5.0, float("inf")),
    ):
        sub = (gt[:, 2] >= lo) & (gt[:, 2] < hi)
        m = sub & valid
        bins[label] = {
            "total": int(sub.sum()),
            "coverage": float(m.sum() / max(1, int(sub.sum()))),
            "error_3d": _summary_stats(error[m]),
            "height_mae": _summary_stats(np.abs(h[m] - gt[m, 2])),
            "height_bias": float(np.mean(h[m] - gt[m, 2])) if m.any() else None,
        }

    f1: Dict[str, Any] = {}
    for thr in (0.5, 1.0, 2.0):
        tp = int(np.sum(valid & (error <= thr)))
        prec = tp / max(1, int(detected.sum()))
        rec = tp / max(1, len(gt))
        f1[str(thr)] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(2.0 * prec * rec / max(1e-12, prec + rec)),
        }

    seq_arr = np.asarray(sequences)
    macro = [
        float(error[valid & (seq_arr == s)].mean())
        for s in np.unique(seq_arr)
        if np.any(valid & (seq_arr == s))
    ]
    pen_mean = float(penalized.mean()) if len(penalized) else penalty
    pen_air = float(penalized[air].mean()) if air.any() else pen_mean
    return {
        "n": int(len(gt)),
        "detected": int(detected.sum()),
        "valid": int(valid.sum()),
        "coverage": float(valid.mean()) if len(valid) else 0.0,
        "error_3d": _summary_stats(error[valid]),
        "error_xy": _summary_stats(np.linalg.norm(xyz[valid, :2] - gt[valid, :2], axis=-1)),
        "height_mae": _summary_stats(np.abs(h[valid] - gt[valid, 2])),
        "airborne_3d": _summary_stats(error[valid & air]),
        "sequence_macro_3d": float(np.mean(macro)) if macro else None,
        "penalized_3d": pen_mean,
        "penalized_airborne_3d": pen_air,
        "selection_score": float(0.5 * pen_mean + 0.5 * pen_air),
        "f1": f1,
        "height_bins": bins,
    }


class StreamingBallHeightPredictor:
    """Online causal streaming predictor matching `predict_v2.py`/`predict_v3.py` on frozen SoccerYolo.

    Simultaneously runs:
      - Frozen SoccerYolo 4-class 2D detections (`ball`, `player`, `goalkeeper`, `referee`)
      - Causal 25-frame `BallHeightHead` -> `ball_height_m` & `ball_xyz_m` (when camera usable)
      - Optional frozen `mesh_head` 3D SMPL-X meshes for detected persons
    """

    def __init__(
        self,
        soccer_yolo_model: nn.Module,
        height_head: Optional[BallHeightHead] = None,
        config: Optional[Dict[str, Any]] = None,
        device: str | torch.device = "cuda:0",
    ):
        self.model = soccer_yolo_model.to(device).eval()
        self.head = (height_head if height_head is not None else soccer_yolo_model.ball_height_head)
        assert self.head is not None, "ball_height_head must be provided or attached to SoccerYolo"
        self.head = self.head.to(device).eval()
        self.config = dict(self.head.config)
        if config:
            self.config.update(config)
        self.device = torch.device(device)
        self.frames: OrderedDict[int, Dict[str, Any]] = OrderedDict()
        self.last_frame: Optional[int] = None
        self.sequence: Optional[str] = None

    def reset(self) -> None:
        self.frames.clear()
        self.last_frame = None

    @torch.no_grad()
    def step(
        self,
        image_bgr: np.ndarray,
        frame_id: int,
        camera_record: Optional[Dict[str, Any]] = None,
        sequence_id: Optional[str] = None,
        *,
        det_conf_thres: float = 0.25,
        det_iou_thres: float = 0.50,
    ) -> Dict[str, Any]:
        frame_id = int(frame_id)
        if self.last_frame is not None and (
            frame_id <= self.last_frame
            or (sequence_id is not None and self.sequence is not None and sequence_id != self.sequence)
        ):
            self.reset()
        if sequence_id is not None:
            self.sequence = sequence_id

        c = self.config
        H_in, W_in = int(c["input_shape"][0]), int(c["input_shape"][1])
        oh, ow = image_bgr.shape[:2]

        usable = camera_is_usable(camera_record or {})
        if usable:
            declared = camera_record["camera"].get("image_size_wh")
            if declared is not None and tuple(int(v) for v in declared) != (ow, oh):
                usable = False
        camera = (
            camera_record["camera"]
            if usable
            else {"K": np.eye(3, dtype=np.float32), "R": np.eye(3, dtype=np.float32), "C": np.zeros(3, dtype=np.float32)}
        )

        # Exact SoccerYolo centered letterbox + RGB normalization
        from .data.dataset import _letterbox_affine_params, _warp_image_isotropic

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        s, tx, ty = _letterbox_affine_params(ow, oh, H_in, W_in, scale_jitter=0.0, translate_jitter=0.0)
        warped = _warp_image_isotropic(rgb, s, tx, ty, H_in, W_in)
        thumb, hist = scene_descriptor(image_bgr)

        img_t = (
            torch.from_numpy(np.ascontiguousarray(warped.transpose(2, 0, 1)))
            .to(self.device)
            .float()
            .div_(255.0)
            .unsqueeze(0)
        )
        fpn_feats, det_out = self.model.forward_fpn_and_detect(img_t)
        raw_pred = det_out[0] if isinstance(det_out, (tuple, list)) else det_out
        enc = extract_ball_frame_features(
            fpn_feats,
            raw_pred,
            input_hw=(H_in, W_in),
            num_candidates=int(c["candidates"]),
            candidate_score=float(c.get("candidate_score", 0.02)),
            candidate_nms_iou=float(c.get("candidate_nms_iou", 0.50)),
        )

        boxes_in = enc["boxes"][0].cpu().numpy()  # [K, 4]
        uv_orig = np.stack(
            [
                (0.5 * (boxes_in[:, 0] + boxes_in[:, 2]) - tx) / s,
                (0.5 * (boxes_in[:, 1] + boxes_in[:, 3]) - ty) / s,
            ],
            axis=-1,
        ).astype(np.float32)  # [K, 2]
        q, a, dz, gv = canonical_rays(
            uv_orig[None],
            np.asarray(camera["K"], dtype=np.float32)[None],
            np.asarray(camera["R"], dtype=np.float32)[None],
            np.asarray(camera["C"], dtype=np.float32)[None],
            np.array([usable], dtype=bool),
            minimum_vertical=float(c.get("minimum_ray_vertical", 0.01)),
        )

        entry = {
            "raw_local": enc["raw_local"][0].cpu().numpy().astype(np.float16),
            "raw_scene": enc["raw_scene"][0].cpu().numpy().astype(np.float16),
            "boxes": boxes_in.astype(np.float32),
            "scores": enc["scores"][0].cpu().numpy().astype(np.float32),
            "candidate_valid": enc["candidate_valid"][0].cpu().numpy().astype(bool),
            "prior": np.full((int(c["candidates"]),), float(c.get("prior_init_m", 0.2)), dtype=np.float32),
            "q": q[0],
            "a": a[0],
            "dz": dz[0],
            "C": np.asarray(camera["C"], dtype=np.float32),
            "camera_valid": gv[0],
            "thumb": thumb,
            "hist": hist,
        }
        self.frames[frame_id] = entry

        win = int(c["window_frames"])
        ids = np.arange(frame_id - win + 1, frame_id + 1, dtype=np.int64)
        present = np.array([int(i) in self.frames for i in ids], dtype=bool)
        stacked = {
            key: np.stack(
                [self.frames[int(i)][key] if int(i) in self.frames else np.zeros_like(entry[key]) for i in ids],
                axis=0,
            )[None]
            for key in ("raw_local", "boxes", "scores", "candidate_valid", "prior", "q", "a", "dz", "C", "camera_valid", "thumb", "hist")
        }
        td = ((ids - frame_id) / float(c["fps"])).astype(np.float32)[None]
        feat_np = make_causal_ball_features(
            **stacked,
            frame_valid=present[None],
            time_delta=td,
            input_shape=(H_in, W_in),
            c0=self.head.c0,
            c1=self.head.c1,
            fps=float(c["fps"]),
        )
        choices = feat_np["choices"][0]  # [T]
        hist_raw_local = np.stack(
            [stacked["raw_local"][0, t_i, int(choices[t_i])] for t_i in range(win)],
            axis=0,
        )[None]  # [1, T, D]
        ball_box_orig = np.array(
            [
                (boxes_in[0, 0] - tx) / s,
                (boxes_in[0, 1] - ty) / s,
                (boxes_in[0, 2] - tx) / s,
                (boxes_in[0, 3] - ty) / s,
            ],
            dtype=np.float32,
        )
        batch = {
            "raw_scene": torch.as_tensor(entry["raw_scene"][None], device=self.device),
            "history_raw_local": torch.as_tensor(hist_raw_local, device=self.device),
            "tracked_box_score": torch.as_tensor(feat_np["tracked_box_score"], device=self.device),
            "geometry": torch.as_tensor(feat_np["geometry"], device=self.device),
            "history_geo": torch.as_tensor(feat_np["history_geo"], device=self.device),
            "history_valid": torch.as_tensor(feat_np["history_valid"], device=self.device),
            "prior": torch.as_tensor(feat_np["prior"], device=self.device),
        }
        if self.head.use_crop_bypass:
            crop_centre = uv_orig[0] if entry["candidate_valid"][0] else (np.nan, np.nan)
            crop_sizes = c.get("crop_sizes", DEFAULT_CROP_SIZES)
            if self.head.crop_mode in ("frozen_fpn", "hybrid"):
                fpn_sz = int(c.get("crop_output_size", DEFAULT_CROP_FPN_INPUT_SIZE))
                crops_256 = make_ball_crops(image_bgr, crop_centre, sizes=crop_sizes, output_size=fpn_sz)
                crops_t = torch.as_tensor(crops_256, device=self.device).float().div_(255.0)
                crop_fpn_feats, _ = self.model.forward_fpn_and_detect(crops_t)
                batch["crop_fpn"] = extract_ball_crop_features(crop_fpn_feats, num_scales=len(crop_sizes))
            if self.head.crop_mode in ("lightweight_cnn", "hybrid"):
                pix_sz = int(c.get("pixel_crop_output_size", DEFAULT_CROP_OUTPUT_SIZE))
                crops_pix = make_ball_crops(image_bgr, crop_centre, sizes=crop_sizes, output_size=pix_sz)
                batch["crops"] = torch.as_tensor(crops_pix[None], device=self.device)
        if self.head.use_scale_features:
            sf_np = compute_scale_features(
                ball_box_orig,
                np.array([ow, oh], dtype=np.float64),
                entry["scores"][0],
                usable,
                K=camera["K"] if usable else None,
                R=camera["R"] if usable else None,
                C=camera["C"] if usable else None,
                q=q[0, 0] if usable else None,
                candidate_valid=entry["candidate_valid"][0],
                geometry_valid=gv[0, 0],
                minimum_ray_vertical=float(c.get("minimum_ray_vertical", 0.01)),
            )
            batch["scale_features"] = torch.as_tensor(sf_np[None], device=self.device)
        h = self.head(batch)["height"]
        xyz, gvalid = ball_world_position(
            h,
            torch.as_tensor(feat_np["q"], device=self.device),
            torch.as_tensor(feat_np["a"], device=self.device),
            torch.as_tensor(feat_np["dz"], device=self.device),
            torch.as_tensor(feat_np["cz"], device=self.device),
            torch.as_tensor(feat_np["geometry_valid"], device=self.device),
        )
        detected = bool(entry["candidate_valid"][0] and entry["scores"][0] >= float(c["detection_score"]))
        valid_3d = bool(detected and gvalid[0].item())

        # Also extract standard 4-class detections mapped to original pixels
        from .model import CLASS_NAMES
        from ultralytics.utils import nms as yolo_nms

        nms_out = yolo_nms.non_max_suppression(
            raw_pred,
            conf_thres=det_conf_thres,
            iou_thres=det_iou_thres,
            agnostic=False,
            max_det=100,
            nc=self.model.nc,
        )[0].cpu().numpy()
        detections = []
        for row in nms_out:
            x1 = float((row[0] - tx) / s)
            y1 = float((row[1] - ty) / s)
            x2 = float((row[2] - tx) / s)
            y2 = float((row[3] - ty) / s)
            cid = int(row[5])
            detections.append(
                {
                    "class_id": cid,
                    "class_name": CLASS_NAMES.get(cid, str(cid)),
                    "score": float(row[4]),
                    "box_xyxy_px": [x1, y1, x2, y2],
                }
            )

        ball_box_orig_list = [float(v) for v in ball_box_orig]
        self.last_frame = frame_id
        while self.frames and next(iter(self.frames)) < int(ids[0]):
            self.frames.popitem(last=False)

        return {
            "frame_id": frame_id,
            "time_seconds": (frame_id - 1) / float(c["fps"]),
            "detections_2d": detections,
            "ball_score": float(entry["scores"][0]),
            "ball_box_xyxy_px": ball_box_orig_list if detected else None,
            "ball_height_m": float(h[0].item()) if detected else None,
            "ball_xyz_m": xyz[0].cpu().tolist() if valid_3d else None,
            "camera_valid": bool(usable),
            "valid_3d": valid_3d,
            "history_visual_frames": int(feat_np["history_visual_count"][0]),
            "history_geometry_frames": int(feat_np["history_geometry_count"][0]),
            "invalid_3d_reason": (
                None
                if valid_3d
                else "ball_not_detected"
                if not detected
                else "camera_unavailable_or_rejected"
                if not usable
                else "ray_height_geometry_invalid"
            ),
        }
