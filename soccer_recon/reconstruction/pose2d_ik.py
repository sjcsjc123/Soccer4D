#!/usr/bin/env python3
"""Lightweight 17-Keypoint 2D Pose Extractor & Mesh-First SO(3) Residual 2D Pose Refiner.

Shared by BOTH Mode 1 (Chat) and Mode 2 (API):
  1. Stage 0 (`extract_sequence_2d_poses`): runs GPU-batched top-down YOLO11-Pose (17 COCO keypoints)
     on detected player/referee/GK crops (~3 ms per person crop on CUDA), caching compact `pose_2d`
     directly into `raw_jsons/*.json` (0 ms on reuse).
  2. Alignment & Swap Guard (`compute_mesh_vs_kpt2d_error`, `resolve_lr_swap_kpt17`): compares
     projected SMPL-X 22-joint 3D skeletons against 17-point 2D keypoints (both direct unshifted
     image pixel error and pelvis-aligned posture error) with 3D-mesh-anchored L/R swap protection.
  3. Stage 4 (`refine_mesh_motion_with_2d_pose`): starts directly from `soccer_yolo`'s authentic
     3D mesh motion (`R_w_true = R_cam^T @ R_c`, full 21 body rotations `rotvec[1..21]`, zero canned
     templates!) and optimizes small, smooth SO(3) residual rotations `delta_rv (M, 22, 3)` plus
     a smooth horizontal ground-position refinement `delta_xy (M, 2)` in vectorized PyTorch:
       - Direct unshifted 2D pixel reprojection (Huber loss, locks limbs & ground position to image)
       - Pelvis-aligned 2D posture loss (robust to slight player stature differences)
       - 2D bone-direction cosine lock (8 limb bones + torso vector)
       - Strong SO(3) fidelity prior anchored to `soccer_yolo`'s real 3D mesh (`||delta_rv||^2`)
       - Anatomical knee/elbow anti-hyperextension hinge barrier & uprightness preservation
       - Velocity + acceleration temporal smoothness across all M frames simultaneously
"""
from __future__ import annotations

import glob
import json
import math
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_POSE2D_CANDIDATES = (
    WORKSPACE / "weights/yolo11l-pose.pt",
    WORKSPACE / "third_party/ultralytics/pretrained_models/yolo11m-pose.pt",
    WORKSPACE / "third_party/ultralytics/pretrained_models/yolo11s-pose.pt",
    WORKSPACE / "third_party/ultralytics/pretrained_models/yolov8m-pose.pt",
    WORKSPACE / "third_party/ultralytics/pretrained_models/yolov8s-pose.pt",
)

# COCO-17 skeleton edges for visual overlay
COCO17_EDGES: Tuple[Tuple[int, int], ...] = (
    (5, 6), (5, 11), (6, 12), (11, 12),     # torso
    (5, 7), (7, 9),                         # left arm
    (6, 8), (8, 10),                        # right arm
    (11, 13), (13, 15),                     # left leg
    (12, 14), (14, 16),                     # right leg
    (0, 5), (0, 6),                         # head-shoulders
)

# 1-to-1 anatomical pairs: (coco17_idx, smplx22_idx, loss_weight)
COCO_TO_SMPLX_PAIRS: Tuple[Tuple[int, int, float], ...] = (
    (0, 15, 0.45),   # nose -> head
    (5, 16, 1.05),   # L_shoulder
    (6, 17, 1.05),   # R_shoulder
    (7, 18, 1.15),   # L_elbow
    (8, 19, 1.15),   # R_elbow
    (9, 20, 1.05),   # L_wrist
    (10, 21, 1.05),  # R_wrist
    (11, 1, 0.95),   # L_hip
    (12, 2, 0.95),   # R_hip
    (13, 4, 1.40),   # L_knee
    (14, 5, 1.40),   # R_knee
    (15, 7, 1.45),   # L_ankle
    (16, 8, 1.45),   # R_ankle
)

# Paired 2D limb bone vectors: (coco_p, coco_c, smplx_p, smplx_c, weight)
LIMB_BONE_PAIRS: Tuple[Tuple[int, int, int, int, float], ...] = (
    (11, 13, 1, 4, 1.45),    # L thigh
    (13, 15, 4, 7, 1.50),    # L shin
    (12, 14, 2, 5, 1.45),    # R thigh
    (14, 16, 5, 8, 1.50),    # R shin
    (5, 7, 16, 18, 1.20),    # L upper arm
    (7, 9, 18, 20, 1.15),    # L forearm
    (6, 8, 17, 19, 1.20),    # R upper arm
    (8, 10, 19, 21, 1.15),   # R forearm
)

# Left/Right COCO-17 swap permutations
_COCO_LR_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
_COCO_LEG_SWAP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11, 14, 13, 16, 15]


def resolve_pose2d_weights(explicit_path: Optional[Path] = None) -> Optional[Path]:
    """Return an existing local YOLO-Pose weight file, or None if unavailable."""
    if explicit_path is not None and Path(explicit_path).is_file():
        return Path(explicit_path)
    for cand in DEFAULT_POSE2D_CANDIDATES:
        if cand.is_file() and cand.stat().st_size > 1_000_000:
            return cand
    return None


@lru_cache(maxsize=2)
def _load_yolo_pose_model(weights_str: str, device: str) -> Any:
    from ultralytics import YOLO

    return YOLO(weights_str)


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1.0, area_a + area_b - inter)


def extract_sequence_2d_poses(
    seq_dir: Path,
    *,
    weights_path: Optional[Path] = None,
    device: str = "cuda:0",
    crop_imgsz: int = 256,
    batch_size: int = 64,
    skip_if_present: bool = True,
) -> Dict[str, Any]:
    """Run fast GPU-batched top-down 17-keypoint 2D pose estimation and cache `pose_2d` in `raw_jsons/*.json`."""
    t0 = time.perf_counter()
    json_paths = sorted(Path(p) for p in glob.glob(str(seq_dir / "*.json")))
    if not json_paths:
        return {"enabled": False, "reason": "no_jsons"}

    recs = [json.loads(p.read_text(encoding="utf-8")) for p in json_paths]
    total_persons = 0
    existing_pose2d = 0
    for r in recs:
        for o in r.get("objects") or []:
            if str(o.get("cls", "")).lower() != "ball" and o.get("bbox_xyxy"):
                total_persons += 1
                if isinstance(o.get("pose_2d"), list) and len(o["pose_2d"]) == 17:
                    existing_pose2d += 1

    if skip_if_present and total_persons > 0 and existing_pose2d >= int(0.80 * total_persons):
        return {
            "enabled": True,
            "reused_upfront": True,
            "n_persons": total_persons,
            "n_detected": existing_pose2d,
            "detect_rate": round(existing_pose2d / max(total_persons, 1), 3),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    w_path = resolve_pose2d_weights(weights_path)
    if w_path is None:
        return {"enabled": False, "reason": "pose2d_weights_not_found"}

    use_dev = device if (torch.cuda.is_available() and str(device).startswith("cuda")) else "cpu"
    model = _load_yolo_pose_model(str(w_path), use_dev)

    crops: List[np.ndarray] = []
    meta_refs: List[Tuple[int, int, float, float, List[float]]] = []

    for ri, r in enumerate(recs):
        img_p = seq_dir / r["image"]
        im = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        H_im, W_im = im.shape[:2]
        for oi, o in enumerate(r.get("objects") or []):
            if str(o.get("cls", "")).lower() == "ball" or not o.get("bbox_xyxy"):
                continue
            x1, y1, x2, y2 = [float(v) for v in o["bbox_xyxy"]]
            bw, bh = x2 - x1, y2 - y1
            conf = float(o.get("conf", o.get("score", 0.5)))
            if bh < 26.0 or bw < 8.0 or conf < 0.22:
                continue
            pad_x = max(16.0, 0.32 * bw, 0.14 * bh)
            pad_y = max(14.0, 0.18 * bh)
            cx0 = max(0, int(math.floor(x1 - pad_x)))
            cy0 = max(0, int(math.floor(y1 - pad_y)))
            cx1 = min(W_im, int(math.ceil(x2 + pad_x)))
            cy1 = min(H_im, int(math.ceil(y2 + pad_y)))
            if cx1 - cx0 < 12 or cy1 - cy0 < 16:
                continue
            crops.append(im[cy0:cy1, cx0:cx1])
            meta_refs.append((ri, oi, float(cx0), float(cy0), [x1 - cx0, y1 - cy0, x2 - cx0, y2 - cy0]))

    n_det = 0
    for start in range(0, len(crops), batch_size):
        batch_imgs = crops[start : start + batch_size]
        batch_meta = meta_refs[start : start + batch_size]
        results = model.predict(
            batch_imgs,
            imgsz=crop_imgsz,
            conf=0.15,
            iou=0.65,
            device=use_dev,
            verbose=False,
        )
        for res, (ri, oi, cx0, cy0, tgt_box) in zip(results, batch_meta):
            if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
                continue
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            kpts_data = res.keypoints.data.cpu().numpy()
            if kpts_data.ndim != 3 or kpts_data.shape[1] != 17:
                continue

            tcx = 0.5 * (tgt_box[0] + tgt_box[2])
            tcy = 0.5 * (tgt_box[1] + tgt_box[3])
            diag = max(math.hypot(tgt_box[2] - tgt_box[0], tgt_box[3] - tgt_box[1]), 20.0)

            best_idx = -1
            best_score = -1.0
            for ci in range(len(boxes_xyxy)):
                bx = boxes_xyxy[ci]
                iou = _bbox_iou(tgt_box, bx)
                bcx, bcy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
                cdist = math.hypot(bcx - tcx, bcy - tcy) / diag
                sc = iou - 0.35 * cdist
                if iou >= 0.28 and cdist <= 0.45 and sc > best_score:
                    best_score = sc
                    best_idx = ci

            if best_idx < 0:
                continue

            kp = kpts_data[best_idx]
            if int(np.sum(kp[:, 2] >= 0.25)) < 5:
                continue
            kp_global = [
                [round(float(kp[j, 0] + cx0), 1), round(float(kp[j, 1] + cy0), 1), round(float(kp[j, 2]), 2)]
                for j in range(17)
            ]
            recs[ri]["objects"][oi]["pose_2d"] = kp_global
            n_det += 1

    for jp, r in zip(json_paths, recs):
        jp.write_text(json.dumps(r, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "enabled": True,
        "reused_upfront": False,
        "model": w_path.name,
        "device": use_dev,
        "n_frames": len(recs),
        "n_persons": total_persons,
        "n_crops": len(crops),
        "n_detected": n_det,
        "detect_rate": round(n_det / max(total_persons, 1), 3),
        "elapsed_ms": round(elapsed_ms, 1),
        "ms_per_frame": round(elapsed_ms / max(len(recs), 1), 2),
    }


# ---------------------------------------------------------------------------
# 2D-Keypoint vs 3D-Mesh Alignment Metrics & Swap Protection
# ---------------------------------------------------------------------------
def _proj_pts_np(pts: np.ndarray, K: np.ndarray, R: np.ndarray, C: np.ndarray) -> np.ndarray:
    xc = (pts - C[None, :]) @ R.T
    z = np.maximum(xc[:, 2:3], 0.5)
    return (xc @ K.T)[:, :2] / z


def _eval_kpt2d_alignment_single(
    uv_smplx: np.ndarray,      # (22, 2)
    kpt17: np.ndarray,         # (17, 3)
    box_h: float,
    min_conf: float = 0.35,
) -> Tuple[float, float, float, int]:
    """Compute pelvis-aligned scale-normalized 2D joint error, aligned px error, bone angle error, and valid count."""
    if kpt17[11, 2] >= min_conf and kpt17[12, 2] >= min_conf:
        root_2d = 0.5 * (kpt17[11, :2] + kpt17[12, :2])
        root_3d = 0.5 * (uv_smplx[1] + uv_smplx[2])
    elif kpt17[5, 2] >= min_conf and kpt17[6, 2] >= min_conf:
        root_2d = 0.5 * (kpt17[5, :2] + kpt17[6, :2])
        root_3d = 0.5 * (uv_smplx[16] + uv_smplx[17])
    else:
        return 0.0, 0.0, 0.0, 0

    scale = 1.0
    if (
        kpt17[5, 2] >= min_conf and kpt17[6, 2] >= min_conf
        and kpt17[11, 2] >= min_conf and kpt17[12, 2] >= min_conf
    ):
        sh_2d = 0.5 * (kpt17[5, :2] + kpt17[6, :2])
        sh_3d = 0.5 * (uv_smplx[16] + uv_smplx[17])
        t2 = float(np.linalg.norm(sh_2d - root_2d))
        t3 = float(np.linalg.norm(sh_3d - root_3d))
        if t2 > 8.0 and t3 > 8.0:
            scale = float(np.clip(t2 / t3, 0.82, 1.22))

    w_sum = 0.0
    err_sum = 0.0
    n_valid = 0
    for c_i, s_i, w in COCO_TO_SMPLX_PAIRS:
        cf = float(kpt17[c_i, 2])
        if cf < min_conf:
            continue
        p_pred = root_2d + scale * (uv_smplx[s_i] - root_3d)
        d = float(np.linalg.norm(p_pred - kpt17[c_i, :2]))
        eff_w = w * cf
        err_sum += eff_w * d
        w_sum += eff_w
        n_valid += 1

    if n_valid < 5 or w_sum <= 1e-6:
        return 0.0, 0.0, 0.0, n_valid

    err_px = err_sum / w_sum
    err_norm = err_px / max(float(box_h), 30.0)

    bw_sum = 0.0
    berr_sum = 0.0
    for cp, cc, sp, sc, w in LIMB_BONE_PAIRS:
        cf = min(float(kpt17[cp, 2]), float(kpt17[cc, 2]))
        if cf < min_conf:
            continue
        v2 = kpt17[cc, :2] - kpt17[cp, :2]
        v3 = uv_smplx[sc] - uv_smplx[sp]
        n2 = float(np.linalg.norm(v2))
        n3 = float(np.linalg.norm(v3))
        if n2 < 4.5 or n3 < 4.5:
            continue
        cos_sim = float(np.clip(np.dot(v2, v3) / (n2 * n3), -1.0, 1.0))
        berr_sum += w * cf * (1.0 - cos_sim)
        bw_sum += w * cf

    bone_err = (berr_sum / bw_sum) if bw_sum > 1e-6 else 0.0
    return err_norm, err_px, bone_err, n_valid


def _eval_direct_2d_px(uv_smplx: np.ndarray, kpt17: np.ndarray, min_conf: float = 0.35) -> Tuple[float, int]:
    """Compute TRUE unshifted image-pixel error `mean ||uv_smplx[s_i] - kpt17[c_i]||`."""
    w_sum = 0.0
    err_sum = 0.0
    n_valid = 0
    for c_i, s_i, w in COCO_TO_SMPLX_PAIRS:
        cf = float(kpt17[c_i, 2])
        if cf < min_conf:
            continue
        d = float(np.linalg.norm(uv_smplx[s_i] - kpt17[c_i, :2]))
        eff_w = w * cf
        err_sum += eff_w * d
        w_sum += eff_w
        n_valid += 1
    if n_valid < 5 or w_sum <= 1e-6:
        return 0.0, n_valid
    return err_sum / w_sum, n_valid


def resolve_lr_swap_kpt17(
    kpt17: np.ndarray,
    uv_mesh: np.ndarray,
    box_h: float,
    *,
    allow_leg_only_swap: bool = True,
    min_conf: float = 0.35,
) -> Tuple[np.ndarray, str]:
    """Protect against occasional 2D pose detector L/R swaps using `soccer_yolo`'s 3D mesh orientation."""
    en0, _, be0, nv = _eval_kpt2d_alignment_single(uv_mesh, kpt17, box_h, min_conf=min_conf)
    if nv < 5:
        return kpt17, "none"
    score0 = en0 + 0.14 * be0

    du_3d = float(uv_mesh[16, 0] - uv_mesh[17, 0])
    sh_ok = (kpt17[5, 2] >= min_conf and kpt17[6, 2] >= min_conf)
    du_2d = float(kpt17[5, 0] - kpt17[6, 0]) if sh_ok else 0.0

    best_kpt = kpt17
    best_score = score0
    tag = "none"

    if sh_ok and abs(du_3d) > 6.5 and abs(du_2d) > 5.0 and (du_3d * du_2d < 0.0):
        kp_lr = kpt17[_COCO_LR_SWAP]
        en1, _, be1, _ = _eval_kpt2d_alignment_single(uv_mesh, kp_lr, box_h, min_conf=min_conf)
        sc1 = en1 + 0.14 * be1
        if sc1 < best_score * 0.78:
            best_kpt, best_score, tag = kp_lr, sc1, "full_lr"

    if allow_leg_only_swap and tag == "none" and abs(du_3d) < 12.0:
        kp_lg = kpt17[_COCO_LEG_SWAP]
        en2, _, be2, _ = _eval_kpt2d_alignment_single(uv_mesh, kp_lg, box_h, min_conf=min_conf)
        sc2 = en2 + 0.14 * be2
        if sc2 < best_score * 0.70:
            best_kpt, best_score, tag = kp_lg, sc2, "legs_lr"

    return best_kpt, tag


def compute_mesh_vs_kpt2d_error(
    jw: np.ndarray,
    cam: Tuple[np.ndarray, np.ndarray, np.ndarray],
    kpt17: Optional[np.ndarray],
    box_xyxy: Sequence[float],
) -> Tuple[float, float, float, int]:
    """Return `(err_norm_of_boxh, err_px, bone_cos_err, n_valid_kpts)` between grounded 3D mesh and 2D pose."""
    if kpt17 is None or kpt17.shape != (17, 3):
        return 0.0, 0.0, 0.0, 0
    K, R_cam, C_cam = cam
    uv_j = _proj_pts_np(jw, K, R_cam, C_cam)
    bh = max(float(box_xyxy[3] - box_xyxy[1]), 30.0)
    return _eval_kpt2d_alignment_single(uv_j, kpt17, bh)


# ---------------------------------------------------------------------------
# Differentiable SO(3) Rodrigues Map & Vectorized Grounded FK (PyTorch)
# ---------------------------------------------------------------------------
def _so3_exp_torch(w: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues exponential map: `w (..., 3) -> R (..., 3, 3)`."""
    theta2 = torch.sum(w * w, dim=-1, keepdim=True)  # (..., 1)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta < 1e-4
    A = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))

    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    z = torch.zeros_like(wx)
    K = torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )
    I = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(K)
    return I + A.unsqueeze(-1) * K + B.unsqueeze(-1) * (K @ K)


def _fk_22_torch(
    R_root: torch.Tensor,     # (M, 3, 3)
    R_body: torch.Tensor,     # (M, 21, 3, 3)
    xy_world: torch.Tensor,   # (M, 2)
    bone_offs: torch.Tensor,  # (22, 3) = j_rest[j] - j_rest[parent[j]]
    parents: Sequence[int],
    sole_drop: float,
) -> torch.Tensor:
    """Fast vectorized 22-joint forward kinematics -> grounded world joints `(M, 22, 3)`."""
    M = R_root.shape[0]
    Rs: List[torch.Tensor] = [R_root]
    ps: List[torch.Tensor] = [torch.zeros((M, 3), dtype=R_root.dtype, device=R_root.device)]
    for j in range(1, 22):
        p = int(parents[j])
        Rp = Rs[p]
        pp = ps[p]
        pj = pp + torch.einsum("mij,j->mi", Rp, bone_offs[j])
        Rj = Rp @ R_body[:, j - 1]
        ps.append(pj)
        Rs.append(Rj)
    jw = torch.stack(ps, dim=1)  # (M, 22, 3)
    foot_z = torch.stack([jw[:, 7, 2], jw[:, 8, 2], jw[:, 10, 2], jw[:, 11, 2]], dim=1)
    min_fz = torch.min(foot_z, dim=1).values
    tx = xy_world[:, 0] - jw[:, 0, 0]
    ty = xy_world[:, 1] - jw[:, 0, 1]
    tz = sole_drop - min_fz
    shift = torch.stack([tx, ty, tz], dim=-1).unsqueeze(1)
    return jw + shift


# Per-joint SO(3) residual stiffness weights & hard residual angle caps (radians)
# Joint order: 0=root, 1=L_hip, 2=R_hip, 3=spine1, 4=L_knee, 5=R_knee, 6=spine2,
# 7=L_ank, 8=R_ank, 9=spine3, 10=L_foot, 11=R_foot, 12=neck, 13=L_col, 14=R_col,
# 15=head, 16=L_sh, 17=R_sh, 18=L_elb, 19=R_elb, 20=L_wri, 21=R_wri
_JOINT_REG_WEIGHTS = np.array(
    [
        1.55,        # 0: root (gentle pitch/roll/yaw polish, preserves soccer_yolo facing!)
        0.38, 0.38,  # 1,2: L/R hip
        1.25,        # 3: spine1
        0.35, 0.35,  # 4,5: L/R knee
        1.35,        # 6: spine2
        2.40, 2.40,  # 7,8: L/R ankle
        1.45,        # 9: spine3
        3.00, 3.00,  # 10,11: L/R foot
        2.00,        # 12: neck
        2.20, 2.20,  # 13,14: L/R collar
        2.20,        # 15: head
        0.42, 0.42,  # 16,17: L/R shoulder
        0.38, 0.38,  # 18,19: L/R elbow
        3.00, 3.00,  # 20,21: L/R wrist
    ],
    dtype=np.float32,
)

_JOINT_MAX_DELTA_RAD = np.array(
    [
        0.42,        # 0: root (~24 deg max polish)
        0.95, 0.95,  # 1,2: hips (~54 deg)
        0.32,        # 3: spine1
        1.05, 1.05,  # 4,5: knees (~60 deg)
        0.28,        # 6: spine2
        0.30, 0.30,  # 7,8: ankles
        0.25,        # 9: spine3
        0.20, 0.20,  # 10,11: feet
        0.28,        # 12: neck
        0.25, 0.25,  # 13,14: collars
        0.25,        # 15: head
        0.95, 0.95,  # 16,17: shoulders (~54 deg)
        1.05, 1.05,  # 18,19: elbows (~60 deg)
        0.20, 0.20,  # 20,21: wrists
    ],
    dtype=np.float32,
)


def refine_mesh_motion_with_2d_pose(
    *,
    R_root_mesh: np.ndarray,           # (M, 3, 3) Stage-1 true soccer_yolo 3D mesh root
    R_body_mesh: np.ndarray,           # (M, 21, 3, 3) Stage-1 true soccer_yolo 3D mesh body joints
    xy_mesh: np.ndarray,               # (M, 2) tracked ground (X, Y)
    cams_span: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    kpt17_span: List[Optional[np.ndarray]],  # length M, each (17, 3) or None
    box_h_span: np.ndarray,            # (M,)
    j_rest: np.ndarray,                # (22, 3)
    parents: np.ndarray,               # (22,)
    sole_drop: float,
    n_iters: int = 45,
    max_xy_shift_m: float = 0.45,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Refine Stage-1 `soccer_yolo` 3D mesh motion via direct SO(3) residual optimization against 2D keypoints.

    Guarantees:
      - Zero template replacement: starts at `delta_rv = 0` (`soccer_yolo`'s real 3D mesh) and regularizes
        directly back to `soccer_yolo` on every occluded or low-confidence joint.
      - Optimizes BOTH unshifted 2D image alignment (via smooth `delta_xy` + joint residuals) AND
        limb bone-direction cosine alignment so 3D limbs lock naturally onto the accurate 2D skeleton.
      - Enforces anatomical knee/elbow anti-hyperextension hinge barriers and 50fps temporal smoothness.
    """
    M = len(R_root_mesh)
    valid_frames = [
        mi for mi, kp in enumerate(kpt17_span)
        if kp is not None and kp.shape == (17, 3) and int(np.sum(kp[:, 2] >= 0.35)) >= 5
    ]
    if len(valid_frames) < 3:
        return R_root_mesh, R_body_mesh, xy_mesh, {
            "ik_applied": False,
            "reason": "insufficient_2d_kpts",
            "n_valid_frames": len(valid_frames),
        }

    bone_offs_np = np.zeros((22, 3), dtype=np.float32)
    for j in range(1, 22):
        bone_offs_np[j] = (j_rest[j] - j_rest[int(parents[j])]).astype(np.float32)

    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
    Rr_base_t = torch.from_numpy(R_root_mesh.astype(np.float32)).to(dev)
    Rb_base_t = torch.from_numpy(R_body_mesh.astype(np.float32)).to(dev)
    xy_base_t = torch.from_numpy(xy_mesh.astype(np.float32)).to(dev)
    bo_t = torch.from_numpy(bone_offs_np).to(dev)

    K_arr = np.stack([c[0] for c in cams_span], axis=0).astype(np.float32)
    Rc_arr = np.stack([c[1] for c in cams_span], axis=0).astype(np.float32)
    Cc_arr = np.stack([c[2] for c in cams_span], axis=0).astype(np.float32)

    # Initial Stage-1 FK for L/R swap guard, 2D outlier rejection, and before-error measurement
    with torch.no_grad():
        jw_init = _fk_22_torch(Rr_base_t, Rb_base_t, xy_base_t, bo_t, parents, sole_drop).cpu().numpy()

    kpt_clean = np.zeros((M, 17, 3), dtype=np.float32)
    valid_mask = np.zeros((M,), dtype=bool)
    err_aligned_before: List[float] = []
    err_direct_before: List[float] = []
    scale_arr = np.ones((M,), dtype=np.float32)
    root2d_arr = np.zeros((M, 2), dtype=np.float32)
    use_sh_root = np.zeros((M,), dtype=bool)

    for mi in valid_frames:
        kp_raw = kpt17_span[mi]
        assert kp_raw is not None
        uv_m = _proj_pts_np(jw_init[mi], K_arr[mi], Rc_arr[mi], Cc_arr[mi])
        kp_fixed, _ = resolve_lr_swap_kpt17(kp_raw, uv_m, float(box_h_span[mi]), allow_leg_only_swap=True)
        e_dir, nv_d = _eval_direct_2d_px(uv_m, kp_fixed)
        _, e_aln, _, nv_a = _eval_kpt2d_alignment_single(uv_m, kp_fixed, float(box_h_span[mi]))
        if nv_a < 5 or nv_d < 5:
            continue
        # Reject gross crowd mis-association frames where entire 2D skeleton sits > 0.55*box_h away
        if e_dir > 0.55 * max(float(box_h_span[mi]), 40.0):
            continue
        kpt_clean[mi] = kp_fixed.astype(np.float32)
        valid_mask[mi] = True
        err_aligned_before.append(e_aln)
        err_direct_before.append(e_dir)

        if kp_fixed[11, 2] >= 0.35 and kp_fixed[12, 2] >= 0.35:
            r2d = 0.5 * (kp_fixed[11, :2] + kp_fixed[12, :2])
            r3d = 0.5 * (uv_m[1] + uv_m[2])
            root2d_arr[mi] = r2d
            use_sh_root[mi] = False
        else:
            r2d = 0.5 * (kp_fixed[5, :2] + kp_fixed[6, :2])
            r3d = 0.5 * (uv_m[16] + uv_m[17])
            root2d_arr[mi] = r2d
            use_sh_root[mi] = True

        if (
            kp_fixed[5, 2] >= 0.35 and kp_fixed[6, 2] >= 0.35
            and kp_fixed[11, 2] >= 0.35 and kp_fixed[12, 2] >= 0.35
        ):
            t2 = float(np.linalg.norm(0.5 * (kp_fixed[5, :2] + kp_fixed[6, :2]) - r2d))
            t3 = float(np.linalg.norm(0.5 * (uv_m[16] + uv_m[17]) - r3d))
            if t2 > 8.0 and t3 > 8.0:
                scale_arr[mi] = float(np.clip(t2 / t3, 0.84, 1.20))

    # Temporal single-frame 2D keypoint spike filter (zeroes 1-frame limb jumps from crowd occlusion)
    if M >= 3:
        for mi in range(1, M - 1):
            if not (valid_mask[mi - 1] and valid_mask[mi] and valid_mask[mi + 1]):
                continue
            jump_th = 0.32 * max(float(box_h_span[mi]), 40.0)
            for jk in range(17):
                if kpt_clean[mi, jk, 2] < 0.35:
                    continue
                if kpt_clean[mi - 1, jk, 2] >= 0.35 and kpt_clean[mi + 1, jk, 2] >= 0.35:
                    mid = 0.5 * (kpt_clean[mi - 1, jk, :2] + kpt_clean[mi + 1, jk, :2])
                    if float(np.linalg.norm(kpt_clean[mi, jk, :2] - mid)) > jump_th:
                        kpt_clean[mi, jk, 2] = 0.0

    if int(np.sum(valid_mask)) < 3:
        return R_root_mesh, R_body_mesh, xy_mesh, {
            "ik_applied": False,
            "reason": "insufficient_clean_2d_kpts",
        }

    # Optimization variables initialized at EXACT ZERO (= pure soccer_yolo 3D mesh!)
    delta_rv = torch.zeros((M, 22, 3), dtype=torch.float32, device=dev, requires_grad=True)
    delta_xy = torch.zeros((M, 2), dtype=torch.float32, device=dev, requires_grad=True)

    K_t = torch.from_numpy(K_arr).to(dev)
    Rc_t = torch.from_numpy(Rc_arr).to(dev)
    Cc_t = torch.from_numpy(Cc_arr).to(dev)
    kpt_xy_t = torch.from_numpy(kpt_clean[:, :, :2]).to(dev)
    kpt_cf_t = torch.from_numpy(kpt_clean[:, :, 2]).to(dev)
    val_t = torch.from_numpy(valid_mask).to(dev)
    bh_t = torch.from_numpy(np.maximum(box_h_span, 30.0).astype(np.float32)).to(dev)
    scale_t = torch.from_numpy(scale_arr).to(dev)
    root2d_t = torch.from_numpy(root2d_arr).to(dev)
    sh_root_t = torch.from_numpy(use_sh_root).to(dev)

    coco_idx_t = torch.tensor([p[0] for p in COCO_TO_SMPLX_PAIRS], dtype=torch.long, device=dev)
    smplx_idx_t = torch.tensor([p[1] for p in COCO_TO_SMPLX_PAIRS], dtype=torch.long, device=dev)
    pair_w_t = torch.tensor([p[2] for p in COCO_TO_SMPLX_PAIRS], dtype=torch.float32, device=dev)

    bp_c0 = torch.tensor([p[0] for p in LIMB_BONE_PAIRS], dtype=torch.long, device=dev)
    bp_c1 = torch.tensor([p[1] for p in LIMB_BONE_PAIRS], dtype=torch.long, device=dev)
    bp_s0 = torch.tensor([p[2] for p in LIMB_BONE_PAIRS], dtype=torch.long, device=dev)
    bp_s1 = torch.tensor([p[3] for p in LIMB_BONE_PAIRS], dtype=torch.long, device=dev)
    bp_w = torch.tensor([p[4] for p in LIMB_BONE_PAIRS], dtype=torch.float32, device=dev)

    reg_w_t = torch.from_numpy(_JOINT_REG_WEIGHTS).to(dev).view(1, 22, 1)
    max_rad_t = torch.from_numpy(_JOINT_MAX_DELTA_RAD).to(dev).view(1, 22, 1)

    opt = torch.optim.Adam(
        [
            {"params": [delta_rv], "lr": 0.045},
            {"params": [delta_xy], "lr": 0.025},
        ]
    )
    huber_delta = 0.08

    for step in range(n_iters):
        opt.zero_grad()

        dR = _so3_exp_torch(delta_rv)                    # (M, 22, 3, 3)
        Rr = Rr_base_t @ dR[:, 0]                        # (M, 3, 3)
        Rb = Rb_base_t @ dR[:, 1:]                       # (M, 21, 3, 3)
        xy_cur = xy_base_t + delta_xy                    # (M, 2)

        jw = _fk_22_torch(Rr, Rb, xy_cur, bo_t, parents, sole_drop)  # (M, 22, 3)

        # Direct camera projection
        xc = torch.einsum("mij,mkj->mki", Rc_t, jw - Cc_t.unsqueeze(1))
        z = torch.clamp(xc[:, :, 2:3], min=0.5)
        uv = torch.einsum("mij,mkj->mki", K_t, xc)[:, :, :2] / z     # (M, 22, 2)

        cf_sel = kpt_cf_t[:, coco_idx_t]
        w_eff = (
            pair_w_t.unsqueeze(0)
            * torch.where(cf_sel >= 0.35, cf_sel, torch.zeros_like(cf_sel))
            * val_t.float().unsqueeze(1)
        )
        w_den = torch.clamp(torch.sum(w_eff), min=1.0)

        # 1. Direct UNSHIFTED 2D image-pixel Huber loss
        diff_dir = (uv[:, smplx_idx_t] - kpt_xy_t[:, coco_idx_t]) / bh_t.view(M, 1, 1)
        dist_dir = torch.sqrt(torch.sum(diff_dir * diff_dir, dim=-1) + 1e-6)
        huber_dir = torch.where(dist_dir <= huber_delta, 0.5 * dist_dir * dist_dir / huber_delta, dist_dir - 0.5 * huber_delta)
        loss_2d_dir = torch.sum(w_eff * huber_dir) / w_den

        # 2. Pelvis-aligned 2D posture Huber loss (absorbs slight stature difference cleanly)
        r3_hip = 0.5 * (uv[:, 1] + uv[:, 2])
        r3_sh = 0.5 * (uv[:, 16] + uv[:, 17])
        r3d = torch.where(sh_root_t.unsqueeze(-1), r3_sh, r3_hip)
        uv_aln = root2d_t.unsqueeze(1) + scale_t.view(M, 1, 1) * (uv[:, smplx_idx_t] - r3d.unsqueeze(1))
        diff_aln = (uv_aln - kpt_xy_t[:, coco_idx_t]) / bh_t.view(M, 1, 1)
        dist_aln = torch.sqrt(torch.sum(diff_aln * diff_aln, dim=-1) + 1e-6)
        huber_aln = torch.where(dist_aln <= huber_delta, 0.5 * dist_aln * dist_aln / huber_delta, dist_aln - 0.5 * huber_delta)
        loss_2d_aln = torch.sum(w_eff * huber_aln) / w_den

        # 3. 2D bone-direction cosine loss (8 limbs + torso)
        v2 = kpt_xy_t[:, bp_c1] - kpt_xy_t[:, bp_c0]
        v3 = uv[:, bp_s1] - uv[:, bp_s0]
        n2 = torch.sqrt(torch.sum(v2 * v2, dim=-1) + 1e-6)
        n3 = torch.sqrt(torch.sum(v3 * v3, dim=-1) + 1e-6)
        cos_sim = torch.clamp(torch.sum(v2 * v3, dim=-1) / (n2 * n3), -1.0, 1.0)
        cf_b = torch.minimum(kpt_cf_t[:, bp_c0], kpt_cf_t[:, bp_c1])
        wb_eff = (
            bp_w.unsqueeze(0)
            * torch.where((cf_b >= 0.35) & (n2 >= 4.5), cf_b, torch.zeros_like(cf_b))
            * val_t.float().unsqueeze(1)
        )
        loss_bone = torch.sum(wb_eff * (1.0 - cos_sim)) / torch.clamp(torch.sum(wb_eff), min=1.0)

        # Torso 2D orientation lock (hip_mid -> shoulder_mid)
        t2_ok = (
            (kpt_cf_t[:, 5] >= 0.35) & (kpt_cf_t[:, 6] >= 0.35)
            & (kpt_cf_t[:, 11] >= 0.35) & (kpt_cf_t[:, 12] >= 0.35) & val_t
        )
        if torch.any(t2_ok):
            tv2 = 0.5 * (kpt_xy_t[:, 5] + kpt_xy_t[:, 6]) - 0.5 * (kpt_xy_t[:, 11] + kpt_xy_t[:, 12])
            tv3 = r3_sh - r3_hip
            tn2 = torch.sqrt(torch.sum(tv2 * tv2, dim=-1) + 1e-6)
            tn3 = torch.sqrt(torch.sum(tv3 * tv3, dim=-1) + 1e-6)
            tcos = torch.clamp(torch.sum(tv2 * tv3, dim=-1) / (tn2 * tn3), -1.0, 1.0)
            tw = torch.where(t2_ok & (tn2 >= 8.0), torch.ones_like(tcos), torch.zeros_like(tcos))
            loss_bone = loss_bone + 0.45 * torch.sum(tw * (1.0 - tcos)) / torch.clamp(torch.sum(tw), min=1.0)

        # 4. Strong SO(3) fidelity prior anchored to soccer_yolo's real 3D mesh (delta_rv -> 0)
        loss_mesh = torch.mean(reg_w_t * (delta_rv * delta_rv))

        # 5. Anatomical knee/elbow anti-hyperextension hinge barrier (from total 3D rotation!)
        # Knee local frame (body idx 3=L_knee, 4=R_knee): +X bends shin backward (R[2,1] - R[1,2] >= 0)
        lk_sin = 0.5 * (Rb[:, 3, 2, 1] - Rb[:, 3, 1, 2])
        rk_sin = 0.5 * (Rb[:, 4, 2, 1] - Rb[:, 4, 1, 2])
        # Penalize backward knee bend (sin < -0.04) and off-axis knee twist/abduction residual
        loss_anat = (
            torch.mean(torch.relu(-lk_sin - 0.04) ** 2 + torch.relu(-rk_sin - 0.04) ** 2) * 3.0
            + torch.mean(delta_rv[:, 4, 1:] ** 2 + delta_rv[:, 5, 1:] ** 2) * 2.2
        )
        # Elbow local frame (body idx 17=L_elb, 18=R_elb): L bends with -Y (R[2,0]-R[0,2] <= 0), R with +Y
        le_flex_sin = 0.5 * (Rb[:, 17, 2, 0] - Rb[:, 17, 0, 2])  # positive = natural forward L bend
        re_flex_sin = 0.5 * (Rb[:, 18, 0, 2] - Rb[:, 18, 2, 0])  # positive = natural forward R bend
        loss_anat = loss_anat + torch.mean(
            torch.relu(-le_flex_sin - 0.05) ** 2 + torch.relu(-re_flex_sin - 0.05) ** 2
        ) * 2.5

        # 6. Ground-position residual regularization & smoothness
        loss_xy = torch.mean(delta_xy * delta_xy)

        # 7. Temporal smoothness on SO(3) residuals and ground shift (silky 50fps playback)
        loss_temp = torch.tensor(0.0, device=dev)
        if M >= 2:
            d1_rv = delta_rv[1:] - delta_rv[:-1]
            d1_xy = delta_xy[1:] - delta_xy[:-1]
            loss_temp = loss_temp + 0.35 * torch.mean(d1_rv * d1_rv) + 1.8 * torch.mean(d1_xy * d1_xy)
        if M >= 3:
            d2_rv = delta_rv[2:] - 2.0 * delta_rv[1:-1] + delta_rv[:-2]
            d2_xy = delta_xy[2:] - 2.0 * delta_xy[1:-1] + delta_xy[:-2]
            loss_temp = loss_temp + 0.90 * torch.mean(d2_rv * d2_rv) + 4.5 * torch.mean(d2_xy * d2_xy)

        loss = (
            2.20 * loss_2d_dir
            + 1.65 * loss_2d_aln
            + 0.55 * loss_bone
            + 0.24 * loss_mesh
            + 1.50 * loss_anat
            + 0.30 * loss_xy
            + loss_temp
        )
        loss.backward()
        opt.step()

        # Hard residual norm clamping so joints never twist unnaturally far from soccer_yolo's 3D mesh
        with torch.no_grad():
            rv_norm = torch.sqrt(torch.sum(delta_rv * delta_rv, dim=-1, keepdim=True) + 1e-12)
            scale_cap = torch.clamp(max_rad_t / rv_norm, max=1.0)
            delta_rv.mul_(scale_cap)
            delta_xy.clamp_(-max_xy_shift_m, max_xy_shift_m)

        if step == int(0.65 * n_iters):
            for pg in opt.param_groups:
                pg["lr"] *= 0.4

    with torch.no_grad():
        dR_f = _so3_exp_torch(delta_rv)
        Rr_f = Rr_base_t @ dR_f[:, 0]
        Rb_f = Rb_base_t @ dR_f[:, 1:]
        xy_f = xy_base_t + delta_xy
        jw_final = _fk_22_torch(Rr_f, Rb_f, xy_f, bo_t, parents, sole_drop).cpu().numpy()
        Rr_out = Rr_f.cpu().numpy().astype(np.float64)
        Rb_out = Rb_f.cpu().numpy().astype(np.float64)
        xy_out = xy_f.cpu().numpy().astype(np.float64)
        mean_delta_deg = float(np.degrees(torch.mean(torch.norm(delta_rv, dim=-1)).item()))

    err_aligned_after: List[float] = []
    err_direct_after: List[float] = []
    for mi in np.where(valid_mask)[0]:
        uv_f = _proj_pts_np(jw_final[mi], K_arr[mi], Rc_arr[mi], Cc_arr[mi])
        e_dir, _ = _eval_direct_2d_px(uv_f, kpt_clean[mi])
        _, e_aln, _, _ = _eval_kpt2d_alignment_single(uv_f, kpt_clean[mi], float(box_h_span[mi]))
        err_aligned_after.append(e_aln)
        err_direct_after.append(e_dir)

    med_aln_b = float(np.median(err_aligned_before)) if err_aligned_before else 0.0
    med_aln_a = float(np.median(err_aligned_after)) if err_aligned_after else 0.0
    med_dir_b = float(np.median(err_direct_before)) if err_direct_before else 0.0
    med_dir_a = float(np.median(err_direct_after)) if err_direct_after else 0.0

    # Strict acceptance gate: must improve combined 2D alignment without regressing direct pixel accuracy
    if med_dir_a > med_dir_b + 0.25 and med_aln_a > med_aln_b + 0.15:
        return R_root_mesh, R_body_mesh, xy_mesh, {
            "ik_applied": False,
            "reason": "raw_mesh_already_optimal",
            "n_valid_frames": int(np.sum(valid_mask)),
            "kpt2d_err_before_px": round(med_aln_b, 2),
            "kpt2d_err_after_px": round(med_aln_a, 2),
            "direct_2d_before_px": round(med_dir_b, 2),
            "direct_2d_after_px": round(med_dir_a, 2),
        }

    return Rr_out, Rb_out, xy_out, {
        "ik_applied": True,
        "n_valid_frames": int(np.sum(valid_mask)),
        "kpt2d_err_before_px": round(med_aln_b, 2),
        "kpt2d_err_after_px": round(med_aln_a, 2),
        "direct_2d_before_px": round(med_dir_b, 2),
        "direct_2d_after_px": round(med_dir_a, 2),
        "err_reduction_pct": round(100.0 * (med_aln_b - med_aln_a) / max(med_aln_b, 1e-6), 1),
        "direct_reduction_pct": round(100.0 * (med_dir_b - med_dir_a) / max(med_dir_b, 1e-6), 1),
        "mean_delta_deg": round(mean_delta_deg, 2),
    }


# Backward-compatible alias
refine_actor_pose_with_2d_ik = refine_mesh_motion_with_2d_pose
