#!/usr/bin/env python3
"""Unified SoccerYolo inference script loading ONE merged single checkpoint and
writing compact, token-efficient LLM-friendly JSON / JSONL outputs.

Predicts simultaneously from one `.pt` file (`weights/soccer_yolo_unified.pt`):
  1. 2D ball (`ball`, default conf >= 0.10) & 2D person classes (`player`, `goalkeeper`, `referee`, conf >= 0.25)
  2. Minimal lossless 3D SMPL-X mesh per person (`rotvec [22,3]`, `betas [10]`, `transl_cam [3]`,
     `depth_m`, `world_xyz [3]`) — omitting redundant derived `joints_3d`/`joints_2d` arrays (~75% fewer tokens)
  3. Monocular 3D ball height & world XYZ (`ball: {score, bbox_xyxy, height_m, xyz_m, valid_3d}`)
     via causal 25-frame window + dual-scale `hybrid` crop bypass + 3-seed `BallHeightHead` ensemble
  4. Compact PnLCalib camera output (`camera_valid`, `camera_status`: `valid | invalid_reprojection |
     ill_conditioned | failed`, optional `camera_invalid_reasons`, `camera: {K, R, C, t} | null`)

Supported modes:
  - `--mode image`    : Single image -> slim JSON (+ optional `--run-pnlcalib`, `--save-vis`)
  - `--mode sequence` : Folder of ordered frames -> slim JSONL (+ optional `--cameras-jsonl`, `--run-pnlcalib`, `--save-vis`)
  - `--mode video`    : Video file -> slim JSONL (+ optional `--cameras-jsonl`, `--run-pnlcalib`, `--save-vis`)
  - `--mode segments` : Multi-GPU (`torchrun`) resumable re-inference on `data/self/segments/{train,validation,test}`

Examples:
  # 1. Single image with live PnLCalib (17-item QC) + overlay visualization:
  python -m soccer_recon.perception.infer_unified \
    --mode image \
    --input data/self/segments/validation/broadcast_m02_s0001/00000000213.jpg \
    --output outputs/unified_demo/00000000213_pred.json \
    --save-vis outputs/unified_demo/00000000213_vis.jpg \
    --run-pnlcalib

  # 2. Video inference with live PnLCalib + visualization video:
  python -m soccer_recon.perception.infer_unified \
    --mode video \
    --input path/to/match.mp4 \
    --output outputs/unified_demo/match_pred.jsonl \
    --save-vis outputs/unified_demo/match_vis.mp4 \
    --run-pnlcalib

  # 3. 8-GPU resumable batch re-inference on data/self/segments:
  torchrun --standalone --nproc_per_node=8 -m soccer_recon.perception.infer_unified \
    --mode segments \
    --segments-root data/self/segments \
    --checkpoint weights/soccer_yolo_unified.pt \
    --batch-size 8 --num-workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PKG_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
ULTRA_REPO_DIR = WORKSPACE_DIR / "third_party/ultralytics"
for _p in (str(WORKSPACE_DIR), str(ULTRA_REPO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ultralytics.utils import nms as yolo_nms

from soccer_recon.perception.ball_height_head import (
    BallHeightHead,
    DEFAULT_CROP_FPN_INPUT_SIZE,
    DEFAULT_CROP_OUTPUT_SIZE,
    DEFAULT_CROP_SIZES,
    camera_is_usable,
    canonical_rays,
    compute_scale_features,
    crop_fpn_spec,
    extract_ball_crop_features,
    extract_ball_frame_features,
    make_ball_crops,
    make_causal_ball_features,
    raw_local_spec,
    scene_descriptor,
)
from soccer_recon.perception.data.dataset import _letterbox_affine_params, _warp_image_isotropic
from soccer_recon.perception.geometry import make_assumed_K, scale_K_affine
from soccer_recon.perception.model import BALL_CLASS_ID, CLASS_NAMES, SoccerYolo
from soccer_recon.calibration.pnlcalib_wrapper import classify_legacy_camera_record, format_compact_camera

DEFAULT_UNIFIED_CKPT = WORKSPACE_DIR / "weights/soccer_yolo_unified.pt"
DEFAULT_BACKUP_MANIFEST = WORKSPACE_DIR / "data/self/segments_json_backup_yoloh_v3/backup_manifest.json"
SEGMENTS_SPLITS = ("train", "validation", "test")

# SMPL-X 22-joint skeleton edges for optional `--save-vis` visualization only (not written to JSON)
SMPLX_22_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 4), (4, 7), (7, 10),
    (0, 2), (2, 5), (5, 8), (8, 11),
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    (9, 13), (13, 16), (16, 18), (18, 20),
    (9, 14), (14, 17), (17, 19), (19, 21),
)

CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "ball": (0, 235, 255),
    "player": (60, 220, 90),
    "goalkeeper": (0, 165, 255),
    "referee": (230, 80, 230),
}


def _now_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _round_list(arr: np.ndarray, ndigits: int) -> Any:
    return np.round(arr.astype(np.float64), ndigits).tolist()


def _normalize_camera_block(rec: Optional[Dict[str, Any]], ow: int, oh: int) -> Tuple[Dict[str, Any], bool, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize any camera record (new slim PnLCalib OR legacy segments JSON) into:
       `(slim_cam_block, camera_valid, K, R, C)`.
    """
    eye3 = np.eye(3, dtype=np.float32)
    z3 = np.zeros(3, dtype=np.float32)
    if not rec:
        return (
            {"camera_valid": False, "camera_status": "failed", "camera_invalid_reasons": ["no_camera_provided"], "camera": None},
            False,
            eye3,
            eye3,
            z3,
        )

    # Already slim schema (from upgraded PnLCalibEstimator or compacted segments JSON)
    if "camera_status" in rec:
        usable = camera_is_usable(rec)
        if usable:
            cam = rec["camera"]
            decl = cam.get("image_size_wh")
            if decl is not None and len(decl) == 2 and int(decl[0]) > 0 and (int(decl[0]) != ow or int(decl[1]) != oh):
                usable = False
        if usable:
            cam = rec["camera"]
            K = np.asarray(cam["K"], dtype=np.float32)
            R = np.asarray(cam["R"], dtype=np.float32)
            C = np.asarray(cam["C"], dtype=np.float32)
            block = {
                "camera_valid": True,
                "camera_status": "valid",
                "camera": format_compact_camera(K, R, C, cam.get("t")),
            }
            return block, True, K, R, C
        block = {
            "camera_valid": False,
            "camera_status": str(rec.get("camera_status") or "failed"),
            "camera_invalid_reasons": list(rec.get("camera_invalid_reasons") or ["camera_invalid"]),
            "camera": None,
        }
        return block, False, eye3, eye3, z3

    # Legacy segments JSON schema (`camera_valid`, `camera`, `calibration`)
    block = classify_legacy_camera_record(rec)
    usable = bool(block["camera_valid"]) and camera_is_usable(block)
    if usable:
        decl = (rec.get("camera") or {}).get("image_size_wh")
        if decl is not None and len(decl) == 2 and int(decl[0]) > 0 and (int(decl[0]) != ow or int(decl[1]) != oh):
            usable = False
            block = {
                "camera_valid": False,
                "camera_status": "ill_conditioned",
                "camera_invalid_reasons": ["image_size_mismatch"],
                "camera": None,
            }
    if usable:
        cam = block["camera"]
        return (
            block,
            True,
            np.asarray(cam["K"], dtype=np.float32),
            np.asarray(cam["R"], dtype=np.float32),
            np.asarray(cam["C"], dtype=np.float32),
        )
    return block, False, eye3, eye3, z3


class UnifiedSoccerEngine:
    """Single-checkpoint inference engine running 4-class 2D det + 3D SMPL-X mesh + 3-seed ball height."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_UNIFIED_CKPT,
        *,
        device: str | torch.device = "cuda:0",
        use_ensemble: bool = True,
        ball_conf_thres: Optional[float] = None,
        person_conf_thres: float = 0.25,
        iou_thres: float = 0.50,
        max_det: int = 100,
        enable_mesh: bool = True,
    ):
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.checkpoint_sha256 = _sha256_file(self.checkpoint_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.enable_mesh = bool(enable_mesh)
        self.person_conf_thres = float(person_conf_thres)
        self.iou_thres = float(iou_thres)
        self.max_det = int(max_det)

        ck = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        self.arch: str = str(ck.get("arch", "p2"))
        hw = ck.get("input_hw") or ck.get("ball_height_config", {}).get("input_shape", [736, 1280])
        self.input_hw: Tuple[int, int] = (int(hw[0]), int(hw[1]))
        self.bh_cfg: Dict[str, Any] = dict(ck["ball_height_config"])
        self.ball_height_exp_name: str = str(ck.get("ball_height_exp_name", "unified_ball_height"))
        self.ball_conf_thres: float = (
            float(ball_conf_thres)
            if ball_conf_thres is not None
            else float(self.bh_cfg.get("detection_score", 0.10))
        )

        self.model = SoccerYolo(
            arch=self.arch,
            pretrained_yolo11x=None,
            enable_mesh=self.enable_mesh,
            enable_ball_height=True,
            ball_height_config=self.bh_cfg,
            verbose=False,
        )
        sd = ck.get("ema") or ck.get("model") or ck
        if not self.enable_mesh:
            sd = {k: v for k, v in sd.items() if not k.startswith("mesh_head.")}
        self.model.load_state_dict(sd, strict=True)
        self.model = self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        ens_list = ck.get("ball_height_ensemble") if use_ensemble else None
        self.height_heads: nn.ModuleList = nn.ModuleList()
        self.height_weights: List[float] = []
        self.height_seeds: List[int] = []
        if ens_list:
            for item in ens_list:
                h = BallHeightHead(fpn_channels=self.model.fpn_channels, config=self.bh_cfg)
                h.load_state_dict(item["state_dict"], strict=True)
                h = h.to(self.device).eval()
                for p in h.parameters():
                    p.requires_grad_(False)
                self.height_heads.append(h)
                self.height_weights.append(float(item.get("weight", 1.0 / len(ens_list))))
                self.height_seeds.append(int(item.get("seed", len(self.height_seeds))))
        else:
            assert self.model.ball_height_head is not None
            self.height_heads.append(self.model.ball_height_head)
            self.height_weights.append(1.0)
            self.height_seeds.append(int(ck.get("ball_height_primary_seed", 0)))

        w_sum = sum(self.height_weights)
        self.height_weights = [w / max(w_sum, 1e-12) for w in self.height_weights]

        self.c0, self.c1, self.c2, self.c_last, self.raw_local_dim = raw_local_spec(self.model.fpn_channels)
        self.crop_mode: str = str(self.bh_cfg.get("crop_mode", "frozen_fpn"))
        self.use_crop_bypass: bool = bool(self.bh_cfg.get("use_crop_bypass", False))
        self.use_scale_features: bool = bool(self.bh_cfg.get("use_scale_features", False))
        self.crop_sizes: Tuple[int, ...] = tuple(int(s) for s in self.bh_cfg.get("crop_sizes", DEFAULT_CROP_SIZES))
        self.crop_fpn_size: int = int(self.bh_cfg.get("crop_output_size", DEFAULT_CROP_FPN_INPUT_SIZE))
        self.crop_pix_size: int = int(self.bh_cfg.get("pixel_crop_output_size", DEFAULT_CROP_OUTPUT_SIZE))
        self.window_frames: int = int(self.bh_cfg.get("window_frames", 25))
        self.num_candidates: int = int(self.bh_cfg.get("candidates", 3))
        self.candidate_score: float = float(self.bh_cfg.get("candidate_score", 0.02))
        self.candidate_nms_iou: float = float(self.bh_cfg.get("candidate_nms_iou", 0.50))
        self.fps: float = float(self.bh_cfg.get("fps", 25.0))
        self.min_ray_vert: float = float(self.bh_cfg.get("minimum_ray_vertical", 0.01))
        self.prior_init_m: float = float(self.bh_cfg.get("prior_init_m", 0.2))
        del ck, sd

    def preprocess_bgr(self, bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert BGR image -> `(img_chw_u8, affine [3], orig_hw [2], thumb, hist)`."""
        H_in, W_in = self.input_hw
        oh, ow = bgr.shape[:2]
        thumb, hist = scene_descriptor(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        s, tx, ty = _letterbox_affine_params(ow, oh, H_in, W_in, scale_jitter=0.0, translate_jitter=0.0)
        warped = _warp_image_isotropic(rgb, s, tx, ty, H_in, W_in)
        img_u8 = np.ascontiguousarray(warped.transpose(2, 0, 1))
        return (
            img_u8,
            np.array([s, tx, ty], dtype=np.float32),
            np.array([oh, ow], dtype=np.int32),
            thumb,
            hist,
        )

    @torch.inference_mode()
    def infer_frame_batch(
        self,
        imgs_u8: torch.Tensor,
        bgr_list: Sequence[np.ndarray],
        aff_np: np.ndarray,
        orig_hw_np: np.ndarray,
        cam_valid_np: np.ndarray,
        K_orig_np: np.ndarray,
        R_orig_np: np.ndarray,
        C_orig_np: np.ndarray,
        *,
        return_vis_joints: bool = False,
    ) -> Dict[str, Any]:
        """Run ONE unified GPU pass returning slim LLM-ready object lists + ball RoI/crop tensors."""
        B = imgs_u8.shape[0]
        H_in, W_in = self.input_hw
        imgs = imgs_u8.to(self.device, non_blocking=True).float().div_(255.0)
        fpn_feats, det_out = self.model.forward_fpn_and_detect(imgs)
        raw_pred = det_out[0] if isinstance(det_out, (tuple, list)) else det_out

        # 1. Ball height per-frame RoI features (FP32 compute -> FP16 store)
        enc = extract_ball_frame_features(
            fpn_feats,
            raw_pred,
            input_hw=self.input_hw,
            num_candidates=self.num_candidates,
            candidate_score=self.candidate_score,
            candidate_nms_iou=self.candidate_nms_iou,
        )
        raw_local_fp16 = enc["raw_local"].cpu().numpy().astype(np.float16)
        raw_scene_fp16 = enc["raw_scene"].cpu().numpy().astype(np.float16)
        ball_boxes_in = enc["boxes"].cpu().numpy().astype(np.float32)
        ball_scores = enc["scores"].cpu().numpy().astype(np.float32)
        ball_cand_valid = enc["candidate_valid"].cpu().numpy().astype(bool)

        # 2. 4-class NMS + class-specific confidence filter
        min_conf = min(self.person_conf_thres, self.ball_conf_thres)
        nms_preds = yolo_nms.non_max_suppression(
            raw_pred,
            conf_thres=min_conf,
            iou_thres=self.iou_thres,
            agnostic=False,
            max_det=self.max_det,
            nc=self.model.nc,
        )

        det_boxes_in: List[np.ndarray] = []
        det_scores: List[np.ndarray] = []
        det_classes: List[np.ndarray] = []
        person_boxes_list: List[torch.Tensor] = []
        person_det_pos: List[List[int]] = []

        for b in range(B):
            p = nms_preds[b]
            if p.numel() > 0:
                boxes = p[:, :4]
                scores = p[:, 4]
                classes = p[:, 5].long()
                keep = torch.where(
                    classes == BALL_CLASS_ID,
                    scores >= self.ball_conf_thres,
                    scores >= self.person_conf_thres,
                )
                boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
                boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0.0, float(W_in))
                boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0.0, float(H_in))
                order = torch.argsort(scores, descending=True)
                boxes, scores, classes = boxes[order], scores[order], classes[order]
            else:
                boxes = torch.zeros((0, 4), device=self.device, dtype=torch.float32)
                scores = torch.zeros((0,), device=self.device, dtype=torch.float32)
                classes = torch.zeros((0,), device=self.device, dtype=torch.long)

            p_mask = classes >= 1
            p_idx = p_mask.nonzero(as_tuple=True)[0]
            person_boxes_list.append(boxes[p_mask])
            person_det_pos.append(p_idx.cpu().tolist())
            det_boxes_in.append(boxes.cpu().numpy())
            det_scores.append(scores.cpu().numpy())
            det_classes.append(classes.cpu().numpy())

        # 3. 3D SMPL-X mesh prediction (minimal lossless parameters only)
        mesh_per_frame: List[Dict[int, Dict[str, Any]]] = [{} for _ in range(B)]
        vis_joints_per_frame: List[Dict[int, np.ndarray]] = [{} for _ in range(B)]
        if self.enable_mesh and self.model.mesh_head is not None and any(pb.numel() > 0 for pb in person_boxes_list):
            K_in_list = []
            for b in range(B):
                s_b, tx_b, ty_b = float(aff_np[b, 0]), float(aff_np[b, 1]), float(aff_np[b, 2])
                oh_b, ow_b = int(orig_hw_np[b, 0]), int(orig_hw_np[b, 1])
                K_base = K_orig_np[b] if bool(cam_valid_np[b]) else make_assumed_K(ow_b, oh_b)
                K_in_list.append(scale_K_affine(K_base, s_b, s_b, tx_b, ty_b))
            K_in_t = torch.from_numpy(np.stack(K_in_list, axis=0)).to(self.device, dtype=torch.float32)

            mesh_out = self.model.mesh_head(
                fpn_feats=fpn_feats,
                input_hw=self.input_hw,
                boxes_in_list=person_boxes_list,
                K_in=K_in_t,
                k_dist=None,
            )
            if mesh_out:
                bidx_np = mesh_out["batch_idx"].cpu().numpy()
                rotvec_np = mesh_out["rotvec"].cpu().numpy()
                betas_np = mesh_out["betas"].cpu().numpy()
                t_pelvis_np = mesh_out["transl_pelvis"].cpu().numpy()
                dist_np = mesh_out["dist"].squeeze(-1).cpu().numpy()
                j2d_in_np = mesh_out["j2d"].cpu().numpy() if return_vis_joints else None

                per_img_cursor = [0] * B
                for i in range(len(bidx_np)):
                    b = int(bidx_np[i])
                    loc_idx = per_img_cursor[b]
                    per_img_cursor[b] += 1
                    det_i = person_det_pos[b][loc_idx]

                    cam_ok = bool(cam_valid_np[b])
                    if cam_ok:
                        pelvis_world = (
                            C_orig_np[b].astype(np.float64)
                            + R_orig_np[b].astype(np.float64).T @ t_pelvis_np[i].astype(np.float64)
                        )
                        world_xyz = _round_list(pelvis_world, 3) if np.isfinite(pelvis_world).all() else None
                    else:
                        world_xyz = None

                    mesh_per_frame[b][det_i] = {
                        "rotvec": _round_list(rotvec_np[i], 3),
                        "betas": _round_list(betas_np[i], 3),
                        "transl_cam": _round_list(t_pelvis_np[i], 3),
                        "depth_m": round(float(dist_np[i]), 3),
                        "world_xyz": world_xyz,
                    }
                    if return_vis_joints and j2d_in_np is not None:
                        s_b, tx_b, ty_b = float(aff_np[b, 0]), float(aff_np[b, 1]), float(aff_np[b, 2])
                        j2d_orig = np.empty_like(j2d_in_np[i])
                        j2d_orig[:, 0] = (j2d_in_np[i, :, 0] - tx_b) / s_b
                        j2d_orig[:, 1] = (j2d_in_np[i, :, 1] - ty_b) / s_b
                        vis_joints_per_frame[b][det_i] = j2d_orig

        del fpn_feats, det_out, raw_pred

        # 4. Dual-scale ball crops ONLY on detected-ball frames
        n_scales = len(self.crop_sizes)
        crop_fpn_out: Optional[np.ndarray] = None
        crops_pix_out: Optional[np.ndarray] = None
        if self.use_crop_bypass:
            need_fpn = self.crop_mode in ("frozen_fpn", "hybrid")
            need_pix = self.crop_mode in ("lightweight_cnn", "hybrid")
            active_idx: List[int] = []
            active_fpn_crops: List[np.ndarray] = []
            if need_pix:
                crops_pix_out = np.full((B, n_scales, 3, self.crop_pix_size, self.crop_pix_size), 114, dtype=np.uint8)

            for b in range(B):
                if bool(ball_cand_valid[b, 0]) and float(ball_scores[b, 0]) >= self.ball_conf_thres:
                    s_b, tx_b, ty_b = float(aff_np[b, 0]), float(aff_np[b, 1]), float(aff_np[b, 2])
                    cx_orig = (0.5 * (float(ball_boxes_in[b, 0, 0]) + float(ball_boxes_in[b, 0, 2])) - tx_b) / s_b
                    cy_orig = (0.5 * (float(ball_boxes_in[b, 0, 1]) + float(ball_boxes_in[b, 0, 3])) - ty_b) / s_b
                    if need_fpn:
                        c256 = make_ball_crops(bgr_list[b], (cx_orig, cy_orig), sizes=self.crop_sizes, output_size=self.crop_fpn_size)
                        active_idx.append(b)
                        active_fpn_crops.append(c256)
                    if need_pix and crops_pix_out is not None:
                        crops_pix_out[b] = make_ball_crops(bgr_list[b], (cx_orig, cy_orig), sizes=self.crop_sizes, output_size=self.crop_pix_size)

            if need_fpn:
                _, _, _, _, raw_crop_dim = crop_fpn_spec(self.model.fpn_channels)
                crop_fpn_out = np.zeros((B, n_scales, raw_crop_dim), dtype=np.float16)
                if active_idx:
                    c_arr = np.concatenate(active_fpn_crops, axis=0)
                    c_t = torch.from_numpy(c_arr).to(self.device, non_blocking=True).float().div_(255.0)
                    c_fpn, _ = self.model.forward_fpn_and_detect(c_t)
                    c_desc = extract_ball_crop_features(c_fpn, num_scales=n_scales).cpu().numpy().astype(np.float16)
                    for k_i, b_i in enumerate(active_idx):
                        crop_fpn_out[b_i] = c_desc[k_i]
                    del c_t, c_fpn

        # 5. Build ultra-clean LLM-friendly `objects` list per frame
        objects_per_frame: List[List[Dict[str, Any]]] = []
        vis_joints_aligned: List[List[Optional[np.ndarray]]] = []
        for b in range(B):
            s_b, tx_b, ty_b = float(aff_np[b, 0]), float(aff_np[b, 1]), float(aff_np[b, 2])
            oh_b, ow_b = int(orig_hw_np[b, 0]), int(orig_hw_np[b, 1])
            boxes_b = det_boxes_in[b]
            scores_b = det_scores[b]
            classes_b = det_classes[b]

            objs: List[Dict[str, Any]] = []
            vj_list: List[Optional[np.ndarray]] = []
            for i in range(len(scores_b)):
                cid = int(classes_b[i])
                x1 = min(max((float(boxes_b[i, 0]) - tx_b) / s_b, 0.0), float(ow_b))
                y1 = min(max((float(boxes_b[i, 1]) - ty_b) / s_b, 0.0), float(oh_b))
                x2 = min(max((float(boxes_b[i, 2]) - tx_b) / s_b, 0.0), float(ow_b))
                y2 = min(max((float(boxes_b[i, 3]) - ty_b) / s_b, 0.0), float(oh_b))
                if x2 <= x1 or y2 <= y1:
                    continue
                obj: Dict[str, Any] = {
                    "cls": CLASS_NAMES.get(cid, f"cls_{cid}"),
                    "conf": round(float(scores_b[i]), 3),
                    "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                }
                if cid >= 1 and i in mesh_per_frame[b]:
                    obj["mesh_3d"] = mesh_per_frame[b][i]
                objs.append(obj)
                vj_list.append(vis_joints_per_frame[b].get(i) if return_vis_joints else None)
            objects_per_frame.append(objs)
            vis_joints_aligned.append(vj_list)

        return {
            "raw_local": raw_local_fp16,
            "raw_scene": raw_scene_fp16,
            "ball_boxes_in": ball_boxes_in,
            "ball_scores": ball_scores,
            "ball_cand_valid": ball_cand_valid,
            "crop_fpn": crop_fpn_out,
            "crops_pix": crops_pix_out,
            "objects": objects_per_frame,
            "vis_joints": vis_joints_aligned,
        }

    @torch.inference_mode()
    def predict_sequence_ball_heights(
        self,
        frame_ids: np.ndarray,
        raw_local: np.ndarray,
        raw_scene: np.ndarray,
        ball_boxes_in: np.ndarray,
        ball_scores: np.ndarray,
        ball_cand_valid: np.ndarray,
        affine: np.ndarray,
        orig_hw: np.ndarray,
        thumb: np.ndarray,
        hist: np.ndarray,
        cam_valid: np.ndarray,
        K_arr: np.ndarray,
        R_arr: np.ndarray,
        C_arr: np.ndarray,
        crop_fpn: Optional[np.ndarray],
        crops_pix: Optional[np.ndarray],
        *,
        eval_batch_size: int = 256,
    ) -> List[Optional[Dict[str, Any]]]:
        """Run exact causal 25-frame ball tracking + 3-seed `BallHeightHead` ensemble -> slim `ball` dict or None."""
        N = len(frame_ids)
        if N == 0:
            return []

        safe_s = np.where(affine[:, 0:1] > 1e-6, affine[:, 0:1], 1.0)
        bx_c = 0.5 * (ball_boxes_in[..., 0] + ball_boxes_in[..., 2])
        by_c = 0.5 * (ball_boxes_in[..., 1] + ball_boxes_in[..., 3])
        uv_orig = np.stack([(bx_c - affine[:, 1:2]) / safe_s, (by_c - affine[:, 2:3]) / safe_s], axis=-1).astype(np.float32)

        q_all, a_all, dz_all, gv_all = canonical_rays(
            uv_orig, K_arr, R_arr, C_arr, cam_valid, minimum_vertical=self.min_ray_vert
        )
        prior_all = np.full(ball_scores.shape, self.prior_init_m, dtype=np.float32)

        win = self.window_frames
        fid_to_idx = {int(fid): idx for idx, fid in enumerate(frame_ids)}
        windows = np.full((N, win), -1, dtype=np.int32)
        for i in range(N):
            fid = int(frame_ids[i])
            for wi, off in enumerate(range(1 - win, 1)):
                j = fid_to_idx.get(fid + off)
                if j is not None:
                    windows[i, wi] = j

        b0_in = ball_boxes_in[:, 0].astype(np.float64)
        aff64 = affine.astype(np.float64)
        s64 = np.where(aff64[:, 0] > 1e-6, aff64[:, 0], 1.0)
        b0_orig = np.stack(
            [
                (b0_in[:, 0] - aff64[:, 1]) / s64,
                (b0_in[:, 1] - aff64[:, 2]) / s64,
                (b0_in[:, 2] - aff64[:, 1]) / s64,
                (b0_in[:, 3] - aff64[:, 2]) / s64,
            ],
            axis=-1,
        )
        orig_wh = orig_hw[:, ::-1].astype(np.float64)

        results: List[Optional[Dict[str, Any]]] = [None] * N
        for start in range(0, N, eval_batch_size):
            stop = min(N, start + eval_batch_size)
            w = windows[start:stop]
            valid = w >= 0
            safe = np.maximum(w, 0)
            delta = (frame_ids[safe] - frame_ids[start:stop, None]) / float(self.fps)
            delta = np.where(valid, delta, 0.0).astype(np.float32)

            feat = make_causal_ball_features(
                raw_local=raw_local[safe],
                boxes=ball_boxes_in[safe],
                scores=ball_scores[safe],
                candidate_valid=ball_cand_valid[safe],
                prior=prior_all[safe],
                q=q_all[safe],
                a=a_all[safe],
                dz=dz_all[safe],
                C=C_arr[safe],
                camera_valid=gv_all[safe],
                frame_valid=valid,
                time_delta=delta,
                thumb=thumb[safe],
                hist=hist[safe],
                input_shape=self.input_hw,
                c0=self.c0,
                c1=self.c1,
                fps=self.fps,
            )

            B_cur = stop - start
            det_mask = feat["candidate_valid"] & (feat["score"] >= self.ball_conf_thres)
            det_ids = np.flatnonzero(det_mask)
            ens_height_all = np.full((B_cur,), np.nan, dtype=np.float32)

            if len(det_ids) > 0:
                sub_safe = safe[det_ids]
                sub_choices = feat["choices"][det_ids].astype(np.int64)
                hist_raw_local = raw_local[sub_safe, sub_choices]

                batch_t: Dict[str, torch.Tensor] = {
                    "raw_scene": torch.from_numpy(raw_scene[start + det_ids]).to(self.device),
                    "history_raw_local": torch.from_numpy(hist_raw_local).to(self.device),
                    "tracked_box_score": torch.from_numpy(feat["tracked_box_score"][det_ids]).to(self.device),
                    "geometry": torch.from_numpy(feat["geometry"][det_ids]).to(self.device),
                    "history_geo": torch.from_numpy(feat["history_geo"][det_ids]).to(self.device),
                    "history_valid": torch.from_numpy(feat["history_valid"][det_ids]).to(self.device),
                    "prior": torch.from_numpy(feat["prior"][det_ids]).to(self.device),
                }
                if self.use_crop_bypass:
                    if self.crop_mode in ("frozen_fpn", "hybrid") and crop_fpn is not None:
                        batch_t["crop_fpn"] = torch.from_numpy(crop_fpn[start + det_ids]).to(self.device)
                    if self.crop_mode in ("lightweight_cnn", "hybrid") and crops_pix is not None:
                        batch_t["crops"] = torch.from_numpy(crops_pix[start + det_ids]).to(self.device)
                if self.use_scale_features:
                    g_idx = start + det_ids
                    sf = compute_scale_features(
                        boxes_xyxy=b0_orig[g_idx],
                        image_wh=orig_wh[g_idx],
                        scores=ball_scores[g_idx, 0].astype(np.float64),
                        camera_valid=cam_valid[g_idx],
                        K=K_arr[g_idx],
                        R=R_arr[g_idx],
                        C=C_arr[g_idx],
                        q=feat["q"][det_ids],
                        candidate_valid=feat["candidate_valid"][det_ids],
                        geometry_valid=feat["geometry_valid"][det_ids],
                        minimum_ray_vertical=self.min_ray_vert,
                    )
                    batch_t["scale_features"] = torch.from_numpy(sf).to(self.device)

                preds_per_head = [
                    h_mod(batch_t)["height"].detach().cpu().numpy().astype(np.float32)
                    for h_mod in self.height_heads
                ]
                comp_mat = np.stack(preds_per_head, axis=-1)
                weights_arr = np.asarray(self.height_weights, dtype=np.float32)[None, :]
                ens_height_all[det_ids] = (comp_mat * weights_arr).sum(axis=-1)

            for loc in range(B_cur):
                g_i = start + loc
                if not bool(det_mask[loc]):
                    results[g_i] = None
                    continue

                c_valid = bool(cam_valid[g_i])
                h_val = float(ens_height_all[loc])
                bx = b0_orig[g_i]
                ow_i, oh_i = float(orig_hw[g_i, 1]), float(orig_hw[g_i, 0])
                box_clean = [
                    round(min(max(float(bx[0]), 0.0), ow_i), 1),
                    round(min(max(float(bx[1]), 0.0), oh_i), 1),
                    round(min(max(float(bx[2]), 0.0), ow_i), 1),
                    round(min(max(float(bx[3]), 0.0), oh_i), 1),
                ]
                if not c_valid:
                    xyz_out, v3d, reason = None, False, "camera_invalid"
                elif not bool(feat["geometry_valid"][loc]):
                    xyz_out, v3d, reason = None, False, "degenerate_camera_ray"
                else:
                    qv = feat["q"][loc].astype(np.float64)
                    av = feat["a"][loc].astype(np.float64)
                    dz_v = float(feat["dz"][loc])
                    cz_v = float(feat["cz"][loc])
                    xy = qv + h_val * av
                    xyz = np.array([xy[0], xy[1], h_val], dtype=np.float64)
                    fwd = ((h_val - cz_v) / (dz_v if abs(dz_v) > 1e-8 else 1.0)) > 0.0
                    if np.isfinite(xyz).all() and h_val >= 0.0 and fwd:
                        xyz_out = [round(float(xyz[0]), 3), round(float(xyz[1]), 3), round(float(xyz[2]), 3)]
                        v3d, reason = True, None
                    else:
                        xyz_out, v3d, reason = None, False, "invalid_3d_ray"

                ball_rec: Dict[str, Any] = {
                    "score": round(float(feat["score"][loc]), 3),
                    "bbox_xyxy": box_clean,
                    "height_m": round(h_val, 3),
                    "xyz_m": xyz_out,
                    "valid_3d": v3d,
                }
                if reason is not None:
                    ball_rec["reason"] = reason
                results[g_i] = ball_rec
        return results


def build_slim_frame_record(
    *,
    image_name: str,
    image_wh: Tuple[int, int],
    cam_block: Dict[str, Any],
    ball_rec: Optional[Dict[str, Any]],
    objects: List[Dict[str, Any]],
    sequence_id: Optional[str] = None,
    split: Optional[str] = None,
    frame_id: Optional[int] = None,
    uid: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the canonical compact LLM-friendly per-frame JSON dict."""
    rec: Dict[str, Any] = {}
    if sequence_id is not None:
        rec["sequence_id"] = sequence_id
    if split is not None:
        rec["split"] = split
    if frame_id is not None:
        rec["frame_id"] = int(frame_id)
    if uid is not None:
        rec["uid"] = uid
    rec["image"] = image_name
    rec["image_wh"] = [int(image_wh[0]), int(image_wh[1])]
    rec["camera_valid"] = bool(cam_block["camera_valid"])
    rec["camera_status"] = str(cam_block["camera_status"])
    if not rec["camera_valid"] and cam_block.get("camera_invalid_reasons"):
        rec["camera_invalid_reasons"] = list(cam_block["camera_invalid_reasons"])
    rec["camera"] = cam_block["camera"] if rec["camera_valid"] else None
    rec["ball"] = ball_rec
    rec["objects"] = objects
    return rec


# ---------------------------------------------------------------------------
# Visualization helper (4-class 2D boxes + 3D SMPL-X skeletons + ball height)
# ---------------------------------------------------------------------------
def draw_unified_overlay(
    image_bgr: np.ndarray,
    objects: List[Dict[str, Any]],
    ball_rec: Optional[Dict[str, Any]] = None,
    vis_joints: Optional[List[Optional[np.ndarray]]] = None,
    pnl_estimator: Any = None,
    pnl_raw_params: Any = None,
) -> np.ndarray:
    vis = image_bgr.copy()
    if pnl_estimator is not None and pnl_raw_params is not None:
        vis = pnl_estimator.draw_pitch_lines(vis, pnl_raw_params)

    for idx, obj in enumerate(objects):
        cls_name = str(obj["cls"])
        color = CLASS_COLORS_BGR.get(cls_name, (255, 255, 255))
        x1, y1, x2, y2 = [int(round(v)) for v in obj["bbox_xyxy"]]
        conf = float(obj["conf"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        j2d = vis_joints[idx] if (vis_joints is not None and idx < len(vis_joints)) else None
        if j2d is not None:
            for a_i, b_i in SMPLX_22_EDGES:
                pa = (int(round(j2d[a_i, 0])), int(round(j2d[a_i, 1])))
                pb = (int(round(j2d[b_i, 0])), int(round(j2d[b_i, 1])))
                cv2.line(vis, pa, pb, (255, 220, 60), 1, cv2.LINE_AA)
            for k_i in range(len(j2d)):
                pk = (int(round(j2d[k_i, 0])), int(round(j2d[k_i, 1])))
                cv2.circle(vis, pk, 2, (40, 255, 255), -1, cv2.LINE_AA)

        mesh = obj.get("mesh_3d")
        if mesh is not None:
            label = f"{cls_name[:3]} {conf:.2f} {mesh['depth_m']:.1f}m"
        else:
            label = f"{cls_name} {conf:.2f}"
        cv2.putText(vis, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    if ball_rec is not None:
        bh = ball_rec["height_m"]
        bxyz = ball_rec.get("xyz_m")
        if bxyz is not None:
            hud = f"Ball H={bh:.2f}m | World XYZ=({bxyz[0]:.1f}, {bxyz[1]:.1f}, {bxyz[2]:.2f})m | score={ball_rec['score']:.2f}"
        else:
            hud = f"Ball H={bh:.2f}m (diag; {ball_rec.get('reason')}) | score={ball_rec['score']:.2f}"
        bx1, by1, bx2, by2 = [int(round(v)) for v in ball_rec["bbox_xyxy"]]
        bcx, bcy = (bx1 + bx2) // 2, (by1 + by2) // 2
        cv2.circle(vis, (bcx, bcy), 10, (0, 235, 255), 2, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"H={bh:.2f}m",
            (bx2 + 8, min(vis.shape[0] - 8, by2 + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 235, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        hud = "Ball: not detected"
    cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 820), 40), (20, 20, 20), -1)
    cv2.putText(vis, hud, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 235, 255), 2, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# Fast zero-copy shared-memory DataLoader for sequence / segments decoding
# ---------------------------------------------------------------------------
class _SeqFrameDataset(Dataset):
    def __init__(self, img_paths: Sequence[Path], input_hw: Tuple[int, int]):
        self.img_paths = list(img_paths)
        self.h_in, self.w_in = int(input_hw[0]), int(input_hw[1])

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        cv2.setNumThreads(1)
        p = self.img_paths[idx]
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(p)
        oh, ow = bgr.shape[:2]
        thumb, hist = scene_descriptor(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        s, tx, ty = _letterbox_affine_params(ow, oh, self.h_in, self.w_in, scale_jitter=0.0, translate_jitter=0.0)
        warped = _warp_image_isotropic(rgb, s, tx, ty, self.h_in, self.w_in)
        img_u8 = torch.from_numpy(np.ascontiguousarray(warped.transpose(2, 0, 1)))
        return idx, img_u8, torch.from_numpy(bgr), np.array([s, tx, ty], dtype=np.float32), np.array([oh, ow], dtype=np.int32), thumb, hist


def _seq_collate(batch):
    idxs = [b[0] for b in batch]
    imgs = torch.stack([b[1] for b in batch], dim=0)
    bgrs = [b[2].numpy() for b in batch]
    affs = np.stack([b[3] for b in batch], axis=0)
    hws = np.stack([b[4] for b in batch], axis=0)
    thumbs = np.stack([b[5] for b in batch], axis=0)
    hists = np.stack([b[6] for b in batch], axis=0)
    return idxs, imgs, bgrs, affs, hws, thumbs, hists


# ---------------------------------------------------------------------------
# Mode 1/2/3: Standalone image / sequence / video inference
# ---------------------------------------------------------------------------
def _load_cameras_jsonl(path: Optional[Path]) -> Dict[Any, Dict[str, Any]]:
    if path is None:
        return {}
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        return {"__single__": obj}
    out: Dict[Any, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            for key in ("image", "file_name"):
                if isinstance(r.get(key), str):
                    out[r[key]] = r
            if "frame_id" in r:
                out[int(r["frame_id"])] = r
            if "frame_index" in r:
                out[int(r["frame_index"])] = r
            out[f"__line_{i}"] = r
    return out


def run_standalone_image(
    engine: UnifiedSoccerEngine,
    image_path: Path,
    output_path: Path,
    *,
    camera_json: Optional[Path] = None,
    run_pnlcalib: bool = False,
    save_vis: Optional[Path] = None,
) -> Dict[str, Any]:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(image_path)
    oh, ow = bgr.shape[:2]

    pnl_est = None
    pnl_raw = None
    cam_rec: Optional[Dict[str, Any]] = None
    if run_pnlcalib:
        from soccer_recon.calibration.pnlcalib_wrapper import PnLCalibEstimator
        pnl_est = PnLCalibEstimator(device=engine.device)
        cam_rec, pnl_raw = pnl_est.estimate_bgr(bgr)
    elif camera_json is not None and camera_json.is_file():
        cam_rec = json.loads(camera_json.read_text(encoding="utf-8"))
    elif image_path.with_suffix(".json").is_file():
        cam_rec = json.loads(image_path.with_suffix(".json").read_text(encoding="utf-8"))

    cam_block, c_valid, K, R, C = _normalize_camera_block(cam_rec, ow, oh)
    img_u8, aff, orig_hw, thumb, hist = engine.preprocess_bgr(bgr)

    out_b = engine.infer_frame_batch(
        imgs_u8=torch.from_numpy(img_u8).unsqueeze(0),
        bgr_list=[bgr],
        aff_np=aff[None],
        orig_hw_np=orig_hw[None],
        cam_valid_np=np.array([c_valid], dtype=bool),
        K_orig_np=K[None],
        R_orig_np=R[None],
        C_orig_np=C[None],
        return_vis_joints=(save_vis is not None),
    )
    fid = int(cam_rec.get("frame_id", 1)) if isinstance(cam_rec, dict) and str(cam_rec.get("frame_id", "")).isdigit() else 1
    bh_list = engine.predict_sequence_ball_heights(
        frame_ids=np.array([fid], dtype=np.int64),
        raw_local=out_b["raw_local"],
        raw_scene=out_b["raw_scene"],
        ball_boxes_in=out_b["ball_boxes_in"],
        ball_scores=out_b["ball_scores"],
        ball_cand_valid=out_b["ball_cand_valid"],
        affine=aff[None],
        orig_hw=orig_hw[None],
        thumb=thumb[None],
        hist=hist[None],
        cam_valid=np.array([c_valid], dtype=bool),
        K_arr=K[None],
        R_arr=R[None],
        C_arr=C[None],
        crop_fpn=out_b["crop_fpn"],
        crops_pix=out_b["crops_pix"],
    )

    objs = out_b["objects"][0]
    ball_rec = bh_list[0]
    result = build_slim_frame_record(
        image_name=image_path.name,
        image_wh=(ow, oh),
        cam_block=cam_block,
        ball_rec=ball_rec,
        objects=objs,
        frame_id=fid,
    )
    _atomic_write_text(output_path, json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    if save_vis is not None:
        vis = draw_unified_overlay(
            bgr, objs, ball_rec, vis_joints=out_b["vis_joints"][0],
            pnl_estimator=pnl_est, pnl_raw_params=pnl_raw,
        )
        save_vis.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_vis), vis)

    n_meshes = sum(1 for o in objs if "mesh_3d" in o)
    print(
        f"[infer image] {image_path.name}: objs={len(objs)} meshes={n_meshes} "
        f"cam={cam_block['camera_status']} ball={ball_rec} | json_bytes={output_path.stat().st_size:,}",
        flush=True,
    )
    return result


def run_standalone_sequence_or_video(
    engine: UnifiedSoccerEngine,
    input_path: Path,
    output_path: Path,
    *,
    is_video: bool,
    cameras_jsonl: Optional[Path] = None,
    run_pnlcalib: bool = False,
    save_vis: Optional[Path] = None,
    batch_size: int = 8,
    max_frames: int = 0,
) -> None:
    cam_lookup = _load_cameras_jsonl(cameras_jsonl)
    pnl_est = None
    if run_pnlcalib:
        from soccer_recon.calibration.pnlcalib_wrapper import PnLCalibEstimator
        pnl_est = PnLCalibEstimator(device=engine.device)

    bgr_frames: List[np.ndarray] = []
    frame_names: List[str] = []
    frame_ids_list: List[int] = []
    cam_recs: List[Optional[Dict[str, Any]]] = []
    pnl_raws: List[Any] = []
    fps_vid = engine.fps

    if is_video:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {input_path}")
        fps_vid = float(cap.get(cv2.CAP_PROP_FPS) or engine.fps)
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            idx += 1
            bgr_frames.append(bgr)
            frame_names.append(f"frame_{idx:06d}.jpg")
            frame_ids_list.append(idx)
            if pnl_est is not None:
                crec, praw = pnl_est.estimate_bgr(bgr)
                cam_recs.append(crec)
                pnl_raws.append(praw)
            else:
                cam_recs.append(cam_lookup.get(idx) or cam_lookup.get(f"__line_{idx - 1}"))
                pnl_raws.append(None)
            if max_frames > 0 and idx >= max_frames:
                break
        cap.release()
    else:
        img_paths = sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if max_frames > 0:
            img_paths = img_paths[:max_frames]
        for idx, p in enumerate(img_paths):
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            bgr_frames.append(bgr)
            frame_names.append(p.name)
            fid = int(p.stem) if p.stem.isdigit() else (idx + 1)
            frame_ids_list.append(fid)
            if pnl_est is not None:
                crec, praw = pnl_est.estimate_bgr(bgr)
                cam_recs.append(crec)
                pnl_raws.append(praw)
            else:
                crec = cam_lookup.get(p.name) or cam_lookup.get(fid)
                if crec is None and p.with_suffix(".json").is_file():
                    crec = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
                cam_recs.append(crec)
                pnl_raws.append(None)

    N = len(bgr_frames)
    if N == 0:
        raise RuntimeError(f"No readable frames found in {input_path}")

    raw_local_list, raw_scene_list = [], []
    boxes_list, scores_list, cvalid_list = [], [], []
    aff_all, hw_all, thumb_all, hist_all = [], [], [], []
    cam_blocks: List[Dict[str, Any]] = []
    cam_valid_arr = np.zeros((N,), dtype=bool)
    K_arr = np.repeat(np.eye(3, dtype=np.float32)[None], N, axis=0)
    R_arr = np.repeat(np.eye(3, dtype=np.float32)[None], N, axis=0)
    C_arr = np.zeros((N, 3), dtype=np.float32)
    crop_fpn_list, crops_pix_list = [], []
    objs_all: List[List[Dict[str, Any]]] = []
    vis_joints_all: List[List[Optional[np.ndarray]]] = []

    for start in range(0, N, batch_size):
        stop = min(N, start + batch_size)
        imgs_b, aff_b, hw_b, th_b, hi_b = [], [], [], [], []
        for i in range(start, stop):
            oh, ow = bgr_frames[i].shape[:2]
            cblk, cv_i, K_i, R_i, C_i = _normalize_camera_block(cam_recs[i], ow, oh)
            cam_blocks.append(cblk)
            cam_valid_arr[i] = cv_i
            K_arr[i], R_arr[i], C_arr[i] = K_i, R_i, C_i
            u8, af, hw, th, hi = engine.preprocess_bgr(bgr_frames[i])
            imgs_b.append(torch.from_numpy(u8))
            aff_b.append(af)
            hw_b.append(hw)
            th_b.append(th)
            hi_b.append(hi)
        aff_np = np.stack(aff_b, axis=0)
        hw_np = np.stack(hw_b, axis=0)
        out_b = engine.infer_frame_batch(
            imgs_u8=torch.stack(imgs_b, dim=0),
            bgr_list=bgr_frames[start:stop],
            aff_np=aff_np,
            orig_hw_np=hw_np,
            cam_valid_np=cam_valid_arr[start:stop],
            K_orig_np=K_arr[start:stop],
            R_orig_np=R_arr[start:stop],
            C_orig_np=C_arr[start:stop],
            return_vis_joints=(save_vis is not None),
        )
        raw_local_list.append(out_b["raw_local"])
        raw_scene_list.append(out_b["raw_scene"])
        boxes_list.append(out_b["ball_boxes_in"])
        scores_list.append(out_b["ball_scores"])
        cvalid_list.append(out_b["ball_cand_valid"])
        if out_b["crop_fpn"] is not None:
            crop_fpn_list.append(out_b["crop_fpn"])
        if out_b["crops_pix"] is not None:
            crops_pix_list.append(out_b["crops_pix"])
        aff_all.append(aff_np)
        hw_all.append(hw_np)
        thumb_all.append(np.stack(th_b, axis=0))
        hist_all.append(np.stack(hi_b, axis=0))
        objs_all.extend(out_b["objects"])
        vis_joints_all.extend(out_b["vis_joints"])

    bh_all = engine.predict_sequence_ball_heights(
        frame_ids=np.asarray(frame_ids_list, dtype=np.int64),
        raw_local=np.concatenate(raw_local_list, axis=0),
        raw_scene=np.concatenate(raw_scene_list, axis=0),
        ball_boxes_in=np.concatenate(boxes_list, axis=0),
        ball_scores=np.concatenate(scores_list, axis=0),
        ball_cand_valid=np.concatenate(cvalid_list, axis=0),
        affine=np.concatenate(aff_all, axis=0),
        orig_hw=np.concatenate(hw_all, axis=0),
        thumb=np.concatenate(thumb_all, axis=0),
        hist=np.concatenate(hist_all, axis=0),
        cam_valid=cam_valid_arr,
        K_arr=K_arr,
        R_arr=R_arr,
        C_arr=C_arr,
        crop_fpn=np.concatenate(crop_fpn_list, axis=0) if crop_fpn_list else None,
        crops_pix=np.concatenate(crops_pix_list, axis=0) if crops_pix_list else None,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    if save_vis is not None:
        if is_video or save_vis.suffix.lower() in (".mp4", ".avi", ".mkv"):
            save_vis.parent.mkdir(parents=True, exist_ok=True)
            oh0, ow0 = bgr_frames[0].shape[:2]
            writer = cv2.VideoWriter(str(save_vis), cv2.VideoWriter_fourcc(*"mp4v"), fps_vid, (ow0, oh0))
        else:
            save_vis.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as fout:
        for i in range(N):
            oh_i, ow_i = bgr_frames[i].shape[:2]
            rec = build_slim_frame_record(
                image_name=frame_names[i],
                image_wh=(ow_i, oh_i),
                cam_block=cam_blocks[i],
                ball_rec=bh_all[i],
                objects=objs_all[i],
                frame_id=frame_ids_list[i],
            )
            fout.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            if save_vis is not None:
                vis = draw_unified_overlay(
                    bgr_frames[i], objs_all[i], bh_all[i], vis_joints=vis_joints_all[i],
                    pnl_estimator=pnl_est, pnl_raw_params=pnl_raws[i],
                )
                if writer is not None:
                    writer.write(vis)
                else:
                    cv2.imwrite(str(save_vis / frame_names[i]), vis)

    if writer is not None:
        writer.release()
    n_det_ball = sum(1 for h in bh_all if h is not None)
    n_v3d = sum(1 for h in bh_all if h is not None and h["valid_3d"])
    n_meshes = sum(sum(1 for o in obs if "mesh_3d" in o) for obs in objs_all)
    print(
        f"[infer {'video' if is_video else 'sequence'}] frames={N} | ball_detected={n_det_ball} "
        f"| valid_3d_ball={n_v3d} | total_3d_meshes={n_meshes} -> {output_path}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Mode 4: 8-GPU resumable sequence-balanced re-inference on data/self/segments
# ---------------------------------------------------------------------------
def _read_json_file(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_compact_json_atomic(args: Tuple[Path, Dict[str, Any]]) -> None:
    path, payload = args
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _process_one_segment_sequence(
    engine: UnifiedSoccerEngine,
    seq_dir: Path,
    split_name: str,
    *,
    pnl_est: Any = None,
    batch_size: int = 8,
    num_workers: int = 4,
    io_threads: int = 16,
    rank: int = 0,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    frame_json_paths = sorted(
        p for p in seq_dir.iterdir()
        if p.is_file() and p.suffix == ".json" and p.name != "sequence.json" and not p.name.startswith(".")
    )

    img_paths: List[Path] = []
    orig_records: List[Dict[str, Any]] = []
    if frame_json_paths:
        with ThreadPoolExecutor(max_workers=io_threads) as ex:
            orig_records = list(ex.map(_read_json_file, frame_json_paths))
        paired = sorted(zip(frame_json_paths, orig_records), key=lambda x: int(x[1]["frame_id"]))
        frame_json_paths = [p for p, _ in paired]
        orig_records = [r for _, r in paired]
    else:
        # Support brand-new sequence folders containing ONLY raw images (no pre-existing JSONs!)
        raw_imgs = sorted(
            p for p in seq_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith(".")
        )
        if not raw_imgs:
            return {"sequence_id": seq_dir.name, "split": split_name, "frames": 0, "elapsed_s": 0.0}
        for idx_im, ip in enumerate(raw_imgs, start=1):
            fid = int(ip.stem) if ip.stem.isdigit() else idx_im
            frame_json_paths.append(ip.with_suffix(".json"))
            orig_records.append(
                {
                    "sequence_id": seq_dir.name,
                    "split": "val" if split_name == "validation" else split_name,
                    "frame_id": fid,
                    "image": ip.name,
                }
            )

    N = len(orig_records)
    frame_ids = np.zeros((N,), dtype=np.int64)
    cam_blocks: List[Dict[str, Any]] = []
    cam_valid = np.zeros((N,), dtype=bool)
    K_arr = np.repeat(np.eye(3, dtype=np.float32)[None], N, axis=0)
    R_arr = np.repeat(np.eye(3, dtype=np.float32)[None], N, axis=0)
    C_arr = np.zeros((N, 3), dtype=np.float32)

    for i, rec in enumerate(orig_records):
        im_field = rec.get("image")
        if isinstance(im_field, dict):
            fn = im_field.get("file_name") or frame_json_paths[i].with_suffix(".jpg").name
            ow_m, oh_m = int(im_field.get("width", 0)), int(im_field.get("height", 0))
        else:
            fn = str(im_field) if im_field else frame_json_paths[i].with_suffix(".jpg").name
            wh = rec.get("image_wh") or [0, 0]
            ow_m, oh_m = int(wh[0]), int(wh[1])
        img_paths.append(seq_dir / fn)
        frame_ids[i] = int(rec["frame_id"])
        if pnl_est is None:
            cblk, cv_i, K_i, R_i, C_i = _normalize_camera_block(rec, ow_m, oh_m)
            cam_blocks.append(cblk)
            cam_valid[i] = cv_i
            K_arr[i], R_arr[i], C_arr[i] = K_i, R_i, C_i
        else:
            cam_blocks.append({"camera_valid": False, "camera_status": "failed", "camera": None})

    ds = _SeqFrameDataset(img_paths, engine.input_hw)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_seq_collate,
        pin_memory=True,
    )

    raw_local_all = np.zeros((N, engine.num_candidates, engine.raw_local_dim), dtype=np.float16)
    raw_scene_all = np.zeros((N, engine.c_last), dtype=np.float16)
    ball_boxes_all = np.zeros((N, engine.num_candidates, 4), dtype=np.float32)
    ball_scores_all = np.zeros((N, engine.num_candidates), dtype=np.float32)
    ball_cvalid_all = np.zeros((N, engine.num_candidates), dtype=bool)
    affine_all = np.zeros((N, 3), dtype=np.float32)
    orig_hw_all = np.zeros((N, 2), dtype=np.int32)
    thumb_all = np.zeros((N, 36, 64, 3), dtype=np.uint8)
    hist_all = np.zeros((N, 128), dtype=np.float32)
    crop_fpn_all: Optional[np.ndarray] = None
    crops_pix_all: Optional[np.ndarray] = None
    objs_all: List[Optional[List[Dict[str, Any]]]] = [None] * N

    done_in_seq = 0
    for step_i, (idxs, imgs_u8, bgrs, aff_np, hw_np, th_np, hi_np) in enumerate(loader, start=1):
        idx_arr = np.asarray(idxs, dtype=np.int64)
        if pnl_est is not None:
            pnl_batch = pnl_est.estimate_bgr_batch(bgrs)
            for loc_k, g_i in enumerate(idx_arr):
                oh_k, ow_k = int(hw_np[loc_k, 0]), int(hw_np[loc_k, 1])
                cblk, cv_k, K_k, R_k, C_k = _normalize_camera_block(pnl_batch[loc_k][0], ow_k, oh_k)
                cam_blocks[int(g_i)] = cblk
                cam_valid[int(g_i)] = cv_k
                K_arr[int(g_i)], R_arr[int(g_i)], C_arr[int(g_i)] = K_k, R_k, C_k

        out_b = engine.infer_frame_batch(
            imgs_u8=imgs_u8,
            bgr_list=bgrs,
            aff_np=aff_np,
            orig_hw_np=hw_np,
            cam_valid_np=cam_valid[idx_arr],
            K_orig_np=K_arr[idx_arr],
            R_orig_np=R_arr[idx_arr],
            C_orig_np=C_arr[idx_arr],
            return_vis_joints=False,
        )
        raw_local_all[idx_arr] = out_b["raw_local"]
        raw_scene_all[idx_arr] = out_b["raw_scene"]
        ball_boxes_all[idx_arr] = out_b["ball_boxes_in"]
        ball_scores_all[idx_arr] = out_b["ball_scores"]
        ball_cvalid_all[idx_arr] = out_b["ball_cand_valid"]
        affine_all[idx_arr] = aff_np
        orig_hw_all[idx_arr] = hw_np
        thumb_all[idx_arr] = th_np
        hist_all[idx_arr] = hi_np
        if out_b["crop_fpn"] is not None:
            if crop_fpn_all is None:
                crop_fpn_all = np.zeros((N, *out_b["crop_fpn"].shape[1:]), dtype=np.float16)
            crop_fpn_all[idx_arr] = out_b["crop_fpn"]
        if out_b["crops_pix"] is not None:
            if crops_pix_all is None:
                crops_pix_all = np.zeros((N, *out_b["crops_pix"].shape[1:]), dtype=np.uint8)
            crops_pix_all[idx_arr] = out_b["crops_pix"]
        for loc_k, g_i in enumerate(idx_arr):
            objs_all[int(g_i)] = out_b["objects"][loc_k]
        done_in_seq += len(idx_arr)
        if N >= 2000 and step_i % 64 == 0:
            rate = done_in_seq / max(time.monotonic() - t0, 1e-3)
            print(f"    [rank{rank} {split_name}/{seq_dir.name}] {done_in_seq:,}/{N:,} frames ({rate:.1f} f/s)", flush=True)

    bh_all = engine.predict_sequence_ball_heights(
        frame_ids=frame_ids,
        raw_local=raw_local_all,
        raw_scene=raw_scene_all,
        ball_boxes_in=ball_boxes_all,
        ball_scores=ball_scores_all,
        ball_cand_valid=ball_cvalid_all,
        affine=affine_all,
        orig_hw=orig_hw_all,
        thumb=thumb_all,
        hist=hist_all,
        cam_valid=cam_valid,
        K_arr=K_arr,
        R_arr=R_arr,
        C_arr=C_arr,
        crop_fpn=crop_fpn_all,
        crops_pix=crops_pix_all,
    )

    write_tasks: List[Tuple[Path, Dict[str, Any]]] = []
    frames_jsonl_lines: List[str] = []
    ball_boxes_tot = player_boxes_tot = gk_boxes_tot = ref_boxes_tot = mesh_tot = 0
    frames_with_ball = frames_with_persons = frames_with_height = frames_with_valid_3d = 0

    for i in range(N):
        orig = orig_records[i]
        objs = objs_all[i] or []
        ball_rec = bh_all[i]
        oh_i, ow_i = int(orig_hw_all[i, 0]), int(orig_hw_all[i, 1])

        slim_rec = build_slim_frame_record(
            image_name=img_paths[i].name,
            image_wh=(ow_i, oh_i),
            cam_block=cam_blocks[i],
            ball_rec=ball_rec,
            objects=objs,
            sequence_id=str(orig.get("sequence_id") or seq_dir.name),
            split=str(orig.get("split") or split_name),
            frame_id=int(frame_ids[i]),
            uid=orig.get("uid"),
        )
        write_tasks.append((frame_json_paths[i], slim_rec))

        b_cnt = sum(1 for o in objs if o["cls"] == "ball")
        p_cnt = sum(1 for o in objs if o["cls"] == "player")
        g_cnt = sum(1 for o in objs if o["cls"] == "goalkeeper")
        r_cnt = sum(1 for o in objs if o["cls"] == "referee")
        m_cnt = sum(1 for o in objs if "mesh_3d" in o)
        ball_boxes_tot += b_cnt
        player_boxes_tot += p_cnt
        gk_boxes_tot += g_cnt
        ref_boxes_tot += r_cnt
        mesh_tot += m_cnt
        frames_with_ball += int(b_cnt > 0)
        frames_with_persons += int((p_cnt + g_cnt + r_cnt) > 0)
        if ball_rec is not None:
            frames_with_height += 1
            if ball_rec["valid_3d"]:
                frames_with_valid_3d += 1

        frames_jsonl_lines.append(
            json.dumps(
                {
                    "sequence_id": slim_rec["sequence_id"],
                    "split": slim_rec["split"],
                    "frame_id": slim_rec["frame_id"],
                    "image": f"{split_name}/{seq_dir.name}/{img_paths[i].name}",
                    "json": f"{split_name}/{seq_dir.name}/{frame_json_paths[i].name}",
                    "camera_valid": slim_rec["camera_valid"],
                    "camera_status": slim_rec["camera_status"],
                    "has_ball": b_cnt > 0,
                    "person_mesh_count": m_cnt,
                    "ball_valid_3d": bool(ball_rec and ball_rec["valid_3d"]),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )

    with ThreadPoolExecutor(max_workers=io_threads) as ex:
        list(ex.map(_write_compact_json_atomic, write_tasks))

    _atomic_write_text(seq_dir / "frames.jsonl", "\n".join(frames_jsonl_lines) + "\n")
    elapsed = time.monotonic() - t0
    return {
        "sequence_id": seq_dir.name,
        "split": split_name,
        "frames": N,
        "elapsed_s": round(elapsed, 2),
        "fps": round(N / max(elapsed, 1e-3), 2),
        "counts": {
            "processed_frames": N,
            "frames_with_ball": frames_with_ball,
            "frames_with_persons": frames_with_persons,
            "ball_boxes": ball_boxes_tot,
            "player_boxes": player_boxes_tot,
            "goalkeeper_boxes": gk_boxes_tot,
            "referee_boxes": ref_boxes_tot,
            "person_meshes": mesh_tot,
            "frames_with_height": frames_with_height,
            "frames_with_valid_3d": frames_with_valid_3d,
        },
        "updated": _now_iso(),
    }


def run_segments_distributed(
    segments_root: Path,
    checkpoint_path: Path,
    *,
    splits: Sequence[str] = SEGMENTS_SPLITS,
    run_pnlcalib: bool = False,
    batch_size: int = 8,
    num_workers: int = 4,
    io_threads: int = 16,
    ball_conf_thres: Optional[float] = None,
    person_conf_thres: float = 0.25,
    iou_thres: float = 0.50,
    use_ensemble: bool = True,
    backup_manifest: Optional[Path] = DEFAULT_BACKUP_MANIFEST,
    device_arg: str = "cuda:0",
    max_sequences: int = 0,
    overwrite_done: bool = False,
) -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))

    if backup_manifest is not None:
        if not backup_manifest.is_file():
            raise RuntimeError(
                f"SAFETY ABORT: Backup manifest not found at {backup_manifest}. "
                "Run `python -m soccer_recon.perception.backup_segments_jsons` first (or pass --no-require-backup for test copies)."
            )
        bm = json.loads(backup_manifest.read_text(encoding="utf-8"))
        if not bm.get("passed"):
            raise RuntimeError(f"SAFETY ABORT: Backup manifest {backup_manifest} has passed={bm.get('passed')}!")

    run_dir = segments_root / "annotation_runs" / "soccer_yolo_unified_v1"
    done_dir = run_dir / "done"
    if rank == 0:
        done_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    all_seqs: List[Tuple[int, str, Path]] = []
    for sp in splits:
        sp_dir = segments_root / sp
        if not sp_dir.is_dir():
            continue
        for seq_dir in sorted(sp_dir.iterdir()):
            if not seq_dir.is_dir():
                continue
            marker = done_dir / sp / f"{seq_dir.name}.json"
            if marker.is_file() and not overwrite_done:
                continue
            n_fr = 0
            n_img = 0
            with os.scandir(seq_dir) as it:
                for e in it:
                    if e.name.startswith("."):
                        continue
                    if e.name.endswith(".json") and e.name != "sequence.json":
                        n_fr += 1
                    elif e.name.lower().endswith((".jpg", ".jpeg", ".png")):
                        n_img += 1
            count = n_fr if n_fr > 0 else n_img
            if count > 0:
                all_seqs.append((count, sp, seq_dir))

    all_seqs.sort(key=lambda x: (-x[0], x[1], x[2].name))
    if max_sequences > 0:
        all_seqs = all_seqs[:max_sequences]

    rank_loads = [0] * world_size
    rank_seqs: List[List[Tuple[int, str, Path]]] = [[] for _ in range(world_size)]
    for item in all_seqs:
        r_min = int(np.argmin(rank_loads))
        rank_seqs[r_min].append(item)
        rank_loads[r_min] += item[0]

    my_seqs = rank_seqs[rank]
    my_total_frames = sum(x[0] for x in my_seqs)

    device = torch.device(f"cuda:{local_rank}") if world_size > 1 else torch.device(device_arg)
    engine = UnifiedSoccerEngine(
        checkpoint_path=checkpoint_path,
        device=device,
        use_ensemble=use_ensemble,
        ball_conf_thres=ball_conf_thres,
        person_conf_thres=person_conf_thres,
        iou_thres=iou_thres,
        enable_mesh=True,
    )

    pnl_est = None
    if run_pnlcalib:
        from soccer_recon.calibration.pnlcalib_wrapper import PnLCalibEstimator
        pnl_est = PnLCalibEstimator(device=device)

    if rank == 0:
        print(
            f"[segments] Starting unified inference | pending_seqs={len(all_seqs)} "
            f"| pending_frames={sum(x[0] for x in all_seqs):,} | world_size={world_size} "
            f"| bs={batch_size} | run_pnlcalib={run_pnlcalib} | per_rank_frames={rank_loads}",
            flush=True,
        )

    t_start = time.monotonic()
    frames_done = 0
    for idx, (_, sp, seq_dir) in enumerate(my_seqs, start=1):
        res = _process_one_segment_sequence(
            engine,
            seq_dir,
            sp,
            pnl_est=pnl_est,
            batch_size=batch_size,
            num_workers=num_workers,
            io_threads=io_threads,
            rank=rank,
        )
        _atomic_write_text(done_dir / sp / f"{seq_dir.name}.json", json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        frames_done += res["frames"]
        gc.collect()
        torch.cuda.empty_cache()

        elapsed = time.monotonic() - t_start
        avg_fps = frames_done / max(elapsed, 1e-3)
        rem_min = (my_total_frames - frames_done) / max(avg_fps, 1e-3) / 60.0
        if idx == 1 or idx % 5 == 0 or idx == len(my_seqs):
            print(
                f"  [rank{rank}] seq {idx}/{len(my_seqs)} ({sp}/{seq_dir.name}, {res['frames']}f @ {res['fps']:.1f}f/s) "
                f"| total {frames_done:,}/{my_total_frames:,} ({100.0 * frames_done / max(1, my_total_frames):.1f}%) "
                f"| avg {avg_fps:.1f} f/s/gpu | ETA {rem_min:.1f} min",
                flush=True,
            )

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        print(f"[segments] ALL RANKS COMPLETED in {(time.monotonic() - t_start) / 60.0:.1f} min", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["image", "sequence", "video", "segments"], required=True)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_UNIFIED_CKPT)
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--save-vis", type=Path, default=None)
    p.add_argument("--cameras-jsonl", type=Path, default=None)
    p.add_argument("--run-pnlcalib", action="store_true")
    p.add_argument("--segments-root", type=Path, default=WORKSPACE_DIR / "data/self/segments")
    p.add_argument("--splits", nargs="+", default=list(SEGMENTS_SPLITS))
    p.add_argument("--backup-manifest", type=Path, default=DEFAULT_BACKUP_MANIFEST)
    p.add_argument("--no-require-backup", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--io-threads", type=int, default=16)
    p.add_argument("--ball-conf-thres", type=float, default=None)
    p.add_argument("--person-conf-thres", type=float, default=0.25)
    p.add_argument("--iou-thres", type=float, default=0.50)
    p.add_argument("--single-seed", action="store_true")
    p.add_argument("--disable-mesh", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--max-sequences", type=int, default=0)
    p.add_argument("--overwrite-done", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    if args.mode == "segments":
        run_segments_distributed(
            segments_root=args.segments_root,
            checkpoint_path=args.checkpoint,
            splits=args.splits,
            run_pnlcalib=args.run_pnlcalib,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            io_threads=args.io_threads,
            ball_conf_thres=args.ball_conf_thres,
            person_conf_thres=args.person_conf_thres,
            iou_thres=args.iou_thres,
            use_ensemble=not args.single_seed,
            backup_manifest=None if args.no_require_backup else args.backup_manifest,
            device_arg=args.device,
            max_sequences=args.max_sequences,
            overwrite_done=args.overwrite_done,
        )
        return

    if args.input is None or args.output is None:
        raise ValueError(f"--input and --output are required for --mode {args.mode}")

    engine = UnifiedSoccerEngine(
        checkpoint_path=args.checkpoint,
        device=args.device,
        use_ensemble=not args.single_seed,
        ball_conf_thres=args.ball_conf_thres,
        person_conf_thres=args.person_conf_thres,
        iou_thres=args.iou_thres,
        enable_mesh=not args.disable_mesh,
    )
    if args.mode == "image":
        run_standalone_image(
            engine,
            args.input,
            args.output,
            camera_json=args.cameras_jsonl,
            run_pnlcalib=args.run_pnlcalib,
            save_vis=args.save_vis,
        )
    elif args.mode in ("sequence", "video"):
        run_standalone_sequence_or_video(
            engine,
            args.input,
            args.output,
            is_video=(args.mode == "video"),
            cameras_jsonl=args.cameras_jsonl,
            run_pnlcalib=args.run_pnlcalib,
            save_vis=args.save_vis,
            batch_size=args.batch_size,
            max_frames=args.max_frames,
        )


if __name__ == "__main__":
    main()
