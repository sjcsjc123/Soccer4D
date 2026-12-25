"""Unified PyTorch Dataset, geometry-preserving augmentations, and DDP-synchronized
dataset-balanced batch sampler for soccer_yolo (issia_soccer + soccernet_v3 + worldpose).
"""
from __future__ import annotations

from collections import OrderedDict
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..geometry import (
    DEFAULT_SMPLX_DIR,
    flip_K_horizontal,
    flip_smplx_horizontal_np,
    make_assumed_K,
    scale_K_affine,
)
from ..model import BALL_CLASS_ID
from .sources import DEFAULT_WORLDPOSE_ROOT

PKG_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = Path(__file__).resolve().parents[3]


def _augment_hsv(img_rgb: np.ndarray, hgain: float = 0.015, sgain: float = 0.7, vgain: float = 0.4) -> np.ndarray:
    """Standard Ultralytics / SoccerNet-v3D HSV color augmentation (in RGB uint8)."""
    if hgain <= 0.0 and sgain <= 0.0 and vgain <= 0.0:
        return img_rgb
    r = np.random.uniform(-1.0, 1.0, 3) * np.array([hgain, sgain, vgain]) + 1.0
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    x = np.arange(0, 256, dtype=np.int16)
    lut_h = ((x * r[0]) % 180).astype(np.uint8)
    lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
    hsv_aug = cv2.merge((cv2.LUT(h, lut_h), cv2.LUT(s, lut_s), cv2.LUT(v, lut_v)))
    return cv2.cvtColor(hsv_aug, cv2.COLOR_HSV2RGB)


def _letterbox_affine_params(
    ow: int,
    oh: int,
    h_in: int,
    w_in: int,
    scale_jitter: float = 0.0,
    translate_jitter: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    """Compute isotropic scale s and translation (tx, ty) mapping [0..ow, 0..oh] -> [0..w_in, 0..h_in]."""
    base_s = min(w_in / float(ow), h_in / float(oh))
    if scale_jitter > 0.0:
        u = float(rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter)) if rng is not None else random.uniform(1.0 - scale_jitter, 1.0 + scale_jitter)
        s = base_s * u
    else:
        s = base_s
    nw = ow * s
    nh = oh * s
    tx = (w_in - nw) * 0.5
    ty = (h_in - nh) * 0.5
    if translate_jitter > 0.0:
        dx = float(rng.uniform(-translate_jitter, translate_jitter)) if rng is not None else random.uniform(-translate_jitter, translate_jitter)
        dy = float(rng.uniform(-translate_jitter, translate_jitter)) if rng is not None else random.uniform(-translate_jitter, translate_jitter)
        tx += dx * w_in
        ty += dy * h_in
    return float(s), float(tx), float(ty)


def _warp_image_isotropic(img_rgb: np.ndarray, s: float, tx: float, ty: float, h_in: int, w_in: int) -> np.ndarray:
    M = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
    return cv2.warpAffine(
        img_rgb,
        M,
        dsize=(w_in, h_in),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )


def _transform_and_filter_boxes(
    boxes_xyxy: np.ndarray,
    s: float,
    tx: float,
    ty: float,
    h_in: int,
    w_in: int,
    min_wh: float = 2.0,
    min_vis_ratio: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply isotropic affine transform to xyxy boxes, clip to [0..w_in, 0..h_in], and return (clipped, keep_mask)."""
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=bool)
    b = boxes_xyxy.astype(np.float32).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * s + tx
    b[:, [1, 3]] = b[:, [1, 3]] * s + ty
    orig_w = np.maximum(b[:, 2] - b[:, 0], 1e-6)
    orig_h = np.maximum(b[:, 3] - b[:, 1], 1e-6)
    orig_area = orig_w * orig_h

    clipped = b.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0.0, float(w_in))
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0.0, float(h_in))
    cw = clipped[:, 2] - clipped[:, 0]
    ch = clipped[:, 3] - clipped[:, 1]
    keep = (cw >= min_wh) & (ch >= min_wh) & ((cw * ch) / orig_area >= min_vis_ratio)
    return clipped[keep], keep


def _jitter_boxes_xyxy(
    boxes_xyxy: np.ndarray,
    h_in: int,
    w_in: int,
    shift_frac: float = 0.04,
    scale_frac: float = 0.05,
) -> np.ndarray:
    """Apply mild detector-noise jitter to WorldPose GT person boxes during 3D mesh training
    so BoxGuidedMeshHead learns to compensate for real YOLO11x box imperfections at inference.
    """
    if len(boxes_xyxy) == 0 or (shift_frac <= 0.0 and scale_frac <= 0.0):
        return boxes_xyxy.copy()
    cx = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2])
    cy = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3])
    bw = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
    bh = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    n = len(boxes_xyxy)
    dx = np.random.uniform(-shift_frac, shift_frac, size=n).astype(np.float32) * bw
    dy = np.random.uniform(-shift_frac, shift_frac, size=n).astype(np.float32) * bh
    sw = np.random.uniform(1.0 - scale_frac, 1.0 + scale_frac, size=n).astype(np.float32)
    sh = np.random.uniform(1.0 - scale_frac, 1.0 + scale_frac, size=n).astype(np.float32)
    nbw = np.maximum(bw * sw, 2.0)
    nbh = np.maximum(bh * sh, 2.0)
    ncx = cx + dx
    ncy = cy + dy
    out = np.stack([ncx - 0.5 * nbw, ncy - 0.5 * nbh, ncx + 0.5 * nbw, ncy + 0.5 * nbh], axis=-1)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(w_in))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(h_in))
    return out.astype(np.float32)


class _WorldPoseClipCache:
    """Per-worker LRU cache of WorldPose clip numpy memmaps for instant 3D SMPL-X reads."""

    def __init__(self, wp_root: Path, max_clips: int = 8):
        self.wp_root = Path(wp_root)
        self.max_clips = int(max_clips)
        self._cache: OrderedDict[str, Dict[str, np.ndarray]] = OrderedDict()

    def get(self, clip: str) -> Dict[str, np.ndarray]:
        if clip in self._cache:
            self._cache.move_to_end(clip)
            return self._cache[clip]
        ad = self.wp_root / "annotations" / clip
        entry = {
            "K": np.load(ad / "K.npy", mmap_mode="r"),
            "k": np.load(ad / "k.npy", mmap_mode="r"),
            "root_pose": np.load(ad / "root_pose.npy", mmap_mode="r"),
            "body_pose": np.load(ad / "body_pose.npy", mmap_mode="r"),
            "transl": np.load(ad / "transl.npy", mmap_mode="r"),
            "betas": np.load(ad / "betas.npy", mmap_mode="r"),
            "visible": np.load(ad / "visible.npy", mmap_mode="r"),
        }
        self._cache[clip] = entry
        while len(self._cache) > self.max_clips:
            self._cache.popitem(last=False)
        return entry


def _load_template_pelvis_x(smplx_dir: Path = DEFAULT_SMPLX_DIR) -> float:
    """Compute exact neutral SMPL-X template pelvis X coordinate (~0.0) for exact 3D horizontal flip."""
    npz_path = Path(smplx_dir) / "smplx/SMPLX_NEUTRAL.npz"
    if not npz_path.is_file():
        return 0.0
    data = np.load(str(npz_path), allow_pickle=True)
    if "J_regressor" in data and "v_template" in data:
        j_reg = data["J_regressor"]
        v_tpl = data["v_template"]
        pelvis_xyz = j_reg[0] @ v_tpl
        return float(pelvis_xyz[0])
    return 0.0


class UnifiedSoccerDataset(Dataset):
    """Unified dataset serving `issia_soccer`, `soccernet_v3`, and `worldpose`.

    - 2D-only datasets (`issia_soccer`, `soccernet_v3`):
      Returns 4-class 2D boxes + `has_3d=False`. Supports full YOLO11x-1280 small-ball
      augmentations (mosaic, scale, translate, fliplr, HSV).
    - 3D-supervised dataset (`worldpose`):
      Returns 4-class 2D boxes + `has_3d=True` + exact aligned 3D SMPL-X parameters
      (`gt_root`, `gt_body`, `gt_betas`, `gt_transl`), `mesh_boxes`, `K_in`, `k_dist`.
      Uses strictly geometry-preserving augmentations (HSV, exact SMPL-X fliplr,
      exact pinhole scale+translate; NO mosaic).
    """

    def __init__(
        self,
        index_paths: Sequence[Path | str],
        input_hw: Tuple[int, int] = (736, 1280),
        augment: bool = True,
        mosaic_prob: float = 0.5,
        fliplr_prob: float = 0.5,
        wp_fliplr_prob: float = 0.5,
        scale_2d: float = 0.5,
        translate_2d: float = 0.1,
        scale_3d: float = 0.20,
        translate_3d: float = 0.08,
        hsv_h: float = 0.015,
        hsv_s: float = 0.7,
        hsv_v: float = 0.4,
        mesh_box_shift_jitter: float = 0.04,
        mesh_box_scale_jitter: float = 0.05,
        workspace_dir: Path | str = WORKSPACE_DIR,
        worldpose_root: Path | str = DEFAULT_WORLDPOSE_ROOT,
        smplx_dir: Path | str = DEFAULT_SMPLX_DIR,
        max_samples_per_dataset: Optional[int] = None,
    ):
        self.workspace_dir = Path(workspace_dir)
        self.worldpose_root = Path(worldpose_root)
        self.h_in, self.w_in = int(input_hw[0]), int(input_hw[1])
        self.augment = bool(augment)
        self.mosaic_prob = float(mosaic_prob) if augment else 0.0
        self.fliplr_prob = float(fliplr_prob) if augment else 0.0
        self.wp_fliplr_prob = float(wp_fliplr_prob) if augment else 0.0
        self.scale_2d = float(scale_2d) if augment else 0.0
        self.translate_2d = float(translate_2d) if augment else 0.0
        self.scale_3d = float(scale_3d) if augment else 0.0
        self.translate_3d = float(translate_3d) if augment else 0.0
        self.hsv_h = float(hsv_h) if augment else 0.0
        self.hsv_s = float(hsv_s) if augment else 0.0
        self.hsv_v = float(hsv_v) if augment else 0.0
        self.mesh_box_shift_jitter = float(mesh_box_shift_jitter) if augment else 0.0
        self.mesh_box_scale_jitter = float(mesh_box_scale_jitter) if augment else 0.0

        self.records: List[Dict[str, Any]] = []
        self.indices_by_dataset: Dict[str, List[int]] = {}
        for ip in index_paths:
            p = Path(ip)
            if not p.is_file():
                raise FileNotFoundError(f"Missing dataset index: {p}")
            ds_counts: Dict[str, int] = {}
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    ds = rec["dataset"]
                    if max_samples_per_dataset is not None and ds_counts.get(ds, 0) >= max_samples_per_dataset:
                        continue
                    idx = len(self.records)
                    self.records.append(rec)
                    self.indices_by_dataset.setdefault(ds, []).append(idx)
                    ds_counts[ds] = ds_counts.get(ds, 0) + 1

        self._wp_cache: Optional[_WorldPoseClipCache] = None
        self.pelvis_local_x = _load_template_pelvis_x(Path(smplx_dir))

    def set_mosaic_prob(self, prob: float) -> None:
        self.mosaic_prob = float(prob) if self.augment else 0.0

    def _get_wp_cache(self) -> _WorldPoseClipCache:
        if self._wp_cache is None:
            cv2.setNumThreads(1)
            self._wp_cache = _WorldPoseClipCache(self.worldpose_root, max_clips=8)
        return self._wp_cache

    def __len__(self) -> int:
        return len(self.records)

    def _read_rgb(self, rec: Dict[str, Any]) -> np.ndarray:
        p = Path(rec["image_path"])
        if not p.is_absolute():
            p = self.workspace_dir / p
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {p}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _load_2d_mosaic(self, rec0: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """4-image mosaic within the same 2D-only dataset (issia_soccer or soccernet_v3)."""
        ds = rec0["dataset"]
        pool = self.indices_by_dataset[ds]
        chosen = [rec0] + [self.records[random.choice(pool)] for _ in range(3)]

        H, W = self.h_in, self.w_in
        xc = int(random.uniform(0.30 * W, 0.70 * W))
        yc = int(random.uniform(0.30 * H, 0.70 * H))
        canvas = np.full((H, W, 3), 114, dtype=np.uint8)
        all_boxes: List[np.ndarray] = []
        all_cls: List[np.ndarray] = []

        for q, rec in enumerate(chosen):
            img = self._read_rgb(rec)
            oh, ow = img.shape[:2]
            # Resize preserving aspect to fit mosaic scale (~0.5..0.9x of target)
            s = min(W / float(ow), H / float(oh)) * random.uniform(0.55, 0.90)
            nw, nh = max(2, int(round(ow * s))), max(2, int(round(oh * s)))
            img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            sx, sy = nw / float(ow), nh / float(oh)

            if q == 0:  # top-left
                x1a, y1a, x2a, y2a = max(xc - nw, 0), max(yc - nh, 0), xc, yc
                x1b, y1b, x2b, y2b = nw - (x2a - x1a), nh - (y2a - y1a), nw, nh
            elif q == 1:  # top-right
                x1a, y1a, x2a, y2a = xc, max(yc - nh, 0), min(xc + nw, W), yc
                x1b, y1b, x2b, y2b = 0, nh - (y2a - y1a), x2a - x1a, nh
            elif q == 2:  # bottom-left
                x1a, y1a, x2a, y2a = max(xc - nw, 0), yc, xc, min(yc + nh, H)
                x1b, y1b, x2b, y2b = nw - (x2a - x1a), 0, nw, y2a - y1a
            else:  # bottom-right
                x1a, y1a, x2a, y2a = xc, yc, min(xc + nw, W), min(yc + nh, H)
                x1b, y1b, x2b, y2b = 0, 0, x2a - x1a, y2a - y1a

            canvas[y1a:y2a, x1a:x2a] = img_r[y1b:y2b, x1b:x2b]
            padw = x1a - x1b
            padh = y1a - y1b

            raw_b = np.asarray(rec["boxes"], dtype=np.float32).reshape(-1, 4)
            raw_c = np.asarray(rec["classes"], dtype=np.int64).reshape(-1)
            if len(raw_b):
                b = raw_b.copy()
                b[:, [0, 2]] = b[:, [0, 2]] * sx + padw
                b[:, [1, 3]] = b[:, [1, 3]] * sy + padh
                # Clip to this quadrant's exact region so objects don't bleed across seams
                orig_a = np.maximum(b[:, 2] - b[:, 0], 1e-6) * np.maximum(b[:, 3] - b[:, 1], 1e-6)
                b[:, [0, 2]] = np.clip(b[:, [0, 2]], float(x1a), float(x2a))
                b[:, [1, 3]] = np.clip(b[:, [1, 3]], float(y1a), float(y2a))
                cw = b[:, 2] - b[:, 0]
                ch = b[:, 3] - b[:, 1]
                # Keep tiny ball boxes (>= 2px) with stricter ratio only for larger boxes
                min_ratio = np.where(raw_c == BALL_CLASS_ID, 0.25, 0.20)
                keep = (cw >= 2.0) & (ch >= 2.0) & ((cw * ch) / orig_a >= min_ratio)
                if keep.any():
                    all_boxes.append(b[keep])
                    all_cls.append(raw_c[keep])

        if all_boxes:
            boxes_cat = np.concatenate(all_boxes, axis=0)
            cls_cat = np.concatenate(all_cls, axis=0)
        else:
            boxes_cat = np.zeros((0, 4), dtype=np.float32)
            cls_cat = np.zeros((0,), dtype=np.int64)

        if self.fliplr_prob > 0.0 and random.random() < self.fliplr_prob:
            canvas = np.ascontiguousarray(canvas[:, ::-1])
            if len(boxes_cat):
                x1_old = boxes_cat[:, 0].copy()
                boxes_cat[:, 0] = W - boxes_cat[:, 2]
                boxes_cat[:, 2] = W - x1_old

        canvas = _augment_hsv(canvas, self.hsv_h, self.hsv_s, self.hsv_v)
        return canvas, boxes_cat, cls_cat

    def _getitem_2d(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        H, W = self.h_in, self.w_in
        if self.augment and self.mosaic_prob > 0.0 and random.random() < self.mosaic_prob:
            img_in, boxes_in, cls_in = self._load_2d_mosaic(rec)
            s, tx, ty = 1.0, 0.0, 0.0
            ow, oh = int(rec["width"]), int(rec["height"])
        else:
            img = self._read_rgb(rec)
            oh, ow = img.shape[:2]
            boxes = np.asarray(rec["boxes"], dtype=np.float32).reshape(-1, 4)
            classes = np.asarray(rec["classes"], dtype=np.int64).reshape(-1)

            if self.fliplr_prob > 0.0 and random.random() < self.fliplr_prob:
                img = np.ascontiguousarray(img[:, ::-1])
                if len(boxes):
                    x1_old = boxes[:, 0].copy()
                    boxes[:, 0] = ow - boxes[:, 2]
                    boxes[:, 2] = ow - x1_old

            s, tx, ty = _letterbox_affine_params(
                ow, oh, H, W, scale_jitter=self.scale_2d, translate_jitter=self.translate_2d
            )
            img_in = _warp_image_isotropic(img, s, tx, ty, H, W)
            boxes_in, keep = _transform_and_filter_boxes(boxes, s, tx, ty, H, W, min_wh=2.0, min_vis_ratio=0.20)
            cls_in = classes[keep]
            if self.augment:
                img_in = _augment_hsv(img_in, self.hsv_h, self.hsv_s, self.hsv_v)

        K_in = make_assumed_K(W, H)
        return self._pack_item(
            rec=rec,
            img_in=img_in,
            boxes_in=boxes_in,
            cls_in=cls_in,
            has_3d=False,
            K_in=K_in,
            k_dist=np.zeros((2,), dtype=np.float32),
            mesh_boxes=np.zeros((0, 4), dtype=np.float32),
            gt_root=np.zeros((0, 3), dtype=np.float32),
            gt_body=np.zeros((0, 63), dtype=np.float32),
            gt_betas=np.zeros((0, 10), dtype=np.float32),
            gt_transl=np.zeros((0, 3), dtype=np.float32),
            affine=(s, tx, ty, ow, oh),
        )

    def _getitem_worldpose(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        H, W = self.h_in, self.w_in
        img = self._read_rgb(rec)
        oh, ow = img.shape[:2]

        clip = rec["clip"]
        fi = int(rec["frame_index"])
        cache = self._get_wp_cache().get(clip)

        K_orig = np.asarray(cache["K"][fi], dtype=np.float32).copy()
        k_dist = np.asarray(cache["k"][fi, :2], dtype=np.float32).copy()
        pids_vis = np.nonzero(cache["visible"][:, fi])[0]

        boxes = np.asarray(rec["boxes"], dtype=np.float32).reshape(-1, 4)
        classes = np.asarray(rec["classes"], dtype=np.int64).reshape(-1)
        person_vis_idx = np.asarray(rec["person_vis_idx"], dtype=np.int64).reshape(-1)

        # Load aligned 3D SMPL-X parameters for each person box (person_vis_idx >= 0)
        is_p3d = person_vis_idx >= 0
        if is_p3d.any():
            sel_pids = pids_vis[person_vis_idx[is_p3d]]
            gt_root = np.asarray(cache["root_pose"][sel_pids, fi], dtype=np.float32).reshape(-1, 3)
            gt_body = np.asarray(cache["body_pose"][sel_pids, fi], dtype=np.float32).reshape(-1, 63)
            gt_betas = np.asarray(cache["betas"][sel_pids, :10], dtype=np.float32).reshape(-1, 10)
            gt_transl = np.asarray(cache["transl"][sel_pids, fi], dtype=np.float32).reshape(-1, 3)
        else:
            gt_root = np.zeros((0, 3), dtype=np.float32)
            gt_body = np.zeros((0, 63), dtype=np.float32)
            gt_betas = np.zeros((0, 10), dtype=np.float32)
            gt_transl = np.zeros((0, 3), dtype=np.float32)

        # 1. Exact geometry-preserving horizontal flip (updates image, boxes, K, and SMPL-X 3D!)
        if self.wp_fliplr_prob > 0.0 and random.random() < self.wp_fliplr_prob:
            img = np.ascontiguousarray(img[:, ::-1])
            K_orig = flip_K_horizontal(K_orig, float(ow))
            if len(boxes):
                x1_old = boxes[:, 0].copy()
                boxes[:, 0] = ow - boxes[:, 2]
                boxes[:, 2] = ow - x1_old
            if len(gt_root):
                gt_root, gt_body, gt_transl = flip_smplx_horizontal_np(
                    gt_root, gt_body, gt_transl, pelvis_local_x=self.pelvis_local_x
                )

        # 2. Exact isotropic scale + translate (updates image, boxes, and K_in; 3D SMPL-X unchanged!)
        s, tx, ty = _letterbox_affine_params(
            ow, oh, H, W, scale_jitter=self.scale_3d, translate_jitter=self.translate_3d
        )
        img_in = _warp_image_isotropic(img, s, tx, ty, H, W)
        K_in = scale_K_affine(K_orig, s, s, tx, ty)

        # Transform all 2D boxes and track which 3D persons survive clipping
        boxes_in, keep = _transform_and_filter_boxes(boxes, s, tx, ty, H, W, min_wh=2.0, min_vis_ratio=0.30)
        cls_in = classes[keep]

        # Align surviving 3D persons 1-to-1 with their box coordinates
        if is_p3d.any():
            p3d_keep = keep[is_p3d]
            gt_root = gt_root[p3d_keep]
            gt_body = gt_body[p3d_keep]
            gt_betas = gt_betas[p3d_keep]
            gt_transl = gt_transl[p3d_keep]
            # Surviving boxes that correspond to 3D persons
            mesh_boxes_clean = boxes_in[is_p3d[keep]]
            assert len(mesh_boxes_clean) == len(gt_root)
            if self.augment:
                mesh_boxes = _jitter_boxes_xyxy(
                    mesh_boxes_clean,
                    H,
                    W,
                    shift_frac=self.mesh_box_shift_jitter,
                    scale_frac=self.mesh_box_scale_jitter,
                )
            else:
                mesh_boxes = mesh_boxes_clean
        else:
            mesh_boxes = np.zeros((0, 4), dtype=np.float32)

        # 3. HSV photometric jitter (zero effect on 3D geometry!)
        if self.augment:
            img_in = _augment_hsv(img_in, self.hsv_h, self.hsv_s, self.hsv_v)

        return self._pack_item(
            rec=rec,
            img_in=img_in,
            boxes_in=boxes_in,
            cls_in=cls_in,
            has_3d=bool(len(mesh_boxes) > 0),
            K_in=K_in,
            k_dist=k_dist,
            mesh_boxes=mesh_boxes,
            gt_root=gt_root,
            gt_body=gt_body,
            gt_betas=gt_betas,
            gt_transl=gt_transl,
            affine=(s, tx, ty, ow, oh),
        )

    def _pack_item(
        self,
        *,
        rec: Dict[str, Any],
        img_in: np.ndarray,
        boxes_in: np.ndarray,
        cls_in: np.ndarray,
        has_3d: bool,
        K_in: np.ndarray,
        k_dist: np.ndarray,
        mesh_boxes: np.ndarray,
        gt_root: np.ndarray,
        gt_body: np.ndarray,
        gt_betas: np.ndarray,
        gt_transl: np.ndarray,
        affine: Tuple[float, float, float, int, int],
    ) -> Dict[str, Any]:
        H, W = self.h_in, self.w_in
        img_t = torch.from_numpy(np.ascontiguousarray(img_in.transpose(2, 0, 1))).float().div_(255.0)

        # Normalized cxcywh for Ultralytics v8DetectionLoss
        if len(boxes_in):
            cx = 0.5 * (boxes_in[:, 0] + boxes_in[:, 2]) / float(W)
            cy = 0.5 * (boxes_in[:, 1] + boxes_in[:, 3]) / float(H)
            bw = (boxes_in[:, 2] - boxes_in[:, 0]) / float(W)
            bh = (boxes_in[:, 3] - boxes_in[:, 1]) / float(H)
            bboxes_xywh_norm = torch.from_numpy(np.stack([cx, cy, bw, bh], axis=-1).astype(np.float32))
            cls_t = torch.from_numpy(cls_in.astype(np.float32))
            boxes_xyxy_t = torch.from_numpy(boxes_in.astype(np.float32))
        else:
            bboxes_xywh_norm = torch.zeros((0, 4), dtype=torch.float32)
            cls_t = torch.zeros((0,), dtype=torch.float32)
            boxes_xyxy_t = torch.zeros((0, 4), dtype=torch.float32)

        return {
            "img": img_t,
            "bboxes": bboxes_xywh_norm,
            "boxes_xyxy": boxes_xyxy_t,
            "cls": cls_t,
            "dataset": rec["dataset"],
            "sample_id": rec["sample_id"],
            "has_3d": bool(has_3d),
            "K_in": torch.from_numpy(K_in.astype(np.float32)),
            "k_dist": torch.from_numpy(k_dist.astype(np.float32)),
            "mesh_boxes": torch.from_numpy(mesh_boxes.astype(np.float32)),
            "gt_root": torch.from_numpy(gt_root.astype(np.float32)),
            "gt_body": torch.from_numpy(gt_body.astype(np.float32)),
            "gt_betas": torch.from_numpy(gt_betas.astype(np.float32)),
            "gt_transl": torch.from_numpy(gt_transl.astype(np.float32)),
            "affine": affine,
        }

    def __getitem__(self, index: int) -> Dict[str, Any]:
        rec = self.records[index]
        if rec["dataset"] == "worldpose" and rec.get("has_3d", False):
            return self._getitem_worldpose(rec)
        return self._getitem_2d(rec)


def collate_soccer_batch(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate unified detection + conditional 3D mesh batch cleanly."""
    imgs = torch.stack([it["img"] for it in items], dim=0)
    K_in = torch.stack([it["K_in"] for it in items], dim=0)
    k_dist = torch.stack([it["k_dist"] for it in items], dim=0)

    b_idx_list, cls_list, bbox_list = [], [], []
    for bi, it in enumerate(items):
        n = it["bboxes"].shape[0]
        if n > 0:
            b_idx_list.append(torch.full((n,), bi, dtype=torch.float32))
            cls_list.append(it["cls"])
            bbox_list.append(it["bboxes"])
    if b_idx_list:
        batch_idx = torch.cat(b_idx_list, dim=0)
        cls_cat = torch.cat(cls_list, dim=0)
        bboxes_cat = torch.cat(bbox_list, dim=0)
    else:
        batch_idx = torch.zeros((0,), dtype=torch.float32)
        cls_cat = torch.zeros((0,), dtype=torch.float32)
        bboxes_cat = torch.zeros((0, 4), dtype=torch.float32)

    has_3d_list = [bool(it["has_3d"]) for it in items]
    mesh_image_indices = torch.tensor(
        [i for i, h3 in enumerate(has_3d_list) if h3], dtype=torch.long
    )

    return {
        "img": imgs,
        "batch_idx": batch_idx,
        "cls": cls_cat,
        "bboxes": bboxes_cat,
        "boxes_xyxy": [it["boxes_xyxy"] for it in items],
        "cls_per_img": [it["cls"] for it in items],
        "datasets": [it["dataset"] for it in items],
        "sample_ids": [it["sample_id"] for it in items],
        "has_3d": has_3d_list,
        "mesh_image_indices": mesh_image_indices,
        "K_in": K_in,
        "k_dist": k_dist,
        "mesh_boxes": [it["mesh_boxes"] for it in items],
        "gt_root": [it["gt_root"] for it in items],
        "gt_body": [it["gt_body"] for it in items],
        "gt_betas": [it["gt_betas"] for it in items],
        "gt_transl": [it["gt_transl"] for it in items],
        "affine": [it["affine"] for it in items],
    }


class DatasetBalancedBatchSampler(Sampler[List[int]]):
    """DDP-synchronized, dataset-homogeneous balanced batch sampler.

    Key design guarantees:
    1. Every batch contains samples from ONE dataset (`worldpose`, `soccernet_v3`, or `issia_soccer`).
       - On `issia_soccer` / `soccernet_v3` batches, ALL DDP ranks skip the 3D mesh branch simultaneously
         (zero wasted compute, zero DDP imbalance, zero gradients/weight-decay on `mesh_head`!).
       - On `worldpose` batches, ALL DDP ranks run 2D + 3D together and update ALL branches!
    2. Balances sampling ratios across the 3 datasets (default: 50% worldpose, 35% soccernet_v3,
       15% issia_soccer) despite their raw frame counts being 125k : 24.5k : 7.8k.
    """

    def __init__(
        self,
        indices_by_dataset: Dict[str, List[int]],
        batch_size: int,
        dataset_weights: Optional[Dict[str, float]] = None,
        steps_per_epoch: Optional[int] = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ):
        self.indices_by_dataset = {k: list(v) for k, v in indices_by_dataset.items() if len(v) > 0}
        if not self.indices_by_dataset:
            raise ValueError("DatasetBalancedBatchSampler received empty dataset pools")
        self.batch_size = int(batch_size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.epoch = 0

        default_w = {"worldpose": 0.50, "soccernet_v3": 0.35, "issia_soccer": 0.15}
        w_in = dataset_weights or default_w
        self.datasets = sorted(self.indices_by_dataset.keys())
        raw_w = np.array([float(w_in.get(d, 1.0)) for d in self.datasets], dtype=np.float64)
        self.probs = raw_w / raw_w.sum()

        if steps_per_epoch is None:
            total_frames = sum(len(v) for v in self.indices_by_dataset.values())
            self.steps_per_epoch = max(1, total_frames // (self.batch_size * self.world_size))
        else:
            self.steps_per_epoch = int(steps_per_epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[List[int]]:
        # Shared RNG across all DDP ranks for synchronized step dataset sequence!
        step_rng = np.random.default_rng(self.seed + self.epoch * 9973)
        # Per-rank RNG for distinct sample indices within the chosen dataset
        rank_rng = np.random.default_rng(self.seed + self.epoch * 9973 + 100003 * (self.rank + 1))

        # Determine exact step counts per dataset for this epoch, then shuffle step order
        step_counts = np.maximum(1, np.round(self.probs * self.steps_per_epoch).astype(int))
        # Adjust largest bucket so sum == steps_per_epoch exactly
        diff = self.steps_per_epoch - int(step_counts.sum())
        if diff != 0:
            idx_max = int(np.argmax(step_counts))
            step_counts[idx_max] = max(1, step_counts[idx_max] + diff)

        ds_schedule: List[str] = []
        for ds, cnt in zip(self.datasets, step_counts.tolist()):
            ds_schedule.extend([ds] * cnt)
        # Trim or pad if rounding pushed over with tiny steps_per_epoch
        ds_schedule = ds_schedule[: self.steps_per_epoch]
        while len(ds_schedule) < self.steps_per_epoch:
            ds_schedule.append(self.datasets[0])
        step_rng.shuffle(ds_schedule)

        # Build shuffled cycling cursors for each dataset
        pools: Dict[str, np.ndarray] = {}
        cursors: Dict[str, int] = {}
        for ds in self.datasets:
            arr = np.asarray(self.indices_by_dataset[ds], dtype=np.int64)
            # Partition across DDP ranks cleanly when pool is large, else independent shuffle
            if len(arr) >= self.world_size * self.batch_size:
                perm = step_rng.permutation(len(arr))
                arr = arr[perm[self.rank :: self.world_size]]
            else:
                arr = arr[rank_rng.permutation(len(arr))]
            pools[ds] = arr
            cursors[ds] = 0

        for ds in ds_schedule:
            pool = pools[ds]
            cur = cursors[ds]
            batch: List[int] = []
            while len(batch) < self.batch_size:
                need = self.batch_size - len(batch)
                avail = len(pool) - cur
                if avail >= need:
                    batch.extend(pool[cur : cur + need].tolist())
                    cur += need
                else:
                    if avail > 0:
                        batch.extend(pool[cur:].tolist())
                    pool = pool[rank_rng.permutation(len(pool))]
                    pools[ds] = pool
                    cur = 0
            cursors[ds] = cur
            yield batch
