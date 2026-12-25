#!/usr/bin/env python3
"""Dual 2D (COCO mAP@50:95 / AP@50 / AP@75) + 3D SMPL-X evaluator for soccer_yolo.

Computes:
1. 2D Detection metrics (overall AND per-dataset breakdown):
   - Exact COCO 101-point AP across 10 IoU thresholds (0.50:0.05:0.95):
     `ap50`, `ap75`, `map50_95`, plus Precision/Recall/F1 at conf >= 0.25 and conf >= 0.50
     for all 4 classes (`0=ball`, `1=player`, `2=goalkeeper`, `3=referee`).
   - 4-class macro averages: `mAP50`, `mAP75`, `mAP50_95`.
   - Single-class `person_merged` (`player + goalkeeper + referee` merged with class-agnostic NMS,
     top-100 detections) for strict apples-to-apples comparison against single-class YOLO11x.
2. 3D SMPL-X mesh metrics on WorldPose (matching predicted person boxes cls>=1 to GT
   visible person boxes via Hungarian IoU >= 0.3):
   - Pelvis-relative MPJPE (mm, 22 body joints) & PVE (mm, 10,475 vertices)
   - Pelvis 3D error (m), depth abs error (m), depth ratio z_pred/z_gt (p05/med/p95)
   - Projected 2D mesh height ratio `h_pred / h_gt` under BOTH calibrated GT K
     AND uncalibrated assumed K (verifying scale consistency without giant/tiny meshes!).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.utils.data import DataLoader
import torchvision

PKG_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.data.dataset import UnifiedSoccerDataset, collate_soccer_batch
from soccer_recon.perception.geometry import NUM_BODY_JOINTS, smplx_gt_forward
from soccer_recon.perception.model import CLASS_NAMES, SoccerYolo, build_soccer_yolo

COCO_IOU_THRS: np.ndarray = np.linspace(0.50, 0.95, 10, dtype=np.float64)
COCO_REC_THRS: np.ndarray = np.linspace(0.0, 1.0, 101, dtype=np.float64)


def _box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-8)


def _match_coco_multi_iou(
    pb: np.ndarray,
    ps: np.ndarray,
    gb: np.ndarray,
    iou_thrs: np.ndarray = COCO_IOU_THRS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy COCO matching across all 10 IoU thresholds (0.50:0.05:0.95).

    Returns:
        tp_mat: [M, 10] float32 TP indicators aligned with descending-confidence `ps_sorted`
        ps_sorted: [M] float32 sorted confidence scores
    """
    n_t = len(iou_thrs)
    if len(pb) == 0:
        return np.zeros((0, n_t), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    order = np.argsort(-ps, kind="mergesort")
    pb_s = pb[order]
    ps_s = ps[order].astype(np.float32, copy=False)
    tp_mat = np.zeros((len(pb_s), n_t), dtype=np.float32)
    if len(gb) == 0:
        return tp_mat, ps_s

    ious = _box_iou_np(pb_s, gb)
    n_p, n_g = ious.shape
    row_max = ious.max(axis=1)
    min_thr = float(iou_thrs[0])

    for ti, thr in enumerate(iou_thrs):
        used = np.zeros(n_g, dtype=bool)
        for i in range(n_p):
            if row_max[i] < thr:
                continue
            # Exact COCO rule: match highest-IoU *unmatched* GT >= thr
            row = ious[i]
            best_g = -1
            best_iou = thr
            for g in range(n_g):
                if not used[g] and row[g] >= best_iou:
                    best_iou = float(row[g])
                    best_g = g
            if best_g >= 0:
                tp_mat[i, ti] = 1.0
                used[best_g] = True
                if used.all():
                    break
        if ti == 0 and min_thr == thr and tp_mat[:, 0].sum() == 0:
            break
    return tp_mat, ps_s


def _compute_coco_ap_and_prf(
    tp_mat: np.ndarray,
    conf: np.ndarray,
    n_gt: int,
) -> Dict[str, Any]:
    """Compute exact COCO 101-point AP@50, AP@75, mAP@50:95 and P/R/F1 at conf>=0.25 & >=0.50."""
    zero = {
        "gt_count": int(n_gt),
        "ap50": 0.0,
        "ap75": 0.0,
        "map50_95": 0.0,
        "precision_conf025": 0.0,
        "recall_conf025": 0.0,
        "f1_conf025": 0.0,
        "precision_conf050": 0.0,
        "recall_conf050": 0.0,
        "f1_conf050": 0.0,
    }
    if n_gt == 0 or len(conf) == 0:
        return zero

    order = np.argsort(-conf, kind="mergesort")
    tp_s = tp_mat[order].astype(np.float64, copy=False)  # [N, 10]
    conf_s = conf[order]
    n_t = tp_s.shape[1]

    aps = np.zeros(n_t, dtype=np.float64)
    for ti in range(n_t):
        tpc = np.cumsum(tp_s[:, ti])
        fpc = np.cumsum(1.0 - tp_s[:, ti])
        recall = tpc / float(n_gt)
        precision = tpc / np.maximum(tpc + fpc, 1e-9)
        # Exact COCO precision envelope & 101-point recall sampling (matches pycocotools.COCOeval)
        mpre = np.concatenate((np.maximum.accumulate(precision[::-1])[::-1], [0.0]))
        inds = np.searchsorted(recall, COCO_REC_THRS, side="left")
        aps[ti] = float(np.mean(mpre[inds]))

    tp50 = tp_s[:, 0]
    fp50 = 1.0 - tp50

    def _prf(th: float) -> Tuple[float, float, float]:
        m = conf_s >= th
        tp_v = float(tp50[m].sum())
        fp_v = float(fp50[m].sum())
        p = tp_v / max(tp_v + fp_v, 1e-9)
        r = tp_v / float(n_gt)
        f1 = 2.0 * p * r / max(p + r, 1e-9)
        return p, r, f1

    p25, r25, f1_25 = _prf(0.25)
    p50, r50, f1_50 = _prf(0.50)

    return {
        "gt_count": int(n_gt),
        "ap50": round(float(aps[0]), 4),
        "ap75": round(float(aps[5]), 4),
        "map50_95": round(float(np.mean(aps)), 4),
        "precision_conf025": round(p25, 4),
        "recall_conf025": round(r25, 4),
        "f1_conf025": round(f1_25, 4),
        "precision_conf050": round(p50, 4),
        "recall_conf050": round(r50, 4),
        "f1_conf050": round(f1_50, 4),
    }


def _compute_ap(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> Tuple[float, float, float, float]:
    """Backward-compatible single-threshold COCO 101-point AP helper."""
    if n_gt == 0 or len(conf) == 0:
        return 0.0, 0.0, 0.0, 0.0
    tp_mat = np.asarray(tp, dtype=np.float32).reshape(-1, 1)
    # Pad to 10 cols so _compute_coco_ap_and_prf works cleanly
    tp_10 = np.repeat(tp_mat, len(COCO_IOU_THRS), axis=1)
    res = _compute_coco_ap_and_prf(tp_10, np.asarray(conf, dtype=np.float32), n_gt)
    return res["ap50"], res["precision_conf025"], res["recall_conf025"], res["f1_conf025"]


class _DetAccumulator:
    """Accumulates 4-class and merged-person COCO detection records for a dataset scope."""

    def __init__(self) -> None:
        self.frames: int = 0
        self.cls_tp: Dict[int, List[np.ndarray]] = {c: [] for c in CLASS_NAMES}
        self.cls_cf: Dict[int, List[np.ndarray]] = {c: [] for c in CLASS_NAMES}
        self.cls_gt: Dict[int, int] = {c: 0 for c in CLASS_NAMES}
        self.per_tp: List[np.ndarray] = []
        self.per_cf: List[np.ndarray] = []
        self.per_gt: int = 0

    def update(
        self,
        p_boxes: np.ndarray,
        p_scores: np.ndarray,
        p_cls: np.ndarray,
        g_boxes: np.ndarray,
        g_cls: np.ndarray,
        person_nms_iou: float,
    ) -> None:
        self.frames += 1
        for c in CLASS_NAMES:
            gb = g_boxes[g_cls == c]
            pm = p_cls == c
            pb = p_boxes[pm]
            ps = p_scores[pm]
            self.cls_gt[c] += len(gb)
            if len(pb) > 0:
                tp_mat, ps_s = _match_coco_multi_iou(pb, ps, gb)
                self.cls_tp[c].append(tp_mat)
                self.cls_cf[c].append(ps_s)

        # Single-class merged person (player + goalkeeper + referee, top-100 class-agnostic NMS)
        gb_p = g_boxes[g_cls >= 1]
        self.per_gt += len(gb_p)
        pm_p = p_cls >= 1
        pb_p = p_boxes[pm_p]
        ps_p = p_scores[pm_p]
        if len(pb_p) > 0:
            keep = torchvision.ops.nms(
                torch.from_numpy(np.ascontiguousarray(pb_p, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(ps_p, dtype=np.float32)),
                float(person_nms_iou),
            ).numpy()[:100]
            pb_p = pb_p[keep]
            ps_p = ps_p[keep]
            tp_mat, ps_s = _match_coco_multi_iou(pb_p, ps_p, gb_p)
            self.per_tp.append(tp_mat)
            self.per_cf.append(ps_s)

    def summarize(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"frames": int(self.frames)}
        ap50_list: List[float] = []
        ap75_list: List[float] = []
        map_list: List[float] = []

        for c, cname in CLASS_NAMES.items():
            tp_arr = (
                np.concatenate(self.cls_tp[c], axis=0)
                if self.cls_tp[c]
                else np.zeros((0, len(COCO_IOU_THRS)), dtype=np.float32)
            )
            cf_arr = (
                np.concatenate(self.cls_cf[c], axis=0)
                if self.cls_cf[c]
                else np.zeros((0,), dtype=np.float32)
            )
            m = _compute_coco_ap_and_prf(tp_arr, cf_arr, self.cls_gt[c])
            out[cname] = m
            if self.cls_gt[c] > 0:
                ap50_list.append(m["ap50"])
                ap75_list.append(m["ap75"])
                map_list.append(m["map50_95"])

        out["mAP50"] = round(float(np.mean(ap50_list)) if ap50_list else 0.0, 4)
        out["mAP75"] = round(float(np.mean(ap75_list)) if ap75_list else 0.0, 4)
        out["mAP50_95"] = round(float(np.mean(map_list)) if map_list else 0.0, 4)

        per_tp_arr = (
            np.concatenate(self.per_tp, axis=0)
            if self.per_tp
            else np.zeros((0, len(COCO_IOU_THRS)), dtype=np.float32)
        )
        per_cf_arr = (
            np.concatenate(self.per_cf, axis=0)
            if self.per_cf
            else np.zeros((0,), dtype=np.float32)
        )
        out["person_merged"] = _compute_coco_ap_and_prf(per_tp_arr, per_cf_arr, self.per_gt)
        return out


def _match_boxes_hungarian(pred_boxes: np.ndarray, gt_boxes: np.ndarray, iou_th: float = 0.30) -> Tuple[List[int], List[int]]:
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return [], []
    ious = _box_iou_np(pred_boxes, gt_boxes)
    rows, cols = linear_sum_assignment(-ious)
    pi, gi = [], []
    for r, c in zip(rows, cols):
        if ious[r, c] >= iou_th:
            pi.append(int(r))
            gi.append(int(c))
    return pi, gi


@torch.no_grad()
def evaluate_soccer_yolo(
    model: SoccerYolo,
    loader: DataLoader,
    device: torch.device,
    *,
    conf_thres: float = 0.001,
    mesh_conf_thres: float = 0.25,
    iou_thres: float = 0.50,
    eval_mesh: bool = True,
    eval_assumed_k: bool = True,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Run unified 2D (COCO mAP@50:95 / AP@50 / AP@75, per-dataset + merged-person) + 3D evaluation."""
    was_training = model.training
    model.eval()
    t0 = time.monotonic()

    acc_all = _DetAccumulator()
    acc_by_ds: Dict[str, _DetAccumulator] = {}

    # 3D mesh accumulators (WorldPose frames)
    mpjpe_list: List[float] = []
    pve_list: List[float] = []
    pelvis_err_list: List[float] = []
    depth_err_list: List[float] = []
    depth_ratio_list: List[float] = []
    h2d_ratio_gtK_list: List[float] = []
    h2d_ratio_noK_list: List[float] = []
    n_wp_frames = 0
    n_wp_gt = 0
    n_wp_matched = 0
    n_frames_total = 0

    try:
        for b_idx, batch in enumerate(loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            imgs = batch["img"].to(device, non_blocking=True)
            B = imgs.shape[0]
            n_frames_total += B

            # 1. Run detection once with low conf_thres for exact COCO AP curves (without mesh yet)
            out_ap = model.predict_batch(
                imgs,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                max_det=300,
                run_mesh=False,
            )

            datasets_b = batch.get("datasets", ["unknown"] * B)
            for b in range(B):
                p_boxes = out_ap["detections"][b]["boxes"].cpu().numpy()
                p_scores = out_ap["detections"][b]["scores"].cpu().numpy()
                p_cls = out_ap["detections"][b]["classes"].cpu().numpy()
                g_boxes = batch["boxes_xyxy"][b].numpy()
                g_cls = batch["cls_per_img"][b].numpy().astype(np.int64)
                ds_name = str(datasets_b[b])

                acc_all.update(p_boxes, p_scores, p_cls, g_boxes, g_cls, person_nms_iou=iou_thres)
                if ds_name not in acc_by_ds:
                    acc_by_ds[ds_name] = _DetAccumulator()
                acc_by_ds[ds_name].update(p_boxes, p_scores, p_cls, g_boxes, g_cls, person_nms_iou=iou_thres)

            # 2. Evaluate 3D SMPL-X meshes ONLY on WorldPose frames in this batch
            mesh_idxs = batch["mesh_image_indices"]
            if eval_mesh and model.mesh_head is not None and mesh_idxs.numel() > 0:
                wp_imgs = imgs[mesh_idxs]
                wp_K = batch["K_in"][mesh_idxs].to(device)
                wp_k = batch["k_dist"][mesh_idxs].to(device)

                out_3d = model.predict_batch(
                    wp_imgs,
                    K_in=wp_K,
                    k_dist=wp_k,
                    conf_thres=mesh_conf_thres,
                    iou_thres=iou_thres,
                    max_det=100,
                    run_mesh=True,
                )
                mesh_gtK = out_3d["mesh"]

                # Optional second pass with uncalibrated assumed K to verify 2D scale invariance!
                mesh_noK = None
                if eval_assumed_k:
                    out_noK = model.predict_batch(
                        wp_imgs,
                        K_in=None,
                        k_dist=None,
                        conf_thres=mesh_conf_thres,
                        iou_thres=iou_thres,
                        max_det=100,
                        run_mesh=True,
                    )
                    mesh_noK = out_noK["mesh"]

                for local_b, orig_b in enumerate(mesh_idxs.tolist()):
                    n_wp_frames += 1
                    gt_pboxes = batch["mesh_boxes"][orig_b]
                    n_g = len(gt_pboxes)
                    n_wp_gt += n_g
                    if n_g == 0 or not mesh_gtK:
                        continue
                    sel_m = (mesh_gtK["batch_idx"] == local_b).nonzero(as_tuple=True)[0]
                    if sel_m.numel() == 0:
                        continue

                    pred_pboxes = mesh_gtK["boxes_in"][sel_m].cpu().numpy()
                    pi, gi = _match_boxes_hungarian(pred_pboxes, gt_pboxes.numpy(), iou_th=0.30)
                    if not pi:
                        continue
                    n_wp_matched += len(pi)

                    P = sel_m[torch.tensor(pi, device=device, dtype=torch.long)]
                    G = torch.tensor(gi, device=device, dtype=torch.long)

                    gt_k_exp = wp_K[local_b].unsqueeze(0).expand(len(gi), -1, -1)
                    gt_kd_exp = wp_k[local_b].unsqueeze(0).expand(len(gi), -1)
                    gt_smpl = smplx_gt_forward(
                        model.mesh_head.smpl_layer,
                        batch["gt_root"][orig_b].to(device)[G],
                        batch["gt_body"][orig_b].to(device)[G],
                        batch["gt_betas"][orig_b].to(device)[G],
                        batch["gt_transl"][orig_b].to(device)[G],
                        K=gt_k_exp,
                        k_dist=gt_kd_exp,
                    )

                    mpjpe = (
                        torch.linalg.vector_norm(
                            mesh_gtK["j3d_rel"][P, :NUM_BODY_JOINTS] - gt_smpl["j3d_rel"][:, :NUM_BODY_JOINTS],
                            dim=-1,
                        ).mean(dim=-1)
                        * 1000.0
                    )
                    pve = (
                        torch.linalg.vector_norm(
                            mesh_gtK["v3d_rel"][P] - gt_smpl["v3d_rel"],
                            dim=-1,
                        ).mean(dim=-1)
                        * 1000.0
                    )
                    pred_pel = mesh_gtK["transl_pelvis"][P]
                    gt_pel = gt_smpl["pelvis"]
                    pel_err = torch.linalg.vector_norm(pred_pel - gt_pel, dim=-1)
                    d_err = (pred_pel[:, 2] - gt_pel[:, 2]).abs()
                    d_rat = pred_pel[:, 2] / gt_pel[:, 2].clamp(min=1e-3)

                    v2p = mesh_gtK["v2d"][P]
                    hp = v2p[:, :, 1].max(dim=1).values - v2p[:, :, 1].min(dim=1).values
                    hg = (gt_smpl["ubox_gt"][:, 3] - gt_smpl["ubox_gt"][:, 1]).clamp(min=1.0)
                    h_rat = hp / hg

                    mpjpe_list.extend(mpjpe.cpu().tolist())
                    pve_list.extend(pve.cpu().tolist())
                    pelvis_err_list.extend(pel_err.cpu().tolist())
                    depth_err_list.extend(d_err.cpu().tolist())
                    depth_ratio_list.extend(d_rat.cpu().tolist())
                    h2d_ratio_gtK_list.extend(h_rat.cpu().tolist())

                    if mesh_noK:
                        sel_n = (mesh_noK["batch_idx"] == local_b).nonzero(as_tuple=True)[0]
                        if sel_n.numel() == sel_m.numel():
                            Pn = sel_n[torch.tensor(pi, device=device, dtype=torch.long)]
                            v2p_n = mesh_noK["v2d"][Pn]
                            hp_n = v2p_n[:, :, 1].max(dim=1).values - v2p_n[:, :, 1].min(dim=1).values
                            h2d_ratio_noK_list.extend((hp_n / hg).cpu().tolist())
    finally:
        model.train(was_training)

    det_metrics = acc_all.summarize()
    per_dataset = {dn: acc_by_ds[dn].summarize() for dn in sorted(acc_by_ds.keys())}

    mesh_metrics: Dict[str, Any] = {
        "n_worldpose_frames": n_wp_frames,
        "n_gt_persons": n_wp_gt,
        "n_matched": n_wp_matched,
        "matched_coverage": round(n_wp_matched / max(n_wp_gt, 1), 4),
    }
    if mpjpe_list:
        dr = np.asarray(depth_ratio_list)
        hr_gt = np.asarray(h2d_ratio_gtK_list)
        mesh_metrics.update(
            {
                "mpjpe_mm": round(float(np.mean(mpjpe_list)), 2),
                "pve_mm": round(float(np.mean(pve_list)), 2),
                "pelvis_err_m": round(float(np.mean(pelvis_err_list)), 3),
                "depth_abs_err_m": round(float(np.mean(depth_err_list)), 3),
                "depth_ratio_med": round(float(np.median(dr)), 4),
                "depth_ratio_p05": round(float(np.percentile(dr, 5)), 4),
                "depth_ratio_p95": round(float(np.percentile(dr, 95)), 4),
                "mesh_2d_h_ratio_gtK_med": round(float(np.median(hr_gt)), 4),
                "mesh_2d_h_ratio_gtK_p05": round(float(np.percentile(hr_gt, 5)), 4),
                "mesh_2d_h_ratio_gtK_p95": round(float(np.percentile(hr_gt, 95)), 4),
            }
        )
        if h2d_ratio_noK_list:
            hr_no = np.asarray(h2d_ratio_noK_list)
            mesh_metrics.update(
                {
                    "mesh_2d_h_ratio_noK_med": round(float(np.median(hr_no)), 4),
                    "mesh_2d_h_ratio_noK_p05": round(float(np.percentile(hr_no, 5)), 4),
                    "mesh_2d_h_ratio_noK_p95": round(float(np.percentile(hr_no, 95)), 4),
                }
            )

    return {
        "frames_evaluated": n_frames_total,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "eval_config": {
            "conf_thres": float(conf_thres),
            "iou_thres": float(iou_thres),
            "mesh_conf_thres": float(mesh_conf_thres),
        },
        "detection_2d": det_metrics,
        "per_dataset": per_dataset,
        "mesh_3d": mesh_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--arch", choices=["p2", "p3"], default="p2")
    parser.add_argument("--index", type=Path, nargs="+", required=True)
    parser.add_argument("--img-h", type=int, default=736)
    parser.add_argument("--img-w", type=int, default=1280)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--mesh-conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--no-mesh", action="store_true", help="Skip 3D mesh evaluation (faster 2D-only eval)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    model = build_soccer_yolo(
        arch=args.arch,
        checkpoint=args.checkpoint,
        enable_mesh=not args.no_mesh,
        device=device,
    )
    ds = UnifiedSoccerDataset(
        index_paths=args.index,
        input_hw=(args.img_h, args.img_w),
        augment=False,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_soccer_batch,
    )
    res = evaluate_soccer_yolo(
        model,
        loader,
        device,
        conf_thres=args.conf,
        mesh_conf_thres=args.mesh_conf,
        iou_thres=args.iou,
        eval_mesh=not args.no_mesh,
        max_batches=args.max_batches,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
