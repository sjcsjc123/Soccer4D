#!/usr/bin/env python3
"""Prepare unified, fast-access dataset indices for soccer_yolo training/validation/testing
across all 3 datasets (issia_soccer, soccernet_v3, worldpose) without modifying data/.

What this script does:
1. ISSIA-Soccer (15,611 frames across cam1..6, vidx >= 397):
   - Sequentially decodes aligned frames (zero AVI keyframe seek drift!) to JPEGs under
     `data/issia_frames/cam{1..6}/` (skipping already-extracted frames).
   - Merges XGTF Person GT boxes + SoccerMaster aligned roles (ignoring 'other') +
     SoccerNet-v3D ball pseudo-labels (`ball_pseudo`, conf >= ball_conf).
   - Standard split: train = cam3,4,6; val = cam5; test = cam1,2 (ISSIA-3D / FootAndBall).
2. SoccerNet-v3 (33,986 frames: train=24,459, valid=4,797, test=4,730):
   - Merges Labels-v3.json GT person boxes + SoccerMaster aligned roles (ignoring 'other',
     falling back to Labels-v3.json exact GT role on the 20% unmatched person boxes so no
     players are dropped) + SoccerNet-v3D ball pseudo-labels (`ball_pseudo`, conf >= ball_conf).
3. WorldPose (152,392 frames: training=125,280 supervised, validation=13,959, test=13,141):
   - Merges SMPL-X 3D->2D GT boxes (`worldpose_gt_boxes_all.json`) + SoccerMaster aligned roles
     (ignoring the 24 'other' instances, fallback 'player' on 0.64% unmatched) +
     SoccerNet-v3D ball pseudo-labels (`ball_pseudo`, conf >= ball_conf).
   - Resolves exact 1-to-1 `vis_idx` mapping between each 2D person box and the clip's
     `visible.npy` SMPL-X 3D person index — including the 508 frames where off-screen/tiny
     SMPL-X persons were filtered out during `precompute_worldpose_gt.py`!

Unified 4-class schema (other ignored):
  0: ball
  1: player
  2: goalkeeper
  3: referee
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

PKG_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.data.sources import (
    DEFAULT_INDEX_DIR,
    DEFAULT_ISSIA_ROOT,
    DEFAULT_SOCCERNET_V3_ROOT,
    DEFAULT_WORLDPOSE_ROOT,
    clamp_boxes,
    get_issia_camera_paths,
    parse_issia_xgtf_persons,
)
from soccer_recon.perception.geometry import DEFAULT_SMPLX_DIR

DEFAULT_PSEUDO_ROOT = WORKSPACE_DIR / "outputs/pseudo_labels"
DEFAULT_WP_GT_ALL_JSON = WORKSPACE_DIR / "outputs/player_detection_eval/worldpose_gt_boxes_all.json"
_legacy_gt = WORKSPACE_DIR / "third_party/SoccerMaster/codes/SoccerMaster/outputs/player_detection_eval/worldpose_gt_boxes_all.json"
if not DEFAULT_WP_GT_ALL_JSON.is_file() and _legacy_gt.is_file():
    DEFAULT_WP_GT_ALL_JSON = _legacy_gt
DEFAULT_OUT_INDEX_DIR = DEFAULT_INDEX_DIR
DEFAULT_ISSIA_FRAME_CACHE = WORKSPACE_DIR / "outputs/cache/issia_frames"

ROLE_TO_CLASS = {
    "ball": 0,
    "player": 1,
    "goalkeeper": 2,
    "referee": 3,
    "other": None,  # Explicitly ignored per user request
}

SNV3_GT_CLASS_TO_ROLE = {
    "Player team left": "player",
    "Player team right": "player",
    "Goalkeeper team left": "goalkeeper",
    "Goalkeeper team right": "goalkeeper",
    "Main referee": "referee",
    "Side referee": "referee",
}

ISSIA_CAM_TO_SPLIT = {
    3: "train",
    4: "train",
    6: "train",
    5: "val",
    1: "test",
    2: "test",
}


def _atomic_write_jsonl(path: Path, records: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False))
            f.write("\n")
    os.replace(tmp, path)


def _extract_issia_camera(args_tuple) -> Tuple[int, List[Dict], Counter]:
    cid, issia_root, pseudo_root, frame_cache_dir, ball_conf, extract_frames, jpeg_quality = args_tuple
    pl_path = pseudo_root / "issia_soccer" / f"cam{cid}.jsonl.gz"
    video_path, xgtf_path = get_issia_camera_paths(issia_root, cid)
    _, xgtf_boxes = parse_issia_xgtf_persons(xgtf_path)

    recs_raw: List[Dict] = []
    with gzip.open(pl_path, "rt", encoding="utf-8") as f:
        for line in f:
            recs_raw.append(json.loads(line))
    by_vidx = {int(r["video_frame"]): r for r in recs_raw}
    max_vidx = max(by_vidx.keys())

    cam_dir = frame_cache_dir / f"cam{cid}"
    cam_dir.mkdir(parents=True, exist_ok=True)

    # Check if all frames are already extracted
    need_extract = extract_frames and any(
        not (cam_dir / f"{r['sample_id']}.jpg").is_file() for r in recs_raw
    )
    if need_extract:
        cap = cv2.VideoCapture(str(video_path))
        vidx = 0
        while vidx <= max_vidx:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if vidx in by_vidx:
                rec = by_vidx[vidx]
                out_jpg = cam_dir / f"{rec['sample_id']}.jpg"
                if not out_jpg.is_file():
                    if rec.get("alignment", {}).get("flip", False):
                        frame_bgr = cv2.flip(frame_bgr, 1)
                    cv2.imwrite(str(out_jpg), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            vidx += 1
        cap.release()

    split = ISSIA_CAM_TO_SPLIT[cid]
    out_records: List[Dict] = []
    stats = Counter()
    for rec in recs_raw:
        w, h = int(rec["width"]), int(rec["height"])
        xf = int(rec["xgtf_frame"])
        gt_boxes = clamp_boxes(xgtf_boxes.get(xf, []), w, h)
        assert len(gt_boxes) == int(rec["num_gt_persons"]), (
            f"ISSIA box count mismatch on {rec['sample_id']}"
        )
        attr_by_idx = {int(a["box_idx"]): a for a in rec["sm_spatial"]["person_attributes"]}

        boxes_out: List[List[float]] = []
        classes_out: List[int] = []
        for idx, box in enumerate(gt_boxes):
            a = attr_by_idx.get(idx)
            role = a["role"] if a is not None else "player"
            cls_id = ROLE_TO_CLASS.get(role)
            if cls_id is None:
                stats["ignored_other"] += 1
                continue
            boxes_out.append([round(float(v), 2) for v in box])
            classes_out.append(cls_id)
            stats[f"cls_{cls_id}"] += 1

        bp = rec.get("ball_pseudo") or {}
        best_ball = bp.get("best")
        if best_ball is not None and float(best_ball["score"]) >= ball_conf:
            bx1, by1, bx2, by2 = best_ball["bbox_xyxy"]
            bx1 = max(0.0, min(float(w), float(bx1)))
            by1 = max(0.0, min(float(h), float(by1)))
            bx2 = max(0.0, min(float(w), float(bx2)))
            by2 = max(0.0, min(float(h), float(by2)))
            if (bx2 - bx1) >= 1.0 and (by2 - by1) >= 1.0:
                boxes_out.append([round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)])
                classes_out.append(0)
                stats["cls_0"] += 1

        img_path = cam_dir / f"{rec['sample_id']}.jpg"
        try:
            rel_img = str(img_path.relative_to(WORKSPACE_DIR))
        except ValueError:
            rel_img = str(img_path)

        out_records.append(
            {
                "dataset": "issia_soccer",
                "split": split,
                "sample_id": rec["sample_id"],
                "image_path": rel_img,
                "width": w,
                "height": h,
                "has_3d": False,
                "boxes": boxes_out,
                "classes": classes_out,
            }
        )
        stats["frames"] += 1
    return cid, out_records, stats


def prepare_issia(
    issia_root: Path,
    pseudo_root: Path,
    frame_cache_dir: Path,
    ball_conf: float = 0.25,
    extract_frames: bool = True,
    jpeg_quality: int = 92,
) -> Dict[str, List[Dict]]:
    t0 = time.monotonic()
    print(f"\n[1/3] Preparing ISSIA-Soccer (extract_frames={extract_frames}, ball_conf={ball_conf})...", flush=True)
    tasks = [
        (cid, issia_root, pseudo_root, frame_cache_dir, ball_conf, extract_frames, jpeg_quality)
        for cid in range(1, 7)
    ]
    by_split: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    total_stats = Counter()
    with ProcessPoolExecutor(max_workers=6) as ex:
        for cid, recs, st in ex.map(_extract_issia_camera, tasks):
            sp = ISSIA_CAM_TO_SPLIT[cid]
            by_split[sp].extend(recs)
            total_stats += st
            print(f"  cam{cid} -> {sp:5s}: {len(recs):5d} frames, stats={dict(st)}", flush=True)
    print(f"  ISSIA done in {time.monotonic()-t0:.1f}s: {dict(total_stats)}", flush=True)
    return by_split


def prepare_soccernet_v3(
    sn_root: Path,
    pseudo_root: Path,
    ball_conf: float = 0.25,
    gt_ball_fallback: bool = False,
) -> Dict[str, List[Dict]]:
    t0 = time.monotonic()
    print(f"\n[2/3] Preparing SoccerNet-v3 (ball_conf={ball_conf}, gt_ball_fallback={gt_ball_fallback})...", flush=True)
    by_split: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    split_map = [("train", "train"), ("valid", "val"), ("test", "test")]
    game_cache: Dict[str, Dict] = {}

    for src_sp, dst_sp in split_map:
        pl_path = pseudo_root / "soccernet_v3" / f"{src_sp}.jsonl.gz"
        stats = Counter()
        out_recs: List[Dict] = []
        with gzip.open(pl_path, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                game = rec["game"]
                if game not in game_cache:
                    game_cache[game] = json.loads((sn_root / game / "Labels-v3.json").read_text(encoding="utf-8"))
                fname = rec["sample_id"].split("/")[-1]
                entry = game_cache[game][rec["group"]][fname]
                meta = entry["imageMetadata"]
                w, h = int(meta["width"]), int(meta["height"])
                wf, hf = float(w), float(h)

                gt_boxes: List[List[float]] = []
                gt_roles: List[str] = []
                gt_ball_boxes: List[List[float]] = []
                for b in entry.get("bboxes", []):
                    cls_name = b.get("class")
                    pts = b.get("points", {})
                    x1 = max(0.0, min(wf, float(min(pts["x1"], pts["x2"]))))
                    y1 = max(0.0, min(hf, float(min(pts["y1"], pts["y2"]))))
                    x2 = max(0.0, min(wf, float(max(pts["x1"], pts["x2"]))))
                    y2 = max(0.0, min(hf, float(max(pts["y1"], pts["y2"]))))
                    if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
                        continue
                    if cls_name in SNV3_GT_CLASS_TO_ROLE:
                        gt_boxes.append([x1, y1, x2, y2])
                        gt_roles.append(SNV3_GT_CLASS_TO_ROLE[cls_name])
                    elif cls_name == "Ball":
                        gt_ball_boxes.append([x1, y1, x2, y2])

                assert len(gt_boxes) == int(rec["num_gt_persons"]), (
                    f"SNv3 box count mismatch on {rec['sample_id']}"
                )
                attr_by_idx = {int(a["box_idx"]): a for a in rec["sm_spatial"]["person_attributes"]}

                boxes_out: List[List[float]] = []
                classes_out: List[int] = []
                for idx, (box, gt_role) in enumerate(zip(gt_boxes, gt_roles)):
                    a = attr_by_idx.get(idx)
                    if a is not None:
                        role = a["role"]
                        if role == "other":
                            stats["ignored_other"] += 1
                            continue
                    else:
                        # Unmatched ~20% GT person boxes: use exact Labels-v3.json GT role
                        role = gt_role
                        stats["fallback_gt_role"] += 1
                    cls_id = ROLE_TO_CLASS.get(role)
                    if cls_id is None:
                        continue
                    boxes_out.append([round(float(v), 2) for v in box])
                    classes_out.append(cls_id)
                    stats[f"cls_{cls_id}"] += 1

                # Ball from SoccerNet-v3D ball_pseudo (optional GT fallback)
                added_ball = False
                bp = rec.get("ball_pseudo") or {}
                best_ball = bp.get("best")
                if best_ball is not None and float(best_ball["score"]) >= ball_conf:
                    bx1, by1, bx2, by2 = best_ball["bbox_xyxy"]
                    bx1 = max(0.0, min(wf, float(bx1)))
                    by1 = max(0.0, min(hf, float(by1)))
                    bx2 = max(0.0, min(wf, float(bx2)))
                    by2 = max(0.0, min(hf, float(by2)))
                    if (bx2 - bx1) >= 1.0 and (by2 - by1) >= 1.0:
                        boxes_out.append([round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)])
                        classes_out.append(0)
                        stats["cls_0"] += 1
                        added_ball = True

                if (not added_ball) and gt_ball_fallback and gt_ball_boxes:
                    bx1, by1, bx2, by2 = gt_ball_boxes[0]
                    boxes_out.append([round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)])
                    classes_out.append(0)
                    stats["cls_0"] += 1
                    stats["ball_gt_fallback"] += 1

                img_abs = sn_root / game / fname
                try:
                    rel_img = str(img_abs.relative_to(WORKSPACE_DIR))
                except ValueError:
                    rel_img = str(img_abs)

                out_recs.append(
                    {
                        "dataset": "soccernet_v3",
                        "split": dst_sp,
                        "sample_id": rec["sample_id"],
                        "image_path": rel_img,
                        "width": w,
                        "height": h,
                        "has_3d": False,
                        "boxes": boxes_out,
                        "classes": classes_out,
                    }
                )
                stats["frames"] += 1
        by_split[dst_sp] = out_recs
        print(f"  soccernet_v3 [{dst_sp:5s}]: {len(out_recs):6d} frames, stats={dict(stats)}", flush=True)
    print(f"  SoccerNet-v3 done in {time.monotonic()-t0:.1f}s", flush=True)
    return by_split


@torch.no_grad()
def _resolve_worldpose_mismatched_frames(
    wp_root: Path,
    mismatched_items: List[Tuple[str, str, int, List[List[float]]]],
    device: str = "cpu",
) -> Dict[Tuple[str, str, int], List[int]]:
    """For the ~508 WorldPose frames where len(gt_boxes_all) != vis_all[:, fi].sum(),
    recompute exact SMPL-X distorted projection boxes (identical to precompute_worldpose_gt.py)
    to recover the exact 0-based `vis_idx` (index within `np.nonzero(visible[:, fi])`) of each box.
    """
    if not mismatched_items:
        return {}
    import smplx

    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
    bm = smplx.create(
        str(DEFAULT_SMPLX_DIR),
        "smplx",
        gender="neutral",
        num_betas=10,
        use_pca=False,
        flat_hand_mean=True,
    ).to(dev).eval()

    by_clip: Dict[str, List[Tuple[str, int, List[List[float]]]]] = {}
    for sp, clip, fi, boxes in mismatched_items:
        by_clip.setdefault(clip, []).append((sp, fi, boxes))

    resolved: Dict[Tuple[str, str, int], List[int]] = {}
    ow, oh = 1920.0, 1080.0
    for clip, entries in by_clip.items():
        ad = wp_root / "annotations" / clip
        K_all = np.load(ad / "K.npy", mmap_mode="r")
        k_all = np.load(ad / "k.npy", mmap_mode="r")
        root_all = np.load(ad / "root_pose.npy", mmap_mode="r")
        body_all = np.load(ad / "body_pose.npy", mmap_mode="r")
        transl_all = np.load(ad / "transl.npy", mmap_mode="r")
        betas_all = np.load(ad / "betas.npy", mmap_mode="r")
        vis_all = np.load(ad / "visible.npy", mmap_mode="r")

        for sp, fi, expected_boxes in entries:
            pids = np.nonzero(vis_all[:, fi])[0]
            m = len(pids)
            if m == 0:
                resolved[(sp, clip, fi)] = []
                continue
            z = lambda w: torch.zeros(m, w, device=dev, dtype=torch.float32)
            out = bm(
                global_orient=torch.from_numpy(np.array(root_all[pids, fi], dtype=np.float32, copy=True)).to(dev),
                body_pose=torch.from_numpy(np.array(body_all[pids, fi], dtype=np.float32, copy=True)).to(dev),
                betas=torch.from_numpy(np.array(betas_all[pids, :10], dtype=np.float32, copy=True)).to(dev),
                transl=torch.from_numpy(np.array(transl_all[pids, fi], dtype=np.float32, copy=True)).to(dev),
                left_hand_pose=z(45),
                right_hand_pose=z(45),
                jaw_pose=z(3),
                leye_pose=z(3),
                reye_pose=z(3),
                expression=z(10),
            )
            verts = out.vertices
            Kf = torch.from_numpy(np.array(K_all[fi], dtype=np.float32, copy=True)).to(dev)[None].expand(m, -1, -1)
            kf = torch.from_numpy(np.array(k_all[fi, :2], dtype=np.float32, copy=True)).to(dev)[None].expand(m, -1)
            y = verts / verts[:, :, 2:3]
            proj = torch.einsum("bij,bkj->bki", Kf, y)[:, :, :2]
            c = Kf[:, [0, 1], [2, 2]][:, None]
            f = Kf[:, 0, 0][:, None, None]
            d = (proj - c) / f
            r2 = (d ** 2).sum(-1, keepdim=True)
            proj = c + (proj - c) * (1.0 + kf[:, 0:1, None] * r2 + kf[:, 1:2, None] * (r2 ** 2))

            in_front = verts[:, :, 2].min(dim=1).values > 0
            lo = proj.min(dim=1).values
            hi = proj.max(dim=1).values
            in_img = in_front & (hi[:, 0] > 0) & (hi[:, 1] > 0) & (lo[:, 0] < ow) & (lo[:, 1] < oh)
            x1 = lo[:, 0].clamp(0.0, ow).cpu().numpy()
            y1 = lo[:, 1].clamp(0.0, oh).cpu().numpy()
            x2 = hi[:, 0].clamp(0.0, ow).cpu().numpy()
            y2 = hi[:, 1].clamp(0.0, oh).cpu().numpy()
            valid_np = in_img.cpu().numpy()

            kept_vis_indices: List[int] = []
            for j in range(m):
                if not valid_np[j]:
                    continue
                if (x2[j] - x1[j]) < 1.0 or (y2[j] - y1[j]) < 1.0:
                    continue
                kept_vis_indices.append(j)
            assert len(kept_vis_indices) == len(expected_boxes), (
                f"Failed to match WorldPose filtered boxes on {sp}/{clip}:{fi}: "
                f"{len(kept_vis_indices)} != {len(expected_boxes)}"
            )
            resolved[(sp, clip, fi)] = kept_vis_indices
    return resolved


def prepare_worldpose(
    wp_root: Path,
    wp_gt_all_json: Path,
    pseudo_root: Path,
    ball_conf: float = 0.25,
    device: str = "cuda:0",
) -> Dict[str, List[Dict]]:
    t0 = time.monotonic()
    print(f"\n[3/3] Preparing WorldPose (ball_conf={ball_conf}, device={device})...", flush=True)
    sa = json.loads((wp_root / "split_assignment.json").read_text(encoding="utf-8"))
    gt_all = json.loads(wp_gt_all_json.read_text(encoding="utf-8"))

    split_map = [("training", "train"), ("validation", "val"), ("test", "test")]
    # First pass: locate the ~508 frames where len(gt_boxes_all) != vis_all.sum()
    mismatched_items: List[Tuple[str, str, int, List[List[float]]]] = []
    vis_counts_cache: Dict[str, np.ndarray] = {}
    for src_sp, _ in split_map:
        for clip in sa["splits"][src_sp]["clips"]:
            vis = np.load(wp_root / "annotations" / clip / "visible.npy", mmap_mode="r")
            vc = vis.sum(axis=0).astype(np.int32)
            vis_counts_cache[clip] = vc
            for fi, boxes in enumerate(gt_all[src_sp][clip]):
                if len(boxes) != int(vc[fi]):
                    mismatched_items.append((src_sp, clip, fi, boxes))

    print(f"  Resolving {len(mismatched_items)} WorldPose frames with off-screen/tiny filtered persons...", flush=True)
    resolved_map = _resolve_worldpose_mismatched_frames(wp_root, mismatched_items, device=device)

    by_split: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for src_sp, dst_sp in split_map:
        stats = Counter()
        out_recs: List[Dict] = []
        # For training split, follow WorldPose convention: exclude the 12 empty-annotation frames
        sup_set = None
        if src_sp == "training":
            sup_txt = wp_root / "splits/training_supervised.txt"
            sup_set = set(line.strip() for line in sup_txt.read_text().splitlines() if line.strip())

        for clip in sa["splits"][src_sp]["clips"]:
            pl_path = pseudo_root / "worldpose" / src_sp / f"{clip}.jsonl.gz"
            clip_gt = gt_all[src_sp][clip]
            vc = vis_counts_cache[clip]
            with gzip.open(pl_path, "rt", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    fi = int(rec["frame_index"])
                    sample_name = rec["sample_id"]
                    if sup_set is not None and sample_name not in sup_set:
                        stats["skipped_empty_train"] += 1
                        continue

                    gt_boxes = clip_gt[fi]
                    assert len(gt_boxes) == int(rec["num_gt_persons"]), (
                        f"WorldPose box count mismatch on {clip}:{fi}"
                    )
                    if (src_sp, clip, fi) in resolved_map:
                        box_to_vis_idx = resolved_map[(src_sp, clip, fi)]
                    else:
                        assert len(gt_boxes) == int(vc[fi])
                        box_to_vis_idx = list(range(len(gt_boxes)))

                    attr_by_idx = {int(a["box_idx"]): a for a in rec["sm_spatial"]["person_attributes"]}
                    w, h = int(rec["width"]), int(rec["height"])
                    wf, hf = float(w), float(h)

                    boxes_out: List[List[float]] = []
                    classes_out: List[int] = []
                    # For each box in boxes_out: >=0 gives exact index into visible persons for 3D SMPL-X,
                    # -1 means no 3D mesh (ball class 0).
                    person_vis_idx_out: List[int] = []

                    for idx, (box, vidx_3d) in enumerate(zip(gt_boxes, box_to_vis_idx)):
                        a = attr_by_idx.get(idx)
                        role = a["role"] if a is not None else "player"
                        cls_id = ROLE_TO_CLASS.get(role)
                        if cls_id is None:
                            stats["ignored_other"] += 1
                            continue
                        boxes_out.append([round(float(v), 2) for v in box])
                        classes_out.append(cls_id)
                        person_vis_idx_out.append(int(vidx_3d))
                        stats[f"cls_{cls_id}"] += 1

                    # Ball from SoccerNet-v3D ball_pseudo
                    bp = rec.get("ball_pseudo") or {}
                    best_ball = bp.get("best")
                    if best_ball is not None and float(best_ball["score"]) >= ball_conf:
                        bx1, by1, bx2, by2 = best_ball["bbox_xyxy"]
                        bx1 = max(0.0, min(wf, float(bx1)))
                        by1 = max(0.0, min(hf, float(by1)))
                        bx2 = max(0.0, min(wf, float(bx2)))
                        by2 = max(0.0, min(hf, float(by2)))
                        if (bx2 - bx1) >= 1.0 and (by2 - by1) >= 1.0:
                            boxes_out.append([round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)])
                            classes_out.append(0)
                            person_vis_idx_out.append(-1)
                            stats["cls_0"] += 1

                    img_abs = wp_root / "frames" / clip / sample_name
                    try:
                        rel_img = str(img_abs.relative_to(WORKSPACE_DIR))
                    except ValueError:
                        rel_img = str(img_abs)

                    has_person_3d = any(v >= 0 for v in person_vis_idx_out)
                    out_recs.append(
                        {
                            "dataset": "worldpose",
                            "split": dst_sp,
                            "sample_id": sample_name,
                            "clip": clip,
                            "frame_index": fi,
                            "image_path": rel_img,
                            "width": w,
                            "height": h,
                            "has_3d": has_person_3d,
                            "boxes": boxes_out,
                            "classes": classes_out,
                            "person_vis_idx": person_vis_idx_out,
                        }
                    )
                    stats["frames"] += 1
        by_split[dst_sp] = out_recs
        print(f"  worldpose [{dst_sp:5s}]: {len(out_recs):6d} frames, stats={dict(stats)}", flush=True)
    print(f"  WorldPose done in {time.monotonic()-t0:.1f}s", flush=True)
    return by_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_INDEX_DIR)
    parser.add_argument("--issia-frame-cache", type=Path, default=DEFAULT_ISSIA_FRAME_CACHE)
    parser.add_argument("--pseudo-root", type=Path, default=DEFAULT_PSEUDO_ROOT)
    parser.add_argument("--issia-root", type=Path, default=DEFAULT_ISSIA_ROOT)
    parser.add_argument("--soccernet-root", type=Path, default=DEFAULT_SOCCERNET_V3_ROOT)
    parser.add_argument("--worldpose-root", type=Path, default=DEFAULT_WORLDPOSE_ROOT)
    parser.add_argument("--worldpose-gt-all-json", type=Path, default=DEFAULT_WP_GT_ALL_JSON)
    parser.add_argument("--ball-conf", type=float, default=0.25)
    parser.add_argument("--snv3-gt-ball-fallback", action="store_true")
    parser.add_argument("--skip-issia-extract", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    t0 = time.monotonic()
    issia_by = prepare_issia(
        args.issia_root,
        args.pseudo_root,
        args.issia_frame_cache,
        ball_conf=args.ball_conf,
        extract_frames=not args.skip_issia_extract,
    )
    snv3_by = prepare_soccernet_v3(
        args.soccernet_root,
        args.pseudo_root,
        ball_conf=args.ball_conf,
        gt_ball_fallback=args.snv3_gt_ball_fallback,
    )
    wp_by = prepare_worldpose(
        args.worldpose_root,
        args.worldpose_gt_all_json,
        args.pseudo_root,
        ball_conf=args.ball_conf,
        device=args.device,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "ball_conf": args.ball_conf,
        "classes": {"0": "ball", "1": "player", "2": "goalkeeper", "3": "referee"},
        "splits": {},
    }
    for sp in ("train", "val", "test"):
        per_ds = {
            "issia_soccer": issia_by[sp],
            "soccernet_v3": snv3_by[sp],
            "worldpose": wp_by[sp],
        }
        all_recs = []
        sp_summary = {}
        for ds_name, recs in per_ds.items():
            _atomic_write_jsonl(args.out_dir / f"{ds_name}_{sp}.jsonl", recs)
            cls_cnt = Counter()
            for r in recs:
                for c in r["classes"]:
                    cls_cnt[str(c)] += 1
            sp_summary[ds_name] = {"frames": len(recs), "class_counts": dict(cls_cnt)}
            all_recs.extend(recs)
        _atomic_write_jsonl(args.out_dir / f"all_{sp}.jsonl", all_recs)
        summary["splits"][sp] = {"total_frames": len(all_recs), "datasets": sp_summary}

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL INDICES SAVED -> {args.out_dir} in {time.monotonic()-t0:.1f}s", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
