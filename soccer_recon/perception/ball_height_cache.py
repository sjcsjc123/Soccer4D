#!/usr/bin/env python3
"""Prepare, extract (multi-GPU frozen SoccerYolo), and assemble causal 25-frame ball-height
feature caches for BOTH `self` and `issia_soccer` datasets.

Input layout:
- `self`:
    * Uses RGB frames under `data/self/segments/{train,validation,test}/`
    * Uses exact triangulated 3D ball centers, causal 25-frame windows, strict QC cameras
      (`v2/cache/{train,val,test}/{centers.npz,frames.npz,index_manifest.json}`) and
      `non_rejected` quality masks (`v3/quality/{train,val,test}/{uid.npy,trusted.npy,manifest.json}`).
      Pass the parent of v2 and v3 as `--ref-yoloh-root` (default: data/self/ball_height).
- `issia_soccer`:
    * Uses `ISSIA-3D.csv`, `issia_calibration.json`, and the six 25 Hz AVIs in
      `original/videos/`. Both direct and nested ISSIA exports are supported.
    * Applies verified horizontal flip on `cam2` & `cam6` (`cv2.flip(frame, 1)`), exact
      `vidx == int(row['frame'])` alignment (`delta=0`), and exact right-handed
      `world_down -> world_up` rotation `S = diag(1, -1, -1)` (`det(R_up) = +1`, `C_z > 0`,
      `ball_z_up = max(0, -z)`, filtering triangulation outlier `z_up < -0.20`).
    * Standard ISSIA-3D split: train = `cam3, cam4, cam6`; val = `cam5`; test = `cam1, cam2`.

The SoccerYolo checkpoint (`outputs/soccer_yolo/yolo11x_p2_hmr_8gpu/last.pt` by default) is
loaded strictly FROZEN (`eval()`, `requires_grad_(False)`, FP32 inference, FP16 stored RoI
features) and never modified.

Usage:
  python -m soccer_recon.perception.ball_height_cache --dataset issia_soccer
  torchrun --standalone --nproc_per_node=8 -m soccer_recon.perception.ball_height_cache --dataset self --ref-yoloh-root /path/to/labels

The trainer and cache builder use outputs/cache/ball_height/<dataset> by default.
Pass the same --cache-root to both commands to use a different split directory.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timedelta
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
from torch.utils.data import DataLoader, Dataset

PKG_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.ball_height_head import (
    DEFAULT_CROP_FPN_INPUT_SIZE,
    DEFAULT_CROP_OUTPUT_SIZE,
    DEFAULT_CROP_SIZES,
    GEOMETRY_NAMES,
    HISTORY_NAMES,
    SCALE_FEATURE_DIM,
    SCALE_FEATURE_NAMES,
    canonical_rays,
    compute_scale_features,
    crop_fpn_spec,
    default_ball_height_config,
    extract_ball_crop_features,
    extract_ball_frame_features,
    make_ball_crops,
    make_causal_ball_features,
    raw_local_spec,
    scene_descriptor,
)
from soccer_recon.perception.data.dataset import _letterbox_affine_params, _warp_image_isotropic
from soccer_recon.perception.data.sources import DEFAULT_ISSIA_ROOT, get_issia_camera_paths
from soccer_recon.perception.model import SoccerYolo

DEFAULT_LAST_CKPT = WORKSPACE_DIR / "outputs/soccer_yolo/yolo11x_p2_hmr_8gpu/last.pt"
DEFAULT_CACHE_ROOT = WORKSPACE_DIR / "outputs/cache/ball_height"
DEFAULT_SELF_SEG_ROOT = WORKSPACE_DIR / "data/self/segments"
DEFAULT_REF_YOLOH_ROOT = WORKSPACE_DIR / "data/self/ball_height"

ISSIA_CAM_TO_SPLIT = {3: "train", 4: "train", 6: "train", 5: "val", 1: "test", 2: "test"}
ISSIA_FLIP_CAMS = {2, 6}


def _now_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 1. PREPARE: Build split indices (centers.npz, frames.npz, paths.json, trusted.npy)
# ---------------------------------------------------------------------------
def _prepare_self(
    cache_root: Path,
    splits: Sequence[str],
    self_seg_root: Path,
    ref_yoloh_root: Path,
) -> None:
    ref_v2_cache = ref_yoloh_root / "v2/cache"
    ref_v3_qual = ref_yoloh_root / "v3/quality"

    pending = [sp for sp in splits if not (cache_root / sp / "index_manifest.json").is_file()]
    if not pending:
        print(f"[prepare self] All splits already indexed under {cache_root}", flush=True)
        return

    print(f"[prepare self] Reading {self_seg_root / 'index.jsonl'}...", flush=True)
    img_lookup: Dict[Tuple[str, str, int], str] = {}
    with (self_seg_root / "index.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            img_lookup[(r["split"], r["sequence_id"], int(r["frame_id"]))] = r["image"]

    for sp in pending:
        src_dir = ref_v2_cache / sp
        dst_dir = cache_root / sp
        dst_dir.mkdir(parents=True, exist_ok=True)

        with np.load(src_dir / "centers.npz") as f_ct:
            centers = {k: f_ct[k] for k in f_ct.files}
        with np.load(src_dir / "frames.npz") as f_fr:
            frames = {k: f_fr[k] for k in f_fr.files}

        seqs = frames["sequence"]
        fids = frames["frame_id"]
        n_frames = len(seqs)
        paths: List[Optional[str]] = [None] * n_frames
        missing = 0
        for i in range(n_frames):
            rel = img_lookup.get((sp, str(seqs[i]), int(fids[i])))
            if rel is not None:
                p = self_seg_root / rel
                if p.is_file():
                    paths[i] = str(p)
                    continue
            if frames["image_valid"][i]:
                missing += 1

        if missing > 0:
            raise RuntimeError(f"[prepare self/{sp}] Missing {missing} required images in {self_seg_root}")

        # Load non_rejected quality mask (exact UID match with v3/quality/<split>/)
        q_dir = ref_v3_qual / sp
        q_uid = np.load(q_dir / "uid.npy")
        if not np.array_equal(q_uid, centers["uid"]):
            raise RuntimeError(f"[prepare self/{sp}] Quality mask UID mismatch!")
        trusted = np.load(q_dir / "trusted.npy").astype(bool)

        np.savez(dst_dir / "centers.npz", **centers)
        np.savez(dst_dir / "frames.npz", **frames)
        np.save(dst_dir / "trusted.npy", trusted)
        _atomic_json(dst_dir / "paths.json", paths)

        manifest = {
            "created": _now_iso(),
            "dataset": "self",
            "split": sp,
            "centers": int(len(centers["uid"])),
            "trusted_centers": int(trusted.sum()),
            "frames": int(n_frames),
            "image_valid_frames": int(frames["image_valid"].sum()),
            "camera_valid_frames": int(frames["camera_valid"].sum()),
            "ref_v2_index_sha256": _sha256_file(src_dir / "index_manifest.json"),
            "ref_v3_quality_sha256": _sha256_file(q_dir / "manifest.json"),
        }
        _atomic_json(dst_dir / "index_manifest.json", manifest)
        print(
            f"[prepare self/{sp:5s}] centers={manifest['centers']} (trusted={manifest['trusted_centers']}), "
            f"frames={manifest['image_valid_frames']}, cam_valid={manifest['camera_valid_frames']}",
            flush=True,
        )


def _extract_issia_cam_jpgs(args_tuple) -> Tuple[int, int, Dict[int, str]]:
    cid, video_path, needed_vidxs, out_cam_dir, flip, jpeg_quality = args_tuple
    out_cam_dir.mkdir(parents=True, exist_ok=True)
    needed_set = set(int(v) for v in needed_vidxs)
    max_vidx = max(needed_set) if needed_set else -1

    # Check if already extracted
    existing: Dict[int, str] = {}
    missing = set()
    for v in needed_set:
        p = out_cam_dir / f"v{v:04d}.jpg"
        if p.is_file():
            existing[v] = str(p)
        else:
            missing.add(v)

    decoded_total = 0
    if missing:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open ISSIA video: {video_path}")
        vidx = 0
        while vidx <= max_vidx:
            ret, frame = cap.read()
            if not ret:
                break
            if vidx in missing:
                if flip:
                    frame = cv2.flip(frame, 1)
                p = out_cam_dir / f"v{vidx:04d}.jpg"
                cv2.imwrite(str(p), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
                existing[vidx] = str(p)
            vidx += 1
        decoded_total = vidx
        cap.release()
    else:
        # Query total frame count from video if already cached
        cap = cv2.VideoCapture(str(video_path))
        decoded_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    return cid, decoded_total, existing


def _prepare_issia(
    cache_root: Path,
    splits: Sequence[str],
    issia_root: Path,
    window_frames: int = 25,
) -> None:
    pending = [sp for sp in splits if not (cache_root / sp / "index_manifest.json").is_file()]
    if not pending:
        print(f"[prepare issia_soccer] All splits already indexed under {cache_root}", flush=True)
        return

    calib_raw = json.loads((issia_root / "issia_calibration.json").read_text(encoding="utf-8"))
    csv_path = issia_root / "ISSIA-3D.csv"
    # Right-handed 180-deg rotation about X: world_down -> world_up (det(S) = +1)
    S = np.diag([1.0, -1.0, -1.0])

    cam_params: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for cid in range(1, 7):
        c = calib_raw[f"cam{cid}"]
        K = np.array(
            [
                [float(c["x_focal_length"]), 0.0, float(c["principal_point"][0])],
                [0.0, float(c["y_focal_length"]), float(c["principal_point"][1])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        R_down = np.asarray(c["rotation_matrix"], dtype=np.float64)
        C_down = np.asarray(c["position_meters"], dtype=np.float64)
        R_up = (R_down @ S.T).astype(np.float32)
        C_up = (S @ C_down).astype(np.float32)
        assert np.isclose(np.linalg.det(R_up), 1.0, atol=1e-4) and C_up[2] > 0.0
        cam_params[cid] = (K, R_up, C_up)

    # Parse ISSIA-3D.csv valid 3D rows per camera
    per_cam_centers: Dict[int, List[Dict[str, Any]]] = {cid: [] for cid in range(1, 7)}
    skipped_outliers = 0
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            b3_s = row["ball_3D"].strip()
            if not b3_s:
                continue
            try:
                xyz_down = np.asarray(ast.literal_eval(b3_s), dtype=np.float64)
            except Exception:
                continue
            if xyz_down.shape != (3,) or not np.isfinite(xyz_down).all():
                continue
            xyz_up = S @ xyz_down
            # Reject extreme triangulation outlier (e.g. frame 1200 at z_up = -10.2m underground)
            if xyz_up[2] < -0.20 or xyz_up[2] > 25.0:
                skipped_outliers += 1
                continue
            # Clamp tiny sub-10cm ground-plane jitter [-0.20, 0) -> 0.0
            xyz_up[2] = max(0.0, float(xyz_up[2]))
            fr = int(row["frame"])
            for cid in range(1, 7):
                xs, ys = row[f"x_cam{cid}"].strip(), row[f"y_cam{cid}"].strip()
                if not xs or not ys:
                    continue
                ux, uy = float(xs), float(ys)
                if not (0.0 <= ux <= 1920.0 and 0.0 <= uy <= 1088.0):
                    continue
                per_cam_centers[cid].append(
                    {
                        "cam_id": cid,
                        "frame_id": fr,
                        "ux": ux,
                        "uy": uy,
                        "xyz_up": xyz_up.astype(np.float32),
                    }
                )

    # Collect needed video frames (centers + 24-frame causal history) per camera
    jpg_root = cache_root / "frames_jpg"
    tasks = []
    for cid in range(1, 7):
        if ISSIA_CAM_TO_SPLIT[cid] not in pending:
            continue
        needed = set()
        for item in per_cam_centers[cid]:
            fr = item["frame_id"]
            for off in range(1 - window_frames, 1):
                if fr + off >= 0:
                    needed.add(fr + off)
        vid_path, _ = get_issia_camera_paths(issia_root, cid)
        tasks.append((cid, vid_path, sorted(needed), jpg_root / f"cam{cid}", cid in ISSIA_FLIP_CAMS, 95))

    print(
        f"[prepare issia_soccer] Extracting flipped/aligned AVI frames for {len(tasks)} cameras "
        f"(skipped_outliers={skipped_outliers})...",
        flush=True,
    )
    cam_jpgs: Dict[int, Dict[int, str]] = {}
    cam_hw: Dict[int, Tuple[int, int]] = {}
    with ProcessPoolExecutor(max_workers=min(6, max(1, len(tasks)))) as ex:
        for cid, dec_tot, mapping in ex.map(_extract_issia_cam_jpgs, tasks):
            cam_jpgs[cid] = mapping
            first_p = next(iter(mapping.values()))
            im0 = cv2.imread(first_p, cv2.IMREAD_COLOR)
            if im0 is None:
                raise RuntimeError(f"Failed to read extracted ISSIA frame: {first_p}")
            cam_hw[cid] = (int(im0.shape[0]), int(im0.shape[1]))
            print(
                f"  cam{cid} (flip={cid in ISSIA_FLIP_CAMS}, hw={cam_hw[cid]}): "
                f"decoded_limit={dec_tot}, extracted_frames={len(mapping)}",
                flush=True,
            )

    for sp in pending:
        dst_dir = cache_root / sp
        dst_dir.mkdir(parents=True, exist_ok=True)
        cids = [cid for cid, sname in ISSIA_CAM_TO_SPLIT.items() if sname == sp]

        # Build unique frame table across cameras in this split
        frame_keys: List[Tuple[int, int]] = []
        frame_key_set = set()
        valid_centers: List[Dict[str, Any]] = []
        skipped_eof = 0
        for cid in sorted(cids):
            jpg_map = cam_jpgs[cid]
            for item in sorted(per_cam_centers[cid], key=lambda x: x["frame_id"]):
                fr = item["frame_id"]
                if fr not in jpg_map:
                    skipped_eof += 1
                    continue
                valid_centers.append(item)
                for off in range(1 - window_frames, 1):
                    f_hist = fr + off
                    if f_hist in jpg_map and (cid, f_hist) not in frame_key_set:
                        frame_key_set.add((cid, f_hist))
                        frame_keys.append((cid, f_hist))

        frame_keys.sort()
        lookup = {k: i for i, k in enumerate(frame_keys)}
        n_fr = len(frame_keys)
        paths = [cam_jpgs[cid][fid] for cid, fid in frame_keys]
        K_arr = np.zeros((n_fr, 3, 3), dtype=np.float32)
        R_arr = np.zeros((n_fr, 3, 3), dtype=np.float32)
        C_arr = np.zeros((n_fr, 3), dtype=np.float32)
        cam_wh_arr = np.zeros((n_fr, 2), dtype=np.int32)
        for i, (cid, _) in enumerate(frame_keys):
            K_arr[i], R_arr[i], C_arr[i] = cam_params[cid]
            ch, cw = cam_hw[cid]
            cam_wh_arr[i] = [cw, ch]

        frames_dict = {
            "K": K_arr,
            "R": R_arr,
            "C": C_arr,
            "camera_valid": np.ones((n_fr,), dtype=bool),
            "camera_image_wh": cam_wh_arr,
            "frame_id": np.array([fid for _, fid in frame_keys], dtype=np.int64),
            "sequence": np.array([f"issia_cam{cid}" for cid, _ in frame_keys]),
            "image_valid": np.ones((n_fr,), dtype=bool),
        }

        n_ct = len(valid_centers)
        windows = np.full((n_ct, window_frames), -1, dtype=np.int32)
        uids = []
        seqs = []
        ct_fids = np.zeros((n_ct,), dtype=np.int64)
        xyz_arr = np.zeros((n_ct, 3), dtype=np.float32)
        ball_box_arr = np.zeros((n_ct, 4), dtype=np.float32)
        shape_arr = np.zeros((n_ct, 2), dtype=np.int32)
        for i, item in enumerate(valid_centers):
            cid = item["cam_id"]
            fr = item["frame_id"]
            ch, cw = cam_hw[cid]
            for wi, off in enumerate(range(1 - window_frames, 1)):
                idx = lookup.get((cid, fr + off))
                if idx is not None:
                    windows[i, wi] = idx
            assert windows[i, -1] >= 0
            uids.append(f"issia:cam{cid}:{fr:04d}")
            seqs.append(f"issia_cam{cid}")
            ct_fids[i] = fr
            xyz_arr[i] = item["xyz_up"]
            shape_arr[i] = [ch, cw]
            ball_box_arr[i] = [item["ux"] / float(cw), item["uy"] / float(ch), 16.0 / float(cw), 16.0 / float(ch)]

        centers_dict = {
            "windows": windows,
            "uid": np.array(uids),
            "sequence": np.array(seqs),
            "frame_id": ct_fids,
            "xyz": xyz_arr,
            "ball_box": ball_box_arr,
            "shape": shape_arr,
            "ground_boundary": (xyz_arr[:, 2] <= 0.05),
            "original_index": np.arange(n_ct, dtype=np.int64),
        }
        trusted = np.ones((n_ct,), dtype=bool)

        np.savez(dst_dir / "centers.npz", **centers_dict)
        np.savez(dst_dir / "frames.npz", **frames_dict)
        np.save(dst_dir / "trusted.npy", trusted)
        _atomic_json(dst_dir / "paths.json", paths)

        manifest = {
            "created": _now_iso(),
            "dataset": "issia_soccer",
            "split": sp,
            "cameras": sorted(cids),
            "flipped_cameras": sorted(c for c in cids if c in ISSIA_FLIP_CAMS),
            "centers": int(n_ct),
            "trusted_centers": int(trusted.sum()),
            "skipped_eof_centers": int(skipped_eof),
            "frames": int(n_fr),
            "image_valid_frames": int(n_fr),
            "camera_valid_frames": int(n_fr),
            "csv_sha256": _sha256_file(csv_path),
            "calib_sha256": _sha256_file(issia_root / "issia_calibration.json"),
        }
        _atomic_json(dst_dir / "index_manifest.json", manifest)
        print(
            f"[prepare issia/{sp:5s}] cams={sorted(cids)} centers={n_ct} (skipped_eof={skipped_eof}), "
            f"unique_frames={n_fr}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# 2. EXTRACT: Frozen SoccerYolo per-frame FP32 inference (resumable, 1 or N GPUs)
# ---------------------------------------------------------------------------
class _FrameExtractDataset(Dataset):
    def __init__(self, paths: Sequence[Optional[str]], indices: np.ndarray, input_hw: Tuple[int, int]):
        self.paths = paths
        self.indices = indices
        self.h_in, self.w_in = int(input_hw[0]), int(input_hw[1])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, j: int):
        cv2.setNumThreads(1)
        idx = int(self.indices[j])
        p = self.paths[idx]
        if p is None:
            raise RuntimeError(f"Null image path at frame index {idx}")
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(p)
        oh, ow = bgr.shape[:2]
        thumb, hist = scene_descriptor(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        s, tx, ty = _letterbox_affine_params(ow, oh, self.h_in, self.w_in, scale_jitter=0.0, translate_jitter=0.0)
        warped = _warp_image_isotropic(rgb, s, tx, ty, self.h_in, self.w_in)
        img_u8 = torch.from_numpy(np.ascontiguousarray(warped.transpose(2, 0, 1)))
        return (
            idx,
            img_u8,
            np.array([s, tx, ty], dtype=np.float32),
            np.array([oh, ow], dtype=np.int32),
            thumb,
            hist,
        )


def _extract_layout(n: int, k: int, raw_local_dim: int, raw_scene_dim: int) -> Dict[str, Tuple[Tuple[int, ...], str]]:
    return {
        "raw_local": ((n, k, raw_local_dim), "float16"),
        "raw_scene": ((n, raw_scene_dim), "float16"),
        "boxes": ((n, k, 4), "float32"),
        "scores": ((n, k), "float32"),
        "candidate_valid": ((n, k), "bool"),
        "affine": ((n, 3), "float32"),
        "original_hw": ((n, 2), "int32"),
        "thumb": ((n, 36, 64, 3), "uint8"),
        "hist": ((n, 128), "float32"),
        "done": ((n,), "bool"),
    }


def _extract_splits(
    cache_root: Path,
    splits: Sequence[str],
    checkpoint_path: Path,
    *,
    arch: str = "p2",
    weights_key: str = "ema",
    input_hw: Tuple[int, int] = (736, 1280),
    candidates: int = 3,
    candidate_score: float = 0.02,
    candidate_nms_iou: float = 0.50,
    batch_size: int = 16,
    num_workers: int = 4,
    device_arg: str = "cuda:0",
    rank: int = 0,
    world_size: int = 1,
    local_rank: int = 0,
) -> None:
    device = torch.device(f"cuda:{local_rank}") if world_size > 1 else torch.device(device_arg)
    ckpt_sha = _sha256_file(checkpoint_path)

    # Check if all requested splits are already extracted with matching contract
    need_extract = False
    for sp in splits:
        marker = cache_root / sp / "feature_manifest.json"
        if not marker.is_file():
            need_extract = True
            break
        old = json.loads(marker.read_text(encoding="utf-8"))
        if not old.get("complete"):
            need_extract = True
            break
        if old.get("contract", {}).get("checkpoint_sha256") != ckpt_sha:
            raise RuntimeError(
                f"Existing cache {marker} was built with a different checkpoint SHA! "
                "Use a new --cache-root or remove the stale cache."
            )
    if not need_extract:
        if rank == 0:
            print(f"[extract] All splits {list(splits)} already extracted with matching checkpoint.", flush=True)
        return

    # Load frozen SoccerYolo detector ONLY (enable_mesh=False -> tiny ~2GB VRAM!)
    ck = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    sd_raw = ck.get(weights_key) or ck.get("ema") or ck.get("model") or ck
    sd = {k: v for k, v in sd_raw.items() if not k.startswith(("mesh_head.", "ball_height_head."))}
    model = SoccerYolo(arch=arch, pretrained_yolo11x=None, enable_mesh=False, enable_ball_height=False, verbose=False)
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    c0, c1, c2, c_last, raw_local_dim = raw_local_spec(model.fpn_channels)
    if rank == 0:
        print(
            f"[extract] Loaded FROZEN SoccerYolo arch={arch} weights_key={weights_key} "
            f"(epoch={ck.get('epoch', '?')}, fpn={model.fpn_channels}, raw_local_dim={raw_local_dim}, "
            f"raw_scene_dim={c_last}) on world_size={world_size}",
            flush=True,
        )
    del ck, sd_raw, sd

    for sp in splits:
        folder = cache_root / sp
        index_manifest_p = folder / "index_manifest.json"
        if not index_manifest_p.is_file():
            raise FileNotFoundError(f"Missing prepared split index: {index_manifest_p}")
        contract = {
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": ckpt_sha,
            "weights_key": weights_key,
            "arch": arch,
            "fpn_channels": list(model.fpn_channels),
            "raw_local_dim": int(raw_local_dim),
            "raw_scene_dim": int(c_last),
            "input_hw": [int(input_hw[0]), int(input_hw[1])],
            "candidates": int(candidates),
            "candidate_score": float(candidate_score),
            "candidate_nms_iou": float(candidate_nms_iou),
            "index_sha256": _sha256_file(index_manifest_p),
            "precision": "FP32 frozen inference; FP16 stored visual features",
        }
        marker = folder / "feature_manifest.json"
        if marker.is_file():
            old = json.loads(marker.read_text(encoding="utf-8"))
            if old.get("contract") != contract:
                raise RuntimeError(f"Feature cache contract mismatch on {folder}")
            if old.get("complete"):
                if rank == 0:
                    print(f"[extract] Already complete: {sp}", flush=True)
                continue

        paths = json.loads((folder / "paths.json").read_text(encoding="utf-8"))
        n = len(paths)
        layout = _extract_layout(n, candidates, raw_local_dim, c_last)
        if rank == 0 and not marker.is_file():
            for key, (shape, dtype) in layout.items():
                arr = np.lib.format.open_memmap(folder / f"{key}.npy", mode="w+", dtype=dtype, shape=shape)
                arr[:] = 0
                arr.flush()
            _atomic_json(marker, {"contract": contract, "complete": False, "created": _now_iso()})
        if world_size > 1:
            dist.barrier()

        arrays = {key: np.load(folder / f"{key}.npy", mmap_mode="r+") for key in layout}
        available = np.array([p is not None for p in paths], dtype=bool)
        shard_start = rank * n // world_size
        shard_end = (rank + 1) * n // world_size
        indices = np.arange(shard_start, shard_end, dtype=np.int64)
        indices = indices[(~arrays["done"][indices]) & available[indices]]

        if len(indices) > 0:
            ds = _FrameExtractDataset(paths, indices, input_hw=input_hw)
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )
            t0 = time.monotonic()
            processed = 0
            with torch.inference_mode():
                for step, (ids, imgs_u8, aff, orig_hw, thumb, hist) in enumerate(loader):
                    imgs = imgs_u8.to(device, non_blocking=True).float().div_(255.0)
                    fpn_feats, det_out = model.forward_fpn_and_detect(imgs)
                    raw_pred = det_out[0] if isinstance(det_out, (tuple, list)) else det_out
                    enc = extract_ball_frame_features(
                        fpn_feats,
                        raw_pred,
                        input_hw=input_hw,
                        num_candidates=candidates,
                        candidate_score=candidate_score,
                        candidate_nms_iou=candidate_nms_iou,
                    )
                    rows = ids.numpy()
                    arrays["raw_local"][rows] = enc["raw_local"].cpu().numpy().astype(np.float16)
                    arrays["raw_scene"][rows] = enc["raw_scene"].cpu().numpy().astype(np.float16)
                    arrays["boxes"][rows] = enc["boxes"].cpu().numpy().astype(np.float32)
                    arrays["scores"][rows] = enc["scores"].cpu().numpy().astype(np.float32)
                    arrays["candidate_valid"][rows] = enc["candidate_valid"].cpu().numpy().astype(bool)
                    arrays["affine"][rows] = aff.numpy()
                    arrays["original_hw"][rows] = orig_hw.numpy()
                    arrays["thumb"][rows] = thumb.numpy()
                    arrays["hist"][rows] = hist.numpy()
                    arrays["done"][rows] = True
                    processed += len(rows)
                    if step == 0 or (step + 1) % 100 == 0 or processed == len(indices):
                        for k_arr in arrays:
                            arrays[k_arr].flush()
                        rate = processed / max(time.monotonic() - t0, 1e-3)
                        if rank == 0 or processed == len(indices):
                            print(
                                f"  [extract {sp} rank{rank}] {processed}/{len(indices)} "
                                f"({rate:.1f} img/s/gpu)",
                                flush=True,
                            )
            for k_arr in arrays:
                arrays[k_arr].flush()

        if world_size > 1:
            dist.barrier()
        if rank == 0:
            done_arr = np.load(folder / "done.npy", mmap_mode="r")
            complete = bool(np.all(done_arr[available]))
            _atomic_json(
                marker,
                {
                    "contract": contract,
                    "complete": complete,
                    "completed_frames": int(done_arr.sum()),
                    "updated": _now_iso(),
                },
            )
            print(
                f"[extract {sp}] complete={complete}, frames={int(done_arr.sum())}/{int(available.sum())}",
                flush=True,
            )
        if world_size > 1:
            dist.barrier()


# ---------------------------------------------------------------------------
# 3. ASSEMBLE: Build compact indexed 25-frame causal training/eval arrays
# ---------------------------------------------------------------------------
def _assemble_splits(
    cache_root: Path,
    splits: Sequence[str],
    *,
    fps: float = 25.0,
    match_center_px: float = 8.0,
    minimum_ray_vertical: float = 0.01,
    detection_score: float = 0.30,
    prior_init_m: float = 0.2,
) -> None:
    for sp in splits:
        folder = cache_root / sp
        dest = folder / "assembled"
        dest.mkdir(parents=True, exist_ok=True)

        fm = json.loads((folder / "feature_manifest.json").read_text(encoding="utf-8"))
        if not fm.get("complete"):
            raise RuntimeError(f"Incomplete feature cache: {folder}")

        contract = {
            "feature_manifest_sha256": _sha256_file(folder / "feature_manifest.json"),
            "fps": float(fps),
            "match_center_px": float(match_center_px),
            "minimum_ray_vertical": float(minimum_ray_vertical),
            "detection_score": float(detection_score),
            "prior_init_m": float(prior_init_m),
        }
        manifest_p = dest / "manifest.json"
        if manifest_p.is_file():
            old_c = json.loads(manifest_p.read_text(encoding="utf-8")).get("contract", {})
            # `detection_score` only affects log stats, not any assembled .npy tensor
            old_cmp = {k: v for k, v in old_c.items() if k != "detection_score"}
            new_cmp = {k: v for k, v in contract.items() if k != "detection_score"}
            if old_cmp == new_cmp:
                print(f"[assemble] Already assembled: {sp}", flush=True)
                continue

        fpn_channels = fm["contract"]["fpn_channels"]
        input_hw = fm["contract"]["input_hw"]
        c0, c1, _, _, _ = raw_local_spec(fpn_channels)

        with np.load(folder / "centers.npz") as f_ct:
            centers = {k: f_ct[k] for k in f_ct.files}
        with np.load(folder / "frames.npz") as f_fr:
            frames = {k: f_fr[k] for k in f_fr.files}
        trusted = np.load(folder / "trusted.npy").astype(bool)

        cache = {
            key: np.load(folder / f"{key}.npy", mmap_mode="r")
            for key in ("raw_local", "raw_scene", "boxes", "scores", "candidate_valid", "affine", "original_hw", "thumb", "hist", "done")
        }
        if not np.all(cache["done"][frames["image_valid"]]):
            raise RuntimeError(f"Missing cached feature rows in {folder}")

        realwh = cache["original_hw"][:, ::-1]
        declared = frames["camera_image_wh"]
        camera = frames["camera_valid"].copy()
        mismatch = camera & (declared > 0).all(-1) & np.any(realwh != declared, axis=-1)
        if mismatch.any():
            raise RuntimeError(f"Camera/image dimension mismatch on {sp}: {int(mismatch.sum())}")

        # Map detected box centers from centered-letterbox input coords back to original image pixels!
        s_arr = cache["affine"][:, 0:1]  # [N_fr, 1]
        tx_arr = cache["affine"][:, 1:2]
        ty_arr = cache["affine"][:, 2:3]
        safe_s = np.where(s_arr > 1e-6, s_arr, 1.0)
        bx_c = 0.5 * (cache["boxes"][..., 0] + cache["boxes"][..., 2])  # [N_fr, K]
        by_c = 0.5 * (cache["boxes"][..., 1] + cache["boxes"][..., 3])
        uv_orig = np.stack([(bx_c - tx_arr) / safe_s, (by_c - ty_arr) / safe_s], axis=-1).astype(np.float32)

        q_all, a_all, dz_all, gv_all = canonical_rays(
            uv_orig, frames["K"], frames["R"], frames["C"], camera, minimum_vertical=minimum_ray_vertical
        )
        prior_all = np.full(cache["scores"].shape, float(prior_init_m), dtype=np.float32)

        n = len(centers["windows"])
        outputs: Dict[str, np.ndarray] = {}
        t0 = time.monotonic()

        for start in range(0, n, 512):
            stop = min(n, start + 512)
            w = centers["windows"][start:stop]  # [B, T]
            valid = w >= 0
            safe = np.maximum(w, 0)
            delta = (frames["frame_id"][safe] - centers["frame_id"][start:stop, None]) / float(fps)
            delta = np.where(valid, delta, 0.0).astype(np.float32)
            if np.any(delta > 0):
                raise RuntimeError("Future frame detected in causal window!")
            if np.any(valid & (frames["sequence"][safe] != centers["sequence"][start:stop, None])):
                raise RuntimeError("Cross-sequence frame detected in causal window!")

            x = make_causal_ball_features(
                raw_local=cache["raw_local"][safe],
                boxes=cache["boxes"][safe],
                scores=cache["scores"][safe],
                candidate_valid=cache["candidate_valid"][safe],
                prior=prior_all[safe],
                q=q_all[safe],
                a=a_all[safe],
                dz=dz_all[safe],
                C=frames["C"][safe],
                camera_valid=gv_all[safe],
                frame_valid=valid,
                time_delta=delta,
                thumb=cache["thumb"][safe],
                hist=cache["hist"][safe],
                input_shape=input_hw,
                c0=c0,
                c1=c1,
                fps=fps,
            )
            current = w[:, -1]
            # Map normalized GT ball center into SoccerYolo's centered-letterbox input coords
            ow_c = centers["shape"][start:stop, 1].astype(np.float32)
            oh_c = centers["shape"][start:stop, 0].astype(np.float32)
            aff_c = cache["affine"][current]  # [B, 3]: s, tx, ty
            truth_x = centers["ball_box"][start:stop, 0].astype(np.float32) * ow_c * aff_c[:, 0] + aff_c[:, 1]
            truth_y = centers["ball_box"][start:stop, 1].astype(np.float32) * oh_c * aff_c[:, 0] + aff_c[:, 2]
            truth_center = np.stack([truth_x, truth_y], axis=-1)
            pred_center = 0.5 * (cache["boxes"][current, 0, :2] + cache["boxes"][current, 0, 2:])
            x["matched"] = np.linalg.norm(pred_center - truth_center, axis=-1) <= float(match_center_px)
            x["gt"] = centers["xyz"][start:stop].astype(np.float32)
            x["window_frames"] = safe.astype(np.int32)
            x["cur_frame_idx"] = current.astype(np.int32)

            for key, val in x.items():
                if key not in outputs:
                    outputs[key] = np.lib.format.open_memmap(
                        dest / f"{key}.npy", mode="w+", dtype=val.dtype, shape=(n, *val.shape[1:])
                    )
                outputs[key][start:stop] = val

            if start % 10240 == 0 or stop == n:
                print(
                    f"  [assemble {sp}] {stop}/{n} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        for arr in outputs.values():
            arr.flush()
        np.save(dest / "trusted.npy", trusted)
        for key in ("uid", "sequence", "frame_id", "original_index"):
            np.save(dest / f"{key}.npy", centers[key])

        report = {
            "contract": contract,
            "created": _now_iso(),
            "split": sp,
            "n": int(n),
            "trusted_count": int(trusted.sum()),
            "fpn_channels": fpn_channels,
            "input_hw": input_hw,
            "geometry_names": GEOMETRY_NAMES,
            "history_names": HISTORY_NAMES,
            "camera_valid_current": int(outputs["geometry_valid"].sum()),
            "matched_current": int(outputs["matched"].sum()),
            "eligible_train_count": int((outputs["matched"] & outputs["candidate_valid"] & outputs["geometry_valid"]).sum()),
            "eligible_trusted_count": int((outputs["matched"] & outputs["candidate_valid"] & outputs["geometry_valid"] & trusted).sum()),
            "detected_current": int((outputs["score"] >= float(detection_score)).sum()),
            "history_visual_mean": float(outputs["history_visual_count"].mean()) if n else 0.0,
            "history_geometry_mean": float(outputs["history_geometry_count"].mean()) if n else 0.0,
        }
        _atomic_json(manifest_p, report)
        print(f"[assemble {sp}] DONE: {json.dumps(report, ensure_ascii=False)}", flush=True)


# ---------------------------------------------------------------------------
# 4. CROPS + SCALE: Fast original-pixel dual-scale ball crops & analytic scale cues
# ---------------------------------------------------------------------------
class _CenterCropDataset(Dataset):
    def __init__(
        self,
        paths: Sequence[Optional[str]],
        frame_ids: np.ndarray,
        centres_xy: np.ndarray,
        cand_valid: np.ndarray,
        sizes: Sequence[int],
        output_size: int,
        rows: Optional[np.ndarray] = None,
    ):
        self.paths = paths
        self.frame_ids = frame_ids
        self.centres_xy = centres_xy
        self.cand_valid = cand_valid
        self.sizes = tuple(int(s) for s in sizes)
        self.output_size = int(output_size)
        self.rows = np.arange(len(frame_ids), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, j: int):
        cv2.setNumThreads(1)
        row = int(self.rows[j])
        fidx = int(self.frame_ids[row])
        p = self.paths[fidx]
        if p is None or not bool(self.cand_valid[row]):
            crops = np.full(
                (len(self.sizes), 3, self.output_size, self.output_size),
                114,
                dtype=np.uint8,
            )
            return row, torch.from_numpy(crops)
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(p)
        crops = make_ball_crops(
            bgr,
            self.centres_xy[row],
            sizes=self.sizes,
            output_size=self.output_size,
        )
        return row, torch.from_numpy(crops)


def _build_crop_and_scale_splits(
    cache_root: Path,
    splits: Sequence[str],
    *,
    crop_sizes: Sequence[int] = DEFAULT_CROP_SIZES,
    crop_output_size: int = DEFAULT_CROP_OUTPUT_SIZE,
    minimum_ray_vertical: float = 0.01,
    num_workers: int = 16,
) -> None:
    """Build original-pixel dual-scale ball crops (`crops.npy`) & 16-dim `scale_features.npy`.

    Uses ONLY predicted top-1 ball boxes from the frozen SoccerYolo cache (zero GT leakage)
    and never invalidates existing `raw_local.npy` / `assembled/` caches.
    """
    crop_sizes_list = [int(s) for s in crop_sizes]
    out_sz = int(crop_output_size)
    n_scales = len(crop_sizes_list)

    for sp in splits:
        folder = cache_root / sp
        dest = folder / "assembled"
        fm_p = folder / "feature_manifest.json"
        am_p = dest / "manifest.json"
        if not fm_p.is_file() or not am_p.is_file():
            raise RuntimeError(f"Missing extracted/assembled cache before crops stage: {folder}")

        contract = {
            "schema": 1,
            "feature_manifest_sha256": _sha256_file(fm_p),
            "crop_sizes": crop_sizes_list,
            "crop_output_size": out_sz,
            "scale_feature_dim": SCALE_FEATURE_DIM,
            "minimum_ray_vertical": float(minimum_ray_vertical),
            "centre_policy": "fixed cached top-1 predicted SoccerYolo ball box mapped via inverse letterbox affine; zero GT",
        }
        marker = dest / "crop_manifest.json"
        if marker.is_file():
            old = json.loads(marker.read_text(encoding="utf-8"))
            if old.get("complete") and old.get("contract") == contract:
                print(f"[crops {sp}] Already complete (n={old.get('n')})", flush=True)
                continue

        with np.load(folder / "centers.npz") as f_ct:
            frame_ids = f_ct["windows"][:, -1].astype(np.int64)
            uids = f_ct["uid"]
        with np.load(folder / "frames.npz") as f_fr:
            K_all = f_fr["K"]
            R_all = f_fr["R"]
            C_all = f_fr["C"]
            cam_valid_all = f_fr["camera_valid"].astype(bool)
            cam_wh_all = f_fr["camera_image_wh"]

        asm_uids = np.load(dest / "uid.npy")
        if not np.array_equal(uids, asm_uids):
            raise RuntimeError(f"UID mismatch between centers.npz and assembled/uid.npy on {sp}")

        paths = json.loads((folder / "paths.json").read_text(encoding="utf-8"))
        boxes_mm = np.load(folder / "boxes.npy", mmap_mode="r")
        scores_mm = np.load(folder / "scores.npy", mmap_mode="r")
        cand_mm = np.load(folder / "candidate_valid.npy", mmap_mode="r")
        aff_mm = np.load(folder / "affine.npy", mmap_mode="r")
        orig_hw_mm = np.load(folder / "original_hw.npy", mmap_mode="r")
        q_asm = np.load(dest / "q.npy", mmap_mode="r")
        gv_asm = np.load(dest / "geometry_valid.npy", mmap_mode="r")

        n = len(frame_ids)
        # Map top-1 predicted boxes from centered-letterbox input coords back to original pixels
        b_in = boxes_mm[frame_ids, 0].astype(np.float64)  # [N, 4]
        aff = aff_mm[frame_ids].astype(np.float64)  # [N, 3]: s, tx, ty
        safe_s = np.where(aff[:, 0:1] > 1e-6, aff[:, 0:1], 1.0)
        b_orig = np.stack(
            [
                (b_in[:, 0] - aff[:, 1]) / safe_s[:, 0],
                (b_in[:, 1] - aff[:, 2]) / safe_s[:, 0],
                (b_in[:, 2] - aff[:, 1]) / safe_s[:, 0],
                (b_in[:, 3] - aff[:, 2]) / safe_s[:, 0],
            ],
            axis=-1,
        )  # [N, 4]
        centres_xy = 0.5 * (b_orig[:, :2] + b_orig[:, 2:])  # [N, 2]
        scores = scores_mm[frame_ids, 0].astype(np.float64)
        cand_valid = cand_mm[frame_ids, 0].astype(bool)
        orig_wh = orig_hw_mm[frame_ids, ::-1].astype(np.float64)

        # 1. Build 16-dim analytic scale_features.npy (instant, ~0.2s)
        cam_valid = cam_valid_all[frame_ids]
        decl_wh = cam_wh_all[frame_ids]
        cam_ok = cam_valid & ~((decl_wh > 0).all(-1) & np.any(orig_wh != decl_wh, axis=-1))
        sf = compute_scale_features(
            boxes_xyxy=b_orig,
            image_wh=orig_wh,
            scores=scores,
            camera_valid=cam_ok,
            K=K_all[frame_ids],
            R=R_all[frame_ids],
            C=C_all[frame_ids],
            q=np.asarray(q_asm),
            candidate_valid=cand_valid,
            geometry_valid=np.asarray(gv_asm),
            minimum_ray_vertical=minimum_ray_vertical,
        )
        np.save(dest / "scale_features.npy", sf.astype(np.float32))

        # 2. Extract original-pixel dual-scale crops in parallel on CPU
        t0 = time.monotonic()
        crops_mm = np.lib.format.open_memmap(
            dest / "crops.npy",
            mode="w+",
            dtype="uint8",
            shape=(n, n_scales, 3, out_sz, out_sz),
        )
        ds = _CenterCropDataset(
            paths=paths,
            frame_ids=frame_ids,
            centres_xy=centres_xy,
            cand_valid=cand_valid,
            sizes=crop_sizes_list,
            output_size=out_sz,
        )
        workers = min(int(num_workers), max(1, (os.cpu_count() or 4) // 2))
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=workers)
        done_cnt = 0
        for step, (rows_t, crops_t) in enumerate(loader):
            rows_np = rows_t.numpy()
            crops_mm[rows_np] = crops_t.numpy()
            done_cnt += len(rows_np)
            if step == 0 or (step + 1) % 50 == 0 or done_cnt == n:
                rate = done_cnt / max(time.monotonic() - t0, 1e-3)
                print(f"  [crops {sp}] {done_cnt}/{n} ({rate:.0f} centers/s)", flush=True)
        crops_mm.flush()

        report = {
            "contract": contract,
            "complete": True,
            "created": _now_iso(),
            "split": sp,
            "n": int(n),
            "crops_shape": [int(n), n_scales, 3, out_sz, out_sz],
            "scale_feature_names": list(SCALE_FEATURE_NAMES),
            "scale_valid_count": int((sf[:, 15] > 0.5).sum()),
            "camera_valid_count": int((sf[:, 14] > 0.5).sum()),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        _atomic_json(marker, report)
        print(
            f"[crops {sp}] DONE in {report['elapsed_seconds']:.1f}s "
            f"(crops={report['crops_shape']}, scale_valid={report['scale_valid_count']}/{n})",
            flush=True,
        )


def _extract_crop_fpn_splits(
    cache_root: Path,
    splits: Sequence[str],
    checkpoint_path: Path,
    *,
    arch: str = "p2",
    weights_key: str = "ema",
    crop_sizes: Sequence[int] = DEFAULT_CROP_SIZES,
    crop_input_size: int = DEFAULT_CROP_FPN_INPUT_SIZE,
    minimum_ray_vertical: float = 0.01,
    batch_size: int = 64,
    num_workers: int = 8,
    device_arg: str = "cuda:0",
    rank: int = 0,
    world_size: int = 1,
    local_rank: int = 0,
) -> None:
    """Multi-GPU frozen SoccerYolo FPN descriptor extraction on dual-scale 256x256 ball crops.

    Saves `assembled/crop_fpn.npy` (`[N, S, D]` FP16), `assembled/scale_features.npy` (`[N, 16]` FP32),
    and `assembled/crop_fpn_manifest.json`. Zero GT boxes touched; reuses the exact frozen SoccerYolo
    checkpoint without touching existing `raw_local.npy` / `assembled/` caches.
    """
    device = torch.device(f"cuda:{local_rank}") if world_size > 1 else torch.device(device_arg)
    ckpt_sha = _sha256_file(checkpoint_path)
    crop_sizes_list = [int(s) for s in crop_sizes]
    in_sz = int(crop_input_size)
    n_scales = len(crop_sizes_list)

    # Quick skip check before loading checkpoint
    need_any = False
    for sp in splits:
        folder = cache_root / sp
        dest = folder / "assembled"
        marker = dest / "crop_fpn_manifest.json"
        if not marker.is_file() or not (dest / "scale_features.npy").is_file():
            need_any = True
            break
        old = json.loads(marker.read_text(encoding="utf-8"))
        if (
            not old.get("complete")
            or old.get("contract", {}).get("checkpoint_sha256") != ckpt_sha
            or old.get("contract", {}).get("crop_sizes") != crop_sizes_list
            or old.get("contract", {}).get("crop_input_size") != in_sz
        ):
            need_any = True
            break
    if not need_any:
        if rank == 0:
            print(f"[crop_fpn] All splits {list(splits)} already complete.", flush=True)
        return

    ck = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    sd_raw = ck.get(weights_key) or ck.get("ema") or ck.get("model") or ck
    sd = {k: v for k, v in sd_raw.items() if not k.startswith(("mesh_head.", "ball_height_head."))}
    model = SoccerYolo(arch=arch, pretrained_yolo11x=None, enable_mesh=False, enable_ball_height=False, verbose=False)
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    _, _, _, _, raw_crop_dim = crop_fpn_spec(model.fpn_channels)
    if rank == 0:
        print(
            f"[crop_fpn] Loaded FROZEN SoccerYolo arch={arch} (fpn={model.fpn_channels}, "
            f"crop_sizes={crop_sizes_list} -> {in_sz}x{in_sz}, raw_crop_dim={raw_crop_dim}) "
            f"on world_size={world_size}",
            flush=True,
        )
    del ck, sd_raw, sd

    for sp in splits:
        folder = cache_root / sp
        dest = folder / "assembled"
        fm_p = folder / "feature_manifest.json"
        am_p = dest / "manifest.json"
        if not fm_p.is_file() or not am_p.is_file():
            raise RuntimeError(f"Missing extracted/assembled cache before crop_fpn stage: {folder}")

        contract = {
            "schema": 1,
            "checkpoint_sha256": ckpt_sha,
            "weights_key": weights_key,
            "arch": arch,
            "fpn_channels": list(model.fpn_channels),
            "feature_manifest_sha256": _sha256_file(fm_p),
            "crop_sizes": crop_sizes_list,
            "crop_input_size": in_sz,
            "raw_crop_dim": int(raw_crop_dim),
            "scale_feature_dim": SCALE_FEATURE_DIM,
            "minimum_ray_vertical": float(minimum_ray_vertical),
            "precision": "FP32 frozen SoccerYolo FPN + pooling; FP16 stored descriptors",
        }
        marker = dest / "crop_fpn_manifest.json"
        if marker.is_file() and (dest / "scale_features.npy").is_file():
            old = json.loads(marker.read_text(encoding="utf-8"))
            if old.get("complete") and old.get("contract") == contract:
                if rank == 0:
                    print(f"[crop_fpn {sp}] Already complete (n={old.get('n')})", flush=True)
                continue

        with np.load(folder / "centers.npz") as f_ct:
            frame_ids = f_ct["windows"][:, -1].astype(np.int64)
            uids = f_ct["uid"]
        with np.load(folder / "frames.npz") as f_fr:
            K_all = f_fr["K"]
            R_all = f_fr["R"]
            C_all = f_fr["C"]
            cam_valid_all = f_fr["camera_valid"].astype(bool)
            cam_wh_all = f_fr["camera_image_wh"]

        paths = json.loads((folder / "paths.json").read_text(encoding="utf-8"))
        boxes_mm = np.load(folder / "boxes.npy", mmap_mode="r")
        scores_mm = np.load(folder / "scores.npy", mmap_mode="r")
        cand_mm = np.load(folder / "candidate_valid.npy", mmap_mode="r")
        aff_mm = np.load(folder / "affine.npy", mmap_mode="r")
        orig_hw_mm = np.load(folder / "original_hw.npy", mmap_mode="r")
        q_asm = np.load(dest / "q.npy", mmap_mode="r")
        gv_asm = np.load(dest / "geometry_valid.npy", mmap_mode="r")

        n = len(frame_ids)
        b_in = boxes_mm[frame_ids, 0].astype(np.float64)
        aff = aff_mm[frame_ids].astype(np.float64)
        safe_s = np.where(aff[:, 0:1] > 1e-6, aff[:, 0:1], 1.0)
        b_orig = np.stack(
            [
                (b_in[:, 0] - aff[:, 1]) / safe_s[:, 0],
                (b_in[:, 1] - aff[:, 2]) / safe_s[:, 0],
                (b_in[:, 2] - aff[:, 1]) / safe_s[:, 0],
                (b_in[:, 3] - aff[:, 2]) / safe_s[:, 0],
            ],
            axis=-1,
        )
        centres_xy = 0.5 * (b_orig[:, :2] + b_orig[:, 2:])
        scores = scores_mm[frame_ids, 0].astype(np.float64)
        cand_valid = cand_mm[frame_ids, 0].astype(bool)
        orig_wh = orig_hw_mm[frame_ids, ::-1].astype(np.float64)

        if rank == 0:
            # Ensure scale_features.npy is present & fresh
            cam_valid = cam_valid_all[frame_ids]
            decl_wh = cam_wh_all[frame_ids]
            cam_ok = cam_valid & ~((decl_wh > 0).all(-1) & np.any(orig_wh != decl_wh, axis=-1))
            sf = compute_scale_features(
                boxes_xyxy=b_orig,
                image_wh=orig_wh,
                scores=scores,
                camera_valid=cam_ok,
                K=K_all[frame_ids],
                R=R_all[frame_ids],
                C=C_all[frame_ids],
                q=np.asarray(q_asm),
                candidate_valid=cand_valid,
                geometry_valid=np.asarray(gv_asm),
                minimum_ray_vertical=minimum_ray_vertical,
            )
            np.save(dest / "scale_features.npy", sf.astype(np.float32))
            fpn_arr = np.lib.format.open_memmap(
                dest / "crop_fpn.npy", mode="w+", dtype="float16", shape=(n, n_scales, raw_crop_dim)
            )
            fpn_arr[:] = 0
            fpn_arr.flush()
            done_arr = np.lib.format.open_memmap(
                dest / "crop_fpn_done.npy", mode="w+", dtype="bool", shape=(n,)
            )
            done_arr[:] = False
            done_arr.flush()
            _atomic_json(marker, {"contract": contract, "complete": False, "created": _now_iso(), "n": int(n)})
        if world_size > 1:
            dist.barrier()

        fpn_mm = np.load(dest / "crop_fpn.npy", mmap_mode="r+")
        done_mm = np.load(dest / "crop_fpn_done.npy", mmap_mode="r+")
        shard_start = rank * n // world_size
        shard_end = (rank + 1) * n // world_size
        rows = np.arange(shard_start, shard_end, dtype=np.int64)
        rows = rows[~done_mm[rows]]

        t0 = time.monotonic()
        if len(rows) > 0:
            ds = _CenterCropDataset(
                paths=paths,
                frame_ids=frame_ids,
                centres_xy=centres_xy,
                cand_valid=cand_valid,
                sizes=crop_sizes_list,
                output_size=in_sz,
                rows=rows,
            )
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
            processed = 0
            with torch.inference_mode():
                for step, (rows_t, crops_u8) in enumerate(loader):
                    b_cur = crops_u8.shape[0]
                    imgs = crops_u8.reshape(b_cur * n_scales, 3, in_sz, in_sz).to(device, non_blocking=True).float().div_(255.0)
                    fpn_feats, _ = model.forward_fpn_and_detect(imgs)
                    desc = extract_ball_crop_features(fpn_feats, num_scales=n_scales)  # [B, S, D]
                    r_np = rows_t.numpy()
                    fpn_mm[r_np] = desc.cpu().numpy().astype(np.float16)
                    done_mm[r_np] = True
                    processed += b_cur
                    if step == 0 or (step + 1) % 50 == 0 or processed == len(rows):
                        fpn_mm.flush()
                        done_mm.flush()
                        if rank == 0 or processed == len(rows):
                            rate = processed / max(time.monotonic() - t0, 1e-3)
                            print(
                                f"  [crop_fpn {sp} rank{rank}] {processed}/{len(rows)} ({rate:.1f} centers/s/gpu)",
                                flush=True,
                            )
            fpn_mm.flush()
            done_mm.flush()

        if world_size > 1:
            dist.barrier()
        if rank == 0:
            done_check = np.load(dest / "crop_fpn_done.npy", mmap_mode="r")
            complete = bool(np.all(done_check))
            report = {
                "contract": contract,
                "complete": complete,
                "created": _now_iso(),
                "split": sp,
                "n": int(n),
                "completed": int(done_check.sum()),
                "shape": [int(n), n_scales, int(raw_crop_dim)],
                "elapsed_seconds": round(time.monotonic() - t0, 2),
            }
            _atomic_json(marker, report)
            print(
                f"[crop_fpn {sp}] complete={complete}, {int(done_check.sum())}/{n} "
                f"in {report['elapsed_seconds']:.1f}s (shape={report['shape']})",
                flush=True,
            )
        if world_size > 1:
            dist.barrier()


def main() -> None:
    cfg = default_ball_height_config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["self", "issia_soccer"], required=True)
    p.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["val", "train", "test"])
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_LAST_CKPT)
    p.add_argument("--arch", choices=["p2", "p3"], default="p2")
    p.add_argument("--weights-key", choices=["ema", "model"], default="ema")
    p.add_argument("--cache-root", type=Path, default=None)
    p.add_argument("--self-seg-root", type=Path, default=DEFAULT_SELF_SEG_ROOT)
    p.add_argument("--ref-yoloh-root", type=Path, default=DEFAULT_REF_YOLOH_ROOT,
                   help="Parent directory of v2/cache and v3/quality for self (default: %(default)s)")
    p.add_argument("--issia-root", type=Path, default=DEFAULT_ISSIA_ROOT)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--crop-workers", type=int, default=24)
    p.add_argument("--crop-batch-size", type=int, default=64)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--stage", choices=["all", "prepare", "extract", "assemble", "crops", "crop_fpn"], default="all")
    args = p.parse_args()

    cache_root = args.cache_root if args.cache_root is not None else (DEFAULT_CACHE_ROOT / args.dataset)
    cache_root.mkdir(parents=True, exist_ok=True)

    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))

    try:
        if args.stage in ("all", "prepare"):
            if rank == 0:
                if args.dataset == "self":
                    _prepare_self(cache_root, args.splits, args.self_seg_root, args.ref_yoloh_root)
                else:
                    _prepare_issia(cache_root, args.splits, args.issia_root, window_frames=int(cfg["window_frames"]))
            if is_ddp:
                dist.barrier()

        if args.stage in ("all", "extract"):
            _extract_splits(
                cache_root,
                args.splits,
                args.checkpoint,
                arch=args.arch,
                weights_key=args.weights_key,
                input_hw=tuple(cfg["input_shape"]),
                candidates=int(cfg["candidates"]),
                candidate_score=float(cfg["candidate_score"]),
                candidate_nms_iou=float(cfg["candidate_nms_iou"]),
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device_arg=args.device,
                rank=rank,
                world_size=world_size,
                local_rank=local_rank,
            )

        if args.stage in ("all", "assemble"):
            if rank == 0:
                _assemble_splits(
                    cache_root,
                    args.splits,
                    fps=float(cfg["fps"]),
                    match_center_px=float(cfg["match_center_px"]),
                    minimum_ray_vertical=float(cfg["minimum_ray_vertical"]),
                    detection_score=float(cfg["detection_score"]),
                    prior_init_m=float(cfg["prior_init_m"]),
                )
            if is_ddp:
                dist.barrier()

        if args.stage == "crops":
            if rank == 0:
                _build_crop_and_scale_splits(
                    cache_root,
                    args.splits,
                    crop_sizes=cfg.get("crop_sizes", DEFAULT_CROP_SIZES),
                    crop_output_size=DEFAULT_CROP_OUTPUT_SIZE,
                    minimum_ray_vertical=float(cfg["minimum_ray_vertical"]),
                    num_workers=int(args.crop_workers),
                )
            if is_ddp:
                dist.barrier()

        if args.stage in ("all", "crop_fpn"):
            _extract_crop_fpn_splits(
                cache_root,
                args.splits,
                args.checkpoint,
                arch=args.arch,
                weights_key=args.weights_key,
                crop_sizes=cfg.get("crop_sizes", DEFAULT_CROP_SIZES),
                crop_input_size=int(cfg.get("crop_output_size", DEFAULT_CROP_FPN_INPUT_SIZE)),
                minimum_ray_vertical=float(cfg["minimum_ray_vertical"]),
                batch_size=int(args.crop_batch_size),
                num_workers=int(args.num_workers),
                device_arg=args.device,
                rank=rank,
                world_size=world_size,
                local_rank=local_rank,
            )
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
