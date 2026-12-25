#!/usr/bin/env python3
"""Stage 0 (Upfront Deterministic Engine, 0 LLM tokens):
  1. Optional unified monocular inference (`soccer_yolo` + live `PnLCalib`) when per-frame JSONs are absent.
  2. Method 1: Pitch white-line edge refinement (`camera_refined`).
  3. Method 2: Subpixel ball center refinement (`ball.uv_subpixel`).
  4. Build four compact sheets and one numeric brief per window.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from soccer_recon.reconstruction.ball3d_physics_wrapper import (
    detect_passive_segments,
    parse_frame_ball_2d,
    parse_frame_ball_height,
    smooth_cameras_shot_aware,
)
from soccer_recon.reconstruction.player_pose_engine import (
    audit_scene_tracks,
    build_player_pose_sheet,
    track_scene_actors,
)
from soccer_recon.calibration.camera_ball_refiner import load_frame_records, refine_sequence_dir
from soccer_recon.reconstruction.trajectory_review import sustained_heights


def _extract_frame_id(path: Path, fallback_idx: int) -> int:
    m = re.findall(r"\d+", path.stem)
    return int(m[-1]) if m else fallback_idx


def _run_unified_inference_if_needed(
    *,
    work_raw_dir: Path,
    images_dir: Optional[Path],
    video_path: Optional[Path],
    frame_start: Optional[int],
    frame_end: Optional[int],
    fps: float,
    device: str = "cuda:0",
    issia_ball_height_dir: Optional[Path] = None,
) -> None:
    """Populate `work_raw_dir` with `<fid:011d>.jpg` + `<fid:011d>.json` via UnifiedSoccerEngine + PnLCalib."""
    import torch
    import torch.nn as nn
    from soccer_recon.perception.ball_height_head import BallHeightHead
    from soccer_recon.perception.infer_unified import (
        DEFAULT_UNIFIED_CKPT,
        UnifiedSoccerEngine,
        _normalize_camera_block,
        build_slim_frame_record,
    )
    from soccer_recon.calibration.pnlcalib_wrapper import PnLCalibEstimator

    work_raw_dir.mkdir(parents=True, exist_ok=True)
    # Gather frames (including up to 24 warm-up frames for causal BallHeightHead!)
    bgr_frames: List[np.ndarray] = []
    frame_ids: List[int] = []
    src_paths: List[Optional[Path]] = []

    if images_dir is not None:
        all_imgs = sorted(
            p for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        indexed = [(_extract_frame_id(p, i), p) for i, p in enumerate(all_imgs)]
        indexed.sort(key=lambda x: x[0])
        f_lo = indexed[0][0] if frame_start is None else int(frame_start)
        f_hi = indexed[-1][0] if frame_end is None else int(frame_end)
        warm_lo = f_lo - 24
        for fid, p in indexed:
            if warm_lo <= fid <= f_hi:
                im = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if im is not None:
                    bgr_frames.append(im)
                    frame_ids.append(fid)
                    src_paths.append(p)
        target_lo, target_hi = f_lo, f_hi
    elif video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        f_lo = 0 if frame_start is None else max(0, int(frame_start))
        f_hi = (tot - 1) if frame_end is None else min(tot - 1, int(frame_end))
        warm_lo = max(0, f_lo - 24)
        cap.set(cv2.CAP_PROP_POS_FRAMES, warm_lo)
        for fid in range(warm_lo, f_hi + 1):
            ok, im = cap.read()
            if not ok:
                break
            bgr_frames.append(im)
            frame_ids.append(fid)
            src_paths.append(None)
        cap.release()
        target_lo, target_hi = f_lo, f_hi
    else:
        raise ValueError("Provide --raw-dir, --images-dir, or --video")

    if not bgr_frames:
        raise RuntimeError("No frames loaded for inference")

    print(f"[stage_preprocess] Running PnLCalib + UnifiedSoccerEngine on {len(bgr_frames)} frames (target [{target_lo}..{target_hi}])...", flush=True)
    pnl_est = PnLCalibEstimator(device=device, qc_mode="relaxed")
    cam_recs = [pnl_est.estimate_bgr(bgr)[0] for bgr in bgr_frames]

    engine = UnifiedSoccerEngine(
        checkpoint_path=DEFAULT_UNIFIED_CKPT,
        device=device,
        use_ensemble=(issia_ball_height_dir is None),
        enable_mesh=True,
    )
    if issia_ball_height_dir is not None and (issia_ball_height_dir / "ensemble_selection.json").is_file():
        ens_meta = json.loads((issia_ball_height_dir / "ensemble_selection.json").read_text(encoding="utf-8"))
        heads = nn.ModuleList()
        weights, seeds = [], []
        for comp in ens_meta["components"]:
            cp = Path(comp["checkpoint"])
            if not cp.exists():
                cp = issia_ball_height_dir / f"seed{comp['seed']}/best.pt"
            ck = torch.load(str(cp), map_location="cpu", weights_only=False)
            h = BallHeightHead(fpn_channels=engine.model.fpn_channels, config=ck["config"])
            h.load_state_dict(ck["model"], strict=True)
            h = h.to(engine.device).eval()
            for p in h.parameters():
                p.requires_grad_(False)
            heads.append(h)
            weights.append(float(comp["weight"]))
            seeds.append(int(comp["seed"]))
        w_sum = sum(weights)
        engine.height_heads = heads
        engine.height_weights = [w / w_sum for w in weights]
        engine.height_seeds = seeds

    N = len(bgr_frames)
    raw_local_l, raw_scene_l, boxes_l, scores_l, cvalid_l = [], [], [], [], []
    aff_l, hw_l, th_l, hi_l, cfpn_l, cpix_l, objs_all = [], [], [], [], [], [], []
    cam_blocks = []
    cam_valid_arr = np.zeros((N,), dtype=bool)
    K_arr = np.repeat(np.eye(3, dtype=np.float32)[None], N, axis=0)
    R_arr = np.repeat(np.eye(3, dtype=np.float32)[None], N, axis=0)
    C_arr = np.zeros((N, 3), dtype=np.float32)

    for start in range(0, N, 8):
        stop = min(N, start + 8)
        imgs_b, aff_b, hw_b, th_b, hi_b = [], [], [], [], []
        for i in range(start, stop):
            oh, ow = bgr_frames[i].shape[:2]
            cblk, cv_i, K_i, R_i, C_i = _normalize_camera_block(cam_recs[i], ow, oh)
            cam_blocks.append(cblk)
            cam_valid_arr[i] = cv_i
            K_arr[i], R_arr[i], C_arr[i] = K_i, R_i, C_i
            u8, af, hw, th, hi = engine.preprocess_bgr(bgr_frames[i])
            imgs_b.append(torch.from_numpy(u8))
            aff_b.append(af); hw_b.append(hw); th_b.append(th); hi_b.append(hi)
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
            return_vis_joints=False,
        )
        raw_local_l.append(out_b["raw_local"]); raw_scene_l.append(out_b["raw_scene"])
        boxes_l.append(out_b["ball_boxes_in"]); scores_l.append(out_b["ball_scores"]); cvalid_l.append(out_b["ball_cand_valid"])
        if out_b["crop_fpn"] is not None:
            cfpn_l.append(out_b["crop_fpn"])
        if out_b["crops_pix"] is not None:
            cpix_l.append(out_b["crops_pix"])
        aff_l.append(aff_np); hw_l.append(hw_np)
        th_l.append(np.stack(th_b, axis=0)); hi_l.append(np.stack(hi_b, axis=0))
        objs_all.extend(out_b["objects"])

    bh_all = engine.predict_sequence_ball_heights(
        frame_ids=np.asarray(frame_ids, dtype=np.int64),
        raw_local=np.concatenate(raw_local_l, axis=0),
        raw_scene=np.concatenate(raw_scene_l, axis=0),
        ball_boxes_in=np.concatenate(boxes_l, axis=0),
        ball_scores=np.concatenate(scores_l, axis=0),
        ball_cand_valid=np.concatenate(cvalid_l, axis=0),
        affine=np.concatenate(aff_l, axis=0),
        orig_hw=np.concatenate(hw_l, axis=0),
        thumb=np.concatenate(th_l, axis=0),
        hist=np.concatenate(hi_l, axis=0),
        cam_valid=cam_valid_arr,
        K_arr=K_arr, R_arr=R_arr, C_arr=C_arr,
        crop_fpn=np.concatenate(cfpn_l, axis=0) if cfpn_l else None,
        crops_pix=np.concatenate(cpix_l, axis=0) if cpix_l else None,
    )

    for i, fid in enumerate(frame_ids):
        if fid < target_lo or fid > target_hi:
            continue
        oh_i, ow_i = bgr_frames[i].shape[:2]
        img_name = f"{fid:011d}.jpg"
        dst_jpg = work_raw_dir / img_name
        if dst_jpg.is_symlink() or dst_jpg.exists():
            dst_jpg.unlink()
        if src_paths[i] is not None:
            os.symlink(src_paths[i].resolve(), dst_jpg)
        else:
            cv2.imwrite(str(dst_jpg), bgr_frames[i], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        rec = build_slim_frame_record(
            image_name=img_name,
            image_wh=(ow_i, oh_i),
            cam_block=cam_blocks[i],
            ball_rec=bh_all[i],
            objects=objs_all[i],
            frame_id=fid,
        )
        (work_raw_dir / f"{fid:011d}.json").write_text(
            json.dumps(rec, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )


def _copy_or_link_existing_raw(
    src_raw_dir: Path,
    work_raw_dir: Path,
    frame_start: Optional[int],
    frame_end: Optional[int],
) -> None:
    """Link images and copy JSONs from an existing `raw_dir` into `work_raw_dir` without mutating source data."""
    work_raw_dir.mkdir(parents=True, exist_ok=True)
    if src_raw_dir.resolve() != work_raw_dir.resolve():
        for old in list(work_raw_dir.glob("*.json")) + list(work_raw_dir.glob("*.jpg")) + list(work_raw_dir.glob("*.png")):
            old.unlink()
    json_files = sorted(src_raw_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No .json files found in {src_raw_dir}")
    indexed = [(_extract_frame_id(p, i), p) for i, p in enumerate(json_files)]
    indexed.sort(key=lambda x: x[0])
    f_lo = indexed[0][0] if frame_start is None else int(frame_start)
    f_hi = indexed[-1][0] if frame_end is None else int(frame_end)
    count = 0
    for fid, jp in indexed:
        if not (f_lo <= fid <= f_hi):
            continue
        rec = json.loads(jp.read_text(encoding="utf-8"))
        img_name = rec.get("image") or f"{jp.stem}.jpg"
        src_img = src_raw_dir / img_name
        if not src_img.exists():
            src_img = jp.with_suffix(".jpg")
        dst_img = work_raw_dir / img_name
        if dst_img.resolve() != src_img.resolve():
            if dst_img.is_symlink() or dst_img.exists():
                dst_img.unlink()
            os.symlink(src_img.resolve(), dst_img)
        dst_json = work_raw_dir / jp.name
        if dst_json.resolve() != jp.resolve():
            dst_json.write_text(jp.read_text(encoding="utf-8"), encoding="utf-8")
        count += 1
    if count == 0:
        raise RuntimeError(f"No frames in [{f_lo}..{f_hi}] under {src_raw_dir}")


def _nearest_player_dist_px(rec: Dict[str, Any], u: float, v: float) -> float:
    best = 999.0
    for o in rec.get("objects") or []:
        if str(o.get("cls", "")).lower() == "ball" or not o.get("bbox_xyxy"):
            continue
        x1, y1, x2, y2 = [float(x) for x in o["bbox_xyxy"]]
        dx = max(0.0, max(x1 - u, u - x2))
        dy = max(0.0, max(y1 - v, v - y2))
        best = min(best, math.hypot(dx, dy))
    return round(best, 1)


def _detect_candidate_events(
    recs: List[Dict[str, Any]],
    fps: float,
) -> Dict[str, Any]:
    """Deterministically propose candidate bounce frames, kick frames, and missed-ball ranges to guide VLM zoom crops."""
    N = len(recs)
    fids = [int(r["frame_id"]) for r in recs]
    uvs = np.full((N, 2), np.nan, dtype=np.float64)
    hs = np.full(N, np.nan, dtype=np.float64)
    near_p = np.full(N, 999.0, dtype=np.float64)
    for i, r in enumerate(recs):
        b2 = parse_frame_ball_2d(r)
        if b2 is not None:
            uvs[i, 0], uvs[i, 1] = b2[0], b2[1]
            near_p[i] = _nearest_player_dist_px(r, b2[0], b2[1])
        height = parse_frame_ball_height(r)
        if height is not None:
            hs[i] = height

    # Candidate bounces: local maxima of image `v(t)` where ball moves downward before (`dv_pre > 0.3`)
    # and upward after (`dv_post < -0.15`), away from player contact!
    cand_bounces: List[int] = []
    cand_kicks: List[int] = []
    for i in range(2, N - 2):
        if np.isnan(uvs[i, 1]):
            continue
        # Find nearest valid neighbors within +/-3 frames
        l_idx = next((j for j in range(i - 1, max(-1, i - 4), -1) if not np.isnan(uvs[j, 1])), None)
        r_idx = next((j for j in range(i + 1, min(N, i + 4)) if not np.isnan(uvs[j, 1])), None)
        if l_idx is None or r_idx is None:
            continue
        vl = (uvs[i] - uvs[l_idx]) / (i - l_idx)
        vr = (uvs[r_idx] - uvs[i]) / (r_idx - i)
        # Local maximum of v (ball bottoming out on grass -> bouncing up!)
        is_primary_bounce = vl[1] > 0.45 and vr[1] < -0.25 and near_p[i] > 28.0
        # Open-turf trailing micro-bounce following an earlier bounce within 0.65s
        is_micro_bounce = (
            bool(cand_bounces)
            and (fids[i] - cand_bounces[-1]) <= int(round(0.65 * fps))
            and vl[1] > 0.20
            and vr[1] < -0.12
            and near_p[i] > 36.0
        )
        if (is_primary_bounce or is_micro_bounce) and uvs[i, 1] >= uvs[l_idx, 1] and uvs[i, 1] >= uvs[r_idx, 1]:
            min_gap = max(3, int(round(0.12 * fps))) if is_micro_bounce else max(3, int(round(0.16 * fps)))
            if not cand_bounces or (fids[i] - cand_bounces[-1]) >= min_gap:
                cand_bounces.append(fids[i])
        # Velocity kink near a player -> candidate kick/touch
        dv = float(np.linalg.norm(vr - vl))
        if near_p[i] < 40.0 and (dv > 4.5 or (i < 6 and near_p[i] < 25.0)):
            if not cand_kicks or (fids[i] - cand_kicks[-1]) >= max(3, int(round(0.16 * fps))):
                cand_kicks.append(fids[i])

    # Missed ball ranges
    missed_ranges: List[List[int]] = []
    ms = None
    for i in range(N):
        if np.isnan(uvs[i, 0]):
            if ms is None:
                ms = fids[i]
        else:
            if ms is not None:
                missed_ranges.append([ms, fids[i - 1]])
                ms = None
    if ms is not None:
        missed_ranges.append([ms, fids[-1]])

    # Also run auto passive segment detector for reference
    sm_cams = smooth_cameras_shot_aware(recs)
    auto_cands = detect_passive_segments(recs, sm_cams, fps=fps)
    auto_props = [
        {
            "frames": [fids[c.start_idx], fids[c.end_idx]],
            "dur_s": round(c.duration_s, 2),
            "disp_m": round(c.disp_m, 1),
            "accepted": bool(c.accepted),
            "skip_reason": c.skip_reason,
        }
        for c in auto_cands
    ]
    return {
        "candidate_bounces": cand_bounces,
        "candidate_kicks": cand_kicks,
        "missed_ranges": missed_ranges,
        "auto_passive_proposals": auto_props,
        "uvs": uvs,
        "hs": hs,
        "near_p": near_p,
    }


def _select_balanced_zoom_frames(
    fids: List[int],
    ev: Dict[str, Any],
    max_tiles: int = 9,
) -> List[Tuple[int, str]]:
    """Select up to `max_tiles` (9) event zoom frames with balanced quotas across kicks, bounces & misses.

    Prevents a long missed-ball span from hogging all 9 tiles and starving kicks/bounces on 4-6s windows.
    """
    N = len(fids)
    kick_cands: List[Tuple[int, str]] = [(kf, "kick?") for kf in ev["candidate_kicks"]]
    bounce_cands: List[Tuple[int, str]] = [(bf, "bounce?") for bf in ev["candidate_bounces"]]
    miss_cands: List[Tuple[int, str]] = []
    for ms, me in ev["missed_ranges"]:
        if me + 1 <= fids[-1]:
            miss_cands.append((me + 1, "post_miss"))
        miss_cands.append((me, "missed_end"))
        if ms != me:
            miss_cands.append((ms, "missed_start"))
        mid_m = (ms + me) // 2
        if mid_m != ms and mid_m != me:
            miss_cands.append((mid_m, "missed_mid"))

    def _spread_take(cands: List[Tuple[int, str]], quota: int) -> List[Tuple[int, str]]:
        if len(cands) <= quota:
            return list(cands)
        idxs = np.linspace(0, len(cands) - 1, quota).round().astype(int)
        return [cands[i] for i in idxs]

    chosen: List[Tuple[int, str]] = []
    seen: set[int] = set()

    def _add(items: List[Tuple[int, str]], limit: int = max_tiles) -> None:
        for fid, tag in items:
            if len(chosen) >= limit:
                break
            if fid not in seen:
                seen.add(fid)
                chosen.append((fid, tag))

    # Include a visible, high-prior sample even if misses would consume the last tile.
    # This gives the planner contact evidence to check against a straight image path.
    high = sorted(ev.get("sustained_height_priors", []), key=lambda run: -run["n"])
    if high:
        lo, hi = high[0]["frames"]
        missed = {f for a, b in ev["missed_ranges"] for f in range(a, b + 1)}
        candidates = [f for f in fids if lo <= f <= hi and f not in missed]
        if candidates:
            _add([(candidates[len(candidates) // 2], "height?")])

    # Round 1: prioritize kicks and bounces, then missed boundaries.
    _add(_spread_take(kick_cands, 3))
    _add(_spread_take(bounce_cands, 3))
    _add(_spread_take(miss_cands, 3))

    # Round 2: Fill remaining slots from overflow kicks -> bounces -> misses -> evenly spaced samples
    _add(kick_cands)
    _add(bounce_cands)
    _add(miss_cands)
    sample_cands = [(fids[idx], "sample") for idx in np.linspace(0, N - 1, max_tiles).round().astype(int)]
    _add(sample_cands)

    chosen.sort(key=lambda x: x[0])
    return chosen


def _compute_chunk_windows(
    fids: List[int],
    fps: float,
    *,
    max_chunk_s: float = 4.5,
    overlap_s: float = 1.0,
    enable_chunking: bool = True,
    fixed_chunks: bool = False,
) -> List[Dict[str, Any]]:
    """Split into fixed or balanced overlapping windows with disjoint core frame ranges."""
    N = len(fids)
    if N <= 1:
        return [{"chunk_id": 1, "start_idx": 0, "end_idx": max(0, N - 1), "core_start_idx": 0, "core_end_idx": max(0, N - 1)}]
    if enable_chunking and fixed_chunks:
        size = round(max_chunk_s * fps)
        overlap = round(overlap_s * fps)
        if not 0 <= overlap < size:
            raise ValueError("Expected 0 <= overlap < window length in frames")
        if any(b != a + 1 for a, b in zip(fids, fids[1:])):
            raise ValueError("Fixed frame windows require consecutive frame IDs")
        step = size - overlap
        windows = []
        for start in range(0, N, step):
            end = min(start + size, N)
            # Half-open ownership splits each overlap exactly once, including odd sizes.
            windows.append({
                "chunk_id": len(windows) + 1,
                "start_idx": start,
                "end_idx": end - 1,
                "core_start_idx": start + overlap // 2 if start else 0,
                "core_end_idx": end - 1 if end == N else start + step + overlap // 2 - 1,
            })
            if end == N:
                break
        return windows
    dur_s = (fids[-1] - fids[0]) / max(float(fps), 1.0)
    if (not enable_chunking) or dur_s <= max_chunk_s + 1e-6 or N <= 24:
        return [{"chunk_id": 1, "start_idx": 0, "end_idx": N - 1, "core_start_idx": 0, "core_end_idx": N - 1}]

    eff_step = max(1.0, max_chunk_s - overlap_s)
    K = max(2, int(math.ceil((dur_s - overlap_s) / eff_step)))
    half_ov_frames = max(2, int(round(0.5 * overlap_s * fps)))

    # Partition [0, N-1] into K equal non-overlapping core spans, then pad each interior boundary by half_ov_frames
    core_edges = np.linspace(0, N - 1, K + 1).round().astype(int)
    windows: List[Dict[str, Any]] = []
    for k in range(K):
        cs = int(core_edges[k]) if k == 0 else int(core_edges[k]) + 1
        ce = int(core_edges[k + 1])
        ws = max(0, cs - half_ov_frames) if k > 0 else 0
        we = min(N - 1, ce + half_ov_frames) if k < K - 1 else (N - 1)
        windows.append(
            {
                "chunk_id": k + 1,
                "start_idx": ws,
                "end_idx": we,
                "core_start_idx": cs,
                "core_end_idx": ce,
            }
        )
    return windows


def _build_single_vlm_bundle(
    *,
    raw_dir: Path,
    out_dir: Path,
    recs: List[Dict[str, Any]],
    full_recs: List[Dict[str, Any]],
    full_cams: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    global_actors: List[Dict[str, Any]],
    win_start_idx: int,
    win_end_idx: int,
    fps: float,
    refine_summary: Dict[str, Any],
    chunk_id: Optional[int] = None,
    num_chunks: int = 1,
    core_frame_range: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Build the 4 compact visual sheets (overview, curve, events zoom, player pose audit) + 1 `llm_brief.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    N = len(recs)
    fids = [int(r["frame_id"]) for r in recs]
    ev = _detect_candidate_events(recs, fps)
    ev["sustained_height_priors"] = sustained_heights(recs, fps)
    uvs, hs, near_p = ev["uvs"], ev["hs"], ev["near_p"]

    # 1. sheet_overview.jpg (3x3 evenly spaced frames, 1200x675)
    ov_idxs = np.linspace(0, N - 1, min(9, N)).round().astype(int)
    tiles = []
    for idx in ov_idxs:
        r = recs[idx]
        im = cv2.imread(str(raw_dir / r["image"]), cv2.IMREAD_COLOR)
        if not np.isnan(uvs[idx, 0]):
            cv2.circle(im, (int(round(uvs[idx, 0])), int(round(uvs[idx, 1]))), 14, (0, 255, 255), 3)
        sm = cv2.resize(im, (400, 225), interpolation=cv2.INTER_AREA)
        t_s = (fids[idx] - fids[0]) / fps
        cv2.putText(sm, f"f={fids[idx]} ({t_s:.2f}s)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(sm)
    while len(tiles) < 9:
        tiles.append(np.zeros((225, 400, 3), dtype=np.uint8))
    ov_grid = np.vstack([np.hstack(tiles[k : k + 3]) for k in range(0, 9, 3)])
    ov_path = out_dir / "sheet_overview.jpg"
    cv2.imwrite(str(ov_path), ov_grid, [int(cv2.IMWRITE_JPEG_QUALITY), 84])

    # 2. sheet_ball_curve.jpg (1200x640 crisp 3-row chart)
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 6.2), dpi=105, sharex=True)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.yaxis.label.set_color("#e2e8f0")
        ax.grid(True, color="#1e293b", ls="--", alpha=0.8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    f_arr = np.asarray(fids)
    ax = axes[0]
    ax.plot(f_arr, uvs[:, 1], "o-", color="#38bdf8", ms=3.2, lw=1.6, label="Ball v (px, inverted: higher=up)")
    ax.invert_yaxis()
    for bf in ev["candidate_bounces"]:
        ax.axvline(bf, color="#fb923c", ls="--", lw=1.2)
        bi = fids.index(bf)
        ax.annotate(f"B:{bf}", (bf, uvs[bi, 1]), xytext=(0, -14), textcoords="offset points", color="#fb923c", fontsize=8, ha="center", fontweight="bold")
    for kf in ev["candidate_kicks"]:
        ax.axvline(kf, color="#f472b6", ls=":", lw=1.2)
        ki = fids.index(kf)
        ax.annotate(f"K:{kf}", (kf, uvs[ki, 1]), xytext=(0, 8), textcoords="offset points", color="#f472b6", fontsize=8, ha="center", fontweight="bold")
    for ms, me in ev["missed_ranges"]:
        ax.axvspan(ms - 0.4, me + 0.4, color="#ef4444", alpha=0.18)
    if core_frame_range is not None and num_chunks > 1:
        ax.axvline(core_frame_range[0], color="#22c55e", ls="-.", lw=0.9, alpha=0.6)
        ax.axvline(core_frame_range[1], color="#22c55e", ls="-.", lw=0.9, alpha=0.6)
    ax.set_ylabel("v (px, inv)")
    chunk_tag = f" [Chunk {chunk_id}/{num_chunks}]" if chunk_id is not None and num_chunks > 1 else ""
    ax.set_title(f"2D Ball Trajectory & Candidate Events{chunk_tag} ({fids[0]}–{fids[-1]}, {fps:.0f}fps | red=missed, orange=bounce?, pink=kick?)", color="#f8fafc", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    ax = axes[1]
    ax.plot(f_arr, uvs[:, 0], "o-", color="#a78bfa", ms=2.8, lw=1.5, label="Ball u (px)")
    for bf in ev["candidate_bounces"]:
        ax.axvline(bf, color="#fb923c", ls="--", lw=1.0, alpha=0.7)
    ax.set_ylabel("u (px)")
    ax.legend(loc="upper left", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    ax = axes[2]
    ax.plot(f_arr, hs, "s-", color="#34d399", ms=2.8, lw=1.4, label="YOLO height_m (noisy prior)")
    near_clip = np.where(near_p < 120.0, near_p / 60.0, np.nan)
    ax.plot(f_arr, near_clip, "x", color="#facc15", ms=4.5, label="Near-player dist (px/60, <0.7=contact)")
    ax.set_ylabel("h (m)")
    ax.set_xlabel("Frame ID")
    ax.legend(loc="upper right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.tight_layout()
    curve_path = out_dir / "sheet_ball_curve.jpg"
    fig.savefig(curve_path, dpi=105, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. sheet_events_zoom.jpg (balanced 3x3 zoomed crops across kicks, bounces & missed boundaries)
    chosen = _select_balanced_zoom_frames(fids, ev, max_tiles=9)
    valid_i = np.where(~np.isnan(uvs[:, 0]))[0]
    u_fill = np.interp(np.arange(N), valid_i, uvs[valid_i, 0]) if len(valid_i) else np.full(N, 960.0)
    v_fill = np.interp(np.arange(N), valid_i, uvs[valid_i, 1]) if len(valid_i) else np.full(N, 540.0)

    ztiles = []
    for fid, tag in chosen:
        idx = fids.index(fid)
        r = recs[idx]
        im = cv2.imread(str(raw_dir / r["image"]), cv2.IMREAD_COLOR)
        H_im, W_im = im.shape[:2]
        cx, cy = int(round(u_fill[idx])), int(round(v_fill[idx]))
        cw, ch = 440, 260
        x0 = max(0, min(W_im - cw, cx - cw // 2))
        y0 = max(0, min(H_im - ch, cy - ch // 2))
        crop = im[y0 : y0 + ch, x0 : x0 + cw].copy()
        if not np.isnan(uvs[idx, 0]):
            # Corner marks leave the ball and the shadow directly below it unobstructed.
            x, y = int(round(uvs[idx, 0] - x0)), int(round(uvs[idx, 1] - y0))
            for dx in (-1, 1):
                for dy in (-1, 1):
                    corner = x + 18 * dx, y + 18 * dy
                    cv2.line(crop, corner, (x + 11 * dx, corner[1]), (0, 255, 255), 1)
                    cv2.line(crop, corner, (corner[0], y + 11 * dy), (0, 255, 255), 1)
        tile = cv2.resize(crop, (400, 240), interpolation=cv2.INTER_CUBIC)
        cv2.putText(tile, f"f={fid} [{tag}] crop=({x0},{y0})", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
        ztiles.append(tile)
    while len(ztiles) < 9:
        ztiles.append(np.zeros((240, 400, 3), dtype=np.uint8))
    zoom_grid = np.vstack([np.hstack(ztiles[k : k + 3]) for k in range(0, 9, 3)])
    zoom_path = out_dir / "sheet_events_zoom.jpg"
    cv2.imwrite(str(zoom_path), zoom_grid, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

    # 3b. sheet_players_pose.jpg (3x2 side-by-side Original RGB vs Projected SMPL-X 3D Mesh Skeleton!)
    win_actors = [
        tr for tr in global_actors
        if tr["f1"] >= win_start_idx and tr["f0"] <= win_end_idx
    ]
    if num_chunks > 1 and win_actors:
        # A track can span the entire match. Avoid showing its global worst frame in every window.
        local = []
        for tr in win_actors:
            obs = {i: v for i, v in tr["obs"].items() if win_start_idx <= i <= win_end_idx}
            if obs:
                local.append(dict(tr, obs=obs))
        local_uvs = np.full((len(full_recs), 2), np.nan)
        local_uvs[win_start_idx:win_end_idx + 1] = uvs
        win_actors = audit_scene_tracks(local, full_recs, full_cams, fps, local_uvs)
    pose_path = out_dir / "sheet_players_pose.jpg"
    pose_audits = build_player_pose_sheet(
        out_path=pose_path,
        raw_dir=raw_dir,
        recs=full_recs,
        cams=full_cams,
        actors=win_actors,
        max_actors=6,
    )
    compact_pose_audit = [
        {
            "id": a["id"],
            "role": a["role_hint"],
            "anom": a["anom_score"],
            "auto_trust": a["auto_mesh_trust"],
            "f_worst": a["worst_frame"],
            "f_ball": a["near_ball_frame"],
            "spd": a["mean_speed_mps"],
            "issues": a["issues"],
        }
        for a in pose_audits
    ]

    # 4. Ultra-compact `llm_brief.json` (1-frame resolution up to 150 frames, else step=2)
    step = 1 if N <= 150 else 2
    compact_rows = []
    for i in range(0, N, step):
        u_v = None if np.isnan(uvs[i, 0]) else round(float(uvs[i, 0]), 1)
        v_v = None if np.isnan(uvs[i, 1]) else round(float(uvs[i, 1]), 1)
        h_v = None if np.isnan(hs[i]) else round(float(hs[i]), 2)
        np_v = None if near_p[i] > 200 else round(float(near_p[i]), 0)
        compact_rows.append([fids[i], u_v, v_v, h_v, np_v])

    brief: Dict[str, Any] = {
        "frame_range": [fids[0], fids[-1]],
        "n_frames": N,
        "fps": fps,
        "timestamp_span_s": round((fids[-1] - fids[0]) / fps, 2),
        "duration_s": round(len(fids) / fps, 2),
        "image_wh": recs[0].get("image_wh", [1920, 1080]),
        "static_camera": bool(refine_summary["method1"].get("static_shot")),
        "camera_line_dist_px": refine_summary["method1"].get("line_dist_after_px", {}).get("median"),
        "ball_subpixel_accepted": f"{refine_summary['method2'].get('n_accepted')}/{refine_summary['method2'].get('n_detected')}",
        "sustained_height_priors": ev["sustained_height_priors"],
        "candidate_bounces": ev["candidate_bounces"],
        "candidate_kicks": ev["candidate_kicks"],
        "missed_ball_ranges": ev["missed_ranges"],
        "auto_passive_proposals": ev["auto_passive_proposals"],
        "player_pose_audit": compact_pose_audit,
        "cols": ["fid", "u_px", "v_px", "yolo_h_m", "near_player_px"],
        "rows_step": step,
        "rows": compact_rows,
    }
    if chunk_id is not None and num_chunks > 1:
        brief["chunk_id"] = chunk_id
        brief["num_chunks"] = num_chunks
        if core_frame_range is not None:
            brief["core_frame_range"] = core_frame_range

    brief_path = out_dir / "llm_brief.json"
    brief_text = json.dumps(brief, ensure_ascii=False, separators=(",", ":"))
    brief_path.write_text(brief_text, encoding="utf-8")

    est_text_tok = int(len(brief_text) / 3.5) + 520
    est_img_tok = 4 * 765
    return {
        "frame_range": [fids[0], fids[-1]],
        "core_frame_range": core_frame_range or [fids[0], fids[-1]],
        "n_frames": N,
        "timestamp_span_s": round((fids[-1] - fids[0]) / fps, 2),
        "duration_s": round(len(fids) / fps, 2),
        "vlm_pack": {
            "sheet_overview": str(ov_path),
            "sheet_ball_curve": str(curve_path),
            "sheet_events_zoom": str(zoom_path),
            "sheet_players_pose": str(pose_path),
            "llm_brief": str(brief_path),
        },
        "token_estimate": {
            "brief_bytes": len(brief_text),
            "est_text_tokens": est_text_tok,
            "est_image_tokens": est_img_tok,
            "est_total_input_tokens": est_text_tok + est_img_tok,
        },
    }


def build_vlm_pack(
    work_dir: Path,
    recs: List[Dict[str, Any]],
    fps: float,
    refine_summary: Dict[str, Any],
    *,
    max_chunk_s: float = 4.5,
    overlap_s: float = 1.0,
    enable_chunking: bool = True,
    fixed_chunks: bool = False,
    input_source: Optional[Path] = None,
) -> Dict[str, Any]:
    """Create compact VLM bundle (`vlm_pack/`) — one bundle per requested window."""
    raw_dir = work_dir / "raw_jsons"
    pack_dir = work_dir / "vlm_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    fids = [int(r["frame_id"]) for r in recs]

    # Track actors ONCE globally across the full clip so actor IDs (`p1, p2, ...`) match Stage 4 1-to-1!
    sm_cams = smooth_cameras_shot_aware(recs)
    valid_cam_idxs = [i_c for i_c, c in enumerate(sm_cams) if c is not None]
    if valid_cam_idxs:
        full_cams = [
            sm_cams[i_c] if sm_cams[i_c] is not None else sm_cams[min(valid_cam_idxs, key=lambda j: abs(j - i_c))]
            for i_c in range(len(sm_cams))
        ]
        full_ball_uvs = np.full((len(recs), 2), np.nan, dtype=np.float64)
        for i_r, r_i in enumerate(recs):
            b2 = parse_frame_ball_2d(r_i)
            if b2 is not None:
                full_ball_uvs[i_r] = [b2[0], b2[1]]
        global_actors = track_scene_actors(recs, full_cams, raw_dir, fps=fps, ball_uvs=full_ball_uvs)
    else:
        full_cams = []
        global_actors = []

    windows = _compute_chunk_windows(
        fids, fps, max_chunk_s=max_chunk_s, overlap_s=overlap_s, enable_chunking=enable_chunking, fixed_chunks=fixed_chunks
    )

    if len(windows) == 1:
        b0 = _build_single_vlm_bundle(
            raw_dir=raw_dir,
            out_dir=pack_dir,
            recs=recs,
            full_recs=recs,
            full_cams=full_cams,
            global_actors=global_actors,
            win_start_idx=0,
            win_end_idx=len(recs) - 1,
            fps=fps,
            refine_summary=refine_summary,
            chunk_id=1,
            num_chunks=1,
            core_frame_range=[fids[0], fids[-1]],
        )
        meta_out = {
            "work_dir": str(work_dir),
            "raw_jsons_dir": str(raw_dir),
            "frame_range": [fids[0], fids[-1]],
            "n_frames": len(recs),
            "fps": fps,
            "timestamp_span_s": round((fids[-1] - fids[0]) / fps, 2),
            "duration_s": round(len(fids) / fps, 2),
            "chunked": False,
            "num_chunks": 1,
            "vlm_pack": b0["vlm_pack"],
            "chunks": [{"chunk_id": 1, **b0}],
            "token_estimate": b0["token_estimate"],
            "refine_summary": refine_summary,
        }
    else:
        chunks_meta: List[Dict[str, Any]] = []
        tot_bytes, tot_txt, tot_img = 0, 0, 0
        for w in windows:
            cid = int(w["chunk_id"])
            sub_recs = recs[w["start_idx"] : w["end_idx"] + 1]
            core_fr = [fids[w["core_start_idx"]], fids[w["core_end_idx"]]]
            cdir = pack_dir / f"chunk_{cid:02d}"
            bc = _build_single_vlm_bundle(
                raw_dir=raw_dir,
                out_dir=cdir,
                recs=sub_recs,
                full_recs=recs,
                full_cams=full_cams,
                global_actors=global_actors,
                win_start_idx=w["start_idx"],
                win_end_idx=w["end_idx"],
                fps=fps,
                refine_summary=refine_summary,
                chunk_id=cid,
                num_chunks=len(windows),
                core_frame_range=core_fr,
            )
            chunks_meta.append({"chunk_id": cid, **bc})
            tot_bytes += bc["token_estimate"]["brief_bytes"]
            tot_txt += bc["token_estimate"]["est_text_tokens"]
            tot_img += bc["token_estimate"]["est_image_tokens"]
        meta_out = {
            "work_dir": str(work_dir),
            "raw_jsons_dir": str(raw_dir),
            "frame_range": [fids[0], fids[-1]],
            "n_frames": len(recs),
            "fps": fps,
            "timestamp_span_s": round((fids[-1] - fids[0]) / fps, 2),
            "duration_s": round(len(fids) / fps, 2),
            "chunked": True,
            "num_chunks": len(windows),
            "vlm_pack": chunks_meta[0]["vlm_pack"],
            "chunks": chunks_meta,
            "token_estimate": {
                "brief_bytes": tot_bytes,
                "est_text_tokens": tot_txt,
                "est_image_tokens": tot_img,
                "est_total_input_tokens": tot_txt + tot_img,
            },
            "refine_summary": refine_summary,
        }

    meta_out["chunk_config"] = {"max_chunk_s": max_chunk_s, "overlap_s": overlap_s,
                                "fixed_chunks": fixed_chunks, "enable_chunking": enable_chunking}
    if input_source is not None:
        meta_out["input_source"] = str(input_source.resolve())
    (pack_dir / "pack_meta.json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta_out


def run_stage_preprocess(
    *,
    work_dir: Path,
    raw_dir: Optional[Path] = None,
    images_dir: Optional[Path] = None,
    video_path: Optional[Path] = None,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
    fps: float = 25.0,
    device: str = "cuda:0",
    issia_ball_height_dir: Optional[Path] = None,
    skip_method1: bool = False,
    skip_method2: bool = False,
    force_refine: bool = False,
    max_chunk_s: float = 4.5,
    overlap_s: float = 1.0,
    enable_chunking: bool = True,
    fixed_chunks: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    work_dir = work_dir.resolve()
    work_raw_dir = work_dir / "raw_jsons"
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")

    if raw_dir is not None:
        _copy_or_link_existing_raw(raw_dir.resolve(), work_raw_dir, frame_start, frame_end)
    else:
        _run_unified_inference_if_needed(
            work_raw_dir=work_raw_dir,
            images_dir=images_dir.resolve() if images_dir else None,
            video_path=video_path.resolve() if video_path else None,
            frame_start=frame_start,
            frame_end=frame_end,
            fps=fps,
            device=device,
            issia_ball_height_dir=issia_ball_height_dir.resolve() if issia_ball_height_dir else None,
        )

    refine_summary = refine_sequence_dir(
        work_raw_dir,
        enable_method1=not skip_method1,
        enable_method2=not skip_method2,
        skip_if_present=not force_refine,
        refine_distortion=True,
    )
    _, recs = load_frame_records(work_raw_dir)
    pack_meta = build_vlm_pack(
        work_dir,
        recs,
        fps=fps,
        refine_summary=refine_summary,
        max_chunk_s=max_chunk_s,
        overlap_s=overlap_s,
        enable_chunking=enable_chunking,
        fixed_chunks=fixed_chunks,
        input_source=raw_dir or images_dir or video_path,
    )
    pack_meta["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    return pack_meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 upfront preprocessing + compact VLM visual packager (0 LLM tokens).")
    ap.add_argument("--work-dir", type=Path, required=True, help="Output workspace directory for this clip.")
    ap.add_argument("--raw-dir", type=Path, default=None, help="Existing folder with .jpg + .json from infer_unified.")
    ap.add_argument("--images-dir", type=Path, default=None, help="Folder of raw .jpg/.png frames (runs infer_unified + PnLCalib).")
    ap.add_argument("--video", type=Path, default=None, help="Input video file .mp4/.avi (runs infer_unified + PnLCalib).")
    ap.add_argument("--frame-start", type=int, default=None)
    ap.add_argument("--frame-end", type=int, default=None)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--issia-ball-height-dir", type=Path, default=None, help="Optional ISSIA BallHeightHead ensemble dir.")
    ap.add_argument("--skip-method1", action="store_true")
    ap.add_argument("--skip-method2", action="store_true")
    ap.add_argument("--force-refine", action="store_true", help="Force re-running Method 1 (ridge + radial k1) and Method 2 even if already present.")
    ap.add_argument("--max-chunk-s", type=float, default=4.5, help="Max duration (s) per VLM visual chunk before auto-chunking (default 4.5s).")
    ap.add_argument("--chunk-overlap-s", type=float, default=1.0, help="Overlap (s) between adjacent chunks for seamless boundary merging (default 1.0s).")
    ap.add_argument("--fixed-chunks", action="store_true", help="Use fixed frame windows, trimming only the last window.")
    ap.add_argument("--no-chunking", action="store_true", help="Disable sliding-window chunking even on clips > max-chunk-s.")
    args = ap.parse_args()

    out = run_stage_preprocess(
        work_dir=args.work_dir,
        raw_dir=args.raw_dir,
        images_dir=args.images_dir,
        video_path=args.video,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        fps=args.fps,
        device=args.device,
        issia_ball_height_dir=args.issia_ball_height_dir,
        skip_method1=args.skip_method1,
        skip_method2=args.skip_method2,
        force_refine=args.force_refine,
        max_chunk_s=args.max_chunk_s,
        overlap_s=args.chunk_overlap_s,
        enable_chunking=not args.no_chunking,
        fixed_chunks=args.fixed_chunks,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
