#!/usr/bin/env python3
"""High-quality 2D (4-class) + 3D SMPL-X shaded mesh visualization tool for soccer_yolo.

Renders side-by-side panels:
  - Left : 2D detections (`ball`, `player`, `goalkeeper`, `referee`) + ball highlight ring & 4x ball crop inset
  - Right: Studio-lit shaded 3D SMPL-X meshes overlaid directly onto the image (with global Z-sorted
           inter-player occlusion, backface culling, and role-coded shading; ball never gets a 3D mesh)

Supports random stratified sampling of N test images per dataset across:
  - `issia_soccer`  (held-out cameras cam1 & cam2, uncalibrated assumed K)
  - `soccernet_v3`  (official test split across distinct matches, uncalibrated assumed K)
  - `worldpose`     (official held-out FRA_MOR test match, calibrated K & radial distortion k)
  - `self`          (unseen broadcast domain test clips, zero-shot uncalibrated assumed K)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

PKG_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.data.sources import DEFAULT_INDEX_DIR
from soccer_recon.perception.data.dataset import DEFAULT_WORLDPOSE_ROOT, _letterbox_affine_params, _warp_image_isotropic
from soccer_recon.perception.geometry import make_assumed_K, scale_K_affine
from soccer_recon.perception.model import CLASS_NAMES, SoccerYolo, build_soccer_yolo

# Vivid BGR colors for 2D bounding boxes
BOX_BGR = {
    0: (230, 50, 255),   # ball: vivid magenta
    1: (75, 225, 65),    # player: green
    2: (255, 185, 45),   # goalkeeper: bright cyan-blue
    3: (35, 225, 255),   # referee: bright yellow
}
SHORT_TAG = {0: "B", 1: "P", 2: "GK", 3: "R"}

# Studio-lit base BGR colors for 3D SMPL-X meshes by person role
MESH_BASE_BGR = {
    1: np.array([235.0, 185.0, 110.0], dtype=np.float32),  # player: studio sky-steel (pops on green grass)
    2: np.array([255.0, 205.0, 60.0], dtype=np.float32),   # goalkeeper: vivid cyan
    3: np.array([65.0, 215.0, 255.0], dtype=np.float32),   # referee: warm gold
}


def _inv_affine_xy(pts: np.ndarray, affine: Tuple[float, float, float, int, int]) -> np.ndarray:
    s, tx, ty, ow, oh = affine
    out = pts.astype(np.float32, copy=True)
    out[..., 0] = (out[..., 0] - tx) / s
    out[..., 1] = (out[..., 1] - ty) / s
    return out


def render_shaded_smplx_meshes(
    bgr: np.ndarray,
    v3d_list: np.ndarray,
    v2d_orig_list: np.ndarray,
    person_classes: np.ndarray,
    faces: np.ndarray,
    alpha: float = 0.78,
) -> np.ndarray:
    """Render studio-lit 3D SMPL-X meshes onto `bgr` using pure NumPy + OpenCV painter's algorithm.

    Globally depth-sorts visible front-facing triangles across ALL people in the frame so
    closer players cleanly occlude farther players, with backface + subpixel culling.
    """
    if len(v3d_list) == 0:
        return bgr.copy()

    H, W = bgr.shape[:2]
    light_key = np.array([-0.32, -0.55, -0.77], dtype=np.float32)
    light_key /= np.linalg.norm(light_key)
    light_fill = np.array([0.45, -0.25, -0.86], dtype=np.float32)
    light_fill /= np.linalg.norm(light_fill)

    all_pts: List[np.ndarray] = []
    all_cols: List[np.ndarray] = []
    all_z: List[np.ndarray] = []

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]

    for i in range(len(v3d_list)):
        v3 = v3d_list[i]       # [10475, 3] camera coords (+X right, +Y down, +Z forward)
        v2 = v2d_orig_list[i]  # [10475, 2] pixel coords on original image
        if not np.isfinite(v2).all():
            continue
        # Quick frustum skip if person mesh is completely outside image
        x_min, x_max = v2[:, 0].min(), v2[:, 0].max()
        y_min, y_max = v2[:, 1].min(), v2[:, 1].max()
        if x_max < 0 or x_min >= W or y_max < 0 or y_min >= H:
            continue

        p0 = v3[f0]
        p1 = v3[f1]
        p2 = v3[f2]
        n = np.cross(p1 - p0, p2 - p0)
        n_len = np.linalg.norm(n, axis=1, keepdims=True)
        valid_n = n_len[:, 0] > 1e-10
        n = n / np.maximum(n_len, 1e-10)

        fc = (p0 + p1 + p2) * (1.0 / 3.0)
        # Outward normals verified (+1) for SMPL-X in OpenCV coords: front-facing iff dot(n, -fc) > 0
        front = valid_n & ((n * (-fc)).sum(axis=1) > 0.0) & (fc[:, 2] > 0.3)
        if not front.any():
            continue

        q0 = v2[f0[front]]
        q1 = v2[f1[front]]
        q2 = v2[f2[front]]
        pts = np.stack([q0, q1, q2], axis=1)  # [Fv, 3, 2]

        # Cull subpixel micro-triangles (eyeballs/teeth/tiny fingers) that contribute <0.45px
        bw = pts[:, :, 0].max(axis=1) - pts[:, :, 0].min(axis=1)
        bh = pts[:, :, 1].max(axis=1) - pts[:, :, 1].min(axis=1)
        in_view = (
            (pts[:, :, 0].max(axis=1) >= 0)
            & (pts[:, :, 0].min(axis=1) < W)
            & (pts[:, :, 1].max(axis=1) >= 0)
            & (pts[:, :, 1].min(axis=1) < H)
            & ((bw >= 0.45) | (bh >= 0.45))
        )
        if not in_view.any():
            continue

        pts_k = pts[in_view]
        n_k = n[front][in_view]
        z_k = fc[front, 2][in_view]

        # Two-light studio Lambertian shading + subtle view rim
        ndotl1 = np.clip((n_k * light_key).sum(axis=1), 0.0, 1.0)
        ndotl2 = np.clip((n_k * light_fill).sum(axis=1), 0.0, 1.0)
        shade = 0.28 + 0.56 * ndotl1 + 0.22 * ndotl2
        base_bgr = MESH_BASE_BGR.get(int(person_classes[i]), MESH_BASE_BGR[1])
        cols = np.clip(shade[:, None] * base_bgr[None, :], 0.0, 255.0).astype(np.uint8)

        all_pts.append(np.rint(pts_k).astype(np.int32))
        all_cols.append(cols)
        all_z.append(z_k)

    if not all_pts:
        return bgr.copy()

    pts_cat = np.concatenate(all_pts, axis=0)
    cols_cat = np.concatenate(all_cols, axis=0)
    z_cat = np.concatenate(all_z, axis=0)

    # Global back-to-front painter's sort across all people
    order = np.argsort(-z_cat, kind="mergesort")
    pts_cat = pts_cat[order]
    cols_cat = cols_cat[order]

    mesh_buf = np.zeros_like(bgr)
    mask = np.zeros((H, W), dtype=np.uint8)
    for poly, col in zip(pts_cat, cols_cat):
        cv2.fillConvexPoly(mesh_buf, poly, (int(col[0]), int(col[1]), int(col[2])))
        cv2.fillConvexPoly(mask, poly, 255)

    out = bgr.copy()
    m_bool = mask > 0
    if m_bool.any():
        blended = (
            alpha * mesh_buf[m_bool].astype(np.float32)
            + (1.0 - alpha) * bgr[m_bool].astype(np.float32)
        )
        out[m_bool] = np.clip(blended, 0, 255).astype(np.uint8)
        # Subtle dark silhouette edge so meshes stand out crisply even on distant players
        edges = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0
        out[edges] = (out[edges].astype(np.float32) * 0.45).astype(np.uint8)
    return out


def _draw_pill_label(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_bgr: Tuple[int, int, int],
    font_scale: float = 0.42,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, font_scale, 1)
    H, W = img.shape[:2]
    tx = max(2, min(W - tw - 6, x))
    ty = max(th + 5, min(H - 4, y))
    cv2.rectangle(img, (tx - 2, ty - th - 4), (tx + tw + 3, ty + 2), bg_bgr, -1)
    # Choose black or white text based on background luminance
    lum = 0.114 * bg_bgr[0] + 0.587 * bg_bgr[1] + 0.299 * bg_bgr[2]
    fg = (15, 15, 15) if lum > 145 else (250, 250, 250)
    cv2.putText(img, text, (tx, ty - 1), font, font_scale, fg, 1, cv2.LINE_AA)


def render_2d_panel(
    bgr: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    vis = bgr.copy()
    H, W = vis.shape[:2]
    scale = max(0.7, W / 1280.0)
    thick = max(2, int(round(2 * scale)))

    # Draw persons first, ball last (on top)
    order = np.argsort(classes == 0, kind="mergesort")
    best_ball = None
    best_ball_sc = -1.0

    for idx in order:
        c = int(classes[idx])
        sc = float(scores[idx])
        x1, y1, x2, y2 = [int(round(v)) for v in boxes[idx]]
        col = BOX_BGR.get(c, (200, 200, 200))
        if c == 0:
            # Make tiny ball unmistakably visible with outer ring + box
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            rad = max(14, int(round(max(x2 - x1, y2 - y1) * 1.15)))
            cv2.circle(vis, (cx, cy), rad, col, thick, cv2.LINE_AA)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
            _draw_pill_label(vis, f"BALL {sc:.2f}", cx - 28, max(20, cy - rad - 4), col, font_scale=0.46 * scale)
            if sc > best_ball_sc:
                best_ball_sc = sc
                best_ball = (x1, y1, x2, y2, sc)
        else:
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)
            _draw_pill_label(vis, f"{SHORT_TAG[c]} {sc:.2f}", x1, y1 - 3, col, font_scale=0.38 * scale)

    # Add a crisp 4x zoomed ball inset in top-right corner when a ball is detected
    if best_ball is not None:
        bx1, by1, bx2, by2, bsc = best_ball
        bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        half = max(22.0, max(bx2 - bx1, by2 - by1) * 2.2)
        cx1 = max(0, int(round(bcx - half)))
        cy1 = max(0, int(round(bcy - half)))
        cx2 = min(W, int(round(bcx + half)))
        cy2 = min(H, int(round(bcy + half)))
        if (cx2 - cx1) >= 8 and (cy2 - cy1) >= 8:
            crop = bgr[cy1:cy2, cx1:cx2].copy()
            # Draw box on crop before zooming
            cv2.rectangle(
                crop,
                (max(0, bx1 - cx1), max(0, by1 - cy1)),
                (min(cx2 - cx1 - 1, bx2 - cx1), min(cy2 - cy1 - 1, by2 - cy1)),
                BOX_BGR[0],
                1,
            )
            inset_sz = int(round(132 * scale))
            zoomed = cv2.resize(crop, (inset_sz, inset_sz), interpolation=cv2.INTER_CUBIC)
            pad = int(round(10 * scale))
            iy1, ix1 = pad, W - inset_sz - pad
            if iy1 >= 0 and ix1 >= 0 and iy1 + inset_sz <= H:
                vis[iy1 : iy1 + inset_sz, ix1 : ix1 + inset_sz] = zoomed
                cv2.rectangle(vis, (ix1, iy1), (ix1 + inset_sz, iy1 + inset_sz), BOX_BGR[0], thick)
                _draw_pill_label(vis, f"Ball Zoom ({bsc:.2f})", ix1 + 2, iy1 + int(18 * scale), BOX_BGR[0], font_scale=0.40 * scale)

    return vis


def render_3d_panel(
    bgr: np.ndarray,
    boxes: np.ndarray,
    classes: np.ndarray,
    mesh_out: Optional[Dict[str, np.ndarray]],
    faces: np.ndarray,
    show_metric_depth: bool = False,
) -> np.ndarray:
    if mesh_out is not None and len(mesh_out["v3d"]) > 0:
        p_idxs = mesh_out["person_det_indices"]
        p_cls = classes[p_idxs]
        vis = render_shaded_smplx_meshes(
            bgr,
            v3d_list=mesh_out["v3d"],
            v2d_orig_list=mesh_out["v2d_orig"],
            person_classes=p_cls,
            faces=faces,
            alpha=0.78,
        )
        H, W = vis.shape[:2]
        scale = max(0.7, W / 1280.0)
        if show_metric_depth:
            depths = mesh_out["depths_m"]
            for k, di in enumerate(p_idxs.tolist()):
                x1, y1, x2, y2 = [int(round(v)) for v in boxes[di]]
                z_m = float(depths[k])
                c = int(classes[di])
                _draw_pill_label(vis, f"{z_m:.1f}m", x1, y1 - 3, BOX_BGR.get(c, (180, 180, 180)), font_scale=0.36 * scale)
    else:
        vis = bgr.copy()

    # Subtly mark the ball (confirming ball is detected in 2D and excluded from 3D mesh)
    H, W = vis.shape[:2]
    scale = max(0.7, W / 1280.0)
    for idx in range(len(classes)):
        if int(classes[idx]) == 0:
            x1, y1, x2, y2 = [int(round(v)) for v in boxes[idx]]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            rad = max(11, int(round(max(x2 - x1, y2 - y1) * 1.0)))
            cv2.circle(vis, (cx, cy), rad, BOX_BGR[0], max(2, int(round(2 * scale))), cv2.LINE_AA)
    return vis


def compose_side_by_side(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    *,
    dataset: str,
    sample_id: str,
    classes: np.ndarray,
    n_meshes: int,
    has_cal_k: bool,
    panel_w: int = 1040,
) -> np.ndarray:
    H0, W0 = left_bgr.shape[:2]
    panel_h = int(round(H0 * (panel_w / float(W0))))
    l_res = cv2.resize(left_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA if W0 > panel_w else cv2.INTER_LINEAR)
    r_res = cv2.resize(right_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA if W0 > panel_w else cv2.INTER_LINEAR)

    gap = 6
    header_h = 42
    total_w = panel_w * 2 + gap
    total_h = header_h + panel_h
    canvas = np.full((total_h, total_w, 3), (24, 27, 34), dtype=np.uint8)
    canvas[header_h:, :panel_w] = l_res
    canvas[header_h:, panel_w + gap :] = r_res

    n_b = int((classes == 0).sum())
    n_p = int((classes == 1).sum())
    n_g = int((classes == 2).sum())
    n_r = int((classes == 3).sum())

    font = cv2.FONT_HERSHEY_SIMPLEX
    short_sid = sample_id if len(sample_id) <= 58 else ("..." + sample_id[-55:])
    left_txt = f"[{dataset}] {short_sid}  |  2D: Ball={n_b} Player={n_p} GK={n_g} Ref={n_r}"
    k_str = "Calibrated K + k_dist (Metric Depth m)" if has_cal_k else "Assumed K (Uncalibrated Scale-Invariant 3D)"
    right_txt = f"3D SMPL-X Meshes={n_meshes}  |  {k_str}"

    cv2.putText(canvas, left_txt, (12, 27), font, 0.54, (235, 240, 248), 1, cv2.LINE_AA)
    cv2.putText(canvas, right_txt, (panel_w + gap + 12, 27), font, 0.54, (215, 235, 255), 1, cv2.LINE_AA)

    # Compact color legend at top-right
    legend = [("Ball", BOX_BGR[0]), ("Player", BOX_BGR[1]), ("GK", BOX_BGR[2]), ("Ref", BOX_BGR[3])]
    lx = total_w - 295
    for name, col in legend:
        cv2.rectangle(canvas, (lx, 13), (lx + 12, 27), col, -1)
        cv2.putText(canvas, name, (lx + 16, 25), font, 0.44, (220, 225, 235), 1, cv2.LINE_AA)
        lx += 72
    return canvas


def build_contact_sheets(
    img_paths: Sequence[Path],
    out_dir: Path,
    dataset: str,
    cols: int = 2,
    rows_per_page: int = 5,
    thumb_w: int = 1120,
) -> List[Path]:
    """Pack rendered side-by-side images into crisp contact-sheet pages (default 10 images/page -> 2 pages for 20)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_page = cols * rows_per_page
    sheets: List[Path] = []
    for p_idx in range(0, len(img_paths), per_page):
        chunk = img_paths[p_idx : p_idx + per_page]
        thumbs = []
        for p in chunk:
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            h, w = im.shape[:2]
            th = int(round(h * (thumb_w / float(w))))
            thumbs.append(cv2.resize(im, (thumb_w, th), interpolation=cv2.INTER_AREA))
        cell_h = max(t.shape[0] for t in thumbs)
        n_rows = (len(thumbs) + cols - 1) // cols
        pad = 8
        title_h = 46
        sheet_w = cols * thumb_w + (cols + 1) * pad
        sheet_h = title_h + n_rows * cell_h + (n_rows + 1) * pad
        sheet = np.full((sheet_h, sheet_w, 3), (18, 20, 26), dtype=np.uint8)
        page_num = p_idx // per_page + 1
        total_pages = (len(img_paths) + per_page - 1) // per_page
        title = f"soccer_yolo Test Visualization | {dataset} | Page {page_num}/{total_pages} (Samples {p_idx+1}-{p_idx+len(chunk)} of {len(img_paths)})"
        cv2.putText(sheet, title, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 244, 250), 2, cv2.LINE_AA)
        for k, t in enumerate(thumbs):
            r, c = divmod(k, cols)
            y0 = title_h + pad + r * (cell_h + pad)
            x0 = pad + c * (thumb_w + pad)
            sheet[y0 : y0 + t.shape[0], x0 : x0 + t.shape[1]] = t
        out_p = out_dir / f"{dataset}_sheet_p{page_num}.jpg"
        cv2.imwrite(str(out_p), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        sheets.append(out_p)
    return sheets


def sample_diverse_records(
    dataset: str,
    n_samples: int,
    seed: int,
    index_dir: Path,
    self_root: Path,
) -> List[Dict[str, Any]]:
    """Randomly sample `n_samples` test images with diversity across cameras / games / clips."""
    rng = random.Random(seed)
    if dataset in ("issia_soccer", "soccernet_v3", "worldpose"):
        jsonl = index_dir / f"{dataset}_test.jsonl"
        recs = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Group by sub-domain (camera / game / clip) so we get diverse scenes, not adjacent frames
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in recs:
            if dataset == "issia_soccer":
                gk = r["sample_id"].split("_")[0]  # cam1 / cam2
            elif dataset == "soccernet_v3":
                gk = "/".join(r["sample_id"].split("/")[:-1])  # game
            else:
                gk = r["clip"]
            groups.setdefault(gk, []).append(r)

        gkeys = sorted(groups.keys())
        rng.shuffle(gkeys)
        chosen: List[Dict[str, Any]] = []
        used_ids = set()
        # Round-robin random draws across groups (ensuring temporal spacing within small group sets like ISSIA cam1/cam2)
        gi = 0
        while len(chosen) < min(n_samples, len(recs)):
            gk = gkeys[gi % len(gkeys)]
            pool = groups[gk]
            cand = rng.choice(pool)
            if cand["sample_id"] not in used_ids:
                used_ids.add(cand["sample_id"])
                chosen.append(cand)
            gi += 1
        return chosen

    if dataset == "self":
        test_dir = self_root / "test"
        clip_dirs = sorted(d for d in test_dir.iterdir() if d.is_dir())
        rng.shuffle(clip_dirs)
        chosen = []
        for cd in clip_dirs:
            jpgs = sorted(cd.glob("*.jpg"))
            if not jpgs:
                continue
            p = rng.choice(jpgs)
            chosen.append(
                {
                    "dataset": "self",
                    "sample_id": f"{cd.name}/{p.name}",
                    "image_path": str(p),
                    "has_3d": False,
                }
            )
            if len(chosen) >= n_samples:
                break
        return chosen

    raise ValueError(f"Unsupported dataset: {dataset}")


@torch.no_grad()
def run_visualization(
    checkpoint: Path,
    out_dir: Path,
    *,
    datasets: Sequence[str] = ("issia_soccer", "soccernet_v3", "worldpose", "self"),
    num_per_dataset: int = 20,
    seed: int = 2026,
    arch: str = "p2",
    input_hw: Tuple[int, int] = (736, 1280),
    conf_thres: float = 0.25,
    ball_conf_thres: float = 0.20,
    iou_thres: float = 0.50,
    device_str: str = "cuda:0",
    index_dir: Path = DEFAULT_INDEX_DIR,
    worldpose_root: Path = DEFAULT_WORLDPOSE_ROOT,
    self_root: Path = WORKSPACE_DIR / "data/self/segments",
) -> Dict[str, Any]:
    t0 = time.monotonic()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    model = build_soccer_yolo(arch=arch, checkpoint=checkpoint, device=device).eval()
    faces = np.asarray(model.mesh_head.smpl_layer.bm.faces, dtype=np.int32)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "conf_thres": conf_thres,
        "ball_conf_thres": ball_conf_thres,
        "iou_thres": iou_thres,
        "seed": seed,
        "datasets": {},
    }

    wp_K_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for ds_idx, ds in enumerate(datasets):
        ds_t0 = time.monotonic()
        recs = sample_diverse_records(ds, num_per_dataset, seed + ds_idx * 101, index_dir, self_root)
        ds_dir = out_dir / ds
        ds_dir.mkdir(parents=True, exist_ok=True)

        # Run GPU inference sequentially (fast, ~1.2GB VRAM), then render shaded meshes in parallel CPU threads!
        render_jobs = []
        per_image_meta = []
        ds_counts = {"frames": 0, "frames_with_ball": 0, "ball": 0, "player": 0, "goalkeeper": 0, "referee": 0, "meshes": 0}

        for k, rec in enumerate(recs):
            img_p = Path(rec["image_path"])
            if not img_p.is_absolute():
                img_p = WORKSPACE_DIR / img_p
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            oh, ow = bgr.shape[:2]
            H_in, W_in = input_hw
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            s, tx, ty = _letterbox_affine_params(ow, oh, H_in, W_in, scale_jitter=0.0, translate_jitter=0.0)
            warped = _warp_image_isotropic(rgb, s, tx, ty, H_in, W_in)
            img_t = torch.from_numpy(np.ascontiguousarray(warped.transpose(2, 0, 1))).float().div_(255.0).unsqueeze(0)

            has_cal_k = False
            kd_t = None
            if ds == "worldpose" and "clip" in rec and "frame_index" in rec:
                clip = rec["clip"]
                fi = int(rec["frame_index"])
                if clip not in wp_K_cache:
                    ad = worldpose_root / "annotations" / clip
                    wp_K_cache[clip] = (np.load(ad / "K.npy", mmap_mode="r"), np.load(ad / "k.npy", mmap_mode="r"))
                K_orig = np.array(wp_K_cache[clip][0][fi], dtype=np.float32, copy=True)
                k_dist = np.array(wp_K_cache[clip][1][fi, :2], dtype=np.float32, copy=True)
                kd_t = torch.from_numpy(k_dist.reshape(1, 2)).to(device)
                has_cal_k = True
            else:
                K_orig = make_assumed_K(ow, oh)
            K_in = torch.from_numpy(scale_K_affine(K_orig, s, s, tx, ty)).unsqueeze(0).to(device)

            out = model.predict_batch(
                img_t.to(device),
                K_in=K_in,
                k_dist=kd_t,
                conf_thres=conf_thres,
                ball_conf_thres=ball_conf_thres,
                iou_thres=iou_thres,
                max_det=100,
                run_mesh=True,
            )
            det = out["detections"][0]
            affine = (s, tx, ty, ow, oh)
            boxes_orig = det["boxes"].cpu().numpy().copy()
            if len(boxes_orig):
                boxes_orig[:, :2] = _inv_affine_xy(boxes_orig[:, :2], affine)
                boxes_orig[:, 2:] = _inv_affine_xy(boxes_orig[:, 2:], affine)
            scores = det["scores"].cpu().numpy()
            classes = det["classes"].cpu().numpy()
            p_det_idxs = out["person_det_indices"][0].cpu().numpy()

            mesh_np = None
            if out["mesh"]:
                m = out["mesh"]
                mesh_np = {
                    "person_det_indices": p_det_idxs,
                    "v3d": m["v3d"].cpu().numpy(),
                    "v2d_orig": _inv_affine_xy(m["v2d_img"].cpu().numpy(), affine),
                    "depths_m": m["dist"].squeeze(-1).cpu().numpy(),
                }

            ds_counts["frames"] += 1
            n_b = int((classes == 0).sum())
            n_p = int((classes == 1).sum())
            n_g = int((classes == 2).sum())
            n_r = int((classes == 3).sum())
            n_m = int(len(mesh_np["v3d"])) if mesh_np is not None else 0
            ds_counts["frames_with_ball"] += int(n_b > 0)
            ds_counts["ball"] += n_b
            ds_counts["player"] += n_p
            ds_counts["goalkeeper"] += n_g
            ds_counts["referee"] += n_r
            ds_counts["meshes"] += n_m

            safe_stem = rec["sample_id"].replace("/", "_").replace(".jpg", "").replace(".png", "")
            out_path = ds_dir / f"{k+1:02d}_{safe_stem}.jpg"
            d_range = None
            if has_cal_k and mesh_np is not None and len(mesh_np["depths_m"]) > 0:
                dm = mesh_np["depths_m"]
                d_range = [round(float(dm.min()), 1), round(float(dm.max()), 1)]
            per_image_meta.append(
                {
                    "index": k + 1,
                    "sample_id": rec["sample_id"],
                    "filename": out_path.name,
                    "path": str(out_path),
                    "ball": n_b,
                    "player": n_p,
                    "goalkeeper": n_g,
                    "referee": n_r,
                    "meshes": n_m,
                    "has_cal_k": has_cal_k,
                    "depth_range_m": d_range,
                }
            )
            render_jobs.append((bgr, boxes_orig, scores, classes, mesh_np, has_cal_k, rec["sample_id"], out_path))

        def _render_one(job):
            bgr, boxes_orig, scores, classes, mesh_np, has_cal_k, sid, out_path = job
            p2d = render_2d_panel(bgr, boxes_orig, scores, classes)
            p3d = render_3d_panel(bgr, boxes_orig, classes, mesh_np, faces, show_metric_depth=has_cal_k)
            comp = compose_side_by_side(
                p2d,
                p3d,
                dataset=ds,
                sample_id=sid,
                classes=classes,
                n_meshes=len(mesh_np["v3d"]) if mesh_np is not None else 0,
                has_cal_k=has_cal_k,
            )
            cv2.imwrite(str(out_path), comp, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            return out_path

        with ThreadPoolExecutor(max_workers=8) as ex:
            saved_paths = list(ex.map(_render_one, render_jobs))

        sheets = build_contact_sheets(saved_paths, out_dir / "contact_sheets", ds)
        summary["datasets"][ds] = {
            "counts": ds_counts,
            "images": [str(p) for p in saved_paths],
            "per_image": per_image_meta,
            "contact_sheets": [str(s) for s in sheets],
            "elapsed_s": round(time.monotonic() - ds_t0, 2),
        }
        print(
            f"[{ds:13s}] rendered {len(saved_paths)} images + {len(sheets)} sheets in {time.monotonic()-ds_t0:.1f}s | {ds_counts}",
            flush=True,
        )

    summary["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    (out_dir / "vis_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL VISUALIZATIONS SAVED -> {out_dir} in {summary['total_elapsed_s']:.1f}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=["issia_soccer", "soccernet_v3", "worldpose", "self"])
    parser.add_argument("--num", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--arch", choices=["p2", "p3"], default="p2")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--ball-conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    run_visualization(
        checkpoint=args.checkpoint,
        out_dir=args.out_dir,
        datasets=args.datasets,
        num_per_dataset=args.num,
        seed=args.seed,
        arch=args.arch,
        conf_thres=args.conf,
        ball_conf_thres=args.ball_conf,
        iou_thres=args.iou,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
