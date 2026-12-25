#!/usr/bin/env python3
"""End-to-end 2D detection (ball, player, goalkeeper, referee) + 3D SMPL-X mesh
inference and visualization entrypoint for soccer_yolo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

PKG_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.data.dataset import _letterbox_affine_params, _warp_image_isotropic
from soccer_recon.perception.geometry import make_assumed_K, scale_K_affine
from soccer_recon.perception.model import CLASS_NAMES, SoccerYolo, build_soccer_yolo

# SMPL-X 22-joint kinematic tree edges for clean 2D skeleton overlay
BODY22_EDGES = (
    (0, 1), (1, 4), (4, 7), (7, 10),
    (0, 2), (2, 5), (5, 8), (8, 11),
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    (9, 13), (13, 16), (16, 18), (18, 20),
    (9, 14), (14, 17), (17, 19), (19, 21),
)

CLASS_BGR = {
    0: (255, 60, 220),   # ball: vivid magenta
    1: (80, 220, 80),    # player: green
    2: (255, 165, 55),   # goalkeeper: sky blue
    3: (0, 230, 255),    # referee: yellow
}


def preprocess_bgr(
    bgr: np.ndarray,
    input_hw: Tuple[int, int] = (736, 1280),
    K_full: Optional[np.ndarray] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[float, float, float, int, int]]:
    oh, ow = bgr.shape[:2]
    H, W = int(input_hw[0]), int(input_hw[1])
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    s, tx, ty = _letterbox_affine_params(ow, oh, H, W, scale_jitter=0.0, translate_jitter=0.0)
    warped = _warp_image_isotropic(rgb, s, tx, ty, H, W)
    img_t = torch.from_numpy(np.ascontiguousarray(warped.transpose(2, 0, 1))).float().div_(255.0).unsqueeze(0)
    K_orig = make_assumed_K(ow, oh) if K_full is None else np.asarray(K_full, dtype=np.float32)
    K_in = torch.from_numpy(scale_K_affine(K_orig, s, s, tx, ty)).unsqueeze(0)
    return img_t, K_in, (s, tx, ty, ow, oh)


def _inv_affine_xy(pts: np.ndarray, affine: Tuple[float, float, float, int, int]) -> np.ndarray:
    s, tx, ty, ow, oh = affine
    out = pts.copy()
    out[..., 0] = (out[..., 0] - tx) / s
    out[..., 1] = (out[..., 1] - ty) / s
    return out


def render_overlay(
    bgr: np.ndarray,
    boxes_orig: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    j2d_orig: Optional[np.ndarray] = None,
    depths_m: Optional[np.ndarray] = None,
    person_det_idxs: Optional[np.ndarray] = None,
) -> np.ndarray:
    vis = bgr.copy()
    depth_by_det: Dict[int, float] = {}
    if person_det_idxs is not None and depths_m is not None:
        for di, z in zip(person_det_idxs.tolist(), depths_m.tolist()):
            depth_by_det[int(di)] = float(z)

    # Draw 2D detections
    for i, (box, sc, cls) in enumerate(zip(boxes_orig, scores, classes)):
        c = int(cls)
        color = CLASS_BGR.get(c, (200, 200, 200))
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        thick = 2 if c != 0 else 2
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        label = f"{CLASS_NAMES.get(c, str(c))} {sc:.2f}"
        if i in depth_by_det:
            label += f" {depth_by_det[i]:.1f}m"
        cv2.putText(vis, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

    # Draw projected 3D SMPL-X 22-joint skeletons for players/goalkeepers/referees
    if j2d_orig is not None:
        for joints in j2d_orig:
            for u, v in BODY22_EDGES:
                p1 = (int(round(joints[u, 0])), int(round(joints[u, 1])))
                p2 = (int(round(joints[v, 0])), int(round(joints[v, 1])))
                cv2.line(vis, p1, p2, (255, 255, 255), 1, cv2.LINE_AA)
            for j in range(len(joints)):
                cv2.circle(vis, (int(round(joints[j, 0])), int(round(joints[j, 1]))), 2, (40, 120, 255), -1)
    return vis


@torch.no_grad()
def infer_image(
    model: SoccerYolo,
    bgr: np.ndarray,
    *,
    device: torch.device,
    input_hw: Tuple[int, int] = (736, 1280),
    K_full: Optional[np.ndarray] = None,
    k_dist: Optional[np.ndarray] = None,
    conf_thres: float = 0.25,
    ball_conf_thres: float = 0.20,
    iou_thres: float = 0.50,
    run_mesh: bool = True,
) -> Dict[str, Any]:
    img_t, K_in, affine = preprocess_bgr(bgr, input_hw=input_hw, K_full=K_full)
    kd_t = (
        torch.from_numpy(np.asarray(k_dist, dtype=np.float32).reshape(1, 2)).to(device)
        if k_dist is not None
        else None
    )
    out = model.predict_batch(
        img_t.to(device),
        K_in=K_in.to(device),
        k_dist=kd_t,
        conf_thres=conf_thres,
        ball_conf_thres=ball_conf_thres,
        iou_thres=iou_thres,
        run_mesh=run_mesh,
    )
    det = out["detections"][0]
    boxes_in = det["boxes"].cpu().numpy()
    boxes_orig = boxes_in.copy()
    if len(boxes_orig):
        boxes_orig[:, :2] = _inv_affine_xy(boxes_orig[:, :2], affine)
        boxes_orig[:, 2:] = _inv_affine_xy(boxes_orig[:, 2:], affine)
    scores = det["scores"].cpu().numpy()
    classes = det["classes"].cpu().numpy()
    person_det_idxs = out["person_det_indices"][0].cpu().numpy()

    mesh_res = None
    if out["mesh"]:
        m = out["mesh"]
        j2d_orig = _inv_affine_xy(m["j2d_img"].cpu().numpy(), affine)
        mesh_res = {
            "person_det_indices": person_det_idxs,
            "v3d": m["v3d"].cpu().numpy(),
            "j3d": m["j3d"].cpu().numpy(),
            "j2d_orig": j2d_orig,
            "rotvec": m["rotvec"].cpu().numpy(),
            "betas": m["betas"].cpu().numpy(),
            "transl_pelvis": m["transl_pelvis"].cpu().numpy(),
            "depths_m": m["dist"].squeeze(-1).cpu().numpy(),
        }

    return {
        "boxes_orig": boxes_orig,
        "scores": scores,
        "classes": classes,
        "mesh": mesh_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Image file or directory of images")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arch", choices=["p2", "p3"], default="p2")
    parser.add_argument("--img-h", type=int, default=736)
    parser.add_argument("--img-w", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--ball-conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--save-npz", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_soccer_yolo(arch=args.arch, checkpoint=args.checkpoint, device=device).eval()

    if args.source.is_dir():
        img_paths = sorted(p for p in args.source.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    else:
        img_paths = [args.source]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_json = []
    for p in img_paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        res = infer_image(
            model,
            bgr,
            device=device,
            input_hw=(args.img_h, args.img_w),
            conf_thres=args.conf,
            ball_conf_thres=args.ball_conf,
            iou_thres=args.iou,
            run_mesh=True,
        )
        m = res["mesh"]
        vis = render_overlay(
            bgr,
            res["boxes_orig"],
            res["scores"],
            res["classes"],
            j2d_orig=m["j2d_orig"] if m is not None else None,
            depths_m=m["depths_m"] if m is not None else None,
            person_det_idxs=m["person_det_indices"] if m is not None else None,
        )
        cv2.imwrite(str(args.out_dir / f"{p.stem}_vis.jpg"), vis)
        if args.save_npz and m is not None:
            np.savez_compressed(args.out_dir / f"{p.stem}_meshes.npz", **m)
        all_json.append(
            {
                "image": str(p),
                "detections": [
                    {
                        "class_id": int(c),
                        "class_name": CLASS_NAMES[int(c)],
                        "score": round(float(sc), 4),
                        "bbox_xyxy": [round(float(v), 2) for v in b],
                    }
                    for b, sc, c in zip(res["boxes_orig"], res["scores"], res["classes"])
                ],
                "num_3d_meshes": int(len(m["v3d"])) if m is not None else 0,
            }
        )
    (args.out_dir / "predictions.json").write_text(json.dumps(all_json, indent=2), encoding="utf-8")
    print(f"Saved {len(all_json)} inference outputs -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
