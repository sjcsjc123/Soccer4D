#!/usr/bin/env python3
"""Export a single unified SoccerYolo inference checkpoint merging:
  - Frozen base `last.pt` (YOLO11x-P2 4-class detector + BoxGuidedMeshHead 3D SMPL-X)
  - Best trained `self` BallHeightHead (both primary `ball_height_head.*` in `ema` AND
    full 3-seed `ball_height_ensemble` state_dicts inside the same single `.pt` file!)

Verifies 100% bitwise equality of detector + mesh weights and strict loadability via
`build_soccer_yolo(..., enable_mesh=True, enable_ball_height=True)`.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import torch

PKG_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.model import build_soccer_yolo


def _now_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_unified_checkpoint(
    base_checkpoint: Path,
    height_exp_dir: Path,
    output_path: Path,
    *,
    seeds: List[int] = [0, 1, 2],
    weights_key: str = "ema",
) -> Dict[str, Any]:
    base_ck = torch.load(str(base_checkpoint), map_location="cpu", weights_only=False)
    base_sd = dict(base_ck.get(weights_key) or base_ck.get("ema") or base_ck.get("model") or base_ck)
    # Strip any prior ball_height_head keys if present
    base_sd = {k: v for k, v in base_sd.items() if not k.startswith("ball_height_head.")}

    components: List[Dict[str, Any]] = []
    best_single_idx = 0
    best_single_val = float("inf")

    for i, s in enumerate(seeds):
        bp = height_exp_dir / f"seed{s}" / "best.pt"
        rp = height_exp_dir / f"seed{s}" / "result.json"
        if not bp.is_file():
            raise FileNotFoundError(f"Missing ball height checkpoint: {bp}")
        hck = torch.load(str(bp), map_location="cpu", weights_only=False)
        res = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {}
        val_3d = float(res.get("validation", {}).get("error_3d", {}).get("mean", float("inf")))
        if val_3d < best_single_val:
            best_single_val = val_3d
            best_single_idx = i
        components.append(
            {
                "seed": int(s),
                "weight": 1.0 / len(seeds),
                "best_epoch": int(hck.get("epoch", -1)),
                "val_3d_mean_m": val_3d,
                "source_checkpoint": str(bp.resolve()),
                "source_sha256": _sha256_file(bp),
                "state_dict": hck["ball_height_head"],
                "config": hck["config"],
                "fpn_channels": list(hck["fpn_channels"]),
            }
        )

    primary = components[best_single_idx]
    merged_sd = dict(base_sd)
    for k, v in primary["state_dict"].items():
        merged_sd[f"ball_height_head.{k}"] = v

    ens_json_p = height_exp_dir / "ensemble_selection.json"
    ens_meta = json.loads(ens_json_p.read_text(encoding="utf-8")) if ens_json_p.is_file() else None

    payload = {
        "schema_version": 1,
        "created": _now_iso(),
        "arch": base_ck.get("arch", "p2"),
        "input_hw": list(base_ck.get("input_hw", primary["config"]["input_shape"])),
        "base_checkpoint": str(base_checkpoint.resolve()),
        "base_checkpoint_sha256": _sha256_file(base_checkpoint),
        "base_epoch": base_ck.get("epoch"),
        "base_weights_key": weights_key,
        "ball_height_dataset": primary.get("dataset", height_exp_dir.parent.name),
        "ball_height_exp_name": height_exp_dir.name,
        "ball_height_config": primary["config"],
        "ball_height_fpn_channels": primary["fpn_channels"],
        "ball_height_primary_seed": primary["seed"],
        "ball_height_ensemble": [
            {
                "seed": c["seed"],
                "weight": c["weight"],
                "best_epoch": c["best_epoch"],
                "val_3d_mean_m": c["val_3d_mean_m"],
                "source_sha256": c["source_sha256"],
                "state_dict": c["state_dict"],
            }
            for c in components
        ],
        "ball_height_ensemble_metrics": {
            "val_3d_mean_m": ens_meta["validation"]["error_3d"]["mean"] if ens_meta else None,
            "val_height_mae_m": ens_meta["validation"]["height_mae"]["mean"] if ens_meta else None,
            "val_airborne_3d_m": ens_meta["validation"]["airborne_3d"]["mean"] if ens_meta else None,
            "test_3d_mean_m": ens_meta["test"]["error_3d"]["mean"] if (ens_meta and ens_meta.get("test")) else None,
            "test_height_mae_m": ens_meta["test"]["height_mae"]["mean"] if (ens_meta and ens_meta.get("test")) else None,
            "test_airborne_3d_m": ens_meta["test"]["airborne_3d"]["mean"] if (ens_meta and ens_meta.get("test")) else None,
        },
        "ema": merged_sd,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    tmp.replace(output_path)

    # Strict verification: load back via build_soccer_yolo and check bitwise equality of detector + mesh!
    model = build_soccer_yolo(
        arch=payload["arch"],
        checkpoint=output_path,
        enable_mesh=True,
        enable_ball_height=True,
        device="cpu",
        verbose=False,
    )
    loaded_sd = model.state_dict()
    for k, v in base_sd.items():
        assert torch.equal(loaded_sd[k], v), f"Bitwise mismatch on frozen base weight: {k}"
    for k, v in primary["state_dict"].items():
        assert torch.equal(loaded_sd[f"ball_height_head.{k}"], v), f"Bitwise mismatch on ball_height_head.{k}"

    out_sha = _sha256_file(output_path)
    meta = {
        "created": payload["created"],
        "output_path": str(output_path.resolve()),
        "output_sha256": out_sha,
        "output_size_mb": round(output_path.stat().st_size / (1024 ** 2), 2),
        "arch": payload["arch"],
        "input_hw": payload["input_hw"],
        "base_checkpoint": payload["base_checkpoint"],
        "base_epoch": payload["base_epoch"],
        "ball_height_exp_name": payload["ball_height_exp_name"],
        "ball_height_primary_seed": payload["ball_height_primary_seed"],
        "ensemble_seeds": [c["seed"] for c in components],
        "ball_height_config": payload["ball_height_config"],
        "ball_height_ensemble_metrics": payload["ball_height_ensemble_metrics"],
        "bitwise_verified": True,
    }
    meta_path = output_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-checkpoint",
        type=Path,
        default=WORKSPACE_DIR / "outputs/soccer_yolo/yolo11x_p2_hmr_8gpu/last.pt",
    )
    p.add_argument(
        "--height-exp-dir",
        type=Path,
        default=WORKSPACE_DIR / "outputs/soccer_yolo/ball_height/self/full_temporal_fresh25_hybrid",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=WORKSPACE_DIR / "weights/soccer_yolo_unified.pt",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    export_unified_checkpoint(args.base_checkpoint, args.height_exp_dir, args.output, seeds=args.seeds)


if __name__ == "__main__":
    main()
