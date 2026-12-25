#!/usr/bin/env python3
"""YOLOH-V3-aligned trainer & evaluator for SoccerYolo's BallHeightHead.

Freezes 100% of SoccerYolo's detector + 3D human mesh_head (loading from the last-epoch
checkpoint `outputs/soccer_yolo/yolo11x_p2_hmr_8gpu/last.pt`) and trains ONLY the
`BallHeightHead` over cached frozen FPN RoI features.

Prepare the features before training, for example:
  python -m soccer_recon.perception.ball_height_cache --dataset issia_soccer
  python -m soccer_recon.perception.train_ball_height --dataset issia_soccer

Supports:
  - `--dataset self`         (default clean_temporal_fresh25: bs=512, quality_subset=non_rejected)
  - `--dataset issia_soccer` (ISSIA-3D cam3,4,6 train / cam5 val / cam1,2 test, bs=128)
  - Multi-seed training & equal-weight ensemble evaluation (`--seeds 0 1 2`)
  - Auto-resume from `last.pt`, exact V3 `metrics.jsonl`/`status.json`/`result.json`,
    optional `--eval-test`, and optional `--export-merged` unified checkpoint.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import torch

PKG_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

DEFAULT_CACHE_ROOT = WORKSPACE_DIR / "outputs/cache/ball_height"
DEFAULT_LAST_CKPT = WORKSPACE_DIR / "outputs/soccer_yolo/yolo11x_p2_hmr_8gpu/last.pt"

from soccer_recon.perception.ball_height_head import (
    BallHeightHead,
    compute_ball_height_metrics,
    default_ball_height_config,
)

METRIC_KEYS = ("gt", "q", "a", "dz", "cz", "geometry_valid", "score", "candidate_valid")
DEFAULT_OUT_ROOT = WORKSPACE_DIR / "outputs/soccer_yolo/ball_height"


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


def _atomic_torch_save(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


class SplitFeatureStore:
    """Memory-efficient loader for assembled window arrays + indexed frozen per-frame RoI features.

    Automatically places `raw_local`/`raw_scene` on GPU when enough free VRAM exists
    (with >= 3.5 GB safety headroom), otherwise keeps them in CPU RAM and slices per batch.
    """

    def __init__(
        self,
        split_dir: Path,
        device: torch.device,
        *,
        temporal: bool = True,
        load_crops: bool = False,
        crop_mode: str = "frozen_fpn",
        load_scale: bool = False,
        gpu_feature_cache: str = "auto",
    ):
        self.split_dir = Path(split_dir)
        self.asm_dir = self.split_dir / "assembled"
        self.device = device
        self.temporal = bool(temporal)
        self.load_crops = bool(load_crops)
        self.crop_mode = str(crop_mode)
        self.load_scale = bool(load_scale)

        self.manifest = json.loads((self.asm_dir / "manifest.json").read_text(encoding="utf-8"))
        self.feature_manifest = json.loads((self.split_dir / "feature_manifest.json").read_text(encoding="utf-8"))
        self.fpn_channels = tuple(int(c) for c in self.feature_manifest["contract"]["fpn_channels"])
        self.contract_sha = _sha256_file(self.asm_dir / "manifest.json")
        cm_name = "crop_fpn_manifest.json" if self.crop_mode == "frozen_fpn" else "crop_manifest.json"
        crop_manifest_p = self.asm_dir / cm_name
        self.crop_contract_sha = _sha256_file(crop_manifest_p) if crop_manifest_p.is_file() else None

        self.uid = np.load(self.asm_dir / "uid.npy")
        self.sequence = np.load(self.asm_dir / "sequence.npy")
        self.trusted = np.load(self.asm_dir / "trusted.npy").astype(bool)
        self.n = int(len(self.uid))

        # Small assembled arrays live directly on CPU (numpy) + GPU tensors for instant indexing
        small_keys = [
            "window_frames",
            "choices",
            "cur_frame_idx",
            "tracked_box_score",
            "geometry",
            "prior",
            "q",
            "a",
            "dz",
            "cz",
            "geometry_valid",
            "score",
            "candidate_valid",
            "matched",
            "gt",
        ]
        if self.temporal:
            small_keys.extend(["history_geo", "history_valid"])
        if self.load_scale:
            sf_path = self.asm_dir / "scale_features.npy"
            if not sf_path.is_file():
                raise FileNotFoundError(
                    f"Missing {sf_path}. Run soccer_recon.perception.ball_height_cache "
                    "with the same dataset and --stage crops first."
                )
            small_keys.append("scale_features")

        self.np_data: Dict[str, np.ndarray] = {k: np.load(self.asm_dir / f"{k}.npy") for k in small_keys}
        self.gpu_small: Dict[str, torch.Tensor] = {
            k: torch.from_numpy(self.np_data[k]).to(device)
            for k in small_keys
            if k not in ("window_frames", "choices", "cur_frame_idx")
        }
        self.win_frames_np = self.np_data["window_frames"]  # [N, T] int32
        self.choices_np = self.np_data["choices"].astype(np.int64)  # [N, T]
        self.cur_frame_np = self.np_data["cur_frame_idx"]  # [N] int32

        # Large per-frame frozen FPN features: raw_local [N_fr, K, D] fp16, raw_scene [N_fr, Ds] fp16
        raw_local_mm = np.load(self.split_dir / "raw_local.npy", mmap_mode="r")
        raw_scene_mm = np.load(self.split_dir / "raw_scene.npy", mmap_mode="r")
        crops_fpn_mm = None
        crops_pix_mm = None
        if self.load_crops:
            if self.crop_mode in ("frozen_fpn", "hybrid"):
                p_fpn = self.asm_dir / "crop_fpn.npy"
                if not p_fpn.is_file():
                    raise FileNotFoundError(f"Missing {p_fpn}. Run soccer_recon.perception.ball_height_cache "
                                            "with the same dataset and --stage crop_fpn first.")
                crops_fpn_mm = np.load(p_fpn, mmap_mode="r")
            if self.crop_mode in ("lightweight_cnn", "hybrid"):
                p_pix = self.asm_dir / "crops.npy"
                if not p_pix.is_file():
                    raise FileNotFoundError(f"Missing {p_pix}. Run soccer_recon.perception.ball_height_cache "
                                            "with the same dataset and --stage crops first.")
                crops_pix_mm = np.load(p_pix, mmap_mode="r")
        total_bytes = int(
            raw_local_mm.nbytes
            + raw_scene_mm.nbytes
            + (crops_fpn_mm.nbytes if crops_fpn_mm is not None else 0)
            + (crops_pix_mm.nbytes if crops_pix_mm is not None else 0)
        )

        use_gpu_cache = False
        if device.type == "cuda" and gpu_feature_cache != "never":
            free_bytes, _ = torch.cuda.mem_get_info(device)
            headroom = int(6.0 * (1024 ** 3))
            if gpu_feature_cache == "always" or (total_bytes + headroom < free_bytes):
                use_gpu_cache = True

        self.on_gpu = use_gpu_cache
        if use_gpu_cache:
            self.raw_local_t = torch.from_numpy(np.array(raw_local_mm, copy=True)).to(device)
            self.raw_scene_t = torch.from_numpy(np.array(raw_scene_mm, copy=True)).to(device)
            self.crop_fpn_t = torch.from_numpy(np.array(crops_fpn_mm, copy=True)).to(device) if crops_fpn_mm is not None else None
            self.crops_pix_t = torch.from_numpy(np.array(crops_pix_mm, copy=True)).to(device) if crops_pix_mm is not None else None
            self.win_frames_t = torch.from_numpy(self.win_frames_np.astype(np.int64)).to(device)
            self.choices_t = torch.from_numpy(self.choices_np).to(device)
            self.cur_frame_t = torch.from_numpy(self.cur_frame_np.astype(np.int64)).to(device)
            self.raw_local_cpu = None
            self.raw_scene_cpu = None
            self.crop_fpn_cpu = None
            self.crops_pix_cpu = None
        else:
            self.raw_local_cpu = np.array(raw_local_mm, copy=True)
            self.raw_scene_cpu = np.array(raw_scene_mm, copy=True)
            self.crop_fpn_cpu = np.array(crops_fpn_mm, copy=True) if crops_fpn_mm is not None else None
            self.crops_pix_cpu = np.array(crops_pix_mm, copy=True) if crops_pix_mm is not None else None
            self.raw_local_t = None
            self.raw_scene_t = None
            self.crop_fpn_t = None
            self.crops_pix_t = None
            self.win_frames_t = None
            self.choices_t = None
            self.cur_frame_t = None

    def get_batch(self, ix_np: np.ndarray) -> Dict[str, torch.Tensor]:
        ix_t = torch.as_tensor(ix_np, device=self.device, dtype=torch.long)
        batch: Dict[str, torch.Tensor] = {k: v[ix_t] for k, v in self.gpu_small.items()}
        if self.on_gpu:
            assert self.raw_local_t is not None and self.raw_scene_t is not None
            batch["raw_scene"] = self.raw_scene_t[self.cur_frame_t[ix_t]]
            if self.crop_fpn_t is not None:
                batch["crop_fpn"] = self.crop_fpn_t[ix_t]
            if self.crops_pix_t is not None:
                batch["crops"] = self.crops_pix_t[ix_t]
            if self.temporal:
                wf = self.win_frames_t[ix_t]  # [B, T]
                ch = self.choices_t[ix_t]  # [B, T]
                batch["history_raw_local"] = self.raw_local_t[wf, ch]
            else:
                cf = self.cur_frame_t[ix_t]
                ch0 = self.choices_t[ix_t, -1]
                batch["history_raw_local"] = self.raw_local_t[cf, ch0].unsqueeze(1)
        else:
            assert self.raw_local_cpu is not None and self.raw_scene_cpu is not None
            sc_np = self.raw_scene_cpu[self.cur_frame_np[ix_np]]
            batch["raw_scene"] = torch.from_numpy(sc_np).to(self.device, non_blocking=True)
            if self.crop_fpn_cpu is not None:
                batch["crop_fpn"] = torch.from_numpy(self.crop_fpn_cpu[ix_np]).to(self.device, non_blocking=True)
            if self.crops_pix_cpu is not None:
                batch["crops"] = torch.from_numpy(self.crops_pix_cpu[ix_np]).to(self.device, non_blocking=True)
            if self.temporal:
                wf = self.win_frames_np[ix_np]
                ch = self.choices_np[ix_np]
                hl_np = self.raw_local_cpu[wf, ch]
            else:
                cf = self.cur_frame_np[ix_np]
                ch0 = self.choices_np[ix_np, -1]
                hl_np = self.raw_local_cpu[cf, ch0][:, None, :]
            batch["history_raw_local"] = torch.from_numpy(hl_np).to(self.device, non_blocking=True)
        return batch

    def metric_dict(self) -> Dict[str, np.ndarray]:
        return {k: self.np_data[k] for k in METRIC_KEYS}


@torch.inference_mode()
def predict_split(model: BallHeightHead, store: SplitFeatureStore, batch_size: int) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    use_bf16 = store.device.type == "cuda" and model.use_crop_bypass and model.crop_mode in ("lightweight_cnn", "hybrid")
    for start in range(0, store.n, batch_size):
        stop = min(store.n, start + batch_size)
        ix = np.arange(start, stop, dtype=np.int64)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(store.get_batch(ix))
        preds.append(out["height"].float().cpu().numpy())
    return np.concatenate(preds, axis=0) if preds else np.zeros((0,), dtype=np.float32)


def eval_predictions(
    pred_h: np.ndarray,
    store: SplitFeatureStore,
    config: Dict[str, Any],
    subset_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    md = store.metric_dict()
    if subset_mask is None:
        return compute_ball_height_metrics(pred_h, md, config, store.sequence)
    m = np.asarray(subset_mask, dtype=bool)
    return compute_ball_height_metrics(pred_h[m], {k: v[m] for k, v in md.items()}, config, store.sequence[m])


def export_merged_checkpoint(
    base_checkpoint: Path,
    head_checkpoint: Path,
    out_path: Path,
    weights_key: str = "ema",
) -> None:
    """Merge frozen SoccerYolo (`last.pt`) + trained `BallHeightHead` into a single unified checkpoint."""
    base = torch.load(str(base_checkpoint), map_location="cpu", weights_only=False)
    head = torch.load(str(head_checkpoint), map_location="cpu", weights_only=False)
    base_sd = dict(base.get(weights_key) or base.get("ema") or base.get("model") or base)
    for k, v in head["ball_height_head"].items():
        base_sd[f"ball_height_head.{k}"] = v
    payload = {
        "created": _now_iso(),
        "arch": base.get("arch", "p2"),
        "input_hw": base.get("input_hw", head["config"]["input_shape"]),
        "base_checkpoint": str(base_checkpoint.resolve()),
        "base_epoch": base.get("epoch"),
        "ball_height_config": head["config"],
        "ball_height_dataset": head.get("dataset"),
        "ball_height_best_epoch": head.get("best_epoch"),
        "ema": base_sd,
    }
    _atomic_torch_save(out_path, payload)


def train_single_seed(
    *,
    dataset: str,
    name: str,
    seed: int,
    config: Dict[str, Any],
    cache_root: Path,
    out_root: Path,
    base_checkpoint: Path,
    device: torch.device,
    gpu_feature_cache: str = "auto",
    eval_test: bool = False,
    export_merged: bool = False,
) -> Dict[str, Any]:
    run_dir = out_root / dataset / name / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "result.json").is_file():
        print(f"[COMPLETE EXISTS] {run_dir}", flush=True)
        return json.loads((run_dir / "result.json").read_text(encoding="utf-8"))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

    temporal = config["variant"] == "temporal" or bool(config.get("use_temporal", False))
    load_crops = bool(config.get("use_crop_bypass", False))
    crop_mode = str(config.get("crop_mode", "frozen_fpn"))
    load_scale = bool(config.get("use_scale_features", False))
    tr_store = SplitFeatureStore(
        cache_root / "train",
        device,
        temporal=temporal,
        load_crops=load_crops,
        crop_mode=crop_mode,
        load_scale=load_scale,
        gpu_feature_cache=gpu_feature_cache,
    )
    va_store = SplitFeatureStore(
        cache_root / "val",
        device,
        temporal=temporal,
        load_crops=load_crops,
        crop_mode=crop_mode,
        load_scale=load_scale,
        gpu_feature_cache=gpu_feature_cache,
    )
    assert tr_store.fpn_channels == va_store.fpn_channels

    print(
        f"[BallHeight Train] dataset={dataset} name={name} seed={seed} variant={config['variant']} "
        f"loss={config['loss']} det_thr={config['detection_score']} crop_bypass={load_crops}({crop_mode}) scale={load_scale} "
        f"history_geometry={config['history_geometry']} fresh={config['fresh']} "
        f"quality_subset={config.get('quality_subset')} bs={config['batch_size']} lr={config['lr']} "
        f"train_on_gpu={tr_store.on_gpu} val_on_gpu={va_store.on_gpu}",
        flush=True,
    )

    sources = {
        str(p.relative_to(WORKSPACE_DIR)): _sha256_file(p)
        for p in (PKG_DIR / "ball_height_head.py", PKG_DIR / "train_ball_height.py")
        if p.is_file()
    }
    manifest = {
        "created": _now_iso(),
        "dataset": dataset,
        "name": name,
        "seed": int(seed),
        "settings": config,
        "fpn_channels": list(tr_store.fpn_channels),
        "frozen_checkpoint": str(base_checkpoint.resolve()),
        "frozen_checkpoint_sha256": tr_store.feature_manifest["contract"]["checkpoint_sha256"],
        "train_contract": tr_store.contract_sha,
        "val_contract": va_store.contract_sha,
        "train_crop_contract": tr_store.crop_contract_sha if (load_crops or load_scale) else None,
        "val_crop_contract": va_store.crop_contract_sha if (load_crops or load_scale) else None,
        "source_hashes": sources,
    }
    manifest_p = run_dir / "manifest.json"
    if manifest_p.is_file():
        old = json.loads(manifest_p.read_text(encoding="utf-8"))
        for key in ("dataset", "settings", "seed", "source_hashes", "train_contract", "val_contract", "frozen_checkpoint_sha256"):
            if old.get(key) != manifest.get(key):
                raise RuntimeError(f"Existing experiment contract mismatch on {run_dir}: {key}")
    else:
        _atomic_json(manifest_p, manifest)

    model = BallHeightHead(fpn_channels=tr_store.fpn_channels, config=config).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable BallHeightHead params: {n_params/1e3:.1f}K (frozen SoccerYolo detector+mesh untouched!)", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(config["epochs"]),
        eta_min=float(config["lr"]) * 0.1,
    )

    # Exact V3 eligible training mask: matched & candidate_valid & geometry_valid (& trusted if non_rejected)
    eligible = (
        tr_store.np_data["matched"].astype(bool)
        & tr_store.np_data["candidate_valid"].astype(bool)
        & tr_store.np_data["geometry_valid"].astype(bool)
    )
    use_quality = config.get("quality_subset") == "non_rejected"
    if use_quality:
        eligible = eligible & tr_store.trusted
    train_ids = np.flatnonzero(eligible)
    if len(train_ids) == 0:
        raise RuntimeError(f"No eligible training samples for {dataset}! Check cache/matching diagnostics.")
    print(f"  Eligible training centers: {len(train_ids)} / {tr_store.n} (val centers={va_store.n})", flush=True)

    use_val_quality = config.get("selection_subset") == "non_rejected"
    initial_pred = predict_split(model, va_store, int(config["batch_size"]))
    initial_full = eval_predictions(initial_pred, va_store, config)
    initial_qual = eval_predictions(initial_pred, va_store, config, va_store.trusted) if use_val_quality else None
    _atomic_json(run_dir / "initial.json", initial_full)

    best_score = float((initial_qual if use_val_quality else initial_full)["penalized_3d"])
    best_epoch = 0
    first_epoch = 1
    started = time.monotonic()

    def _save_ckpt(path: Path, epoch_num: int) -> None:
        ck = {
            "model": model.state_dict(),
            "ball_height_head": model.state_dict(),
            "fpn_channels": list(tr_store.fpn_channels),
            "dataset": dataset,
            "config": config,
            "epoch": int(epoch_num),
            "best": float(best_score),
            "best_epoch": int(best_epoch),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "manifest": manifest,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        _atomic_torch_save(path, ck)

    last_pt = run_dir / "last.pt"
    best_pt = run_dir / "best.pt"
    if last_pt.is_file():
        ck = torch.load(str(last_pt), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        best_score = float(ck["best"])
        best_epoch = int(ck["best_epoch"])
        first_epoch = int(ck["epoch"]) + 1
        torch.set_rng_state(ck["rng"])
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        print(f"  [Resume] Loaded {last_pt} -> epoch {first_epoch} (best={best_score:.4f} @ ep {best_epoch})", flush=True)
    else:
        _save_ckpt(best_pt, 0)

    bs = int(config["batch_size"])
    epochs = int(config["epochs"])
    patience = int(config["patience"])
    clip_norm = float(config.get("clip_grad_norm", 10.0))
    rng_np = np.random.default_rng(seed + 1000)

    last_ran_epoch = first_epoch - 1
    use_bf16 = device.type == "cuda" and load_crops and crop_mode in ("lightweight_cnn", "hybrid")
    for epoch in range(first_epoch, epochs + 1):
        last_ran_epoch = epoch
        model.train()
        order = train_ids[rng_np.permutation(len(train_ids))]
        total_loss = 0.0
        count = 0
        for start in range(0, len(order), bs):
            ix = order[start : start + bs]
            batch = tr_store.get_batch(ix)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(batch)
            loss = model.compute_loss(out, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(ix)
            count += len(ix)

        scheduler.step()
        val_pred = predict_split(model, va_store, bs)
        val_full = eval_predictions(val_pred, va_store, config)
        val_qual = eval_predictions(val_pred, va_store, config, va_store.trusted) if use_val_quality else None
        score = float((val_qual if use_val_quality else val_full)["penalized_3d"])
        if score < best_score:
            best_score = score
            best_epoch = epoch
            _save_ckpt(best_pt, epoch)
        _save_ckpt(last_pt, epoch)

        row = {
            "state": "training",
            "updated": _now_iso(),
            "epoch": epoch,
            "best_epoch": best_epoch,
            "train_loss": total_loss / max(count, 1),
            "validation": val_full,
            "validation_non_rejected": val_qual,
            "eligible_training_count": int(len(train_ids)),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        _atomic_json(run_dir / "status.json", row)
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "name": name,
                    "seed": seed,
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "loss": round(total_loss / max(count, 1), 4),
                    "val_3d": round(val_full["error_3d"]["mean"] or -1.0, 4),
                    "val_h_mae": round(val_full["height_mae"]["mean"] or -1.0, 4),
                    "val_air": round(val_full["airborne_3d"]["mean"] or -1.0, 4),
                    "f1_1m": round(val_full["f1"]["1.0"]["f1"], 4),
                    "pen_3d": round(score, 4),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if epoch - best_epoch >= patience:
            print(f"  [Early stop] No improvement for {patience} epochs (best_epoch={best_epoch})", flush=True)
            break

    # Final best-model evaluation on val (+ optional test)
    best_ck = torch.load(str(best_pt), map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model"], strict=True)
    val_pred = predict_split(model, va_store, bs)
    val_full = eval_predictions(val_pred, va_store, config)
    val_qual = eval_predictions(val_pred, va_store, config, va_store.trusted) if use_val_quality else None
    np.savez(run_dir / "val_predictions.npz", uid=va_store.uid, height=val_pred)

    test_full = None
    test_qual = None
    if eval_test and (cache_root / "test/assembled/manifest.json").is_file():
        te_store = SplitFeatureStore(
            cache_root / "test",
            device,
            temporal=temporal,
            load_crops=load_crops,
            crop_mode=crop_mode,
            load_scale=load_scale,
            gpu_feature_cache=gpu_feature_cache,
        )
        te_pred = predict_split(model, te_store, bs)
        test_full = eval_predictions(te_pred, te_store, config)
        test_qual = eval_predictions(te_pred, te_store, config, te_store.trusted) if use_val_quality else None
        np.savez(run_dir / "test_predictions.npz", uid=te_store.uid, height=te_pred)
        _atomic_json(run_dir / "test_result.json", {"full": test_full, "non_rejected": test_qual})

    if export_merged and base_checkpoint.is_file():
        merged_path = run_dir / "best_merged_soccer_yolo.pt"
        export_merged_checkpoint(base_checkpoint, best_pt, merged_path)
        print(f"  Exported unified SoccerYolo+BallHeight checkpoint -> {merged_path}", flush=True)

    report = {
        "state": "complete",
        "updated": _now_iso(),
        "dataset": dataset,
        "name": name,
        "seed": int(seed),
        "config": config,
        "trainable_params": int(n_params),
        "best_epoch": int(best_ck["epoch"]),
        "last_epoch": int(last_ran_epoch),
        "validation": val_full,
        "validation_non_rejected": val_qual,
        "test": test_full,
        "test_non_rejected": test_qual,
        "eligible_training_count": int(len(train_ids)),
        "initial": initial_full,
        "initial_non_rejected": initial_qual,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    _atomic_json(run_dir / "result.json", report)
    _atomic_json(run_dir / "status.json", report)
    return report


def evaluate_seed_ensemble(
    *,
    dataset: str,
    name: str,
    seeds: Sequence[int],
    config: Dict[str, Any],
    cache_root: Path,
    out_root: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute equal-weight multi-seed ensemble metrics (matching YOLOH V3 `selected/selection.json`)."""
    exp_dir = out_root / dataset / name
    temporal = config["variant"] == "temporal" or bool(config.get("use_temporal", False))
    use_val_quality = config.get("selection_subset") == "non_rejected"

    components = []
    val_preds = []
    test_preds = []
    for s in seeds:
        sdir = exp_dir / f"seed{s}"
        bp = sdir / "best.pt"
        components.append(
            {
                "seed": int(s),
                "checkpoint": str(bp.resolve()),
                "checkpoint_sha256": _sha256_file(bp),
                "weight": 1.0 / len(seeds),
            }
        )
        vp = np.load(sdir / "val_predictions.npz")
        val_preds.append(vp["height"])
        tp_path = sdir / "test_predictions.npz"
        if tp_path.is_file():
            test_preds.append(np.load(tp_path)["height"])

    va_store = SplitFeatureStore(cache_root / "val", device, temporal=temporal, gpu_feature_cache="never")
    ens_val_h = np.mean(val_preds, axis=0)
    val_full = eval_predictions(ens_val_h, va_store, config)
    val_qual = eval_predictions(ens_val_h, va_store, config, va_store.trusted) if use_val_quality else None

    test_full = None
    test_qual = None
    if len(test_preds) == len(seeds) and (cache_root / "test/assembled/manifest.json").is_file():
        te_store = SplitFeatureStore(cache_root / "test", device, temporal=temporal, gpu_feature_cache="never")
        ens_te_h = np.mean(test_preds, axis=0)
        test_full = eval_predictions(ens_te_h, te_store, config)
        test_qual = eval_predictions(ens_te_h, te_store, config, te_store.trusted) if use_val_quality else None

    selection = {
        "created": _now_iso(),
        "locked": True,
        "dataset": dataset,
        "name": name,
        "components": components,
        "validation": val_full,
        "validation_non_rejected": val_qual,
        "test": test_full,
        "test_non_rejected": test_qual,
    }
    _atomic_json(exp_dir / "ensemble_selection.json", selection)
    print(
        f"[Ensemble {dataset}/{name} ({len(seeds)} seeds)] "
        f"val_3d={val_full['error_3d']['mean']:.4f}m val_h_mae={val_full['height_mae']['mean']:.4f}m "
        f"val_air={val_full['airborne_3d']['mean']:.4f}m f1_1m={val_full['f1']['1.0']['f1']:.4f}"
        + (
            f" | test_3d={test_full['error_3d']['mean']:.4f}m test_h_mae={test_full['height_mae']['mean']:.4f}m "
            f"test_air={test_full['airborne_3d']['mean']:.4f}m test_f1_1m={test_full['f1']['1.0']['f1']:.4f}"
            if test_full is not None and test_full["error_3d"]["mean"] is not None
            else ""
        ),
        flush=True,
    )
    return selection


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["self", "issia_soccer"], required=True)
    p.add_argument("--name", type=str, default="clean_temporal_fresh25_cropfpn")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_LAST_CKPT)
    p.add_argument("--cache-root", type=Path, default=None)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--settings", type=str, default="{}")
    p.add_argument("--config-file", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--detection-score", type=float, default=None)
    p.add_argument("--variant", choices=["visual", "geometry", "temporal"], default=None)
    p.add_argument("--loss", choices=["mae3d", "height_l1", "huber01"], default=None)
    p.add_argument("--history-geometry", action="store_true", help="Enable historical camera geometry (default False like clean_temporal_fresh25)")
    p.add_argument("--crop-mode", choices=["frozen_fpn", "lightweight_cnn", "hybrid"], default=None)
    p.add_argument("--no-crop-bypass", action="store_true", help="Disable crop bypass branch")
    p.add_argument("--no-scale-features", action="store_true", help="Disable 16-dim analytic camera scale cues")
    p.add_argument("--no-crop-aug", action="store_true", help="Disable crop training augmentation")
    p.add_argument("--full-subset", action="store_true", help="Train/select on full centers instead of non_rejected quality subset on self")
    p.add_argument("--gpu-feature-cache", choices=["auto", "always", "never"], default="auto")
    p.add_argument("--eval-test", action="store_true", help="Evaluate best.pt on test split after training")
    p.add_argument("--export-merged", action="store_true", help="Also save merged SoccerYolo+BallHeight checkpoint")
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    cfg = default_ball_height_config()
    # Dataset-appropriate defaults (100% aligned with YOLOH V3 clean_temporal_fresh25)
    if args.dataset == "self":
        cfg["batch_size"] = 512
        cfg["quality_subset"] = None if args.full_subset else "non_rejected"
        cfg["selection_subset"] = None if args.full_subset else "non_rejected"
    else:
        cfg["batch_size"] = 128
        cfg["quality_subset"] = None
        cfg["selection_subset"] = None

    if args.config_file is not None:
        cfg.update(json.loads(args.config_file.read_text(encoding="utf-8")))
    if args.settings:
        cfg.update(json.loads(args.settings))
    if args.batch_size is not None:
        cfg["batch_size"] = int(args.batch_size)
    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)
    if args.patience is not None:
        cfg["patience"] = int(args.patience)
    if args.lr is not None:
        cfg["lr"] = float(args.lr)
    if args.detection_score is not None:
        cfg["detection_score"] = float(args.detection_score)
    if args.variant is not None:
        cfg["variant"] = args.variant
        cfg["use_temporal"] = args.variant == "temporal"
    if args.loss is not None:
        cfg["loss"] = args.loss
    if args.history_geometry:
        cfg["history_geometry"] = True
    if args.crop_mode is not None:
        cfg["crop_mode"] = args.crop_mode
        if args.crop_mode == "lightweight_cnn":
            cfg["crop_output_size"] = 96
    if args.no_crop_bypass:
        cfg["use_crop_bypass"] = False
    if args.no_scale_features:
        cfg["use_scale_features"] = False
    if args.no_crop_aug:
        cfg["crop_aug"] = False

    cache_root = args.cache_root if args.cache_root is not None else (DEFAULT_CACHE_ROOT / args.dataset)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for seed in args.seeds:
        train_single_seed(
            dataset=args.dataset,
            name=args.name,
            seed=int(seed),
            config=cfg,
            cache_root=cache_root,
            out_root=args.out_root,
            base_checkpoint=args.checkpoint,
            device=device,
            gpu_feature_cache=args.gpu_feature_cache,
            eval_test=args.eval_test,
            export_merged=args.export_merged,
        )

    if len(args.seeds) > 1:
        evaluate_seed_ensemble(
            dataset=args.dataset,
            name=args.name,
            seeds=args.seeds,
            config=cfg,
            cache_root=cache_root,
            out_root=args.out_root,
            device=device,
        )


if __name__ == "__main__":
    main()
