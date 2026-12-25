#!/usr/bin/env python3
"""Joint multi-dataset trainer for soccer_yolo (single-GPU or multi-GPU torchrun DDP).

Strict multi-dataset branch routing (as required):
- Batches from `issia_soccer` or `soccernet_v3`:
    * 3D mesh branch (`model.mesh_head`) is NOT executed and receives ZERO gradients (`grad is None`).
    * Only YOLO11x backbone + neck + 4-class detection head are updated.
- Batches from `worldpose`:
    * BOTH 4-class 2D detection loss AND 3D SMPL-X mesh loss are computed.
    * ALL branches (YOLO11x backbone, neck, 4-class detection head, AND 3D mesh head) are updated jointly!

Usage (single GPU):
  python -m soccer_recon.perception.train --run-dir outputs/soccer_yolo/exp1 --device cuda:0

Usage (8-GPU DDP):
  torchrun --nproc_per_node=8 -m soccer_recon.perception.train --run-dir outputs/soccer_yolo/exp1
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import timedelta
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

PKG_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.data.sources import DEFAULT_INDEX_DIR
from soccer_recon.perception.data.dataset import (
    DatasetBalancedBatchSampler,
    UnifiedSoccerDataset,
    collate_soccer_batch,
)
from soccer_recon.perception.evaluate import evaluate_soccer_yolo
from soccer_recon.perception.losses import SoccerDetectionLoss, SoccerMeshLoss
from soccer_recon.perception.model import DEFAULT_YOLO11X_PT, SoccerYolo


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _setup_ddp(device_arg: str) -> Tuple[bool, int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=60))
        return True, rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device(device_arg if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return False, 0, 1, 0, dev


def _cleanup_ddp(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


class ModelEMA:
    """Exponential Moving Average of trainable parameters & buffers (matching Ultralytics EMA)."""

    def __init__(self, model: SoccerYolo, decay: float = 0.9995, tau: float = 2000.0):
        self.ema = deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay_target = float(decay)
        self.tau = float(tau)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: SoccerYolo) -> None:
        self.updates += 1
        d = self.decay_target * (1.0 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def _lr_factor(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.01) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


def _atomic_save(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def train_one_step(
    model: torch.nn.Module,
    raw_model: SoccerYolo,
    det_criterion: SoccerDetectionLoss,
    mesh_criterion: SoccerMeshLoss,
    batch: Dict[str, Any],
    device: torch.device,
    *,
    amp_dtype: Optional[torch.dtype],
    mesh_loss_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float], bool]:
    """Run one forward + loss step with strict dataset-conditional 3D mesh routing.

    Returns:
        total_loss, stats_dict, ran_mesh_branch (bool)
    """
    imgs = batch["img"].to(device, non_blocking=True)
    mesh_idxs = batch["mesh_image_indices"]  # ONLY WorldPose samples with visible 3D persons!
    has_worldpose_3d = (
        raw_model.mesh_head is not None
        and mesh_idxs.numel() > 0
        and all(batch["datasets"][i] == "worldpose" for i in mesh_idxs.tolist())
    )

    if has_worldpose_3d:
        wp_boxes = [batch["mesh_boxes"][i].to(device, non_blocking=True) for i in mesh_idxs.tolist()]
        wp_K = batch["K_in"][mesh_idxs].to(device, non_blocking=True)
        wp_k = batch["k_dist"][mesh_idxs].to(device, non_blocking=True)
        gt_root = torch.cat([batch["gt_root"][i] for i in mesh_idxs.tolist()], dim=0)
        gt_body = torch.cat([batch["gt_body"][i] for i in mesh_idxs.tolist()], dim=0)
        gt_betas = torch.cat([batch["gt_betas"][i] for i in mesh_idxs.tolist()], dim=0)
        gt_transl = torch.cat([batch["gt_transl"][i] for i in mesh_idxs.tolist()], dim=0)
    else:
        wp_boxes = None
        wp_K = None
        wp_k = None
        gt_root = gt_body = gt_betas = gt_transl = None

    use_amp = amp_dtype is not None and device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = model(
            imgs,
            run_mesh=has_worldpose_3d,
            mesh_image_indices=mesh_idxs.to(device) if has_worldpose_3d else None,
            mesh_boxes_list=wp_boxes,
            K_in=wp_K,
            k_dist=wp_k,
        )
        det_loss, det_stats = det_criterion(out["det_out"], batch)

    total_loss = det_loss.float()
    stats = dict(det_stats)
    ran_mesh = False

    if has_worldpose_3d and out["mesh_out"]:
        mesh_out = out["mesh_out"]
        mesh_loss, mesh_stats = mesh_criterion(
            mesh_out=mesh_out,
            smpl_layer=raw_model.mesh_head.smpl_layer,
            gt_root=gt_root,
            gt_body=gt_body,
            gt_betas=gt_betas,
            gt_transl=gt_transl,
            K_det=mesh_out["K_det"],
            k_det=mesh_out["k_det"],
        )
        if mesh_loss is not None:
            total_loss = total_loss + float(mesh_loss_weight) * mesh_loss
            stats.update(mesh_stats)
            ran_mesh = True

    stats["total_loss"] = float(total_loss.detach())
    stats["ran_mesh"] = float(ran_mesh)
    return total_loss, stats, ran_mesh


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=WORKSPACE_DIR / "outputs/soccer_yolo/exp1")
    p.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    p.add_argument("--arch", choices=["p2", "p3"], default="p2")
    p.add_argument("--pretrained-yolo11x", type=Path, default=DEFAULT_YOLO11X_PT)
    p.add_argument("--img-h", type=int, default=736)
    p.add_argument("--img-w", type=int, default=1280)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--steps-per-epoch", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=2, help="Per-GPU batch size")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=5e-4)
    p.add_argument("--mesh-lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=float, default=2.0)
    p.add_argument("--close-mosaic", type=int, default=8)
    p.add_argument("--mosaic-prob", type=float, default=0.5)
    p.add_argument("--mesh-loss-weight", type=float, default=0.25)
    p.add_argument("--w-worldpose", type=float, default=0.50)
    p.add_argument("--w-soccernet", type=float, default=0.35)
    p.add_argument("--w-issia", type=float, default=0.15)
    p.add_argument("--amp", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--val-max-batches", type=int, default=150, help="Cap val batches per epoch (None/0 for full)")
    p.add_argument("--val-iou", type=float, default=0.50, help="NMS IoU threshold during validation")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-samples-per-dataset", type=int, default=None, help="Debug cap for fast smoke tests")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    is_ddp, rank, world_size, local_rank, device = _setup_ddp(args.device)
    is_main = rank == 0
    _seed_everything(args.seed + rank)

    try:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        train_indices = [
            args.index_dir / "issia_soccer_train.jsonl",
            args.index_dir / "soccernet_v3_train.jsonl",
            args.index_dir / "worldpose_train.jsonl",
        ]
        val_indices = [
            args.index_dir / "issia_soccer_val.jsonl",
            args.index_dir / "soccernet_v3_val.jsonl",
            args.index_dir / "worldpose_val.jsonl",
        ]

        train_ds = UnifiedSoccerDataset(
            index_paths=train_indices,
            input_hw=(args.img_h, args.img_w),
            augment=True,
            mosaic_prob=args.mosaic_prob,
            max_samples_per_dataset=args.max_samples_per_dataset,
        )
        val_ds = UnifiedSoccerDataset(
            index_paths=val_indices,
            input_hw=(args.img_h, args.img_w),
            augment=False,
            max_samples_per_dataset=args.max_samples_per_dataset,
        )

        ds_weights = {
            "worldpose": args.w_worldpose,
            "soccernet_v3": args.w_soccernet,
            "issia_soccer": args.w_issia,
        }
        batch_sampler = DatasetBalancedBatchSampler(
            train_ds.indices_by_dataset,
            batch_size=args.batch_size,
            dataset_weights=ds_weights,
            steps_per_epoch=args.steps_per_epoch,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=collate_soccer_batch,
            persistent_workers=args.num_workers > 0,
        )
        # Build stratified validation subset when val_max_batches > 0 so ALL 3 datasets
        # (issia_soccer, soccernet_v3, worldpose 3D) are evaluated every epoch!
        if args.val_max_batches and args.val_max_batches > 0:
            total_val_imgs = args.val_max_batches * args.batch_size
            ds_names_val = sorted(val_ds.indices_by_dataset.keys())
            per_ds_quota = max(1, total_val_imgs // max(len(ds_names_val), 1))
            strat_indices: List[int] = []
            for dn in ds_names_val:
                pool = val_ds.indices_by_dataset[dn]
                if len(pool) <= per_ds_quota:
                    strat_indices.extend(pool)
                else:
                    picks = np.linspace(0, len(pool) - 1, per_ds_quota, dtype=int).tolist()
                    strat_indices.extend(pool[i] for i in picks)
            val_eval_ds: torch.utils.data.Dataset = torch.utils.data.Subset(val_ds, strat_indices)
        else:
            val_eval_ds = val_ds

        val_loader = DataLoader(
            val_eval_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=max(1, args.num_workers // 2) if args.num_workers > 0 else 0,
            pin_memory=True,
            collate_fn=collate_soccer_batch,
        )

        if is_main and not args.resume and args.pretrained_yolo11x and not args.pretrained_yolo11x.is_file():
            print(f"Training without pretrained weights. Missing {args.pretrained_yolo11x}.", flush=True)

        raw_model = SoccerYolo(
            arch=args.arch,
            pretrained_yolo11x=args.pretrained_yolo11x if not args.resume else None,
            verbose=is_main,
        ).to(device)

        # Create EMA BEFORE converting detector BN -> SyncBatchNorm so EMA stays standard
        # BatchNorm2d (safe for single-rank validation and single-GPU checkpoint loading).
        ema = ModelEMA(raw_model) if is_main else None

        if is_ddp and args.batch_size <= 4:
            raw_model.detector = torch.nn.SyncBatchNorm.convert_sync_batchnorm(raw_model.detector)

        det_criterion = SoccerDetectionLoss(raw_model.detector).to(device)
        mesh_criterion = SoccerMeshLoss().to(device)

        param_groups = raw_model.parameter_groups(
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            mesh_lr=args.mesh_lr,
            weight_decay=args.weight_decay,
        )
        base_lrs = [g["lr"] for g in param_groups]
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.amp]
        scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16" and device.type == "cuda"))

        start_epoch = 0
        global_step = 0
        best_fitness = -1e9
        last_pt = args.run_dir / "last.pt"
        if args.resume and last_pt.is_file():
            ck = torch.load(str(last_pt), map_location="cpu", weights_only=False)
            raw_model.load_state_dict(ck["model"], strict=True)
            optimizer.load_state_dict(ck["optimizer"])
            if ema is not None and "ema" in ck:
                ema.ema.load_state_dict(ck["ema"], strict=True)
                ema.updates = int(ck.get("ema_updates", 0))
            start_epoch = int(ck["epoch"]) + 1
            global_step = int(ck.get("global_step", 0))
            best_fitness = float(ck.get("best_fitness", -1e9))
            if is_main:
                print(f"[Resume] Loaded {last_pt} -> starting epoch {start_epoch}", flush=True)

        model: torch.nn.Module = raw_model
        if is_ddp:
            model = DDP(
                raw_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
            )

        total_opt_steps = max(1, (args.epochs * len(train_loader)) // max(args.grad_accum, 1))
        warmup_opt_steps = int(args.warmup_epochs * len(train_loader) / max(args.grad_accum, 1))

        if is_main:
            n_det_params = sum(p.numel() for p in raw_model.detector.parameters() if p.requires_grad)
            n_mesh_params = sum(p.numel() for p in raw_model.mesh_head.parameters() if p.requires_grad)
            cfg_dump = {
                **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "world_size": world_size,
                "detector_trainable_params": n_det_params,
                "mesh_head_trainable_params": n_mesh_params,
                "train_counts": {k: len(v) for k, v in train_ds.indices_by_dataset.items()},
                "val_counts": {k: len(v) for k, v in val_ds.indices_by_dataset.items()},
            }
            (args.run_dir / "config.json").write_text(json.dumps(cfg_dump, indent=2), encoding="utf-8")
            print(
                f"[SoccerYolo Train] arch={args.arch} imgsz=({args.img_h},{args.img_w}) "
                f"det_params={n_det_params/1e6:.2f}M mesh_params={n_mesh_params/1e6:.2f}M "
                f"world_size={world_size} amp={args.amp}",
                flush=True,
            )

        for epoch in range(start_epoch, args.epochs):
            batch_sampler.set_epoch(epoch)
            # Close mosaic for final epochs (matching SoccerNet-v3D / Ultralytics recipe)
            if args.close_mosaic > 0 and epoch >= (args.epochs - args.close_mosaic):
                train_ds.set_mosaic_prob(0.0)
            else:
                train_ds.set_mosaic_prob(args.mosaic_prob)

            model.train()
            if raw_model.mesh_head is not None:
                raw_model.mesh_head.smpl_layer.eval()

            optimizer.zero_grad(set_to_none=True)
            t_ep = time.monotonic()
            running: Dict[str, float] = {}
            running_cnt: Dict[str, int] = {}
            window_ran_mesh = False

            for step_in_ep, batch in enumerate(train_loader, start=1):
                ds_tag = batch["datasets"][0]
                is_accum_boundary = (step_in_ep % args.grad_accum == 0) or (step_in_ep == len(train_loader))

                loss, stats, ran_mesh = train_one_step(
                    model=model,
                    raw_model=raw_model,
                    det_criterion=det_criterion,
                    mesh_criterion=mesh_criterion,
                    batch=batch,
                    device=device,
                    amp_dtype=amp_dtype,
                    mesh_loss_weight=args.mesh_loss_weight,
                )
                if is_ddp:
                    rm_t = torch.tensor(int(ran_mesh), device=device, dtype=torch.int32)
                    dist.all_reduce(rm_t, op=dist.ReduceOp.MAX)
                    ran_mesh_global = bool(rm_t.item() > 0)
                else:
                    ran_mesh_global = ran_mesh
                window_ran_mesh = window_ran_mesh or ran_mesh_global

                scaled_loss = loss / float(args.grad_accum)
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                if is_accum_boundary:
                    # In DDP with find_unused_parameters=True, PyTorch writes zero tensors into
                    # unused mesh_head grads on 2D-only steps; clear them to None so AdamW never
                    # applies weight decay or momentum updates to mesh_head on issia/soccernet steps!
                    if not window_ran_mesh and raw_model.mesh_head is not None:
                        for p in raw_model.mesh_head.parameters():
                            p.grad = None

                    factor = _lr_factor(global_step, total_opt_steps, warmup_opt_steps)
                    for g, blr in zip(optimizer.param_groups, base_lrs):
                        g["lr"] = blr * factor
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in raw_model.parameters() if p.grad is not None], args.grad_clip
                        )
                    if scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    window_ran_mesh = False
                    global_step += 1
                    if ema is not None:
                        ema.update(raw_model)

                for k, v in stats.items():
                    running[k] = running.get(k, 0.0) + v
                    running_cnt[k] = running_cnt.get(k, 0) + 1

                if is_main and (step_in_ep == 1 or step_in_ep % args.log_every == 0 or step_in_ep == len(train_loader)):
                    avg = {k: running[k] / max(running_cnt[k], 1) for k in running}
                    dt = max(time.monotonic() - t_ep, 1e-3)
                    ips = step_in_ep * args.batch_size * world_size / dt
                    mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                    msg = (
                        f"Ep {epoch+1:02d}/{args.epochs} [{step_in_ep:4d}/{len(train_loader)}] "
                        f"ds={ds_tag:12s} | det={avg.get('det_total',0):.3f} "
                        f"(box={avg.get('det_box',0):.2f} cls={avg.get('det_cls',0):.2f} nwd={avg.get('det_ball_nwd',0):.2f})"
                    )
                    if "mesh_total" in avg:
                        msg += (
                            f" | mesh={avg['mesh_total']:.3f} "
                            f"(mpjpe={avg.get('mesh_mpjpe_mm',0):.1f}mm z_err={avg.get('mesh_depth_err_m',0):.2f}m "
                            f"2d_h={avg.get('mesh_2d_h_ratio',0):.2f})"
                        )
                    msg += f" | {ips:.1f} img/s | mem={mem_gb:.2f}GB"
                    print(msg, flush=True)

            if is_ddp:
                dist.barrier()

            if is_main:
                eval_model = ema.ema if ema is not None else raw_model
                val_res = evaluate_soccer_yolo(
                    eval_model,
                    val_loader,
                    device=device,
                    iou_thres=args.val_iou,
                    max_batches=None,
                )
                map50 = val_res["detection_2d"]["mAP50"]
                map50_95 = val_res["detection_2d"]["mAP50_95"]
                person_ap50 = val_res["detection_2d"]["person_merged"]["ap50"]
                ball_ap50 = val_res["detection_2d"]["ball"]["ap50"]
                mpjpe_mm = val_res["mesh_3d"].get("mpjpe_mm")
                # Combined fitness: rewards both 2D mAP + ball AP + low 3D MPJPE
                fitness = 0.5 * map50 + 0.3 * ball_ap50 - (0.002 * mpjpe_mm if mpjpe_mm is not None else 0.0)

                record = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "train_avg": {k: round(running[k] / max(running_cnt[k], 1), 4) for k in running},
                    "val": val_res,
                    "fitness": round(fitness, 5),
                }
                with (args.run_dir / "history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(record, ensure_ascii=False) + "\n")

                print(
                    f"=== Epoch {epoch+1}/{args.epochs} Val | mAP50={map50:.4f} mAP50:95={map50_95:.4f} "
                    f"person_AP50={person_ap50:.4f} ball_AP50={ball_ap50:.4f} "
                    f"| 3D={val_res['mesh_3d']} | fitness={fitness:.4f} ===",
                    flush=True,
                )

                ckpt_last = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "arch": args.arch,
                    "input_hw": [args.img_h, args.img_w],
                    "model": raw_model.state_dict(),
                    "ema": ema.ema.state_dict() if ema is not None else raw_model.state_dict(),
                    "ema_updates": ema.updates if ema is not None else 0,
                    "optimizer": optimizer.state_dict(),
                    "best_fitness": max(best_fitness, fitness),
                    "val_metrics": val_res,
                }
                _atomic_save(last_pt, ckpt_last)
                if fitness > best_fitness:
                    best_fitness = fitness
                    ckpt_best = {
                        "epoch": epoch,
                        "global_step": global_step,
                        "arch": args.arch,
                        "input_hw": [args.img_h, args.img_w],
                        "ema": ckpt_last["ema"],
                        "best_fitness": best_fitness,
                        "val_metrics": val_res,
                    }
                    _atomic_save(args.run_dir / "best.pt", ckpt_best)

            if is_ddp:
                dist.barrier()
    finally:
        _cleanup_ddp(is_ddp)


if __name__ == "__main__":
    main()
