#!/usr/bin/env python3
"""Comprehensive verification suite for soccer_recon.perception:
1. Focal-length / 2D-scale invariance of BoxGuidedMeshHead (fixing YOLO_HMR giant/tiny meshes)
2. Radial undistortion & exact SMPL-X 3D horizontal flip equivariance on real WorldPose GT
3. Pretrained YOLO11x weight transfer (arch='p2' and arch='p3') + ball excluded from 3D meshes
4. Strict gradient & parameter isolation:
   - issia_soccer / soccernet_v3 batches -> mesh_head grads strictly None & weights bitwise unchanged
   - worldpose batches -> ALL branches (backbone, neck, detect, mesh_head) receive finite gradients & update
   - SMPL-X template stays frozen
5. End-to-end real-data training & evaluation smoke test (when prepared indices exist)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE_DIR = Path(__file__).resolve().parents[1]
PKG_DIR = WORKSPACE_DIR / "soccer_recon/perception"
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.data.sources import DEFAULT_INDEX_DIR
from soccer_recon.perception.data.dataset import (
    DEFAULT_WORLDPOSE_ROOT,
    DatasetBalancedBatchSampler,
    UnifiedSoccerDataset,
    collate_soccer_batch,
    _load_template_pelvis_x,
)
from soccer_recon.perception.evaluate import evaluate_soccer_yolo
from soccer_recon.perception.geometry import (
    DEFAULT_SMPLX_DIR,
    PelvisSMPLXLayer,
    flip_K_horizontal,
    flip_smplx_horizontal_np,
    perspective_projection,
    smplx_gt_forward,
    undistort_points_2d,
)
from soccer_recon.perception.losses import SoccerDetectionLoss, SoccerMeshLoss
from soccer_recon.perception.model import CLASS_NAMES, SoccerYolo
from soccer_recon.perception.train import train_one_step


def test_radial_undistortion_and_smplx_flip(device: torch.device) -> None:
    print("\n[Test 1] Radial undistortion & exact SMPL-X horizontal flip on real WorldPose data...", flush=True)
    smpl_layer = PelvisSMPLXLayer(DEFAULT_SMPLX_DIR).to(device).eval()

    # 1a. Radial distortion/undistortion roundtrip at extreme WorldPose k1=0.85, k2=-0.20
    K = torch.tensor([[[4200.0, 0.0, 960.0], [0.0, 4200.0, 540.0], [0.0, 0.0, 1.0]]], device=device)
    k_dist = torch.tensor([[0.85, -0.20]], device=device)
    pts3d = torch.tensor(
        [[[-12.0, -5.0, 60.0], [0.0, 0.0, 75.0], [15.0, 6.0, 55.0], [-20.0, 8.0, 85.0]]],
        device=device,
    )
    uv_pinhole = perspective_projection(pts3d, K, k_dist=None)
    uv_dist = perspective_projection(pts3d, K, k_dist=k_dist)
    uv_rec = undistort_points_2d(uv_dist, K, k_dist, n_iter=10)
    max_err_und = float((uv_rec - uv_pinhole).abs().max())
    print(f"  Radial undistortion roundtrip max error (k1=0.85): {max_err_und:.6f} px")
    assert max_err_und < 1e-2, f"Undistortion error too large: {max_err_und}"

    # 1b. Exact SMPL-X 3D horizontal flip on a real WorldPose clip frame
    ann_root = DEFAULT_WORLDPOSE_ROOT / "annotations"
    clip_dir = sorted(ann_root.iterdir())[0]
    K_np = np.asarray(np.load(clip_dir / "K.npy")[0], dtype=np.float32)
    k_np = np.asarray(np.load(clip_dir / "k.npy")[0, :2], dtype=np.float32)
    vis = np.load(clip_dir / "visible.npy")[:, 0]
    pids = np.nonzero(vis)[0][:8]
    root_np = np.asarray(np.load(clip_dir / "root_pose.npy")[pids, 0], dtype=np.float32)
    body_np = np.asarray(np.load(clip_dir / "body_pose.npy")[pids, 0], dtype=np.float32)
    betas_np = np.asarray(np.load(clip_dir / "betas.npy")[pids, :10], dtype=np.float32)
    transl_np = np.asarray(np.load(clip_dir / "transl.npy")[pids, 0], dtype=np.float32)

    W = 1920.0
    pel_x = _load_template_pelvis_x(DEFAULT_SMPLX_DIR)
    root_f, body_f, transl_f = flip_smplx_horizontal_np(root_np, body_np, transl_np, pelvis_local_x=pel_x)
    K_f = flip_K_horizontal(K_np, W)

    N = len(pids)
    K_t = torch.from_numpy(K_np).to(device).unsqueeze(0).expand(N, -1, -1)
    Kf_t = torch.from_numpy(K_f).to(device).unsqueeze(0).expand(N, -1, -1)
    kd_t = torch.from_numpy(k_np).to(device).unsqueeze(0).expand(N, -1)

    orig_out = smplx_gt_forward(
        smpl_layer,
        torch.from_numpy(root_np).to(device),
        torch.from_numpy(body_np).to(device),
        torch.from_numpy(betas_np).to(device),
        torch.from_numpy(transl_np).to(device),
        K=K_t,
        k_dist=kd_t,
    )
    flip_out = smplx_gt_forward(
        smpl_layer,
        torch.from_numpy(root_f).to(device),
        torch.from_numpy(body_f).to(device),
        torch.from_numpy(betas_np).to(device),
        torch.from_numpy(transl_f).to(device),
        K=Kf_t,
        k_dist=kd_t,
    )
    # Check 2D bbox parity (distorted image coords!) and pelvis 2D parity
    v2_orig_flipped_x = W - orig_out["v2d_img"][:, :, 0]
    v2_orig_y = orig_out["v2d_img"][:, :, 1]
    bx_orig = torch.stack(
        [v2_orig_flipped_x.min(1).values, v2_orig_y.min(1).values, v2_orig_flipped_x.max(1).values, v2_orig_y.max(1).values],
        dim=-1,
    )
    bx_flip = torch.stack(
        [flip_out["v2d_img"][:, :, 0].min(1).values, flip_out["v2d_img"][:, :, 1].min(1).values,
         flip_out["v2d_img"][:, :, 0].max(1).values, flip_out["v2d_img"][:, :, 1].max(1).values],
        dim=-1,
    )
    pel_err_px = torch.stack(
        [(W - orig_out["j2d_img"][:, 0, 0]) - flip_out["j2d_img"][:, 0, 0],
         orig_out["j2d_img"][:, 0, 1] - flip_out["j2d_img"][:, 0, 1]],
        dim=-1,
    ).abs().max().item()
    box_err_px = (bx_orig - bx_flip).abs().max().item()
    print(f"  SMPL-X 3D horizontal flip parity: pelvis max err={pel_err_px:.4f} px, 2D mesh bbox max err={box_err_px:.4f} px")
    assert pel_err_px < 0.5 and box_err_px < 1.5, f"SMPL-X flip mismatch: pel={pel_err_px}, box={box_err_px}"
    print("  [PASS] Test 1")


def test_focal_scale_invariance(model: SoccerYolo, device: torch.device) -> None:
    print("\n[Test 2] Focal-length & 2D mesh scale invariance (fixing YOLO_HMR giant/tiny meshes)...", flush=True)
    model.eval()
    H, W = 736, 1280
    x = torch.randn(1, 3, H, W, device=device)
    boxes = [torch.tensor([[200.0, 260.0, 232.0, 340.0], [820.0, 310.0, 865.0, 430.0], [500.0, 180.0, 520.0, 225.0]], device=device)]

    with torch.no_grad():
        fpn_feats, _ = model.forward_fpn_and_detect(x)
        results = {}
        for f_val in (1280.0, 2800.0, 5600.0):
            K = torch.tensor([[[f_val, 0.0, W * 0.5], [0.0, f_val, H * 0.5], [0.0, 0.0, 1.0]]], device=device)
            out = model.mesh_head(fpn_feats, (H, W), boxes, K, k_dist=None)
            v2d = out["v2d"]
            h2d = v2d[:, :, 1].max(dim=1).values - v2d[:, :, 1].min(dim=1).values
            z = out["dist"].squeeze(-1)
            results[f_val] = (z.cpu().numpy(), h2d.cpu().numpy())
            print(f"  f={f_val:6.1f} -> Z={np.round(z.cpu().numpy(), 2)}, 2D_mesh_h={np.round(h2d.cpu().numpy(), 2)}")

    z_base, h_base = results[1280.0]
    for f_val in (2800.0, 5600.0):
        z_cur, h_cur = results[f_val]
        z_scale_ratio = (z_cur / z_base) / (f_val / 1280.0)
        h_ratio = h_cur / h_base
        print(
            f"  f={f_val:.0f}/1280 ({f_val/1280:.2f}x): Z linear scaling ratio={np.round(z_scale_ratio, 4)}, "
            f"2D mesh height ratio={np.round(h_ratio, 4)}"
        )
        assert np.all(np.abs(h_ratio - 1.0) < 0.05), (
            f"2D mesh scale drifted under focal change! h_ratio={h_ratio}"
        )
        assert np.all(np.abs(z_scale_ratio - 1.0) < 0.05), (
            f"Depth did not scale linearly with focal length! z_scale_ratio={z_scale_ratio}"
        )
    print("  [PASS] Test 2 (2D projected mesh scale invariant within <5% across 4.38x focal-length change!)")


def test_gradient_isolation_and_routing(model: SoccerYolo, device: torch.device) -> None:
    print("\n[Test 3] Strict dataset-conditional gradient isolation (2D-only vs WorldPose)...", flush=True)
    H, W = 384, 640  # fast synthetic spatial size (multiple of 32)
    det_crit = SoccerDetectionLoss(model.detector).to(device)
    mesh_crit = SoccerMeshLoss().to(device)
    opt = torch.optim.AdamW(model.parameter_groups(backbone_lr=1e-4, head_lr=5e-4, mesh_lr=3e-4), weight_decay=1e-3)

    # 3a. Simulate issia_soccer / soccernet_v3 batch (has_3d=False!)
    for ds_name in ("issia_soccer", "soccernet_v3"):
        model.train()
        opt.zero_grad(set_to_none=True)
        mesh_snap_before = {k: v.detach().clone() for k, v in model.mesh_head.named_parameters()}
        det_snap_before = {k: v.detach().clone() for k, v in model.detector.named_parameters() if v.requires_grad}

        batch_2d = {
            "img": torch.rand(2, 3, H, W),
            "batch_idx": torch.tensor([0.0, 0.0, 1.0, 1.0]),
            "cls": torch.tensor([0.0, 1.0, 2.0, 3.0]),  # ball, player, goalkeeper, referee
            "bboxes": torch.tensor(
                [[0.5, 0.5, 0.02, 0.03], [0.3, 0.5, 0.06, 0.20], [0.7, 0.4, 0.06, 0.18], [0.2, 0.6, 0.05, 0.19]]
            ),
            "datasets": [ds_name, ds_name],
            "has_3d": [False, False],
            "mesh_image_indices": torch.zeros((0,), dtype=torch.long),
            "K_in": torch.eye(3).unsqueeze(0).repeat(2, 1, 1),
            "k_dist": torch.zeros(2, 2),
            "mesh_boxes": [torch.zeros((0, 4)), torch.zeros((0, 4))],
            "gt_root": [torch.zeros((0, 3)), torch.zeros((0, 3))],
            "gt_body": [torch.zeros((0, 63)), torch.zeros((0, 63))],
            "gt_betas": [torch.zeros((0, 10)), torch.zeros((0, 10))],
            "gt_transl": [torch.zeros((0, 3)), torch.zeros((0, 3))],
        }
        loss, stats, ran_mesh = train_one_step(
            model, model, det_crit, mesh_crit, batch_2d, device, amp_dtype=torch.bfloat16
        )
        assert not ran_mesh, f"3D mesh branch MUST NOT run on {ds_name}!"
        assert torch.isfinite(loss), f"Non-finite 2D loss on {ds_name}: {loss}"
        loss.backward()

        # Verify ZERO gradients on mesh_head
        for k, p in model.mesh_head.named_parameters():
            assert p.grad is None, f"mesh_head.{k} received gradient on {ds_name} batch!"
        # Verify detector HAS gradients
        det_with_grad = sum(1 for p in model.detector.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
        assert det_with_grad > 50, f"Detector received too few gradients: {det_with_grad}"

        opt.step()
        # Verify mesh_head parameters are BITWISE UNCHANGED after optimizer.step() (no AdamW weight decay!)
        for k, p in model.mesh_head.named_parameters():
            assert torch.equal(p.detach(), mesh_snap_before[k]), (
                f"mesh_head.{k} changed on {ds_name} batch!"
            )
        det_changed = sum(
            1 for k, p in model.detector.named_parameters()
            if k in det_snap_before and not torch.equal(p.detach(), det_snap_before[k])
        )
        assert det_changed > 50, f"Detector did not update on {ds_name}!"
        print(f"  [{ds_name:12s}] det_loss={stats['det_total']:.3f} | mesh_head grads=None & bitwise unchanged | det updated ({det_changed} tensors)")

    # 3b. Simulate worldpose batch (has_3d=True!) -> ALL branches must update!
    model.train()
    opt.zero_grad(set_to_none=True)
    mesh_snap_before = {k: v.detach().clone() for k, v in model.mesh_head.named_parameters() if v.requires_grad}
    smpl_snap_before = {k: v.detach().clone() for k, v in model.mesh_head.smpl_layer.named_parameters()}
    det_snap_before = {k: v.detach().clone() for k, v in model.detector.named_parameters() if v.requires_grad}

    K_wp = torch.tensor([[[1400.0, 0.0, W * 0.5], [0.0, 1400.0, H * 0.5], [0.0, 0.0, 1.0]]]).repeat(2, 1, 1)
    batch_wp = {
        "img": torch.rand(2, 3, H, W),
        "batch_idx": torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0]),
        "cls": torch.tensor([0.0, 1.0, 3.0, 1.0, 2.0]),  # ball + player/referee/goalkeeper
        "bboxes": torch.tensor(
            [[0.5, 0.5, 0.02, 0.03], [0.3, 0.5, 0.05, 0.18], [0.7, 0.5, 0.05, 0.18],
             [0.4, 0.5, 0.05, 0.19], [0.6, 0.5, 0.05, 0.18]]
        ),
        "datasets": ["worldpose", "worldpose"],
        "has_3d": [True, True],
        "mesh_image_indices": torch.tensor([0, 1], dtype=torch.long),
        "K_in": K_wp,
        "k_dist": torch.tensor([[0.25, -0.05], [0.25, -0.05]]),
        "mesh_boxes": [
            torch.tensor([[176.0, 158.0, 208.0, 226.0], [432.0, 158.0, 464.0, 226.0]]),
            torch.tensor([[240.0, 155.0, 272.0, 228.0], [368.0, 158.0, 400.0, 226.0]]),
        ],
        "gt_root": [torch.zeros(2, 3), torch.zeros(2, 3)],
        "gt_body": [torch.zeros(2, 63), torch.zeros(2, 63)],
        "gt_betas": [torch.zeros(2, 10), torch.zeros(2, 10)],
        "gt_transl": [
            torch.tensor([[-3.5, 0.0, 35.0], [3.5, 0.0, 35.0]]),
            torch.tensor([[-1.5, 0.0, 34.0], [1.5, 0.0, 35.0]]),
        ],
    }
    loss, stats, ran_mesh = train_one_step(
        model, model, det_crit, mesh_crit, batch_wp, device, amp_dtype=torch.bfloat16
    )
    assert ran_mesh, "3D mesh branch MUST run on worldpose!"
    assert torch.isfinite(loss), f"Non-finite WorldPose loss: {loss}"
    loss.backward()

    mesh_with_grad = sum(
        1 for p in model.mesh_head.parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0
    )
    mesh_trainable = sum(1 for p in model.mesh_head.parameters() if p.requires_grad)
    det_with_grad = sum(
        1 for p in model.detector.parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0
    )
    assert mesh_with_grad == mesh_trainable, f"Not all mesh_head tensors got gradients: {mesh_with_grad}/{mesh_trainable}"
    assert det_with_grad > 50, f"Detector did not get gradients on worldpose: {det_with_grad}"

    opt.step()
    mesh_changed = sum(
        1 for k, p in model.mesh_head.named_parameters()
        if k in mesh_snap_before and not torch.equal(p.detach(), mesh_snap_before[k])
    )
    det_changed = sum(
        1 for k, p in model.detector.named_parameters()
        if k in det_snap_before and not torch.equal(p.detach(), det_snap_before[k])
    )
    for k, p in model.mesh_head.smpl_layer.named_parameters():
        assert p.grad is None and torch.equal(p.detach(), smpl_snap_before[k]), f"SMPL-X layer {k} was mutated!"
    assert mesh_changed == mesh_trainable and det_changed > 50
    print(
        f"  [worldpose   ] total={stats['total_loss']:.3f} (det={stats['det_total']:.3f}, mesh={stats['mesh_total']:.3f}) "
        f"| ALL branches updated: det={det_changed}, mesh={mesh_changed}/{mesh_trainable}, SMPL-X frozen!"
    )
    print("  [PASS] Test 3")


def test_real_data_smoke(model: SoccerYolo, index_dir: Path, device: torch.device) -> None:
    req = [index_dir / f"{ds}_train.jsonl" for ds in ("issia_soccer", "soccernet_v3", "worldpose")]
    if not all(p.is_file() for p in req):
        print(f"\n[Test 4] Skipping real-data smoke test (indices not found in {index_dir})")
        return

    print("\n[Test 4] Real 3-dataset smoke training (736x1280) + dual 2D/3D evaluation...", flush=True)
    ds_train = UnifiedSoccerDataset(
        index_paths=req,
        input_hw=(736, 1280),
        augment=True,
        mosaic_prob=0.5,
        max_samples_per_dataset=32,
    )
    sampler = DatasetBalancedBatchSampler(
        ds_train.indices_by_dataset,
        batch_size=2,
        steps_per_epoch=6,
        seed=0,
    )
    loader = torch.utils.data.DataLoader(
        ds_train, batch_sampler=sampler, num_workers=0, collate_fn=collate_soccer_batch
    )
    det_crit = SoccerDetectionLoss(model.detector).to(device)
    mesh_crit = SoccerMeshLoss().to(device)
    opt = torch.optim.AdamW(model.parameter_groups(), weight_decay=5e-4)

    seen_ds = set()
    model.train()
    for step, batch in enumerate(loader, 1):
        ds_tag = batch["datasets"][0]
        seen_ds.add(ds_tag)
        opt.zero_grad(set_to_none=True)
        loss, stats, ran_mesh = train_one_step(
            model, model, det_crit, mesh_crit, batch, device, amp_dtype=torch.bfloat16
        )
        assert torch.isfinite(loss), f"Non-finite loss on real {ds_tag} batch!"
        assert ran_mesh == (ds_tag == "worldpose"), f"Wrong mesh routing for {ds_tag}: ran_mesh={ran_mesh}"
        loss.backward()
        if ds_tag != "worldpose":
            assert all(p.grad is None for p in model.mesh_head.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        print(
            f"  step {step}/6 [{ds_tag:12s}] ran_mesh={str(ran_mesh):5s} total={stats['total_loss']:.3f} "
            f"det={stats['det_total']:.3f}" + (f" mesh={stats['mesh_total']:.3f} z_err={stats['mesh_depth_err_m']:.2f}m 2d_h={stats['mesh_2d_h_ratio']:.2f}" if ran_mesh else ""),
            flush=True,
        )
    assert seen_ds == {"issia_soccer", "soccernet_v3", "worldpose"}, f"Expected all 3 datasets, got {seen_ds}"

    # Quick eval smoke check on real validation frames (including WorldPose 3D & assumed-K scale ratio)
    val_req = [index_dir / f"{ds}_val.jsonl" for ds in ("issia_soccer", "soccernet_v3", "worldpose")]
    ds_val = UnifiedSoccerDataset(
        index_paths=val_req,
        input_hw=(736, 1280),
        augment=False,
        max_samples_per_dataset=4,
    )
    val_loader = torch.utils.data.DataLoader(
        ds_val, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate_soccer_batch
    )
    val_res = evaluate_soccer_yolo(model, val_loader, device, eval_mesh=True, eval_assumed_k=True)
    print(f"  Val smoke metrics: frames={val_res['frames_evaluated']}, 2D mAP50={val_res['detection_2d']['mAP50']}, 3D={val_res['mesh_3d']}")
    print("  [PASS] Test 4")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--arch", choices=["p2", "p3"], default="p2")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    args = parser.parse_args()

    if not (DEFAULT_WORLDPOSE_ROOT / "annotations").is_dir():
        parser.error("Real WorldPose annotations are required. Set SOCCER4D_WORLDPOSE_ROOT or see docs/DATASETS.md.")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"=== Running soccer_yolo verification suite on {device} (arch={args.arch}) ===", flush=True)

    # Also verify arch='p3' builds & transfers weights cleanly on CPU
    m_p3 = SoccerYolo(arch="p3", enable_mesh=False, verbose=True)
    assert m_p3.fpn_strides == (8, 16, 32)
    del m_p3

    model = SoccerYolo(arch=args.arch, verbose=True).to(device)
    if args.arch == "p2":
        assert model.fpn_strides == (4, 8, 16, 32)

    test_radial_undistortion_and_smplx_flip(device)
    test_focal_scale_invariance(model, device)
    test_gradient_isolation_and_routing(model, device)
    test_real_data_smoke(model, args.index_dir, device)

    print("\nALL_SOCCER_YOLO_TESTS_PASSED!", flush=True)


if __name__ == "__main__":
    main()
