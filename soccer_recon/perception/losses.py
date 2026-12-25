"""Multi-task losses for soccer_yolo:
1. SoccerDetectionLoss:
   - Ultralytics v8DetectionLoss (TaskAlignedAssigner + CIoU + DFL + BCE)
   - Class-weighted BCE boosting rare/small soccer classes: [ball=2.5, player=1.0, goalkeeper=2.0, referee=1.8]
   - Small-ball Normalized Wasserstein Distance (NWD) auxiliary regression loss on ball foreground anchors
     for smooth, non-vanishing localization gradients on 6-12px broadcast soccer balls.
2. SoccerMeshLoss (WorldPose ONLY, person classes {player, goalkeeper, referee} ONLY):
   - Scale-invariant log-depth loss: SmoothL1(log(Z_pred) - log(Z_gt))
   - Scale-invariant relative 3D pelvis translation loss: |t_pred - t_gt| / Z_gt
   - Metric 3D pelvis translation loss (meters)
   - Box-height-normalized 2D joint reprojection loss (|j2d_pred - j2d_gt| / gt_box_h)
   - Box-height-normalized 2D projected mesh bbox & height consistency loss (prevents giant/tiny meshes!)
   - Pelvis-relative 3D joint loss (MPJPE, 22 body joints) + vertex loss (PVE, 10,475 vertices)
   - 22-joint rotation matrix loss + 10D SMPL-X betas loss + mild betas L2 regularization
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

WORKSPACE_DIR = Path(__file__).resolve().parents[2]
ULTRA_REPO_DIR = WORKSPACE_DIR / "third_party/ultralytics"
if ULTRA_REPO_DIR.is_dir() and str(ULTRA_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(ULTRA_REPO_DIR))

from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors

from .geometry import NUM_BODY_JOINTS, PelvisSMPLXLayer, smplx_gt_forward
from .model import BALL_CLASS_ID


def normalized_wasserstein_distance_loss(
    pred_xyxy: torch.Tensor,
    target_xyxy: torch.Tensor,
    const_c: float = 12.0,
) -> torch.Tensor:
    """Normalized Gaussian Wasserstein Distance loss (1 - NWD) for tiny objects (soccer ball).

    Args:
        pred_xyxy, target_xyxy: [M, 4] pixel xyxy boxes
        const_c: scale constant in pixels (12.0 matches typical 8-14px ball size at 1280px)
    """
    px = 0.5 * (pred_xyxy[:, 0] + pred_xyxy[:, 2])
    py = 0.5 * (pred_xyxy[:, 1] + pred_xyxy[:, 3])
    pw = (pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp(min=1e-3)
    ph = (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp(min=1e-3)

    gx = 0.5 * (target_xyxy[:, 0] + target_xyxy[:, 2])
    gy = 0.5 * (target_xyxy[:, 1] + target_xyxy[:, 3])
    gw = (target_xyxy[:, 2] - target_xyxy[:, 0]).clamp(min=1e-3)
    gh = (target_xyxy[:, 3] - target_xyxy[:, 1]).clamp(min=1e-3)

    w2_sq = (px - gx).pow(2) + (py - gy).pow(2) + 0.25 * ((pw - gw).pow(2) + (ph - gh).pow(2))
    w2 = torch.sqrt(w2_sq + 1e-7)
    nwd = torch.exp(-w2 / float(const_c))
    return 1.0 - nwd


class SoccerDetectionLoss(v8DetectionLoss):
    """Batch-size-invariant YOLO11x detection loss with class weights + tiny-ball NWD loss."""

    def __init__(
        self,
        det_model: nn.Module,
        box_gain: float = 7.5,
        cls_gain: float = 0.5,
        dfl_gain: float = 1.5,
        ball_nwd_gain: float = 2.0,
        ball_nwd_c: float = 12.0,
        class_weights: Sequence[float] = (2.5, 1.0, 2.0, 1.8),
        tal_topk: int = 10,
    ):
        det_model.args = SimpleNamespace(box=float(box_gain), cls=float(cls_gain), dfl=float(dfl_gain))
        det_model.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        super().__init__(det_model, tal_topk=tal_topk)
        self.ball_nwd_gain = float(ball_nwd_gain)
        self.ball_nwd_c = float(ball_nwd_c)

    def to(self, device: torch.device | str) -> "SoccerDetectionLoss":
        dev = torch.device(device)
        self.device = dev
        self.stride = self.stride.to(dev)
        self.proj = self.proj.to(dev)
        self.bbox_loss = self.bbox_loss.to(dev)
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(dev)
        return self

    def __call__(
        self,
        preds: Dict[str, torch.Tensor] | Tuple[torch.Tensor, Dict[str, torch.Tensor]],
        batch: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        parsed = self.parse_output(preds)
        pred_dev = parsed["boxes"].device
        if self.device != pred_dev:
            self.to(pred_dev)

        # Standard v8DetectionLoss (box, cls, dfl) — already mean-normalized per image!
        (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor), loss_vec, _ = (
            self.get_assigned_targets_and_loss(parsed, batch)
        )

        # Tiny-ball Normalized Wasserstein Distance auxiliary loss on ball foreground anchors
        loss_ball_nwd = parsed["boxes"].new_zeros(())
        if self.ball_nwd_gain > 0.0 and bool(fg_mask.any()):
            pred_distri = parsed["boxes"].permute(0, 2, 1).contiguous()
            pred_bboxes_px = self.bbox_decode(anchor_points, pred_distri) * stride_tensor  # [B, A, 4]

            # Recover GT class for each assigned foreground anchor
            batch_size = pred_distri.shape[0]
            imgsz = (
                torch.tensor(parsed["feats"][0].shape[2:], device=self.device, dtype=pred_distri.dtype)
                * self.stride[0]
            )
            targets = torch.cat(
                (batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), dim=1
            )
            targets_pad = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels = targets_pad[..., 0].long()  # [B, max_gt]
            if gt_labels.shape[1] > 0:
                assigned_cls = gt_labels.gather(1, target_gt_idx.clamp(min=0, max=gt_labels.shape[1] - 1))
                ball_fg = fg_mask & (assigned_cls == BALL_CLASS_ID)
                if bool(ball_fg.any()):
                    nwd_per = normalized_wasserstein_distance_loss(
                        pred_bboxes_px[ball_fg].float(),
                        target_bboxes[ball_fg].float(),
                        const_c=self.ball_nwd_c,
                    )
                    loss_ball_nwd = nwd_per.mean() * self.ball_nwd_gain

        total_det = loss_vec[0] + loss_vec[1] + loss_vec[2] + loss_ball_nwd
        stats = {
            "det_total": float(total_det.detach()),
            "det_box": float(loss_vec[0].detach()),
            "det_cls": float(loss_vec[1].detach()),
            "det_dfl": float(loss_vec[2].detach()),
            "det_ball_nwd": float(loss_ball_nwd.detach()),
        }
        return total_det, stats


class SoccerMeshLoss(nn.Module):
    """Balanced, scale-consistent 3D SMPL-X mesh loss for WorldPose person instances.

    Addresses all depth & scale weighting flaws of YOLO_HMR:
    - Scale-invariant log-depth loss (no fn/f shrinking on telephoto cameras)
    - Depth-normalized 3D translation loss + metric pelvis translation loss
    - Box-height-normalized 2D joint AND 2D mesh-bbox reprojection consistency losses
      (directly enforces exact 2D mesh scale at every depth, eliminating giant/tiny meshes!)
    - Pelvis-relative 3D MPJPE (22 joints) + PVE (10,475 vertices) + rotmat + betas + prior reg
    """

    def __init__(
        self,
        w_logz: float = 15.0,
        w_transl_rel: float = 15.0,
        w_transl_m: float = 0.5,
        w_j2d_norm: float = 10.0,
        w_box2d_norm: float = 8.0,
        w_j3d: float = 50.0,
        w_v3d: float = 50.0,
        w_rotmat: float = 1.0,
        w_betas: float = 1.0,
        w_betas_reg: float = 0.01,
    ):
        super().__init__()
        self.w_logz = float(w_logz)
        self.w_transl_rel = float(w_transl_rel)
        self.w_transl_m = float(w_transl_m)
        self.w_j2d_norm = float(w_j2d_norm)
        self.w_box2d_norm = float(w_box2d_norm)
        self.w_j3d = float(w_j3d)
        self.w_v3d = float(w_v3d)
        self.w_rotmat = float(w_rotmat)
        self.w_betas = float(w_betas)
        self.w_betas_reg = float(w_betas_reg)

    def forward(
        self,
        mesh_out: Optional[Dict[str, torch.Tensor]],
        smpl_layer: PelvisSMPLXLayer,
        gt_root: torch.Tensor,
        gt_body: torch.Tensor,
        gt_betas: torch.Tensor,
        gt_transl: torch.Tensor,
        K_det: torch.Tensor,
        k_det: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
        """Compute 3D mesh supervision loss for 1-to-1 aligned WorldPose person instances.

        Args:
            mesh_out: output dict from BoxGuidedMeshHead (N people)
            gt_root:  [N, 3], gt_body: [N, 63], gt_betas: [N, 10], gt_transl: [N, 3]
            K_det:    [N, 3, 3] pinhole intrinsics in input coordinates
            k_det:    [N, 2] optional radial distortion
        """
        if not mesh_out or gt_betas.numel() == 0:
            return None, {}

        dev = mesh_out["v3d"].device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            gt = smplx_gt_forward(
                smpl_layer=smpl_layer,
                root_pose=gt_root.to(dev),
                body_pose=gt_body.to(dev),
                betas=gt_betas.to(dev),
                transl=gt_transl.to(dev),
                K=K_det.to(dev),
                k_dist=k_det.to(dev) if k_det is not None else None,
            )

            pred_pelvis = mesh_out["transl_pelvis"]  # [N, 3]
            gt_pelvis = gt["pelvis"]                 # [N, 3]
            z_pred = pred_pelvis[:, 2].clamp(min=1e-2)
            z_gt = gt_pelvis[:, 2].clamp(min=1e-2)

            # 1. Scale-invariant log-depth loss (independent of focal length & distance!)
            l_logz = F.smooth_l1_loss(torch.log(z_pred), torch.log(z_gt), beta=0.05)

            # 2. Relative 3D pelvis translation loss (error / Z_gt) + metric L1 (meters)
            l_transl_rel = ((pred_pelvis - gt_pelvis).abs() / z_gt.unsqueeze(-1)).sum(dim=-1).mean()
            l_transl_m = F.smooth_l1_loss(pred_pelvis, gt_pelvis, beta=0.5, reduction="none").sum(dim=-1).mean()

            # 3. Pelvis-relative 3D joint (22 body joints) & vertex (10,475 verts) errors (meters)
            l_j3d = (mesh_out["j3d_rel"][:, :NUM_BODY_JOINTS] - gt["j3d_rel"][:, :NUM_BODY_JOINTS]).abs().sum(dim=-1).mean()
            l_v3d = (mesh_out["v3d_rel"] - gt["v3d_rel"]).abs().sum(dim=-1).mean()

            # 4. Pose rotation matrix (22 body joints) & shape (10 betas) losses
            l_rotmat = (mesh_out["rotmat"] - gt["rotmat"]).abs().sum(dim=(1, 2, 3)).mean() / float(NUM_BODY_JOINTS)
            l_betas = (mesh_out["betas"] - gt["betas"]).abs().mean()
            l_betas_reg = (mesh_out["betas"] ** 2).mean()

            # 5. Box-height-normalized 2D joint reprojection & 2D mesh-bbox consistency losses
            # Normalize by GT undistorted 2D mesh height so close and distant players have equal scale pressure!
            gt_ubox = gt["ubox_gt"]  # [N, 4]
            gt_h = (gt_ubox[:, 3] - gt_ubox[:, 1]).clamp(min=8.0)  # [N]

            l_j2d_norm = (
                (mesh_out["j2d"][:, :NUM_BODY_JOINTS] - gt["j2d"][:, :NUM_BODY_JOINTS]).abs().sum(dim=-1).mean(dim=-1)
                / gt_h
            ).mean()

            pred_v2d = mesh_out["v2d"]
            pred_ubox = torch.cat([pred_v2d.min(dim=1).values, pred_v2d.max(dim=1).values], dim=-1)  # [N, 4]
            pred_h = (pred_ubox[:, 3] - pred_ubox[:, 1]).clamp(min=1.0)
            l_box_edges = ((pred_ubox - gt_ubox).abs().mean(dim=-1) / gt_h).mean()
            l_box_scale = torch.log((pred_h / gt_h).clamp(min=0.1, max=10.0)).abs().mean()
            l_box2d_norm = l_box_edges + l_box_scale

            total = (
                self.w_logz * l_logz
                + self.w_transl_rel * l_transl_rel
                + self.w_transl_m * l_transl_m
                + self.w_j2d_norm * l_j2d_norm
                + self.w_box2d_norm * l_box2d_norm
                + self.w_j3d * l_j3d
                + self.w_v3d * l_v3d
                + self.w_rotmat * l_rotmat
                + self.w_betas * l_betas
                + self.w_betas_reg * l_betas_reg
            )

            # Diagnostic metrics (detached)
            with torch.no_grad():
                mpjpe_mm = (
                    torch.linalg.vector_norm(
                        mesh_out["j3d_rel"][:, :NUM_BODY_JOINTS] - gt["j3d_rel"][:, :NUM_BODY_JOINTS], dim=-1
                    ).mean()
                    * 1000.0
                )
                depth_err_m = (z_pred - z_gt).abs().mean()
                scale_2d_ratio = (pred_h / gt_h).mean()

        stats = {
            "mesh_total": float(total.detach()),
            "mesh_logz": float(l_logz.detach()),
            "mesh_transl_rel": float(l_transl_rel.detach()),
            "mesh_transl_m": float(l_transl_m.detach()),
            "mesh_j2d_norm": float(l_j2d_norm.detach()),
            "mesh_box2d_norm": float(l_box2d_norm.detach()),
            "mesh_j3d": float(l_j3d.detach()),
            "mesh_v3d": float(l_v3d.detach()),
            "mesh_rotmat": float(l_rotmat.detach()),
            "mesh_betas": float(l_betas.detach()),
            "mesh_mpjpe_mm": float(mpjpe_mm),
            "mesh_depth_err_m": float(depth_err_m),
            "mesh_2d_h_ratio": float(scale_2d_ratio),
        }
        return total, stats
