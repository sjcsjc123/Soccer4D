"""Box-Guided Multi-Scale RoI Transformer 3D SMPL-X Mesh Head for soccer_yolo.

Architecture highlights:
1. Multi-scale RoIAlign (7x7) over YOLO11x high-resolution FPN pyramid ([P2, P3, P4] or [P3, P4, P5])
   with 1.10x context expansion -> crisp spatial limb/posture tokens even for distant 30px players
   (5x higher spatial resolution than DINOv2-ViT-L/14 @ 896 used in YOLO_HMR).
2. Dual-context Transformer Decoder:
   - Spatial Cross-Attention: each player token attends to its own 49 (7x7) RoI visual tokens.
   - Inter-Player Self-Attention: all players in the same frame exchange global field/scale context.
3. Focal-Invariant Depth Branch (fixing YOLO_HMR's giant/tiny mesh depth bug):
   - Analytical pinhole depth prior: Z_prior = (fy * H_ref) / ubh (using undistorted box height).
   - Dedicated focal-free depth residual head predicting `delta_log_z = max_log_z * tanh(...)`
     purely from RoI visual posture + aspect ratio `log(ubw/ubh)` + predicted body pose/shape,
     so 2D projected mesh scale is invariant even when camera focal length is unknown at inference!
   - Pelvis 2D center residual `(delta_u, delta_v)` relative to undistorted box center.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from .geometry import (
    DEFAULT_H_REF_M,
    DEFAULT_MEAN_PARAMS,
    DEFAULT_SMPLX_DIR,
    NUM_BODY_JOINTS,
    FourierRayEncoding,
    PelvisSMPLXLayer,
    compute_box_depth_prior,
    rot6d_to_rotmat,
    undistort_boxes_xyxy,
)


class _CrossAttentionBlock(nn.Module):
    """PreNorm Cross-Attention from per-person query [N, 1, D] to spatial RoI tokens [N, K, D]."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        out, _ = self.attn(qn, kvn, kvn, need_weights=False)
        q = q + out
        q = q + self.ff(self.norm_ff(q))
        return q


class _InterPlayerSelfAttentionBlock(nn.Module):
    """PreNorm Self-Attention across all players in the same frame [B, N_max, D] with padding mask."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        # key_padding_mask: [B, N_max], True where padded (invalid)
        xn = self.norm1(x)
        out, _ = self.attn(xn, xn, xn, key_padding_mask=key_padding_mask, need_weights=False)
        # Zero out padded positions to prevent NaNs or drift
        valid = (~key_padding_mask).unsqueeze(-1).to(x.dtype)
        x = (x + out) * valid
        x = (x + self.ff(self.norm2(x))) * valid
        return x


def _pack_by_image(
    tokens: torch.Tensor,
    batch_indices: torch.Tensor,
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """Pack ragged [N_total, D] person tokens into padded [B_nonempty, N_max, D] for inter-player attention."""
    per_img_pos: List[torch.Tensor] = []
    counts: List[int] = []
    for b in range(batch_size):
        pos = (batch_indices == b).nonzero(as_tuple=True)[0]
        if pos.numel() > 0:
            per_img_pos.append(pos)
            counts.append(int(pos.numel()))
    max_n = max(counts)
    d = tokens.shape[-1]
    padded = tokens.new_zeros((len(per_img_pos), max_n, d))
    pad_mask = torch.ones((len(per_img_pos), max_n), device=tokens.device, dtype=torch.bool)
    for row_i, pos in enumerate(per_img_pos):
        c = pos.numel()
        padded[row_i, :c] = tokens[pos]
        pad_mask[row_i, :c] = False
    return padded, pad_mask, per_img_pos


def _unpack_by_image(
    padded: torch.Tensor,
    per_img_pos: List[torch.Tensor],
    n_total: int,
) -> torch.Tensor:
    out = padded.new_empty((n_total, padded.shape[-1]))
    for row_i, pos in enumerate(per_img_pos):
        out[pos] = padded[row_i, : pos.numel()]
    return out


class BoxGuidedMeshHead(nn.Module):
    """Unified YOLO11x-native 3D SMPL-X Mesh Head for players, goalkeepers, and referees."""

    def __init__(
        self,
        fpn_channels: Sequence[int],
        fpn_strides: Sequence[int],
        roi_size: int = 7,
        roi_expand: float = 1.10,
        d_roi: int = 256,
        d_model: int = 512,
        depth: int = 3,
        num_heads: int = 8,
        dropout: float = 0.0,
        num_betas: int = 10,
        h_ref_m: float = DEFAULT_H_REF_M,
        max_delta_log_z: float = 1.0,
        max_delta_uv: float = 0.5,
        smplx_dir: Path | str = DEFAULT_SMPLX_DIR,
        mean_params_path: Path | str = DEFAULT_MEAN_PARAMS,
    ):
        super().__init__()
        self.fpn_channels = tuple(int(c) for c in fpn_channels)
        self.fpn_strides = tuple(int(s) for s in fpn_strides)
        # Use up to 3 highest-resolution levels for RoIAlign ([P2, P3, P4] or [P3, P4, P5])
        self.num_roi_levels = min(3, len(self.fpn_channels))
        self.roi_size = int(roi_size)
        self.roi_expand = float(roi_expand)
        self.d_roi = int(d_roi)
        self.d_model = int(d_model)
        self.num_betas = int(num_betas)
        self.n_pose_params = NUM_BODY_JOINTS * 6  # 22 * 6 = 132
        self.h_ref_m = float(h_ref_m)
        self.max_delta_log_z = float(max_delta_log_z)
        self.max_delta_uv = float(max_delta_uv)

        # 1. Multi-scale FPN projections for RoIAlign
        self.level_projs = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(c, d_roi, kernel_size=1, bias=False),
                nn.GroupNorm(16, d_roi),
                nn.SiLU(inplace=True),
            )
            for c in self.fpn_channels[: self.num_roi_levels]
        )
        # Fuse concatenated multi-scale 7x7 RoIs -> d_model spatial tokens
        self.roi_fuse = nn.Sequential(
            nn.Conv2d(d_roi * self.num_roi_levels, d_model, kernel_size=1, bias=False),
            nn.GroupNorm(32, d_model),
            nn.SiLU(inplace=True),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, d_model),
            nn.SiLU(inplace=True),
        )
        # Learned 2D spatial positional encoding for 7x7 RoI tokens
        self.roi_pos_embed = nn.Parameter(torch.randn(1, roi_size * roi_size, d_model) * 0.02)

        # Global scene context from coarsest FPN level (P5/32)
        self.scene_proj = nn.Sequential(
            nn.Linear(self.fpn_channels[-1], d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 2. Geometric encoders
        # (a) Focal-free box appearance geometry (safe for depth residual under ANY focal length!)
        #     [ucx/W - 0.5, ucy/H - 0.5, ubw/W, ubh/H, log(ubw/ubh)] -> 5 dims
        self.box_geom_dim = 5
        self.box_geom_mlp = nn.Sequential(
            nn.Linear(self.box_geom_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )
        # (b) CLIFF camera ray encoding (for global orientation / perspective pose cues)
        self.ray_enc = FourierRayEncoding(num_bands=8, max_freq=16.0)
        #     [ray_fourier (34), ang_w, ang_h] -> 36 dims
        self.ray_mlp = nn.Sequential(
            nn.Linear(self.ray_enc.out_dim + 2, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )

        # 3. Query initializers
        # Visual-only posture query (STRICTLY focal-invariant -> drives depth residual + pelvis offset!)
        self.vis_query_init = nn.Sequential(
            nn.Linear(d_model * 2 + 128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Pose/Shape query (visual + CLIFF camera rays + scene context + SMPL mean params)
        self.pose_query_init = nn.Sequential(
            nn.Linear(d_model * 2 + 128 + 128 + self.n_pose_params + self.num_betas, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 4. Spatial Cross-Attention (focal-free visual posture extraction)
        self.vis_cross_layers = nn.ModuleList(
            _CrossAttentionBlock(d_model, num_heads=num_heads, dropout=dropout)
            for _ in range(max(1, depth - 1))
        )
        # Full Pose/Shape Transformer Decoder (Spatial Cross-Attn + Inter-Player Self-Attn)
        self.pose_cross_layers = nn.ModuleList(
            _CrossAttentionBlock(d_model, num_heads=num_heads, dropout=dropout)
            for _ in range(depth)
        )
        self.inter_player_layers = nn.ModuleList(
            _InterPlayerSelfAttentionBlock(d_model, num_heads=num_heads, dropout=dropout)
            for _ in range(depth)
        )

        # 5. Regression heads (initialized near zero so Step-0 starts at SMPL mean pose & exact Z_prior!)
        self.pose_norm = nn.LayerNorm(d_model)
        self.dec_pose = nn.Linear(d_model, self.n_pose_params)
        self.dec_shape = nn.Linear(d_model, self.num_betas)
        nn.init.normal_(self.dec_pose.weight, std=1e-3)
        nn.init.zeros_(self.dec_pose.bias)
        nn.init.normal_(self.dec_shape.weight, std=1e-3)
        nn.init.zeros_(self.dec_shape.bias)

        # Focal-invariant depth residual & 2D pelvis offset head:
        # Takes focal-free RoI visual token + box_geom (aspect ratio, norm coords) + predicted betas + body_pose_6d
        # Notice: NEVER sees raw focal length f or K!
        cam_in_dim = d_model + 128 + self.num_betas + (NUM_BODY_JOINTS - 1) * 6
        self.cam_mlp = nn.Sequential(
            nn.LayerNorm(cam_in_dim),
            nn.Linear(cam_in_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.dec_cam = nn.Linear(128, 3)  # [raw_du, raw_dv, raw_dz]
        nn.init.normal_(self.dec_cam.weight, std=1e-3)
        nn.init.zeros_(self.dec_cam.bias)

        # 6. Register SMPL mean pose & shape buffers
        self._init_smpl_mean_buffers(Path(mean_params_path))

        # 7. Frozen differentiable Pelvis-Centered SMPL-X kinematics layer
        self.smpl_layer = PelvisSMPLXLayer(smplx_dir=smplx_dir, gender="neutral", num_betas=self.num_betas)

    def _init_smpl_mean_buffers(self, mean_params_path: Path) -> None:
        init_pose = (
            torch.eye(3, dtype=torch.float32)
            .reshape(1, 3, 3)
            .repeat(NUM_BODY_JOINTS, 1, 1)[:, :, :2]
            .reshape(1, self.n_pose_params)
        )
        init_betas = torch.zeros(1, self.num_betas, dtype=torch.float32)
        if mean_params_path.is_file():
            mp = np.load(str(mean_params_path))
            # smpl_mean_params.npz stores 24*6=144 pose6d (pelvis + 23 SMPL joints); first 22 match SMPL-X body
            if "pose" in mp and mp["pose"].size >= self.n_pose_params:
                init_pose = torch.from_numpy(mp["pose"][: self.n_pose_params].astype(np.float32)).reshape(1, -1)
            if "shape" in mp and mp["shape"].size >= self.num_betas:
                init_betas = torch.from_numpy(mp["shape"][: self.num_betas].astype(np.float32)).reshape(1, -1)
        self.register_buffer("init_pose_6d", init_pose)
        self.register_buffer("init_betas", init_betas)

    def train(self, mode: bool = True) -> "BoxGuidedMeshHead":
        super().train(mode)
        # Keep SMPL-X layer frozen in eval mode (autograd still flows through its outputs)
        self.smpl_layer.eval()
        return self

    def _expand_boxes(self, boxes: torch.Tensor, h_in: int, w_in: int) -> torch.Tensor:
        if self.roi_expand <= 1.0:
            return boxes
        cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
        cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
        bw = (boxes[:, 2] - boxes[:, 0]) * self.roi_expand
        bh = (boxes[:, 3] - boxes[:, 1]) * self.roi_expand
        x1 = (cx - 0.5 * bw).clamp(0.0, float(w_in))
        y1 = (cy - 0.5 * bh).clamp(0.0, float(h_in))
        x2 = (cx + 0.5 * bw).clamp(0.0, float(w_in))
        y2 = (cy + 0.5 * bh).clamp(0.0, float(h_in))
        return torch.stack([x1, y1, x2, y2], dim=-1)

    def forward(
        self,
        fpn_feats: Sequence[torch.Tensor],
        input_hw: Tuple[int, int],
        boxes_in_list: Sequence[torch.Tensor],
        K_in: torch.Tensor,
        k_dist: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Predict 3D SMPL-X meshes for all person boxes across the provided batch of images.

        Args:
            fpn_feats:     Tuple/list of YOLO11x neck feature maps [P2, P3, P4, P5] (or [P3, P4, P5])
            input_hw:      (H_in, W_in) of the YOLO input image tensor
            boxes_in_list: Sequence of B tensors [N_b, 4] (xyxy in input pixel coordinates)
            K_in:          [B, 3, 3] pinhole intrinsics in input pixel coordinates
            k_dist:        Optional [B, 2] radial distortion (k1, k2)
        """
        h_in, w_in = int(input_hw[0]), int(input_hw[1])
        B = len(boxes_in_list)
        dev = fpn_feats[0].device

        # Flatten person boxes with batch indices
        boxes_flat_list = []
        roi_boxes_list = []
        bi_list = []
        for b, boxes in enumerate(boxes_in_list):
            if boxes is None or boxes.numel() == 0:
                continue
            b_t = boxes.to(device=dev, dtype=torch.float32).reshape(-1, 4)
            boxes_flat_list.append(b_t)
            roi_boxes_list.append(self._expand_boxes(b_t, h_in, w_in))
            bi_list.append(torch.full((b_t.shape[0],), b, device=dev, dtype=torch.long))

        if not boxes_flat_list:
            return {}

        boxes_flat = torch.cat(boxes_flat_list, dim=0)  # [N_total, 4]
        roi_boxes = torch.cat(roi_boxes_list, dim=0)    # [N_total, 4]
        batch_idx = torch.cat(bi_list, dim=0)           # [N_total]
        N_total = boxes_flat.shape[0]

        # Run RoIAlign and geometry in FP32 for numerical stability across BF16/FP16 AMP
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            rois = torch.cat([batch_idx.float().unsqueeze(1), roi_boxes.float()], dim=1)  # [N, 5]

            # 1. Multi-scale RoIAlign on top-3 highest-resolution FPN levels
            roi_feats_per_lvl = []
            for lvl in range(self.num_roi_levels):
                feat_l = self.level_projs[lvl](fpn_feats[lvl].float())
                scale_l = 1.0 / float(self.fpn_strides[lvl])
                pooled = roi_align(
                    feat_l,
                    rois,
                    output_size=(self.roi_size, self.roi_size),
                    spatial_scale=scale_l,
                    sampling_ratio=2,
                    aligned=True,
                )
                roi_feats_per_lvl.append(pooled)

            roi_fused = self.roi_fuse(torch.cat(roi_feats_per_lvl, dim=1))  # [N, D, 7, 7]
            roi_avg = roi_fused.mean(dim=(-2, -1))                          # [N, D]
            roi_max = roi_fused.amax(dim=(-2, -1))                          # [N, D]
            roi_tokens = (
                roi_fused.flatten(2).transpose(1, 2) + self.roi_pos_embed
            )  # [N, 49, D]

            # Global scene feature from coarsest FPN level (P5/32)
            scene_feat = self.scene_proj(fpn_feats[-1].float().mean(dim=(-2, -1)))  # [B, D]
            scene_per_person = scene_feat[batch_idx]  # [N, D]

            # 2. Undistort boxes & compute analytical pinhole depth prior
            K_det = K_in.to(device=dev, dtype=torch.float32)[batch_idx]  # [N, 3, 3]
            k_det = (
                k_dist.to(device=dev, dtype=torch.float32)[batch_idx]
                if k_dist is not None
                else None
            )
            uboxes = undistort_boxes_xyxy(boxes_flat, K_det, k_det)
            z_prior, ucx, ucy, ubw, ubh = compute_box_depth_prior(
                uboxes, K_det, h_ref_m=self.h_ref_m
            )

            # (a) Focal-free box appearance geometry
            box_geom = torch.stack(
                [
                    ucx / float(w_in) - 0.5,
                    ucy / float(h_in) - 0.5,
                    ubw / float(w_in),
                    ubh / float(h_in),
                    torch.log((ubw / ubh).clamp(min=0.1, max=10.0)),
                ],
                dim=-1,
            )  # [N, 5]
            box_geom_emb = self.box_geom_mlp(box_geom)  # [N, 128]

            # (b) CLIFF camera ray geometry (correct (u, v) = (x, y) order!)
            fx = K_det[:, 0, 0].clamp(min=1.0)
            fy = K_det[:, 1, 1].clamp(min=1.0)
            cx = K_det[:, 0, 2]
            cy = K_det[:, 1, 2]
            rays_xy = torch.stack([(ucx - cx) / fx, (ucy - cy) / fy], dim=-1).clamp(-2.0, 2.0)
            ang_wh = torch.stack([ubw / fx, ubh / fy], dim=-1).clamp(0.0, 2.0)
            ray_emb = self.ray_mlp(torch.cat([self.ray_enc(rays_xy), ang_wh], dim=-1))  # [N, 128]

            # 3. Focal-free visual posture branch (for depth residual & pelvis offset)
            vis_q = self.vis_query_init(torch.cat([roi_avg, roi_max, box_geom_emb], dim=-1)).unsqueeze(1)
            for blk in self.vis_cross_layers:
                vis_q = blk(vis_q, roi_tokens)
            vis_token = vis_q.squeeze(1)  # [N, D]

            # 4. Pose & Shape Transformer branch (Spatial Cross-Attn + Inter-Player Self-Attn)
            init_pose = self.init_pose_6d.expand(N_total, -1)
            init_betas = self.init_betas.expand(N_total, -1)
            pose_q = self.pose_query_init(
                torch.cat(
                    [roi_avg, scene_per_person, box_geom_emb, ray_emb, init_pose, init_betas],
                    dim=-1,
                )
            )
            for cross_blk, self_blk in zip(self.pose_cross_layers, self.inter_player_layers):
                pose_q = cross_blk(pose_q.unsqueeze(1), roi_tokens).squeeze(1)
                padded, pad_mask, per_img_pos = _pack_by_image(pose_q, batch_idx, B)
                padded = self_blk(padded, pad_mask)
                pose_q = _unpack_by_image(padded, per_img_pos, N_total)

            pose_feat = self.pose_norm(pose_q)
            pred_pose_6d = init_pose + self.dec_pose(pose_feat)      # [N, 132]
            pred_betas = init_betas + self.dec_shape(pose_feat)      # [N, 10]
            pred_rotmat = rot6d_to_rotmat(pred_pose_6d.reshape(N_total, NUM_BODY_JOINTS, 6))

            # 5. Focal-invariant depth residual & 2D pelvis offset prediction
            # Uses ONLY focal-free visual posture token + box appearance geom + body betas/pose (NO ray_emb / NO f!)
            # Note: body_pose_6d (joints 1..21) is focal-free articulation (crouching/running/jumping);
            # we detach nothing so 2D reprojection and depth losses cleanly refine visual posture features.
            # Detach betas & body_pose when feeding cam_mlp so depth loss never leaks raw focal
            # shortcuts through pose_feat -> ray_emb; depth gradients flow purely through focal-free
            # vis_token (RoI features) and box_geom_emb!
            body_pose_6d = pred_pose_6d[:, 6:].detach()  # [N, 21*6 = 126]
            cam_feat = self.cam_mlp(
                torch.cat([vis_token, box_geom_emb, pred_betas.detach(), body_pose_6d], dim=-1)
            )
            cam_raw = self.dec_cam(cam_feat)  # [N, 3]
            delta_u = self.max_delta_uv * torch.tanh(cam_raw[:, 0])
            delta_v = self.max_delta_uv * torch.tanh(cam_raw[:, 1])
            delta_log_z = self.max_delta_log_z * torch.tanh(cam_raw[:, 2])

            pelvis_u = ucx + delta_u * ubw
            pelvis_v = ucy + delta_v * ubh
            pelvis_uv = torch.stack([pelvis_u, pelvis_v], dim=-1)
            pelvis_z = z_prior * torch.exp(delta_log_z.unsqueeze(-1))

            # 6. Pelvis-centered differentiable SMPL-X forward kinematics
            smpl_out = self.smpl_layer(
                rotmat=pred_rotmat,
                betas=pred_betas,
                pelvis_uv=pelvis_uv,
                pelvis_z=pelvis_z,
                K=K_det,
                k_dist=k_det,
            )

        smpl_out.update(
            {
                "batch_idx": batch_idx,
                "boxes_in": boxes_flat,
                "uboxes_in": uboxes,
                "z_prior": z_prior,
                "delta_log_z": delta_log_z,
                "delta_uv": torch.stack([delta_u, delta_v], dim=-1),
                "K_det": K_det,
                "k_det": k_det,
            }
        )
        return smpl_out
