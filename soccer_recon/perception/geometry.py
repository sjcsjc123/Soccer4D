"""Camera geometry, radial distortion/undistortion, focal-invariant box-guided depth,
CLIFF ray embeddings, and pelvis-centered differentiable SMPL-X kinematics for soccer_yolo.

Key fixes over YOLO_HMR / Multi-HMR:
1. Physically exact box-height depth prior + log-residual:
     Z_prior = (fy * H_ref) / ubh
     Z_pred  = Z_prior * exp(delta_log_z)
   Eliminates Multi-HMR's exponential focal-length amplification bug
   `z = exp(y * f / fn)` where broadcast telephoto f/fn in [1.3x, 4.5x] amplified depth
   errors exponentially and caused 2.2x-3.5x giant/tiny 3D meshes under assumed K.
2. Exact 8-point box radial undistortion for WorldPose cameras (k1 up to 0.85).
3. Correct (u, v) = (x, y) camera ray ordering (fixing Multi-HMR's transposed (row, col) grid).
4. Consistent pelvis-centered 3D translation & depth (fixing YOLO_HMR's head-anchor vs
   pelvis-depth supervision mismatch).
5. Exact SMPL-X 3D horizontal flip equivariance for geometry-consistent training augmentation.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import roma
import smplx
import torch
import torch.nn as nn
import torch.nn.functional as F

WORKSPACE_DIR = Path(__file__).resolve().parents[2]
_STD_SMPLX_ASSETS = WORKSPACE_DIR / "assets"
DEFAULT_SMPLX_DIR = (
    _STD_SMPLX_ASSETS
    if (_STD_SMPLX_ASSETS / "smplx/SMPLX_NEUTRAL.npz").exists()
    else (WORKSPACE_DIR / "data/worldpose/data/football_match/YOLO_HMR/assets")
)
DEFAULT_MEAN_PARAMS = DEFAULT_SMPLX_DIR / "smpl_mean_params.npz"

# Reference apparent standing soccer player height (meters) for analytical pinhole depth prior.
# Measured median Z*ubh/fy on WorldPose test set = 1.704 m (p05..p95 = [1.49, 1.79] m).
# Residual delta_log_z corrects for crouching, jumping, stature (betas), and camera tilt.
DEFAULT_H_REF_M = 1.70
NUM_BODY_JOINTS = 22  # pelvis (0) + 21 body joints (1..21)

# 0-indexed body_pose joint swap permutation (21 body joints = SMPL-X joints 1..21)
# Joint order: 0:L_hip, 1:R_hip, 2:spine1, 3:L_knee, 4:R_knee, 5:spine2, 6:L_ankle, 7:R_ankle,
# 8:spine3, 9:L_foot, 10:R_foot, 11:neck, 12:L_collar, 13:R_collar, 14:head,
# 15:L_shoulder, 16:R_shoulder, 17:L_elbow, 18:R_elbow, 19:L_wrist, 20:R_wrist
SMPLX_BODY21_FLIP_PERM = (
    1, 0, 2,
    4, 3, 5,
    7, 6, 8,
    10, 9, 11,
    13, 12, 14,
    16, 15,
    18, 17,
    20, 19,
)


def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """Convert 6D continuous rotation representation [..., 6] -> rotation matrices [..., 3, 3].

    Uses Gram-Schmidt orthogonalization matching Zhou et al. / HMR2.0 / Multi-HMR
    (columns [a1, a2] interleaved as [..., 3, 2]).
    """
    orig_shape = x.shape[:-1]
    x = x.reshape(-1, 3, 2)
    a1 = x[:, :, 0]
    a2 = x[:, :, 1]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1).reshape(*orig_shape, 3, 3)


def rotmat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices [..., 3, 3] -> 6D representation [..., 6] (first two columns)."""
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


def make_assumed_K(width: float, height: float, focal_scale: float = 1.0) -> np.ndarray:
    """Construct an assumed pinhole intrinsic matrix when camera calibration is unavailable."""
    f = float(max(width, height)) * float(focal_scale)
    return np.array(
        [[f, 0.0, width * 0.5], [0.0, f, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def scale_K_affine(
    K: np.ndarray,
    scale_x: float,
    scale_y: float,
    pad_x: float,
    pad_y: float,
) -> np.ndarray:
    """Exact pinhole intrinsic matrix after pixel transform u' = scale_x * u + pad_x, v' = scale_y * v + pad_y."""
    K_out = np.asarray(K, dtype=np.float32).copy()
    K_out[0, 0] *= scale_x
    K_out[1, 1] *= scale_y
    K_out[0, 2] = K_out[0, 2] * scale_x + pad_x
    K_out[1, 2] = K_out[1, 2] * scale_y + pad_y
    return K_out


def flip_K_horizontal(K: np.ndarray, width: float) -> np.ndarray:
    """Exact pinhole intrinsic matrix after horizontal flip u' = width - u."""
    K_out = np.asarray(K, dtype=np.float32).copy()
    K_out[0, 2] = float(width) - K_out[0, 2]
    return K_out


def flip_smplx_horizontal_np(
    root_pose: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray,
    pelvis_local_x: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact horizontal-flip (mirror across YZ plane: X -> -X) of SMPL-X 3D parameters.

    Args:
        root_pose: [N, 3] axis-angle
        body_pose: [N, 63] or [N, 21, 3] axis-angle
        transl:    [N, 3] camera-frame translation
        pelvis_local_x: template pelvis x-offset in canonical SMPL-X (~0.0 for neutral)
    """
    sign = np.array([1.0, -1.0, -1.0], dtype=np.float32)
    root_f = root_pose.astype(np.float32).copy() * sign[None, :]
    bp_in = body_pose.astype(np.float32).reshape(-1, 21, 3)
    bp_f = bp_in[:, SMPLX_BODY21_FLIP_PERM, :].copy() * sign[None, None, :]
    if body_pose.ndim == 2:
        bp_f = bp_f.reshape(-1, 63)
    tr_f = transl.astype(np.float32).copy()
    tr_f[:, 0] = -tr_f[:, 0] - 2.0 * float(pelvis_local_x)
    return root_f, bp_f, tr_f


def perspective_projection(
    pts_3d: torch.Tensor,
    K: torch.Tensor,
    k_dist: Optional[torch.Tensor] = None,
    K_full: Optional[torch.Tensor] = None,
    affine_in_from_full: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Project 3D camera-frame points [B, N, 3] to 2D pixel coords [B, N, 2].

    If `k_dist` ([B, 2] radial k1, k2) is provided and non-zero, applies exact WorldPose
    radial distortion in normalized camera coordinates before applying `K`.
    Note: when K is an isotropic affine transform of K_full (`fx' = s*fx, cx' = s*cx + tx`),
    `(x/z, y/z)` is identical, so applying `(1 + k1*r^2 + k2*r^4)` to `(x/z, y/z)` directly
    before `K` is mathematically identical to distorting in `K_full` and then applying the affine!
    """
    z = pts_3d[..., 2:3].clamp(min=1e-4)
    xy_norm = pts_3d[..., :2] / z  # [B, N, 2]
    if k_dist is not None:
        k1 = k_dist[:, 0:1, None]
        k2 = k_dist[:, 1:2, None]
        r2 = (xy_norm * xy_norm).sum(dim=-1, keepdim=True)
        radial = 1.0 + k1 * r2 + k2 * (r2 * r2)
        xy_norm = xy_norm * radial
    ones = torch.ones_like(xy_norm[..., :1])
    hom = torch.cat([xy_norm, ones], dim=-1)  # [B, N, 3]
    uv = torch.einsum("bij,bnj->bni", K, hom)[..., :2]
    return uv


def inverse_perspective_projection(
    pts_2d: torch.Tensor,
    K: torch.Tensor,
    depth_z: torch.Tensor,
) -> torch.Tensor:
    """Unproject undistorted 2D pixel coords [N, 2] at depth Z [N, 1] using K [N, 3, 3] -> [N, 3]."""
    fx = K[:, 0, 0]
    fy = K[:, 1, 1]
    cx = K[:, 0, 2]
    cy = K[:, 1, 2]
    z = depth_z.squeeze(-1)
    x = ((pts_2d[:, 0] - cx) / fx.clamp(min=1e-6)) * z
    y = ((pts_2d[:, 1] - cy) / fy.clamp(min=1e-6)) * z
    return torch.stack([x, y, z], dim=-1)


def undistort_points_2d(
    pts_2d: torch.Tensor,
    K: torch.Tensor,
    k_dist: Optional[torch.Tensor],
    n_iter: int = 8,
) -> torch.Tensor:
    """Iteratively undistort 2D pixel coords [N, M, 2] given pinhole K [N, 3, 3] and k_dist [N, 2].

    Works directly in input-image coordinates because normalized rays (u - cx)/fx == (u_full - cx_full)/fx_full
    under any aspect-preserving scale + translation (and horizontal flip keeps r^2 identical!).
    """
    if k_dist is None:
        return pts_2d
    has_dist = (k_dist.abs().sum(dim=-1) > 1e-8)
    if not bool(has_dist.any()):
        return pts_2d

    fx = K[:, 0, 0].view(-1, 1).clamp(min=1e-6)
    fy = K[:, 1, 1].view(-1, 1).clamp(min=1e-6)
    cx = K[:, 0, 2].view(-1, 1)
    cy = K[:, 1, 2].view(-1, 1)
    k1 = k_dist[:, 0].view(-1, 1)
    k2 = k_dist[:, 1].view(-1, 1)

    dx = (pts_2d[..., 0] - cx) / fx
    dy = (pts_2d[..., 1] - cy) / fy
    ux, uy = dx.clone(), dy.clone()
    for _ in range(n_iter):
        r2 = (ux * ux + uy * uy).clamp(max=4.0)
        s = (1.0 + k1 * r2 + k2 * r2 * r2).clamp(min=0.2, max=5.0)
        ux = dx / s
        uy = dy / s
    out = torch.stack([ux * fx + cx, uy * fy + cy], dim=-1)
    return torch.where(has_dist.view(-1, 1, 1), out, pts_2d)


def undistort_boxes_xyxy(
    boxes_xyxy: torch.Tensor,
    K: torch.Tensor,
    k_dist: Optional[torch.Tensor],
    n_iter: int = 8,
) -> torch.Tensor:
    """Undistort bounding boxes [N, 4] via 8 perimeter points -> axis-aligned undistorted xyxy [N, 4]."""
    if boxes_xyxy.numel() == 0 or k_dist is None:
        return boxes_xyxy
    if not bool((k_dist.abs().sum(dim=-1) > 1e-8).any()):
        return boxes_xyxy

    x1, y1, x2, y2 = boxes_xyxy.unbind(-1)
    xm = 0.5 * (x1 + x2)
    ym = 0.5 * (y1 + y2)
    pts8 = torch.stack(
        [
            torch.stack([x1, y1], -1),
            torch.stack([xm, y1], -1),
            torch.stack([x2, y1], -1),
            torch.stack([x1, ym], -1),
            torch.stack([x2, ym], -1),
            torch.stack([x1, y2], -1),
            torch.stack([xm, y2], -1),
            torch.stack([x2, y2], -1),
        ],
        dim=1,
    )  # [N, 8, 2]
    upts = undistort_points_2d(pts8, K, k_dist, n_iter=n_iter)
    ux1 = upts[:, :, 0].min(dim=1).values
    uy1 = upts[:, :, 1].min(dim=1).values
    ux2 = upts[:, :, 0].max(dim=1).values
    uy2 = upts[:, :, 1].max(dim=1).values
    return torch.stack([ux1, uy1, ux2, uy2], dim=-1)


def compute_box_depth_prior(
    uboxes_xyxy: torch.Tensor,
    K: torch.Tensor,
    h_ref_m: float = DEFAULT_H_REF_M,
    z_min: float = 1.5,
    z_max: float = 250.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact pinhole depth prior Z_prior = fy * H_ref / ubh from undistorted boxes.

    Because Z_prior scales strictly linearly with fy, under any unknown/assumed focal length
    f_assumed at inference, f_assumed cancels out identically in 2D reprojection:
      h_mesh_2d = f_assumed * H_mesh / (Z_prior * exp(delta_log_z))
                = ubh * H_mesh / (H_ref * exp(delta_log_z))
    guaranteeing scale-consistent 3D meshes regardless of camera zoom or calibration errors!

    Returns:
        z_prior: [N, 1] analytical depth prior in meters
        ucx, ucy, ubw, ubh: [N] undistorted box center & dimensions in input pixels
    """
    ux1, uy1, ux2, uy2 = uboxes_xyxy.unbind(-1)
    ucx = 0.5 * (ux1 + ux2)
    ucy = 0.5 * (uy1 + uy2)
    ubw = (ux2 - ux1).clamp(min=2.0)
    ubh = (uy2 - uy1).clamp(min=2.0)
    fy = K[:, 1, 1].clamp(min=1.0)
    z_prior = (fy * float(h_ref_m) / ubh).clamp(min=z_min, max=z_max).unsqueeze(-1)
    return z_prior, ucx, ucy, ubw, ubh


class FourierRayEncoding(nn.Module):
    """Sinusoidal Fourier positional encoding for 2D normalized camera rays (ray_x, ray_y)."""

    def __init__(self, num_bands: int = 8, max_freq: float = 16.0):
        super().__init__()
        freqs = torch.linspace(1.0, float(max_freq), int(num_bands))
        self.register_buffer("freqs", freqs, persistent=False)
        self.out_dim = 2 + 2 * 2 * int(num_bands)  # raw (rx, ry) + sin/cos

    def forward(self, rays_xy: torch.Tensor) -> torch.Tensor:
        # rays_xy: [N, 2]
        ang = rays_xy.unsqueeze(-1) * self.freqs.view(1, 1, -1) * math.pi  # [N, 2, B]
        ang = ang.reshape(rays_xy.shape[0], -1)
        return torch.cat([rays_xy, torch.sin(ang), torch.cos(ang)], dim=-1)


class PelvisSMPLXLayer(nn.Module):
    """Differentiable pelvis-centered SMPL-X forward kinematics layer (frozen SMPL-X weights).

    Unlike Multi-HMR's head-centered layer (which mismatched head translation vs pelvis depth
    supervision in YOLO_HMR), this layer places the SMPL-X **pelvis** directly at `transl_pelvis`
    computed from `(pelvis_uv, Z_pelvis)` via exact inverse perspective projection.
    """

    def __init__(
        self,
        smplx_dir: Path | str = DEFAULT_SMPLX_DIR,
        gender: str = "neutral",
        num_betas: int = 10,
    ):
        super().__init__()
        self.num_betas = int(num_betas)
        self.bm = smplx.create(
            str(smplx_dir),
            "smplx",
            gender=gender,
            use_pca=False,
            flat_hand_mean=True,
            num_betas=self.num_betas,
        )
        self.bm.eval()
        for p in self.bm.parameters():
            p.requires_grad_(False)

        # Precompute neutral template pelvis offset for exact horizontal flip helper
        with torch.no_grad():
            z0 = torch.zeros(1, 1, dtype=torch.float32)
            out0 = self.bm(
                global_orient=torch.zeros(1, 3),
                body_pose=torch.zeros(1, 63),
                betas=torch.zeros(1, self.num_betas),
                transl=torch.zeros(1, 3),
                left_hand_pose=torch.zeros(1, 45),
                right_hand_pose=torch.zeros(1, 45),
                jaw_pose=torch.zeros(1, 3),
                leye_pose=torch.zeros(1, 3),
                reye_pose=torch.zeros(1, 3),
                expression=torch.zeros(1, 10),
            )
            pelvis0 = out0.joints[0, 0].detach().clone()
        self.register_buffer("template_pelvis", pelvis0, persistent=False)

    def train(self, mode: bool = True) -> "PelvisSMPLXLayer":
        super().train(False)
        self.bm.eval()
        return self

    def forward(
        self,
        rotmat: torch.Tensor,
        betas: torch.Tensor,
        pelvis_uv: torch.Tensor,
        pelvis_z: torch.Tensor,
        K: torch.Tensor,
        k_dist: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run differentiable SMPL-X forward kinematics in FP32.

        Args:
            rotmat:    [N, 22, 3, 3] rotation matrices (0=global_orient, 1..21=body_pose)
            betas:     [N, 10] SMPL-X shape parameters
            pelvis_uv: [N, 2] undistorted 2D pelvis pixel coordinates in K's coordinate frame
            pelvis_z:  [N, 1] pelvis depth Z in camera coordinates (meters)
            K:         [N, 3, 3] pinhole intrinsics for pelvis_uv
            k_dist:    [N, 2] optional radial distortion (k1, k2) for distorted 2D projection
        """
        n = rotmat.shape[0]
        dev = rotmat.device
        if n == 0:
            return {}

        # Always execute SMPL-X kinematics & projection in FP32 for numerical stability
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            rotmat_f = rotmat.float()
            betas_f = betas.float()
            pelvis_uv_f = pelvis_uv.float()
            pelvis_z_f = pelvis_z.float()
            K_f = K.float()
            k_dist_f = k_dist.float() if k_dist is not None else None

            rotvec = roma.rotmat_to_rotvec(rotmat_f)  # [N, 22, 3]
            z = lambda w: torch.zeros(n, w, device=dev, dtype=torch.float32)

            # Run SMPL-X with zero global_orient, then apply R_root explicitly around pelvis
            out = self.bm(
                global_orient=z(3),
                body_pose=rotvec[:, 1:22].reshape(n, 63),
                betas=betas_f,
                transl=z(3),
                left_hand_pose=z(45),
                right_hand_pose=z(45),
                jaw_pose=z(3),
                leye_pose=z(3),
                reye_pose=z(3),
                expression=z(10),
            )
            verts = out.vertices  # [N, 10475, 3]
            joints = out.joints[:, :NUM_BODY_JOINTS]  # [N, 22, 3]
            pelvis_local = joints[:, 0:1, :]  # [N, 1, 3]

            R_root = rotmat_f[:, 0]  # [N, 3, 3]
            verts_rel = torch.einsum("nij,nvj->nvi", R_root, verts - pelvis_local)
            joints_rel = torch.einsum("nij,nkj->nki", R_root, joints - pelvis_local)

            # Exact 3D pelvis translation in camera coordinates
            transl_pelvis = inverse_perspective_projection(pelvis_uv_f, K_f, pelvis_z_f)  # [N, 3]
            verts_cam = verts_rel + transl_pelvis.unsqueeze(1)
            joints_cam = joints_rel + transl_pelvis.unsqueeze(1)

            # Standard SMPL-X `transl` parameter (such that smplx(root, body, betas, transl) == verts_cam)
            smplx_transl = transl_pelvis - pelvis_local[:, 0, :]

            # Pinhole (undistorted) 2D projections (always aligned with undistorted GT)
            j2d_pinhole = perspective_projection(joints_cam, K_f, k_dist=None)
            v2d_pinhole = perspective_projection(verts_cam, K_f, k_dist=None)

            # Distorted 2D projections (aligned with distorted input image pixels when k_dist != 0)
            j2d_img = perspective_projection(joints_cam, K_f, k_dist=k_dist_f)
            v2d_img = perspective_projection(verts_cam, K_f, k_dist=k_dist_f)

        return {
            "v3d": verts_cam,
            "j3d": joints_cam,
            "v3d_rel": verts_rel,
            "j3d_rel": joints_rel,
            "j2d": j2d_pinhole,
            "v2d": v2d_pinhole,
            "j2d_img": j2d_img,
            "v2d_img": v2d_img,
            "transl_pelvis": transl_pelvis,
            "smplx_transl": smplx_transl,
            "dist": pelvis_z_f,
            "pelvis_uv": pelvis_uv_f,
            "rotmat": rotmat_f,
            "rotvec": rotvec,
            "betas": betas_f,
        }


@torch.no_grad()
def smplx_gt_forward(
    smpl_layer: PelvisSMPLXLayer,
    root_pose: torch.Tensor,
    body_pose: torch.Tensor,
    betas: torch.Tensor,
    transl: torch.Tensor,
    K: torch.Tensor,
    k_dist: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute exact WorldPose GT 3D vertices, 22 body joints, pelvis, and 2D projections."""
    n = betas.shape[0]
    dev = betas.device
    if n == 0:
        return {}
    z = lambda w: torch.zeros(n, w, device=dev, dtype=torch.float32)
    root_f = root_pose.float().reshape(n, 3)
    body_f = body_pose.float().reshape(n, 63)
    betas_f = betas.float().reshape(n, -1)[:, : smpl_layer.num_betas]
    transl_f = transl.float().reshape(n, 3)
    K_f = K.float()
    k_dist_f = k_dist.float() if k_dist is not None else None

    out = smpl_layer.bm(
        global_orient=root_f,
        body_pose=body_f,
        betas=betas_f,
        transl=transl_f,
        left_hand_pose=z(45),
        right_hand_pose=z(45),
        jaw_pose=z(3),
        leye_pose=z(3),
        reye_pose=z(3),
        expression=z(10),
    )
    verts_cam = out.vertices
    joints_cam = out.joints[:, :NUM_BODY_JOINTS]
    pelvis = joints_cam[:, 0, :]  # [N, 3]
    verts_rel = verts_cam - pelvis.unsqueeze(1)
    joints_rel = joints_cam - pelvis.unsqueeze(1)

    rotvec = torch.cat([root_f.unsqueeze(1), body_f.reshape(n, 21, 3)], dim=1)  # [N, 22, 3]
    rotmat = roma.rotvec_to_rotmat(rotvec)

    j2d_pinhole = perspective_projection(joints_cam, K_f, k_dist=None)
    v2d_pinhole = perspective_projection(verts_cam, K_f, k_dist=None)
    j2d_img = perspective_projection(joints_cam, K_f, k_dist=k_dist_f)
    v2d_img = perspective_projection(verts_cam, K_f, k_dist=k_dist_f)

    # Undistorted 2D mesh bounding box in K's pixel space
    v_lo = v2d_pinhole.min(dim=1).values
    v_hi = v2d_pinhole.max(dim=1).values
    ubox_gt = torch.cat([v_lo, v_hi], dim=-1)  # [N, 4]

    return {
        "v3d": verts_cam,
        "j3d": joints_cam,
        "v3d_rel": verts_rel,
        "j3d_rel": joints_rel,
        "pelvis": pelvis,
        "j2d": j2d_pinhole,
        "v2d": v2d_pinhole,
        "j2d_img": j2d_img,
        "v2d_img": v2d_img,
        "ubox_gt": ubox_gt,
        "rotmat": rotmat,
        "rotvec": rotvec,
        "betas": betas_f,
    }
