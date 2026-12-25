#!/usr/bin/env python3
"""Unified Multi-Format Deliverables Exporter for Monocular 3D Soccer Reconstruction.

Shared automatically by BOTH Mode 1 (Chat Agent) and Mode 2 (API Pipeline) via `stage_reconstruct.py`.
Zero external 3D library dependencies (pure Python + NumPy + PIL + OpenCV + optional ffmpeg):
  1. `tracks.csv`          — Unified per-frame 2D/3D tracks for ALL players, GK, referee & ball
                             with explicit `visible | estimated | offscreen | ground_estimate` status.
  2. `camera.json`         — Clean calibrated camera specification (intrinsics, extrinsics, radial k1,
                             projection formula, world-to-glTF convention).
  3. `scene.glb`           — Standard glTF 2.0 binary with embedded real turf,
                             3D chalk lines, goalposts/nets, contact shadows, articulated animated
                             players driven by SMPL-X FK joints, animated football, and camera node.
  4. `offline_replay.html` — Optional single-file zero-server offline bundle of the full WebGL2 PBR viewer.
  5. `orig_cam.mp4` & `follow.mp4` — Optional 1080p offline MP4 renders (calibrated original view + follow cam).
"""
from __future__ import annotations

import base64
import csv
import json
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from soccer_recon.reconstruction.ball3d_physics_wrapper import distort_norm_xy

BALL_R = 0.11


def _proj_pt_k1(
    pt: np.ndarray, K: np.ndarray, R: np.ndarray, C: np.ndarray, k1: float = 0.0
) -> Optional[np.ndarray]:
    xc = R @ (np.asarray(pt, dtype=np.float64) - C)
    if float(xc[2]) <= 0.25:
        return None
    xn = float(xc[0] / xc[2])
    yn = float(xc[1] / xc[2])
    xn, yn = distort_norm_xy(xn, yn, k1=k1)
    return np.array([K[0, 0] * xn + K[0, 2], K[1, 1] * yn + K[1, 2]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Unified tracks.csv (All Players + Ball with observation state)
# ---------------------------------------------------------------------------
def export_tracks_csv(
    out_path: Path,
    frame_ids: Sequence[int],
    fps: float,
    ball_xyz: np.ndarray,
    ball_obs_status: Dict[int, str],
    motion_frames: Sequence[Sequence[Dict[str, Any]]],
    cams: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    k1s: Sequence[float],
) -> Path:
    """Write unified per-frame `tracks.csv` covering all actors and the football."""
    rows: List[List[Any]] = []
    f0 = int(frame_ids[0])
    for i, fid in enumerate(frame_ids):
        t_s = round((int(fid) - f0) / max(float(fps), 1.0), 4)
        K, R, C = cams[i]
        k1 = float(k1s[i])
        for pl in motion_frames[i]:
            xy = pl.get("xy")
            if not xy or len(xy) < 2:
                continue
            pt_g = np.array([float(xy[0]), float(xy[1]), 0.0], dtype=np.float64)
            uv = _proj_pt_k1(pt_g, K, R, C, k1=k1)
            u_s = f"{uv[0]:.2f}" if uv is not None else ""
            v_s = f"{uv[1]:.2f}" if uv is not None else ""
            rows.append([
                int(fid), t_s, str(pl.get("id", "")), str(pl.get("role", pl.get("team", "player"))),
                u_s, v_s, f"{pt_g[0]:.5f}", f"{pt_g[1]:.5f}", "0.0", "ground_estimate",
            ])
        st = ball_obs_status.get(int(fid), "visible")
        if st == "offscreen":
            rows.append([int(fid), t_s, "Ball", "ball", "", "", "", "", "", "offscreen"])
        else:
            pb = np.asarray(ball_xyz[i], dtype=np.float64)
            uv_b = _proj_pt_k1(pb, K, R, C, k1=k1)
            u_b = f"{uv_b[0]:.2f}" if uv_b is not None else ""
            v_b = f"{uv_b[1]:.2f}" if uv_b is not None else ""
            rows.append([
                int(fid), t_s, "Ball", "ball", u_b, v_b,
                f"{pb[0]:.5f}", f"{pb[1]:.5f}", f"{pb[2]:.5f}", st,
            ])

    with out_path.open("w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["frame", "time_s", "id", "role", "u_px", "v_px", "x", "y", "z", "observation"])
        w.writerows(rows)
    return out_path


# ---------------------------------------------------------------------------
# 2. Clean camera.json
# ---------------------------------------------------------------------------
def export_camera_json(
    out_path: Path,
    sequence_id: str,
    recs: Sequence[Dict[str, Any]],
    cams: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    k1s: Sequence[float],
    fps: float,
) -> Path:
    """Export clean standalone `camera.json` with exact projection formula and radial distortion."""
    frame_ids = [int(r["frame_id"]) for r in recs]
    img_wh = list(recs[0].get("image_wh") or [1920, 1080])
    rvs = np.array([Rotation.from_matrix(c[1]).as_rotvec() for c in cams])
    fs = np.array([float(c[0][0, 0]) for c in cams])
    is_static = (
        len(cams) < 2
        or (
            float(np.degrees(np.max(np.linalg.norm(rvs - rvs[0:1], axis=1)))) < 0.25
            and float((fs.max() - fs.min()) / max(float(np.median(fs)), 1.0)) < 0.02
        )
    )
    K0, R0, C0 = cams[0]
    f0 = float(0.5 * (K0[0, 0] + K0[1, 1]))
    k1_0 = float(k1s[0])
    k_px2 = float(k1_0 / (f0 * f0)) if f0 > 1.0 else 0.0
    cam_doc: Dict[str, Any] = {
        "source": sequence_id,
        "image_size_px": [int(img_wh[0]), int(img_wh[1])],
        "frames": [frame_ids[0], frame_ids[-1]],
        "n_frames": len(frame_ids),
        "fps": float(fps),
        "static_camera": bool(is_static),
        "world": "UEFA 105m x 68m pitch center origin, X along pitch length [-52.5, +52.5], Y across width [-34, +34], Z up (meters).",
        "world_to_gltf": ["X", "Z", "-Y"],
        "C": [round(float(v), 6) for v in C0],
        "R_world_to_camera": [[round(float(v), 8) for v in row] for row in R0],
        "K": [[round(float(v), 4) for v in row] for row in K0],
        "principal_px": [round(float(K0[0, 2]), 2), round(float(K0[1, 2]), 2)],
        "focal_px": round(f0, 4),
        "k1": round(k1_0, 6),
        "k_per_pixel_squared": k_px2,
        "projection": "p = R @ (X - C); q = p[:2] / p[2]; uv = principal + [K[0,0], K[1,1]] * q * (1 + k1 * dot(q, q))",
        "pitch_geometry_m": {
            "pitch_length": 105.0,
            "pitch_width": 68.0,
            "box_depth": 16.5,
            "box_half_width": 20.16,
            "small_box_depth": 5.5,
            "small_box_half_width": 9.16,
            "goal_half_width": 3.66,
            "goal_height": 2.44,
            "spot_depth": 11.0,
            "arc_radius": 9.15,
        },
    }
    if not is_static:
        cam_doc["per_frame"] = [
            {
                "frame": frame_ids[i],
                "focal_px": round(float(cams[i][0][0, 0]), 3),
                "C": [round(float(v), 4) for v in cams[i][2]],
                "R": [[round(float(v), 6) for v in row] for row in cams[i][1]],
                "k1": round(float(k1s[i]), 6),
            }
            for i in range(len(frame_ids))
        ]
    out_path.write_text(json.dumps(cam_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# 3. Pure-Python glTF 2.0 Binary Exporter (`scene.glb`)
# ---------------------------------------------------------------------------
def _make_cylinder_mesh(
    r0: float, r1: float, length: float = 1.0, segs: int = 8
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit tapered limb along +Z from z=0 to z=length."""
    angs = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    ca, sa = np.cos(angs), np.sin(angs)
    pos, nrm, idx = [], [], []
    # Side rings
    for i in range(segs):
        pos.append([r0 * ca[i], r0 * sa[i], 0.0])
        nrm.append([ca[i], sa[i], 0.0])
    for i in range(segs):
        pos.append([r1 * ca[i], r1 * sa[i], length])
        nrm.append([ca[i], sa[i], 0.0])
    for i in range(segs):
        j = (i + 1) % segs
        idx.extend([i, j, segs + j, i, segs + j, segs + i])
    # Caps
    b_c = len(pos)
    pos.append([0.0, 0.0, 0.0]); nrm.append([0.0, 0.0, -1.0])
    t_c = len(pos)
    pos.append([0.0, 0.0, length]); nrm.append([0.0, 0.0, 1.0])
    for i in range(segs):
        j = (i + 1) % segs
        idx.extend([b_c, j, i])
        idx.extend([t_c, segs + i, segs + j])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(idx, dtype=np.uint16),
    )


def _make_sphere_mesh(radius: float = 1.0, stacks: int = 8, slices: int = 12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos, nrm, idx = [], [], []
    for st in range(stacks + 1):
        phi = math.pi * st / stacks
        sp, cp = math.sin(phi), math.cos(phi)
        for sl in range(slices + 1):
            th = 2.0 * math.pi * sl / slices
            nx, ny, nz = sp * math.cos(th), sp * math.sin(th), cp
            pos.append([radius * nx, radius * ny, radius * nz])
            nrm.append([nx, ny, nz])
    stride = slices + 1
    for st in range(stacks):
        for sl in range(slices):
            a = st * stride + sl
            b = a + stride
            idx.extend([a, b, a + 1, a + 1, b, b + 1])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(idx, dtype=np.uint16),
    )


def _make_disc_mesh(radius: float = 0.42, segs: int = 16) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = [[0.0, 0.0, 0.0]]
    nrm = [[0.0, 0.0, 1.0]]
    idx = []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        pos.append([radius * math.cos(a), radius * math.sin(a), 0.0])
        nrm.append([0.0, 0.0, 1.0])
    for i in range(segs):
        j = (i + 1) % segs
        idx.extend([0, 1 + i, 1 + j])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(idx, dtype=np.uint16),
    )


def _make_pitch_lines_mesh() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build crisp 3D chalk line strips (width 0.14m, z=0.014m) for standard 105m x 68m pitch."""
    pos_l: List[List[float]] = []
    nrm_l: List[List[float]] = []
    idx_l: List[int] = []

    def add_strip(p0: Tuple[float, float], p1: Tuple[float, float], w: float = 0.14, z: float = 0.015):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy)
        if L < 1e-4:
            return
        nx, ny = -dy / L * (0.5 * w), dx / L * (0.5 * w)
        base = len(pos_l)
        for q in [
            [p0[0] - nx, p0[1] - ny, z],
            [p0[0] + nx, p0[1] + ny, z],
            [p1[0] + nx, p1[1] + ny, z],
            [p1[0] - nx, p1[1] - ny, z],
        ]:
            pos_l.append(q); nrm_l.append([0.0, 0.0, 1.0])
        idx_l.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    hl, hw = 52.5, 34.0
    add_strip((-hl, -hw), (hl, -hw)); add_strip((-hl, hw), (hl, hw))
    add_strip((-hl, -hw), (-hl, hw)); add_strip((hl, -hw), (hl, hw))
    add_strip((0.0, -hw), (0.0, hw))
    # Center circle
    n_c = 64
    for i in range(n_c):
        a0, a1 = 2.0 * math.pi * i / n_c, 2.0 * math.pi * (i + 1) / n_c
        add_strip((9.15 * math.cos(a0), 9.15 * math.sin(a0)), (9.15 * math.cos(a1), 9.15 * math.sin(a1)), w=0.13)
    for sgn in (-1.0, 1.0):
        add_strip((sgn * 36.0, -20.16), (sgn * hl, -20.16))
        add_strip((sgn * 36.0,  20.16), (sgn * hl,  20.16))
        add_strip((sgn * 36.0, -20.16), (sgn * 36.0, 20.16))
        add_strip((sgn * 47.0, -9.16),  (sgn * hl, -9.16))
        add_strip((sgn * 47.0,  9.16),  (sgn * hl,  9.16))
        add_strip((sgn * 47.0, -9.16),  (sgn * 47.0, 9.16))
        d_ang = math.acos(5.5 / 9.15)
        angs = np.linspace(math.pi - d_ang, math.pi + d_ang, 22) if sgn > 0 else np.linspace(-d_ang, d_ang, 22)
        for a0, a1 in zip(angs[:-1], angs[1:]):
            add_strip((sgn * 41.5 + 9.15 * math.cos(a0), 9.15 * math.sin(a0)),
                      (sgn * 41.5 + 9.15 * math.cos(a1), 9.15 * math.sin(a1)), w=0.13)
    return (
        np.asarray(pos_l, dtype=np.float32),
        np.asarray(nrm_l, dtype=np.float32),
        np.asarray(idx_l, dtype=np.uint16),
    )


def _make_goals_mesh() -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build 3D goal frames (posts/crossbar/supports) and semi-transparent net panels for both ends."""
    f_pos, f_nrm, f_idx = [], [], []
    n_pos, n_nrm, n_idx = [], [], []
    cyl_p, cyl_n, cyl_i = _make_cylinder_mesh(0.065, 0.065, 1.0, segs=8)

    def add_bar(a: np.ndarray, b: np.ndarray, rad_scale: float = 1.0):
        v = b - a
        L = float(np.linalg.norm(v))
        if L < 1e-4:
            return
        z_ax = v / L
        ref = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        x_ax = np.cross(ref, z_ax); x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        R_m = np.column_stack([x_ax * rad_scale, y_ax * rad_scale, z_ax * L])
        R_n = np.column_stack([x_ax, y_ax, z_ax])
        base = len(f_pos)
        pts = (cyl_p @ R_m.T) + a[None, :]
        nrs = cyl_n @ R_n.T
        f_pos.extend(pts.tolist())
        f_nrm.extend(nrs.tolist())
        f_idx.extend((cyl_i + base).tolist())

    def add_quad(p0, p1, p2, p3):
        a, b, c, d = [np.asarray(q, dtype=np.float64) for q in (p0, p1, p2, p3)]
        nr = np.cross(b - a, c - a)
        ln = np.linalg.norm(nr)
        nr = (nr / ln) if ln > 1e-6 else np.array([0.0, 0.0, 1.0])
        base = len(n_pos)
        for q in (a, b, c, d):
            n_pos.append(q.tolist()); n_nrm.append(nr.tolist())
        n_idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    for sgn in (-1.0, 1.0):
        gx = sgn * 52.5
        bx = sgn * 54.6
        gh, gy = 2.44, 3.66
        add_bar(np.array([gx, -gy, 0.0]), np.array([gx, -gy, gh]))
        add_bar(np.array([gx,  gy, 0.0]), np.array([gx,  gy, gh]))
        add_bar(np.array([gx, -gy, gh]),  np.array([gx,  gy, gh]))
        add_bar(np.array([gx, -gy, gh]),  np.array([bx, -gy, gh * 0.88]), 0.55)
        add_bar(np.array([gx,  gy, gh]),  np.array([bx,  gy, gh * 0.88]), 0.55)
        add_bar(np.array([bx, -gy, 0.0]), np.array([bx, -gy, gh * 0.88]), 0.55)
        add_bar(np.array([bx,  gy, 0.0]), np.array([bx,  gy, gh * 0.88]), 0.55)
        add_bar(np.array([bx, -gy, 0.0]), np.array([bx,  gy, 0.0]), 0.55)
        # Net panels (back, top, left, right)
        add_quad([bx, -gy, 0.0], [bx, gy, 0.0], [bx, gy, gh * 0.88], [bx, -gy, gh * 0.88])
        add_quad([gx, -gy, gh], [gx, gy, gh], [bx, gy, gh * 0.88], [bx, -gy, gh * 0.88])
        add_quad([gx, -gy, 0.0], [bx, -gy, 0.0], [bx, -gy, gh * 0.88], [gx, -gy, gh])
        add_quad([gx,  gy, 0.0], [bx,  gy, 0.0], [bx,  gy, gh * 0.88], [gx,  gy, gh])

    return (
        (np.asarray(f_pos, np.float32), np.asarray(f_nrm, np.float32), np.asarray(f_idx, np.uint16)),
        (np.asarray(n_pos, np.float32), np.asarray(n_nrm, np.float32), np.asarray(n_idx, np.uint16)),
    )


def _quat_from_z_to_vec(v: np.ndarray) -> np.ndarray:
    """Return xyzw quaternion rotating local +Z `[0,0,1]` onto unit vector `v`."""
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    u = v / L
    dot = float(u[2])
    if dot > 0.99999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    if dot < -0.99999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # cross([0,0,1], u) = [-u_y, u_x, 0]
    q = np.array([-u[1], u[0], 0.0, 1.0 + dot], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q.astype(np.float32)


def export_scene_glb(
    out_path: Path,
    web_dir: Path,
    frame_ids: Sequence[int],
    fps: float,
    cams: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ball_xyz: np.ndarray,
    ball_obs_status: Dict[int, str],
    motion_frames: Sequence[Sequence[Dict[str, Any]]],
    actors_meta: Sequence[Dict[str, Any]],
    kits_spec: Dict[str, Any],
    *,
    legacy_boards: bool = False,
    legacy_board_path: Optional[Path] = None,
) -> Path:
    """Build an animated GLB. Only exact replays of old bundles use legacy_boards."""
    N = len(frame_ids)
    times = np.arange(N, dtype=np.float32) / float(max(fps, 1.0))

    bin_chunks: List[bytes] = []
    bin_len = 0
    buffer_views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    images: List[Dict[str, Any]] = []
    textures: List[Dict[str, Any]] = []
    materials: List[Dict[str, Any]] = []
    meshes: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []
    channels: List[Dict[str, Any]] = []
    samplers: List[Dict[str, Any]] = []

    def add_bytes(data: bytes, target: Optional[int] = None) -> int:
        nonlocal bin_len
        pad = (4 - (bin_len % 4)) % 4
        if pad:
            bin_chunks.append(b"\x00" * pad)
            bin_len += pad
        bv: Dict[str, Any] = {"buffer": 0, "byteOffset": bin_len, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        bin_chunks.append(data)
        bin_len += len(data)
        return bv_idx

    def add_accessor(arr: np.ndarray, comp_type: int, acc_type: str, target: Optional[int] = None, minmax: bool = False) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        bv_idx = add_bytes(raw, target=target)
        acc: Dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if minmax and arr.size > 0:
            if arr.ndim == 1:
                acc["min"] = [float(np.min(arr))]
                acc["max"] = [float(np.max(arr))]
            else:
                acc["min"] = [float(v) for v in np.min(arr, axis=0)]
                acc["max"] = [float(v) for v in np.max(arr, axis=0)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    def add_mesh(name: str, pos: np.ndarray, nrm: np.ndarray, indices: np.ndarray, mat_idx: int, uv: Optional[np.ndarray] = None) -> int:
        attrs: Dict[str, int] = {
            "POSITION": add_accessor(pos.astype(np.float32), 5126, "VEC3", target=34962, minmax=True),
            "NORMAL": add_accessor(nrm.astype(np.float32), 5126, "VEC3", target=34962),
        }
        if uv is not None:
            attrs["TEXCOORD_0"] = add_accessor(uv.astype(np.float32), 5126, "VEC2", target=34962)
        idx_acc = add_accessor(indices.astype(np.uint16), 5123, "SCALAR", target=34963)
        m_idx = len(meshes)
        meshes.append({"name": name, "primitives": [{"attributes": attrs, "indices": idx_acc, "material": mat_idx}]})
        return m_idx

    def add_mat(name: str, rgba: Sequence[float], rough: float = 0.78, metal: float = 0.0, alpha_mode: Optional[str] = None, double_sided: bool = False, tex_idx: Optional[int] = None) -> int:
        pbr: Dict[str, Any] = {"roughnessFactor": float(rough), "metallicFactor": float(metal)}
        if tex_idx is not None:
            pbr["baseColorTexture"] = {"index": tex_idx}
        else:
            pbr["baseColorFactor"] = [float(c) for c in rgba]
        mat: Dict[str, Any] = {"name": name, "pbrMetallicRoughness": pbr}
        if alpha_mode:
            mat["alphaMode"] = alpha_mode
        if double_sided:
            mat["doubleSided"] = True
        idx = len(materials)
        materials.append(mat)
        return idx

    def add_jpeg_texture(name: str, img_path: Path) -> Optional[int]:
        if not img_path.is_file():
            return None
        bv_idx = add_bytes(img_path.read_bytes())
        im_idx = len(images)
        images.append({"name": name, "bufferView": bv_idx, "mimeType": "image/jpeg"})
        t_idx = len(textures)
        textures.append({"source": im_idx})
        return t_idx

    # Shared animation time accessor
    time_acc = add_accessor(times, 5126, "SCALAR", minmax=True)

    # Textures & materials
    turf_tex = add_jpeg_texture("pitch_rgb", web_dir / "pitch_rgb.jpg")
    # Preserve historical buffer, material, mesh and node order for frozen SHA-256 references.
    if legacy_boards:
        ad_far_tex = add_jpeg_texture("ad_boards_far", legacy_board_path or web_dir / "ad_boards_far.jpg")
    mat_turf = add_mat("MownTurf", [0.22, 0.45, 0.24, 1.0], rough=0.92, tex_idx=turf_tex)
    mat_white = add_mat("WhiteMarkings", [0.95, 0.97, 0.95, 1.0], rough=0.55)
    mat_net = add_mat("GoalNet", [0.92, 0.95, 0.94, 0.28], rough=0.85, alpha_mode="BLEND", double_sided=True)
    mat_shadow = add_mat("ContactShadow", [0.03, 0.07, 0.05, 0.42], rough=1.0, alpha_mode="BLEND", double_sided=True)
    mat_ball = add_mat("Football", [0.97, 0.97, 0.98, 1.0], rough=0.35)
    if legacy_boards:
        mat_ad_far = add_mat("AdBoardsFar", [0.16, 0.20, 0.26, 1.0], rough=0.65, double_sided=True, tex_idx=ad_far_tex)
    mat_flag = add_mat("LinesmanFlag", [0.98, 0.78, 0.10, 1.0], rough=0.55, double_sided=True)

    # Team kit materials (sRGB -> linear approximation)
    def srgb_to_lin(rgb_255: Sequence[float]) -> List[float]:
        return [pow(max(0.0, min(1.0, float(c) / 255.0)), 2.2) for c in rgb_255] + [1.0]

    kit_mats: Dict[str, Dict[str, int]] = {}
    for kname in kits_spec:
        sp = kits_spec[kname]
        kit_mats[kname] = {
            "shirt": add_mat(f"{kname}_shirt", srgb_to_lin(sp["shirt_rgb"]), rough=0.72),
            "shorts": add_mat(f"{kname}_shorts", srgb_to_lin(sp["shorts_rgb"]), rough=0.75),
            "socks": add_mat(f"{kname}_socks", srgb_to_lin(sp["socks_rgb"]), rough=0.80),
        }
    skin_mats = [add_mat(f"skin_{i}", [pow(c, 2.2) for c in pal] + [1.0], rough=0.65) for i, pal in enumerate([[0.86, 0.65, 0.49], [0.80, 0.58, 0.42], [0.72, 0.51, 0.36], [0.54, 0.36, 0.24]])]
    boot_mat = add_mat("boots", [0.04, 0.04, 0.05, 1.0], rough=0.45)

    # Static scene meshes (in world Z-up coordinates; root node rotates Z-up -> glTF Y-up!)
    # Turf quad: pitch_rgb.jpg spans x in [-56, +56], y in [+38 (top, v=0) .. -38 (bottom, v=1)]
    turf_p = np.array([[-56.0, -38.0, 0.0], [56.0, -38.0, 0.0], [56.0, 38.0, 0.0], [-56.0, 38.0, 0.0]], dtype=np.float32)
    turf_n = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
    turf_uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    turf_i = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)
    mesh_turf = add_mesh("Turf", turf_p, turf_n, turf_i, mat_turf, uv=turf_uv)

    lp, ln, li = _make_pitch_lines_mesh()
    mesh_lines = add_mesh("PitchLines", lp, ln, li, mat_white)

    (gp, gn, gi), (np_, nn_, ni_) = _make_goals_mesh()
    mesh_goals = add_mesh("GoalFrames", gp, gn, gi, mat_white)
    mesh_nets = add_mesh("GoalNets", np_, nn_, ni_, mat_net)

    static_meshes = [
        ("PlayingSurface", mesh_turf),
        ("PitchLines", mesh_lines),
        ("GoalFrames", mesh_goals),
        ("GoalNets", mesh_nets),
    ]
    if legacy_boards:
        ad_p = np.array([[-54.0, 35.6, 0.0], [54.0, 35.6, 0.0], [54.0, 35.6, 1.15], [-54.0, 35.6, 1.15]], dtype=np.float32)
        ad_n = np.array([[0.0, -1.0, 0.0]] * 4, dtype=np.float32)
        mesh_ad_far = add_mesh("FarAdBoards", ad_p, ad_n, turf_i, mat_ad_far, uv=turf_uv)
        static_meshes.append(("FarAdBoards", mesh_ad_far))

    # Reusable dynamic geometry meshes (unit ball, shadow disc, unit limb cylinders & head sphere per kit)
    sp_p, sp_n, sp_i = _make_sphere_mesh(BALL_R, stacks=10, slices=14)
    mesh_ball = add_mesh("FootballMesh", sp_p, sp_n, sp_i, mat_ball)
    sd_p, sd_n, sd_i = _make_disc_mesh(1.0, segs=16)
    mesh_shadow = add_mesh("ShadowDisc", sd_p, sd_n, sd_i, mat_shadow)

    cyl_torso = _make_cylinder_mesh(0.16, 0.21, 1.0, segs=8)
    cyl_limb = _make_cylinder_mesh(0.068, 0.055, 1.0, segs=7)
    cyl_arm = _make_cylinder_mesh(0.050, 0.042, 1.0, segs=6)
    head_s = _make_sphere_mesh(0.115, stacks=7, slices=10)

    part_meshes: Dict[Tuple[str, str], int] = {}
    for kname in kits_spec:
        part_meshes[(kname, "torso")] = add_mesh(f"{kname}_torso", *cyl_torso, kit_mats[kname]["shirt"])
        part_meshes[(kname, "arm")] = add_mesh(f"{kname}_arm", *cyl_arm, kit_mats[kname]["shirt"])
        part_meshes[(kname, "thigh")] = add_mesh(f"{kname}_thigh", *cyl_limb, kit_mats[kname]["shorts"])
        part_meshes[(kname, "shin")] = add_mesh(f"{kname}_shin", *cyl_limb, kit_mats[kname]["socks"])
    head_meshes = [add_mesh(f"head_{i}", *head_s, sm) for i, sm in enumerate(skin_mats)]
    boot_mesh = add_mesh("boot", *_make_cylinder_mesh(0.055, 0.045, 1.0, segs=6), boot_mat)

    # Root node converting world Z-up (X, Y, Z) -> glTF Y-up (X, Z, -Y) via -90 deg rotation around X!
    root_children: List[int] = []
    root_idx = 0
    nodes.append({
        "name": "Pitch | Z up to Y up",
        "rotation": [-0.70710678, 0.0, 0.0, 0.70710678],
        "children": root_children,
    })

    for nm, mid in static_meshes:
        ni = len(nodes)
        nodes.append({"name": nm, "mesh": mid})
        root_children.append(ni)

    def add_anim_channel(node_idx: int, path: str, arr: np.ndarray, acc_type: str):
        out_acc = add_accessor(arr.astype(np.float32), 5126, acc_type)
        s_idx = len(samplers)
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": out_acc})
        channels.append({"sampler": s_idx, "target": {"node": node_idx, "path": path}})

    # Animated Ball + Ball Ground Shadow
    ball_tr = np.zeros((N, 3), dtype=np.float32)
    ball_sc = np.ones((N, 3), dtype=np.float32)
    ball_rot = np.zeros((N, 4), dtype=np.float32)
    bsh_tr = np.zeros((N, 3), dtype=np.float32)
    bsh_sc = np.zeros((N, 3), dtype=np.float32)
    for i, fid in enumerate(frame_ids):
        st = ball_obs_status.get(int(fid), "visible")
        p = np.asarray(ball_xyz[i], dtype=np.float64)
        if st == "offscreen" or not np.isfinite(p).all():
            ball_sc[i] = [0.0, 0.0, 0.0]
            bsh_sc[i] = [0.0, 0.0, 0.0]
            ball_rot[i] = [0.0, 0.0, 0.0, 1.0]
        else:
            ball_tr[i] = p.astype(np.float32)
            ang = float(i) * 0.35
            ball_rot[i] = [0.0, math.sin(0.5 * ang), 0.0, math.cos(0.5 * ang)]
            bsh_tr[i] = [float(p[0]), float(p[1]), 0.012]
            sr = max(0.08, 0.22 / (1.0 + 0.18 * max(0.0, float(p[2]) - BALL_R)))
            bsh_sc[i] = [sr, sr, 1.0]

    ball_node = len(nodes)
    nodes.append({"name": "Ball", "mesh": mesh_ball, "translation": ball_tr[0].tolist(), "rotation": ball_rot[0].tolist(), "scale": ball_sc[0].tolist()})
    root_children.append(ball_node)
    add_anim_channel(ball_node, "translation", ball_tr, "VEC3")
    add_anim_channel(ball_node, "rotation", ball_rot, "VEC4")
    add_anim_channel(ball_node, "scale", ball_sc, "VEC3")

    bsh_node = len(nodes)
    nodes.append({"name": "BallShadow", "mesh": mesh_shadow, "translation": bsh_tr[0].tolist(), "scale": bsh_sc[0].tolist()})
    root_children.append(bsh_node)
    add_anim_channel(bsh_node, "translation", bsh_tr, "VEC3")
    add_anim_channel(bsh_node, "scale", bsh_sc, "VEC3")

    # Animated Articulated Players driven directly by cleaned SMPL-X FK joints!
    # Map actor_id -> per-frame player dict
    actor_frames: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for fi in range(N):
        for pl in motion_frames[fi]:
            aid = str(pl.get("id", ""))
            if aid:
                actor_frames.setdefault(aid, {})[fi] = pl

    # Segment specs: (part_name, joint_a, joint_b, mesh_kind)
    bone_specs = [
        ("Torso", "pelvis", "neck", "torso"),
        ("LThigh", "leftHip", "leftKnee", "thigh"),
        ("LShin", "leftKnee", "leftAnkle", "shin"),
        ("LBoot", "leftAnkle", "leftToe", "boot"),
        ("RThigh", "rightHip", "rightKnee", "thigh"),
        ("RShin", "rightKnee", "rightAnkle", "shin"),
        ("RBoot", "rightAnkle", "rightToe", "boot"),
        ("LArm", "leftShoulder", "leftElbow", "arm"),
        ("LForearm", "leftElbow", "leftWrist", "arm"),
        ("RArm", "rightShoulder", "rightElbow", "arm"),
        ("RForearm", "rightElbow", "rightWrist", "arm"),
    ]

    for a_i, am in enumerate(actors_meta):
        aid = str(am["id"])
        fmap = actor_frames.get(aid)
        if not fmap:
            continue
        kit = str(am.get("kit", "home"))
        if kit not in kit_mats:
            kit = "home"

        # Ground shadow disc under player
        sh_tr = np.zeros((N, 3), dtype=np.float32)
        sh_sc = np.zeros((N, 3), dtype=np.float32)
        hd_tr = np.zeros((N, 3), dtype=np.float32)
        hd_sc = np.zeros((N, 3), dtype=np.float32)

        part_tr = {b[0]: np.zeros((N, 3), dtype=np.float32) for b in bone_specs}
        part_rot = {b[0]: np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (N, 1)) for b in bone_specs}
        part_sc = {b[0]: np.zeros((N, 3), dtype=np.float32) for b in bone_specs}

        for fi in range(N):
            pl = fmap.get(fi)
            if pl is None:
                continue
            xy = pl.get("xy") or [0.0, 0.0]
            sh_tr[fi] = [float(xy[0]), float(xy[1]), 0.014]
            sh_sc[fi] = [0.42, 0.42, 1.0]
            jnts = pl.get("joints") or {}
            if "head" in jnts:
                hd_tr[fi] = np.asarray(jnts["head"], dtype=np.float32)
                hd_sc[fi] = [1.0, 1.0, 1.0]
            for pname, ja, jb, _ in bone_specs:
                if ja in jnts and jb in jnts:
                    pa = np.asarray(jnts[ja], dtype=np.float64)
                    pb = np.asarray(jnts[jb], dtype=np.float64)
                    vec = pb - pa
                    L = float(np.linalg.norm(vec))
                    if L > 0.02:
                        part_tr[pname][fi] = pa.astype(np.float32)
                        part_rot[pname][fi] = _quat_from_z_to_vec(vec)
                        part_sc[pname][fi] = [1.0, 1.0, L]

        actor_children: List[int] = []
        # Shadow node
        ni = len(nodes)
        nodes.append({"name": f"{aid}_Shadow", "mesh": mesh_shadow, "translation": sh_tr[0].tolist(), "scale": sh_sc[0].tolist()})
        actor_children.append(ni)
        add_anim_channel(ni, "translation", sh_tr, "VEC3")
        add_anim_channel(ni, "scale", sh_sc, "VEC3")
        # Head node
        ni = len(nodes)
        nodes.append({"name": f"{aid}_Head", "mesh": head_meshes[a_i % len(head_meshes)], "translation": hd_tr[0].tolist(), "scale": hd_sc[0].tolist()})
        actor_children.append(ni)
        add_anim_channel(ni, "translation", hd_tr, "VEC3")
        add_anim_channel(ni, "scale", hd_sc, "VEC3")
        # Body segment nodes
        for pname, _, _, kind in bone_specs:
            mid = boot_mesh if kind == "boot" else part_meshes[(kit, kind)]
            ni = len(nodes)
            nodes.append({
                "name": f"{aid}_{pname}",
                "mesh": mid,
                "translation": part_tr[pname][0].tolist(),
                "rotation": part_rot[pname][0].tolist(),
                "scale": part_sc[pname][0].tolist(),
            })
            actor_children.append(ni)
            add_anim_channel(ni, "translation", part_tr[pname], "VEC3")
            add_anim_channel(ni, "rotation", part_rot[pname], "VEC4")
            add_anim_channel(ni, "scale", part_sc[pname], "VEC3")

        grp_idx = len(nodes)
        nodes.append({"name": aid, "children": actor_children})
        root_children.append(grp_idx)

    # Calibrated Camera Node (glTF camera looks along -Z, +Y up, +X right)
    K0, R0, C0 = cams[0]
    W_im = max(2.0 * float(K0[0, 2]), 640.0)
    H_im = max(2.0 * float(K0[1, 2]), 360.0)
    yfov = float(2.0 * math.atan(H_im / (2.0 * max(float(K0[1, 1]), 1.0))))
    # OpenCV camera coords have +X right, +Y down, +Z forward -> glTF camera has +X right, +Y up, -Z forward
    cv_to_gltf_cam = np.diag([1.0, -1.0, -1.0])
    R_cam_to_world_gltf = R0.T @ cv_to_gltf_cam
    q_cam = Rotation.from_matrix(R_cam_to_world_gltf).as_quat().astype(np.float32).tolist()
    cam_node = len(nodes)
    nodes.append({
        "name": "CalibratedCamera",
        "camera": 0,
        "translation": [float(v) for v in C0],
        "rotation": q_cam,
    })
    root_children.append(cam_node)

    # Finalize buffer padding
    pad = (4 - (bin_len % 4)) % 4
    if pad:
        bin_chunks.append(b"\x00" * pad)
        bin_len += pad
    bin_blob = b"".join(bin_chunks)

    gltf_doc: Dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "soccer_rebuild v2 | monocular 3D reconstruction"},
        "scene": 0,
        "scenes": [{"name": "SoccerScene", "nodes": [root_idx]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "cameras": [{
            "name": "BroadcastCam",
            "type": "perspective",
            "perspective": {"aspectRatio": W_im / H_im, "yfov": yfov, "znear": 0.2, "zfar": 350.0},
        }],
        "animations": [{
            "name": f"frames_{frame_ids[0]}_{frame_ids[-1]}_{int(round(fps))}fps",
            "channels": channels,
            "samplers": samplers,
        }],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    if images:
        gltf_doc["images"] = images
    if textures:
        gltf_doc["textures"] = textures

    json_bytes = json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    jpad = (4 - (len(json_bytes) % 4)) % 4
    if jpad:
        json_bytes += b" " * jpad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    with out_path.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))  # JSON
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))    # BIN
        f.write(bin_blob)
    return out_path


# ---------------------------------------------------------------------------
# 4. Self-Contained Zero-Server Single-File Offline Viewer (`offline_replay.html`)
# ---------------------------------------------------------------------------
def export_offline_replay_html(out_path: Path, web_dir: Path, *, include_glb: bool = True) -> Path:
    """Bundle the WebGL2 viewer and downloads. Respect --no-glb even in a reused directory."""
    html_src = (web_dir / "index.html").read_text(encoding="utf-8")
    css_src = (web_dir / "style.css").read_text(encoding="utf-8")
    motion_js = (web_dir / "motion-renderer.js").read_text(encoding="utf-8")
    webgl_js = (web_dir / "webgl-renderer.js").read_text(encoding="utf-8")
    app_js = (web_dir / "app.js").read_text(encoding="utf-8")

    # Collect every fetched/image asset into a base64 dictionary keyed by relative URL path
    assets: Dict[str, Tuple[str, str]] = {}
    frame_paths = set()
    mime_map = {
        ".json": "application/json",
        ".bin": "application/octet-stream",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".csv": "text/csv",
        ".glb": "model/gltf-binary",
    }
    for rel_name in (
        "data.json", "motion.json", "players_appearance.json",
        "smplx_pbr_mesh.bin", "smplx_uv_mesh.bin", "smplx_anim.bin",
        "player_uv_textures.json",
        "pitch_rgb.jpg",
        *(p.name for p in sorted(web_dir.glob("kit_*.png"))),
        *(p.name for p in sorted(web_dir.glob("uv_*.jpg"))),
        "trajectory.csv", "tracks.csv", "camera.json",
        "scene.glb",
    ):
        if rel_name == "scene.glb" and not include_glb:
            continue
        p = web_dir / rel_name
        if p.is_file():
            mime = mime_map.get(p.suffix.lower(), "application/octet-stream")
            payload = p.read_bytes()
            if rel_name == "data.json":
                data = json.loads(payload)
                include_glb = include_glb and data.get("meta", {}).get("hasGlb", True)
                # A previous export in the same directory may have covered a longer clip.
                frame_paths = {frame.get("image") for frame in data.get("frames", [])}
                del data
            assets[rel_name] = (mime, base64.b64encode(payload).decode("ascii"))
    frames_dir = web_dir / "frames"
    if frames_dir.is_dir():
        for fp in sorted(frames_dir.glob("*.jpg")):
            key = f"frames/{fp.name}"
            if key in frame_paths:
                assets[key] = ("image/jpeg", base64.b64encode(fp.read_bytes()).decode("ascii"))

    # Compact fetch + Image.src offline interceptor (works over file:// with zero HTTP server!)
    shim_js = (
        "window.__OFFLINE_ASSETS__="
        + json.dumps(assets, separators=(",", ":"))
        + """;
(function(){
  const A=window.__OFFLINE_ASSETS__,cache=new Map();
  const norm=u=>String(u||'').split('?')[0].replace(/^\\.\\//,'');
  function b64ToBytes(b){const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return u;}
  const origFetch=window.fetch?window.fetch.bind(window):null;
  window.fetch=function(input,init){
    const key=norm(typeof input==='string'?input:input?.url);
    if(A[key]){
      const [mime,b64]=A[key];
      const bytes=b64ToBytes(b64);
      return Promise.resolve({
        ok:true,status:200,headers:{get:()=>mime},
        arrayBuffer:()=>Promise.resolve(bytes.buffer),
        blob:()=>Promise.resolve(new Blob([bytes],{type:mime})),
        text:()=>Promise.resolve(new TextDecoder().decode(bytes)),
        json:()=>Promise.resolve(JSON.parse(new TextDecoder().decode(bytes))),
      });
    }
    if(origFetch)return origFetch(input,init);
    return Promise.reject(new Error('Offline asset missing: '+key));
  };
  const desc=Object.getOwnPropertyDescriptor(HTMLImageElement.prototype,'src');
  if(desc&&desc.set){
    Object.defineProperty(HTMLImageElement.prototype,'src',{
      get(){return desc.get.call(this);},
      set(v){
        const key=norm(v);
        if(A[key]){
          if(!cache.has(key))cache.set(key,'data:'+A[key][0]+';base64,'+A[key][1]);
          desc.set.call(this,cache.get(key));
        }else{desc.set.call(this,v);}
      }
    });
  }
})();
"""
    )

    # Inline CSS and scripts cleanly into index.html
    import re as _re
    out_html = _re.sub(
        r'<link rel="stylesheet" href="style\.css[^"]*">',
        lambda _: f"<style>\n{css_src}\n</style>",
        html_src,
    )
    out_html = _re.sub(
        r'<script src="motion-renderer\.js[^"]*"></script>',
        lambda _: f"<script>\n{shim_js}\n</script>\n<script>\n{motion_js}\n</script>",
        out_html,
    )
    out_html = _re.sub(
        r'<script src="webgl-renderer\.js[^"]*"></script>',
        lambda _: f"<script>\n{webgl_js}\n</script>",
        out_html,
    )
    out_html = _re.sub(
        r'<script src="app\.js[^"]*"></script>',
        lambda _: f"<script>\n{app_js}\n</script>",
        out_html,
    )
    out_path.write_text(out_html, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# 5. Optional 1080p MP4 Renders (`orig_cam.mp4` + `follow.mp4`)
# ---------------------------------------------------------------------------
def _encode_frames_ffmpeg(frames_dir: Path, out_mp4: Path, fps: float) -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", f"{fps:.3f}",
        "-i", str(frames_dir / "f_%06d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, check=False)
    return res.returncode == 0 and out_mp4.is_file()


def _orbit_cam_matrix(
    target: np.ndarray, yaw: float, elev: float, dist: float, f_px: float, W: int, H: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cy, sy = math.cos(yaw), math.sin(yaw)
    ce, se = math.cos(elev), math.sin(elev)
    C = np.array([target[0] - dist * sy * ce, target[1] - dist * cy * ce, target[2] + dist * se], dtype=np.float64)
    fwd = target - C
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    K = np.array([[f_px, 0.0, 0.5 * W], [0.0, f_px, 0.5 * H], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, R, C


def _lens_remap(K: np.ndarray, k1: float, size_wh: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pinhole render intrinsics and inverse radial map for the complete original-camera image."""
    w, h = size_wh
    dx = np.arange(w, dtype=np.float32)[None, :] - float(K[0, 2])
    dy = np.arange(h, dtype=np.float32)[:, None] - float(K[1, 2])
    q = k1 * ((dx / float(K[0, 0])) ** 2 + (dy / float(K[1, 1])) ** 2)
    invalid = q < -4.0 / 27.0
    np.maximum(q, -4.0 / 27.0, out=q)
    # Match the WebGL lens pass. s = ru / rd, so s * (1 + q * s^2) = 1.
    s = np.ones_like(q)
    for _ in range(7):
        a = q * s * s
        s -= (s * (1.0 + a) - 1.0) / np.maximum(1.0e-6, 1.0 + 3.0 * a)
    zoom = min(1.0, 1.0 / float(s.max()))
    pinhole = K.copy()
    pinhole[0, 0] *= zoom
    pinhole[1, 1] *= zoom
    s *= zoom
    map_x = dx * s + float(K[0, 2])
    map_y = dy * s + float(K[1, 2])
    map_x[invalid] = map_y[invalid] = -1.0
    return pinhole, map_x, map_y


def export_preview_videos(
    out_dir: Path,
    web_dir: Path,
    frame_ids: Sequence[int],
    fps: float,
    cams: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    k1s: Sequence[float],
    ball_xyz: np.ndarray,
    ball_obs_status: Dict[int, str],
    motion_frames: Sequence[Sequence[Dict[str, Any]]],
    kits_spec: Dict[str, Any],
    size_wh: Tuple[int, int] = (1280, 720),
    source_wh: Optional[Sequence[int]] = None,
) -> Dict[str, Optional[str]]:
    """Render clean `orig_cam.mp4` (calibrated original view) and `follow.mp4` (smooth 3D follow cam)."""
    if shutil.which("ffmpeg") is None:
        return {"orig_cam_mp4": None, "follow_mp4": None}

    W, H = size_wh
    N = len(frame_ids)
    pitch_img = cv2.imread(str(web_dir / "pitch_rgb.jpg"), cv2.IMREAD_COLOR)
    if pitch_img is None:
        pitch_img = np.full((760, 1120, 3), (45, 92, 54), dtype=np.uint8)
    PH, PW = pitch_img.shape[:2]

    # Precompute smooth 15-frame follow-cam targets (blending ball + active player centroid)
    raw_tgts = np.zeros((N, 3), dtype=np.float64)
    last_good = np.array([0.0, 0.0, 0.5], dtype=np.float64)
    for i, fid in enumerate(frame_ids):
        st = ball_obs_status.get(int(fid), "visible")
        pls = motion_frames[i]
        p_xy = np.mean([p["xy"] for p in pls], axis=0) if pls else last_good[:2]
        if st != "offscreen" and np.isfinite(ball_xyz[i]).all():
            t = np.array([0.72 * ball_xyz[i, 0] + 0.28 * p_xy[0], 0.72 * ball_xyz[i, 1] + 0.28 * p_xy[1], min(1.8, 0.35 + 0.35 * ball_xyz[i, 2])])
            last_good = t
        else:
            t = np.array([p_xy[0], p_xy[1], 0.8])
        raw_tgts[i] = t
    sm_tgts = np.zeros_like(raw_tgts)
    for i in range(N):
        w_sum, acc = 0.0, np.zeros(3)
        for d in range(-9, 10):
            j = max(0, min(N - 1, i + d))
            w = 10.0 - abs(d)
            acc += w * raw_tgts[j]
            w_sum += w
        sm_tgts[i] = acc / w_sum

    # Reuse the previous lens map across static frames and the intervening follow-camera draws.
    last_lens = None
    lens_map = None

    def kit_bgr(team: str, part: str = "shirt_rgb") -> Tuple[int, int, int]:
        rgb = kits_spec.get(team, kits_spec["home"]).get(part, [220, 220, 220])
        return (int(rgb[2]), int(rgb[1]), int(rgb[0]))

    def render_one(i: int, K: np.ndarray, R: np.ndarray, C: np.ndarray, k1: float, label: str) -> np.ndarray:
        nonlocal last_lens, lens_map
        if k1:
            key = (K.tobytes(), k1)
            if key != last_lens:
                lens_map = _lens_remap(K, k1, size_wh)
                last_lens = key
            K, map_x, map_y = lens_map
        # Project ground plane using inverse homography directly on pitch grid
        H_w2i = K @ np.column_stack([R[:, 0], R[:, 1], -R @ C])
        # Map pixel -> pitch (x,y) -> turf texture pixel via cv2.warpPerspective
        M_tex2w = np.array([
            [112.0 / (PW - 1.0), 0.0, -56.0],
            [0.0, -76.0 / (PH - 1.0), 38.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        H_tex2img = H_w2i @ M_tex2w
        warped = cv2.warpPerspective(pitch_img, H_tex2img, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(30, 24, 15))
        canvas = warped

        def proj(pt: Sequence[float]) -> Optional[Tuple[int, int, float]]:
            xc = R @ (np.asarray(pt, dtype=np.float64) - C)
            if xc[2] <= 0.3:
                return None
            xn, yn = float(xc[0] / xc[2]), float(xc[1] / xc[2])
            return int(round(K[0, 0] * xn + K[0, 2])), int(round(K[1, 1] * yn + K[1, 2])), float(xc[2])

        def draw_seg(a, b, col, thick=2):
            pa, pb = proj(a), proj(b)
            if pa is not None and pb is not None:
                cv2.line(canvas, (pa[0], pa[1]), (pb[0], pb[1]), col, thick, cv2.LINE_AA)

        # Crisp pitch chalk lines & goal frames
        wcol = (232, 240, 232)
        for a, b in [
            ([-52.5, -34, 0], [52.5, -34, 0]), ([-52.5, 34, 0], [52.5, 34, 0]),
            ([-52.5, -34, 0], [-52.5, 34, 0]), ([52.5, -34, 0], [52.5, 34, 0]), ([0, -34, 0], [0, 34, 0]),
        ]:
            draw_seg(a, b, wcol, 1)
        for sgn in (-1.0, 1.0):
            for a, b in [
                ([sgn * 36, -20.16, 0], [sgn * 52.5, -20.16, 0]), ([sgn * 36, 20.16, 0], [sgn * 52.5, 20.16, 0]),
                ([sgn * 36, -20.16, 0], [sgn * 36, 20.16, 0]),
                ([sgn * 47, -9.16, 0], [sgn * 52.5, -9.16, 0]), ([sgn * 47, 9.16, 0], [sgn * 52.5, 9.16, 0]),
                ([sgn * 47, -9.16, 0], [sgn * 47, 9.16, 0]),
                ([sgn * 52.5, -3.66, 0], [sgn * 52.5, -3.66, 2.44]), ([sgn * 52.5, 3.66, 0], [sgn * 52.5, 3.66, 2.44]),
                ([sgn * 52.5, -3.66, 2.44], [sgn * 52.5, 3.66, 2.44]),
            ]:
                draw_seg(a, b, wcol, 2)

        # Depth-sort players back-to-front and render articulated silhouettes + ground shadows
        draw_items = []
        for pl in motion_frames[i]:
            xy = pl.get("xy") or [0, 0]
            p0 = proj([xy[0], xy[1], 0.9])
            if p0 is not None:
                draw_items.append((p0[2], pl))
        draw_items.sort(key=lambda x: -x[0])

        for depth, pl in draw_items:
            xy = pl["xy"]
            team = pl.get("team", "home")
            sc = float(K[0, 0]) / max(depth, 1.0)
            # Ground contact shadow
            pg = proj([xy[0], xy[1], 0.01])
            if pg is not None:
                rx = max(3, int(round(0.36 * sc)))
                ry = max(2, int(round(0.14 * sc)))
                overlay = canvas.copy()
                cv2.ellipse(overlay, (pg[0], pg[1]), (rx, ry), 0, 0, 360, (12, 24, 15), -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)
            jnts = pl.get("joints") or {}
            col_sh = kit_bgr(team, "shirt_rgb")
            col_st = kit_bgr(team, "shorts_rgb")
            col_sk = kit_bgr(team, "socks_rgb")
            t_limb = max(2, int(round(0.10 * sc)))
            t_torso = max(3, int(round(0.24 * sc)))
            for a, b, col, th in [
                ("leftHip", "leftKnee", col_st, t_limb), ("leftKnee", "leftAnkle", col_sk, max(1, t_limb - 1)),
                ("rightHip", "rightKnee", col_st, t_limb), ("rightKnee", "rightAnkle", col_sk, max(1, t_limb - 1)),
                ("pelvis", "neck", col_sh, t_torso),
                ("leftShoulder", "leftElbow", col_sh, max(1, t_limb - 1)), ("leftElbow", "leftWrist", (150, 180, 210), max(1, t_limb - 2)),
                ("rightShoulder", "rightElbow", col_sh, max(1, t_limb - 1)), ("rightElbow", "rightWrist", (150, 180, 210), max(1, t_limb - 2)),
            ]:
                if a in jnts and b in jnts:
                    draw_seg(jnts[a], jnts[b], col, th)
            if "head" in jnts:
                ph = proj(jnts["head"])
                if ph is not None:
                    cv2.circle(canvas, (ph[0], ph[1]), max(2, int(round(0.12 * sc))), (145, 178, 215), -1, cv2.LINE_AA)

        # Glowing 16-frame ball trail + football + turf shadow
        fid = int(frame_ids[i])
        st = ball_obs_status.get(fid, "visible")
        if st != "offscreen":
            prev_p = None
            for j in range(max(0, i - 15), i + 1):
                if ball_obs_status.get(int(frame_ids[j]), "visible") == "offscreen":
                    prev_p = None
                    continue
                pj = proj(ball_xyz[j])
                if pj is not None and prev_p is not None:
                    cv2.line(canvas, (prev_p[0], prev_p[1]), (pj[0], pj[1]), (131, 255, 226), 2, cv2.LINE_AA)
                prev_p = pj
            pb = proj(ball_xyz[i])
            pbg = proj([ball_xyz[i, 0], ball_xyz[i, 1], 0.01])
            if pbg is not None:
                cv2.ellipse(canvas, (pbg[0], pbg[1]), (5, 2), 0, 0, 360, (12, 24, 15), -1, cv2.LINE_AA)
            if pb is not None:
                r_b = max(4, int(round(BALL_R * float(K[0, 0]) / max(pb[2], 1.0))))
                cv2.circle(canvas, (pb[0], pb[1]), r_b, (248, 248, 250), -1, cv2.LINE_AA)
                cv2.circle(canvas, (pb[0], pb[1]), r_b + 1, (30, 38, 34), 1, cv2.LINE_AA)

        # Apply the same lens once to turf, field markings, silhouettes and ball.
        if k1:
            canvas = cv2.remap(canvas, map_x, map_y, cv2.INTER_LINEAR, borderValue=(30, 24, 15))

        # Clean HUD pill
        cv2.rectangle(canvas, (14, 14), (350, 48), (18, 26, 22), -1)
        cv2.putText(canvas, f"{label} | f={fid} | {(fid - frame_ids[0]) / fps:.2f}s | {st}", (24, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (196, 245, 118), 1, cv2.LINE_AA)
        return canvas

    res_paths: Dict[str, Optional[str]] = {"orig_cam_mp4": None, "follow_mp4": None}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        d_orig = tmp_p / "orig"
        d_foll = tmp_p / "follow"
        d_orig.mkdir(); d_foll.mkdir()

        # Scale calibrated intrinsics to video output W x H
        for i in range(N):
            K_i, R_i, C_i = cams[i]
            src_w, src_h = source_wh if source_wh is not None else (
                max(2.0 * float(K_i[0, 2]), 640.0),
                max(2.0 * float(K_i[1, 2]), 360.0),
            )
            K_sc = np.array([
                [K_i[0, 0] * (W / src_w), 0.0, K_i[0, 2] * (W / src_w)],
                [0.0, K_i[1, 1] * (H / src_h), K_i[1, 2] * (H / src_h)],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            im_o = render_one(i, K_sc, R_i, C_i, float(k1s[i]), "3D OrigCam")
            cv2.imwrite(str(d_orig / f"f_{i:06d}.png"), im_o)

            # Smooth dynamic follow camera orbiting around sm_tgts[i]
            t_frac = i / max(N - 1, 1)
            Kf, Rf, Cf = _orbit_cam_matrix(
                sm_tgts[i],
                yaw=0.18 + 0.36 * t_frac,
                elev=0.46 + 0.08 * math.sin(math.pi * t_frac),
                dist=21.0 - 4.0 * t_frac,
                f_px=1320.0 * (W / 1280.0),
                W=W, H=H,
            )
            im_f = render_one(i, Kf, Rf, Cf, 0.0, "3D Follow")
            cv2.imwrite(str(d_foll / f"f_{i:06d}.png"), im_f)

        orig_mp4 = out_dir / "orig_cam.mp4"
        foll_mp4 = out_dir / "follow.mp4"
        if _encode_frames_ffmpeg(d_orig, orig_mp4, fps):
            res_paths["orig_cam_mp4"] = str(orig_mp4)
        if _encode_frames_ffmpeg(d_foll, foll_mp4, fps):
            res_paths["follow_mp4"] = str(foll_mp4)
    return res_paths
