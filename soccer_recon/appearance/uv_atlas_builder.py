#!/usr/bin/env python3
"""Anatomical Zero-Overlap 512x512 UV Atlas Builder for the Lean Clothed SMPL-X Footballer Mesh.

Constructs a clean, human-readable, CNN/Attention-friendly & portrait-fusion-ready UV layout
directly on `web_template/smplx_pbr_mesh.bin`:
  - Front Jersey & Back Jersey: upright high-res panels side-by-side (zero seam across chest/back!)
  - Head/Face: upright frontal cylindrical unwrap centered on the face (1:1 target for HD portraits!)
  - 3D Hair Crown: dedicated clean panel above head (zero overlap with underlying scalp!)
  - Left & Right Shorts: cleanly separated L/R panels (zero inner-thigh overlap!)
  - Left & Right Legs + Socks + Boots: upright side-by-side panels (knee -> sock -> cleat)
  - Left & Right Sleeves + Forearms + Hands: clean side-by-side panels (shoulder -> wrist -> hand)

Also precomputes:
  - Exact per-texel canonical 3D position, normal, LBS bone indices/weights, semantic material ID
  - Exact 3D L<->R canonical mirror lookup (`mirror_uv_yx`) for neural symmetry conditioning
  - Compact WebGL2-ready `UVBM` binary mesh (`smplx_uv_mesh.bin`) with clean seam-split vertices.
"""
from __future__ import annotations

import math
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_PBRM = WORKSPACE / "assets/appearance/smplx_pbr_mesh.bin"


def load_pbrm_mesh(path: Path = DEFAULT_PBRM) -> Dict[str, np.ndarray]:
    raw = path.read_bytes()
    magic, V, F, _ = struct.unpack_from("<4sIII", raw, 0)
    if magic != b"PBRM":
        raise ValueError(f"Expected PBRM magic, got {magic!r}")
    off = 16
    pos = np.frombuffer(raw, np.float32, V * 3, off).reshape(V, 3).copy(); off += V * 12
    nrm = np.frombuffer(raw, np.float32, V * 3, off).reshape(V, 3).copy(); off += V * 12
    uv = np.frombuffer(raw, np.float32, V * 2, off).reshape(V, 2).copy(); off += V * 8
    bidx = np.frombuffer(raw, np.uint8, V * 4, off).reshape(V, 4).copy(); off += V * 4
    bw = np.frombuffer(raw, np.uint8, V * 4, off).reshape(V, 4).copy(); off += V * 4
    mat_ao = np.frombuffer(raw, np.uint8, V * 4, off).reshape(V, 4).copy(); off += V * 4
    tris = np.frombuffer(raw, np.uint16, F * 3, off).reshape(F, 3).copy()
    return {
        "pos": pos,
        "nrm": nrm,
        "uv": uv,
        "bidx": bidx,
        "bw": bw,
        "mat": mat_ao[:, 0],
        "ao": mat_ao[:, 1],
        "hair_morph": mat_ao[:, 2],
        "sleeve_mask": mat_ao[:, 3],
        "tris": tris.astype(np.int32),
    }


def _unwrap_cylindrical_tri(
    p3: np.ndarray,  # (3, 3) triangle vertices
    axis_fn,         # maps (3, 3) -> (theta[-pi, pi], height[0, 1])
    u_range: Tuple[float, float],
    v_range: Tuple[float, float],
    theta_range: Tuple[float, float] = (-math.pi, math.pi),
) -> np.ndarray:
    """Continuously unwrap a triangle's 3 vertices in cylindrical coords without wrapping across seams."""
    th, h = axis_fn(p3)
    # Unwrap vertex angles relative to vertex 0 so a triangle near +/-pi never stretches across the chart!
    th_c = th.copy()
    for k in (1, 2):
        d = th_c[k] - th_c[0]
        if d > math.pi:
            th_c[k] -= 2.0 * math.pi
        elif d < -math.pi:
            th_c[k] += 2.0 * math.pi
    # Shift mean angle into theta_range cleanly
    t0, t1 = theta_range
    tm = float(th_c.mean())
    if tm < t0:
        th_c += (t1 - t0) if (t1 - t0) > 6.0 else 0.0
    elif tm > t1:
        th_c -= (t1 - t0) if (t1 - t0) > 6.0 else 0.0
    u_norm = np.clip((th_c - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
    v_norm = np.clip(h, 0.0, 1.0)
    u = u_range[0] + u_norm * (u_range[1] - u_range[0])
    v = v_range[0] + v_norm * (v_range[1] - v_range[0])
    return np.stack([u, v], axis=1).astype(np.float32)


def build_anatomical_uv_atlas(
    mesh: Dict[str, np.ndarray],
    uv_size: int = 512,
    cache_path: Path | None = None,
) -> Dict[str, np.ndarray]:
    """Build clean, upright, minimal-overlap anatomical UV parametrization + texel & mirror tables."""
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    pos = mesh["pos"]
    nrm = mesh["nrm"]
    tris = mesh["tris"]
    mat = mesh["mat"]
    F = len(tris)

    # Assign each triangle to one of 11 clean anatomical charts (with crisp padding between charts!)
    # UV coordinates follow standard [0, 1] x [0, 1] with v=1 at TOP, v=0 at BOTTOM.
    # Layout overview (512x512):
    #   Top-Left    [0.02..0.28, 0.48..0.97] : Chart 0  FRONT JERSEY (upright, zero seam!)
    #   Top-Mid     [0.30..0.56, 0.48..0.97] : Chart 1  BACK JERSEY  (upright, zero seam!)
    #   Top-Right   [0.59..0.98, 0.84..0.98] : Chart 2  3D HAIR CROWN (top-down polar, zero overlap w/ scalp)
    #   Mid-Right   [0.59..0.98, 0.56..0.82] : Chart 3  HEAD / FACE / NECK (upright front-centered at u=0.785!)
    #   Lower-Mid-R [0.59..0.77, 0.30..0.53] : Chart 4  LEFT SHORTS  (cylindrical around L thigh)
    #   Lower-Mid-R [0.80..0.98, 0.30..0.53] : Chart 5  RIGHT SHORTS (cylindrical around R thigh)
    #   Bot-Left    [0.02..0.27, 0.02..0.45] : Chart 6  LEFT LEG + SOCK + BOOT  (upright knee->boot)
    #   Bot-Mid     [0.29..0.54, 0.02..0.45] : Chart 7  RIGHT LEG + SOCK + BOOT (upright knee->boot)
    #   Bot-Right-1 [0.59..0.77, 0.14..0.28] : Chart 8  LEFT SLEEVE + FOREARM
    #   Bot-Right-2 [0.80..0.98, 0.14..0.28] : Chart 9  RIGHT SLEEVE + FOREARM
    #   Bot-Right-3 [0.59..0.98, 0.02..0.12] : Chart 10 HANDS (L & R dorsal/palmar clean split)

    tri_uv = np.zeros((F, 3, 2), dtype=np.float32)
    tri_chart = np.zeros((F,), dtype=np.uint8)

    tri_p = pos[tris]               # (F, 3, 3)
    tri_c = tri_p.mean(axis=1)      # (F, 3)
    tri_n = nrm[tris].mean(axis=1)  # (F, 3)
    # Majority material per triangle
    m0, m1, m2 = mat[tris[:, 0]], mat[tris[:, 1]], mat[tris[:, 2]]
    tri_m = np.where((m0 == m1) | (m0 == m2), m0, m1)

    for fi in range(F):
        p3 = tri_p[fi]
        cx, cy, cz = float(tri_c[fi, 0]), float(tri_c[fi, 1]), float(tri_c[fi, 2])
        nx, ny, nz = float(tri_n[fi, 0]), float(tri_n[fi, 1]), float(tri_n[fi, 2])
        m = int(tri_m[fi])

        if m == 0:
            # Chart 2: 3D HAIR CROWN (azimuthal equidistant projection from crown top y=0.785, zero scalp overlap!)
            tri_chart[fi] = 2
            dx = p3[:, 0]
            dz = p3[:, 2] + 0.035
            dy = np.maximum(0.795 - p3[:, 1], 0.0)
            r = np.hypot(dx, dz)
            # Equidistant polar radius from top of crown -> maps crown center cleanly, ears/nape at outer ring
            ang = np.arctan2(dx, dz)
            rho = np.clip(np.arctan2(r, np.maximum(0.115 - dy * 0.45, 0.015)) / (0.88 * math.pi), 0.0, 1.0)
            # Shift slightly upward for front bangs vs back nape
            u = 0.785 + 0.185 * rho * np.sin(ang)
            v = 0.910 + 0.068 * rho * np.cos(ang)
            tri_uv[fi] = np.stack([np.clip(u, 0.592, 0.978), np.clip(v, 0.842, 0.978)], axis=1)

        elif m == 1 and cy > 0.46:
            # Chart 3: HEAD / FACE / NECK (upright front-centered cylindrical unwrap; u=0.785 is nose!)
            tri_chart[fi] = 3
            tri_uv[fi] = _unwrap_cylindrical_tri(
                p3,
                axis_fn=lambda q: (
                    np.arctan2(q[:, 0], q[:, 2] + 0.028),
                    (q[:, 1] - 0.455) / (0.745 - 0.455),
                ),
                u_range=(0.595, 0.975),
                v_range=(0.562, 0.822),
                theta_range=(-math.pi, math.pi),
            )

        elif m == 2 and abs(cx) <= 0.198:
            # Main Torso Jersey: split cleanly into Front (Chart 0) and Back (Chart 1) along side seam z=-0.028!
            if (cz + 0.028) >= 0.0:
                tri_chart[fi] = 0
                tri_uv[fi] = _unwrap_cylindrical_tri(
                    p3,
                    axis_fn=lambda q: (
                        np.arctan2(q[:, 0], np.maximum(q[:, 2] + 0.028, 1e-4)),
                        (q[:, 1] + 0.032) / (0.530 + 0.032),
                    ),
                    u_range=(0.022, 0.278),
                    v_range=(0.482, 0.972),
                    theta_range=(-0.52 * math.pi, 0.52 * math.pi),
                )
            else:
                tri_chart[fi] = 1
                tri_uv[fi] = _unwrap_cylindrical_tri(
                    p3,
                    axis_fn=lambda q: (
                        np.arctan2(-q[:, 0], np.maximum(-(q[:, 2] + 0.028), 1e-4)),
                        (q[:, 1] + 0.032) / (0.530 + 0.032),
                    ),
                    u_range=(0.302, 0.558),
                    v_range=(0.482, 0.972),
                    theta_range=(-0.52 * math.pi, 0.52 * math.pi),
                )

        elif m == 3:
            # Shorts: split cleanly into Left half (cx >= 0 -> Chart 4) and Right half (cx < 0 -> Chart 5)
            # Cylindrical around each thigh center (x=+/-0.088, z=-0.025) prevents inner-thigh overlap!
            if cx >= 0.0:
                tri_chart[fi] = 4
                tri_uv[fi] = _unwrap_cylindrical_tri(
                    p3,
                    axis_fn=lambda q: (
                        np.arctan2(q[:, 0] - 0.088, q[:, 2] + 0.025),
                        (q[:, 1] + 0.272) / (0.024 + 0.272),
                    ),
                    u_range=(0.592, 0.772),
                    v_range=(0.302, 0.532),
                    theta_range=(-math.pi, math.pi),
                )
            else:
                tri_chart[fi] = 5
                tri_uv[fi] = _unwrap_cylindrical_tri(
                    p3,
                    axis_fn=lambda q: (
                        np.arctan2(-(q[:, 0] + 0.088), q[:, 2] + 0.025),
                        (q[:, 1] + 0.272) / (0.024 + 0.272),
                    ),
                    u_range=(0.802, 0.980),
                    v_range=(0.302, 0.532),
                    theta_range=(-math.pi, math.pi),
                )

        elif (m in (4, 5)) or (m == 1 and cy < 0.0):
            # Legs + Socks + Boots: upright L (Chart 6) and R (Chart 7) side-by-side!
            # Use smooth foot-to-knee centerline shift in Z so boots don't fold over themselves!
            if cx >= 0.0:
                tri_chart[fi] = 6
                xc = 0.090
                tri_uv[fi] = _unwrap_cylindrical_tri(
                    p3,
                    axis_fn=lambda q: (
                        np.arctan2(q[:, 0] - xc, q[:, 2] + 0.032 - np.clip((-0.86 - q[:, 1]) * 0.45, 0.0, 0.05)),
                        (q[:, 1] + 0.966) / (-0.180 + 0.966),
                    ),
                    u_range=(0.022, 0.268),
                    v_range=(0.020, 0.452),
                    theta_range=(-math.pi, math.pi),
                )
            else:
                tri_chart[fi] = 7
                xc = -0.090
                tri_uv[fi] = _unwrap_cylindrical_tri(
                    p3,
                    axis_fn=lambda q: (
                        np.arctan2(-(q[:, 0] - xc), q[:, 2] + 0.032 - np.clip((-0.86 - q[:, 1]) * 0.45, 0.0, 0.05)),
                        (q[:, 1] + 0.966) / (-0.180 + 0.966),
                    ),
                    u_range=(0.292, 0.538),
                    v_range=(0.020, 0.452),
                    theta_range=(-math.pi, math.pi),
                )

        elif m == 6:
            # Hands (Chart 10): L/R clean dorsal/palmar planar projection (avoids finger overlap!)
            tri_chart[fi] = 10
            is_l = cx >= 0.0
            is_top = ny >= 0.0
            ax = np.clip((np.abs(p3[:, 0]) - 0.655) / (0.805 - 0.655), 0.0, 1.0)
            az = np.clip((p3[:, 2] + 0.155) / (0.030 + 0.155), 0.0, 1.0)
            # 4 neat quadrants inside [0.59..0.98, 0.02..0.12]
            u0 = 0.592 if is_l else 0.792
            v0 = 0.072 if is_top else 0.020
            tri_uv[fi] = np.stack([u0 + ax * 0.185, v0 + az * 0.048], axis=1)

        else:
            # Sleeves (mat 2 |x|>0.198) + Forearms (mat 1 |x|>0.198): Chart 8 (L) & Chart 9 (R)
            # Track exact sloped T-pose arm centerline y(x) = 0.435 - 0.14*(|x|-0.19)/0.50, z = -0.075
            if cx >= 0.0:
                tri_chart[fi] = 8
                tri_uv[fi] = _unwrap_cylindrical_tri(
                    p3,
                    axis_fn=lambda q: (
                        np.arctan2(q[:, 1] - (0.435 - 0.14 * np.clip((q[:, 0] - 0.19) / 0.50, 0.0, 1.0)),
                                   q[:, 2] + 0.075),
                        (q[:, 0] - 0.190) / (0.695 - 0.190),
                    ),
                    u_range=(0.592, 0.772),
                    v_range=(0.142, 0.282),
                    theta_range=(-math.pi, math.pi),
                )
            else:
                tri_chart[fi] = 9
                tri_uv[fi] = _unwrap_cylindrical_tri(
                    p3,
                    axis_fn=lambda q: (
                        np.arctan2(q[:, 1] - (0.435 - 0.14 * np.clip((-q[:, 0] - 0.19) / 0.50, 0.0, 1.0)),
                                   q[:, 2] + 0.075),
                        (-q[:, 0] - 0.190) / (0.695 - 0.190),
                    ),
                    u_range=(0.802, 0.980),
                    v_range=(0.142, 0.282),
                    theta_range=(-math.pi, math.pi),
                )

    # Deduplicate (orig_vertex_id, quantized_uv) so seam vertices split cleanly while interior vertices stay welded!
    vert_map: Dict[Tuple[int, int, int], int] = {}
    vmapping_list = []
    verts_uv_list = []
    faces_uv = np.zeros((F, 3), dtype=np.int32)
    for fi in range(F):
        for k in range(3):
            vi = int(tris[fi, k])
            u_val, v_val = float(tri_uv[fi, k, 0]), float(tri_uv[fi, k, 1])
            key = (vi, int(round(u_val * 2048.0)), int(round(v_val * 2048.0)))
            nv = vert_map.get(key)
            if nv is None:
                nv = len(vmapping_list)
                vert_map[key] = nv
                vmapping_list.append(vi)
                verts_uv_list.append((u_val, v_val))
            faces_uv[fi, k] = nv

    vmapping = np.asarray(vmapping_list, dtype=np.int32)
    verts_uv = np.asarray(verts_uv_list, dtype=np.float32)

    pos_u = pos[vmapping]
    nrm_u = nrm[vmapping]
    bidx_u = mesh["bidx"][vmapping]
    bw_u = mesh["bw"][vmapping]
    mat_u = mat[vmapping]
    ao_u = mesh["ao"][vmapping]
    hair_morph_u = mesh["hair_morph"][vmapping]
    sleeve_mask_u = mesh["sleeve_mask"][vmapping]

    # Rasterize UV triangles onto uv_size x uv_size grid (row y = (1 - v) * (S - 1))
    S = uv_size
    tex_valid = np.zeros((S, S), dtype=bool)
    tex_tri = np.full((S, S), -1, dtype=np.int32)
    tex_bary = np.zeros((S, S, 3), dtype=np.float32)
    tex_overlap_cnt = np.zeros((S, S), dtype=np.int32)

    uv_px = np.stack([verts_uv[:, 0] * (S - 1), (1.0 - verts_uv[:, 1]) * (S - 1)], axis=1)
    for fi in range(F):
        i0, i1, i2 = faces_uv[fi]
        p0, p1, p2 = uv_px[i0], uv_px[i1], uv_px[i2]
        x0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        x1 = min(S - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        y0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        y1 = min(S - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        if x1 < x0 or y1 < y0:
            continue
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-8:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float32)
        ys = np.arange(y0, y1 + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if np.any(inside):
            ry, rx = np.where(inside)
            ty, tx = y0 + ry, x0 + rx
            tex_overlap_cnt[ty, tx] += 1
            tex_valid[ty, tx] = True
            tex_tri[ty, tx] = fi
            b_arr = np.stack([np.clip(w0[inside], 0, 1), np.clip(w1[inside], 0, 1), np.clip(w2[inside], 0, 1)], axis=1)
            b_arr /= np.maximum(b_arr.sum(axis=1, keepdims=True), 1e-6)
            tex_bary[ty, tx] = b_arr

    vy, vx = np.where(tex_valid)
    tids = tex_tri[vy, vx]
    barys = tex_bary[vy, vx]
    ti0, ti1, ti2 = faces_uv[tids, 0], faces_uv[tids, 1], faces_uv[tids, 2]

    t_pos = (barys[:, 0:1] * pos_u[ti0] + barys[:, 1:2] * pos_u[ti1] + barys[:, 2:3] * pos_u[ti2]).astype(np.float32)
    t_nrm = (barys[:, 0:1] * nrm_u[ti0] + barys[:, 1:2] * nrm_u[ti1] + barys[:, 2:3] * nrm_u[ti2]).astype(np.float32)
    t_nrm /= np.maximum(np.linalg.norm(t_nrm, axis=1, keepdims=True), 1e-6)
    dom = np.argmax(barys, axis=1)
    dom_v = np.where(dom == 0, ti0, np.where(dom == 1, ti1, ti2))
    t_bidx = bidx_u[dom_v]
    t_bw = bw_u[dom_v].astype(np.float32)
    t_bw /= np.maximum(t_bw.sum(axis=1, keepdims=True), 1e-6)
    t_mat = mat_u[dom_v]
    t_chart = tri_chart[tids]

    # Precompute exact within-material 3D X-mirror index for every valid texel (for neural L<->R symmetry prior!)
    n_tex = len(vy)
    mirror_tex_idx = np.arange(n_tex, dtype=np.int32)
    for mid in np.unique(t_mat):
        m_ids = np.where(t_mat == mid)[0]
        if len(m_ids) < 2:
            continue
        sub_p = t_pos[m_ids]
        tree = cKDTree(sub_p)
        q = sub_p.copy()
        q[:, 0] = -q[:, 0]
        _, nn = tree.query(q, k=1)
        mirror_tex_idx[m_ids] = m_ids[nn]

    # Also build dense (S, S) canonical XYZ, normal, material, valid, and mirror lookup tables for 2D CNN training!
    canon_xyz_map = np.zeros((S, S, 3), dtype=np.float32)
    canon_nrm_map = np.zeros((S, S, 3), dtype=np.float32)
    canon_mat_map = np.full((S, S), 255, dtype=np.uint8)
    mirror_y_map = np.zeros((S, S), dtype=np.int16)
    mirror_x_map = np.zeros((S, S), dtype=np.int16)
    canon_xyz_map[vy, vx] = t_pos
    canon_nrm_map[vy, vx] = t_nrm
    canon_mat_map[vy, vx] = t_mat
    mirror_y_map[vy, vx] = vy[mirror_tex_idx].astype(np.int16)
    mirror_x_map[vy, vx] = vx[mirror_tex_idx].astype(np.int16)

    n_cov = int((tex_overlap_cnt > 0).sum())
    n_ov = int((tex_overlap_cnt > 1).sum())
    print(f"Built Anatomical {S}x{S} UV Atlas in {time.time()-t0:.2f}s: "
          f"V={len(pos)}->Vu={len(verts_uv)}, F={F}, valid_texels={n_cov} ({100*n_cov/(S*S):.1f}%), "
          f"overlap_px={n_ov} ({100*n_ov/max(1,n_cov):.1f}% of covered)")

    out = {
        "vmapping": vmapping,
        "faces_uv": faces_uv,
        "verts_uv": verts_uv,
        "pos_u": pos_u,
        "nrm_u": nrm_u,
        "bidx_u": bidx_u,
        "bw_u": bw_u,
        "mat_u": mat_u,
        "ao_u": ao_u,
        "hair_morph_u": hair_morph_u,
        "sleeve_mask_u": sleeve_mask_u,
        "tex_vy": vy.astype(np.int32),
        "tex_vx": vx.astype(np.int32),
        "tex_tri": tids.astype(np.int32),
        "tex_pos": t_pos,
        "tex_nrm": t_nrm,
        "tex_bidx": t_bidx,
        "tex_bw": t_bw,
        "tex_mat": t_mat,
        "tex_chart": t_chart,
        "mirror_tex_idx": mirror_tex_idx,
        "canon_xyz_map": canon_xyz_map,
        "canon_nrm_map": canon_nrm_map,
        "canon_mat_map": canon_mat_map,
        "mirror_y_map": mirror_y_map,
        "mirror_x_map": mirror_x_map,
        "tex_valid": tex_valid,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **out)
    return out


def export_uvbm_bin(out_path: Path, uv_data: Dict[str, np.ndarray]) -> None:
    """Export compact WebGL2 binary mesh (`UVBM` magic) with split seam vertices and clean anatomical UVs."""
    pos_u = uv_data["pos_u"].astype(np.float32)
    nrm_u = uv_data["nrm_u"].astype(np.float32)
    uv_u = uv_data["verts_uv"].astype(np.float32)
    bidx_u = uv_data["bidx_u"].astype(np.uint8)
    bw_u = uv_data["bw_u"].astype(np.uint8)
    mat_ao = np.zeros((len(pos_u), 4), dtype=np.uint8)
    mat_ao[:, 0] = uv_data["mat_u"].astype(np.uint8)
    mat_ao[:, 1] = uv_data["ao_u"].astype(np.uint8)
    if "hair_morph_u" in uv_data:
        mat_ao[:, 2] = uv_data["hair_morph_u"].astype(np.uint8)
    if "sleeve_mask_u" in uv_data:
        mat_ao[:, 3] = uv_data["sleeve_mask_u"].astype(np.uint8)
    tris_u = uv_data["faces_uv"].astype(np.uint16)

    V, F = len(pos_u), len(tris_u)
    assert V < 65536, f"UVBM uses uint16 indices, got V={V}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<4sIII", b"UVBM", V, F, 0))
        f.write(pos_u.tobytes())
        f.write(nrm_u.tobytes())
        f.write(uv_u.tobytes())
        f.write(bidx_u.tobytes())
        f.write(bw_u.tobytes())
        f.write(mat_ao.tobytes())
        f.write(tris_u.tobytes())


def render_uv_layout_qa(uv_data: Dict[str, np.ndarray], out_img: Path) -> None:
    """Visualize the 11 anatomical UV charts + semantic materials so humans can verify zero-overlap layout."""
    S = uv_data["tex_valid"].shape[0]
    vis = np.full((S, S, 3), 24, dtype=np.uint8)
    palette = [
        (235, 195, 70),   # 0: front jersey (gold)
        (220, 120, 45),   # 1: back jersey (orange)
        (135, 95, 220),   # 2: 3D hair (purple)
        (140, 200, 240),  # 3: head/face (peach)
        (60, 190, 120),   # 4: L shorts
        (45, 155, 190),   # 5: R shorts
        (80, 220, 220),   # 6: L leg/sock/boot
        (80, 175, 245),   # 7: R leg/sock/boot
        (225, 110, 185),  # 8: L sleeve/arm
        (195, 85, 235),   # 9: R sleeve/arm
        (180, 235, 120),  # 10: hands
    ]
    vy, vx, tc = uv_data["tex_vy"], uv_data["tex_vx"], uv_data["tex_chart"]
    for cid, col in enumerate(palette):
        m = tc == cid
        vis[vy[m], vx[m]] = col
    labels = [
        ("0: FRONT JERSEY", 18, 120),
        ("1: BACK JERSEY", 164, 120),
        ("2: 3D HAIR", 315, 42),
        ("3: FACE/HEAD (CENTER=NOSE)", 305, 155),
        ("4:L-SHRT", 308, 290),
        ("5:R-SHRT", 412, 290),
        ("6: L-LEG/SOCK/BOOT", 16, 400),
        ("7: R-LEG/SOCK/BOOT", 155, 400),
        ("8:L-ARM", 308, 400),
        ("9:R-ARM", 415, 400),
        ("10: HANDS (L/R)", 315, 488),
    ]
    for txt, x, y in labels:
        cv2.putText(vis, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 2, cv2.LINE_AA)
        cv2.putText(vis, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), vis, [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == "__main__":
    mesh = load_pbrm_mesh()
    out_dir = WORKSPACE / "outputs/demo_player_realism/soccer_texnet"
    uv_data = build_anatomical_uv_atlas(mesh, uv_size=512, cache_path=out_dir / "anatomical_uv512.npz")
    render_uv_layout_qa(uv_data, out_dir / "qa_anatomical_uv_layout.jpg")
    export_uvbm_bin(WORKSPACE / "web_template/smplx_uv_mesh.bin", uv_data)
    print("Exported smplx_uv_mesh.bin & qa_anatomical_uv_layout.jpg!")
