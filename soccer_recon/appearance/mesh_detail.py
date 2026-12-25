"""Pure appearance-only mesh sculpting & pro-cleat helpers (zero motion dependencies).

Extracted cleanly from dev/player-realism's appearance layer so feat/dkw-realism-blender
upgrades only the canonical rest-pose hair silhouette, subtle athletic garment tailoring,
and 1024px boot detail without importing or altering any kinematics/pose code.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def ramp(x: np.ndarray | float) -> np.ndarray:
    """Smooth cubic Hermite ramp on [0, 1]."""
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def find_temple_hair_islands(atlas: Dict[str, np.ndarray]) -> np.ndarray:
    """Detect disconnected temple hair shards in the duplicated hair cap by topology."""
    m = atlas["mat_u"]
    f = atlas["faces_uv"]
    tri = f[(m[f] == 0).all(1)]
    if len(tri) == 0:
        return np.zeros(len(m), dtype=bool)
    a = tri.ravel()
    b = np.roll(tri, 1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(a), dtype=np.float32), (a, b)), shape=(len(m), len(m)))
    _, ids = connected_components(graph, directed=False)
    hair_ids = ids[m == 0]
    if len(hair_ids) == 0:
        return np.zeros(len(m), dtype=bool)
    main = int(np.argmax(np.bincount(hair_ids)))
    return (m == 0) & (ids != main)


def sculpt_hair_silhouette(
    atlas: Dict[str, np.ndarray],
    pos: np.ndarray,
    style: int = 0,
) -> np.ndarray:
    """Refine duplicated hair cap silhouette while keeping scalp & ear seams closed."""
    out = pos.astype(np.float32, copy=True)
    x, y, z = atlas["pos_u"].T
    m = atlas["mat_u"]
    cap = m == 0
    if not np.any(cap):
        return out

    # Pull duplicated ear triangles cleanly behind the actual sculpted ears
    ear = ramp((np.abs(x) - 0.049) / 0.024) * ramp((0.695 - y) / 0.032) * ramp((z + 0.078) / 0.032) * cap
    out[:, 0] *= 1.0 - 0.243 * ear
    out[:, 2] -= 0.006 * ear

    # Taper sharp nape smoothly into the back of the neck
    nape = ramp((0.661 - y) / 0.038) * ramp((-z - 0.049) / 0.037)
    out[:, 2] -= (0.001 + 0.008 * ramp((y - 0.585) / 0.022)) * nape * cap
    out[:, 2] += 0.004 * ramp((y - 0.577) / 0.027) * nape * (m == 1)

    # Organic athletic hair crown undulation
    upper = ramp((y - 0.676) / 0.054) * cap
    out[:, 0] += upper * (0.002 * np.sin(96.0 * z + 51.0 * y) + 0.0025 * ramp((0.05 - z) / 0.12))
    out[:, 1] += upper * (0.0023 * np.sin(x * 92.0 + z * 39.0) + 0.0013 * np.cos(120.0 * z - 53.0 * x))

    # Laplacian smooth on the duplicated hair cap interior (anchors face & rim)
    f = atlas["faces_uv"]
    tri = f[np.all(cap[f], axis=1)]
    if len(tri) > 0:
        i = tri.ravel()
        j = np.roll(tri, 1, axis=1).ravel()
        a, b = np.r_[i, j], np.r_[j, i]
        weight = ramp((y - 0.647) / 0.037) * cap
        strength = (0.46 * weight)[:, None]
        degree = np.maximum(np.bincount(a, minlength=len(out)), 1)
        for _ in range(3):
            total = np.zeros_like(out)
            np.add.at(total, a, out[b])
            out += strength * (total / degree[:, None] - out)

    # Sink disconnected temple shards cleanly inside the cranium
    islands = find_temple_hair_islands(atlas)
    if np.any(islands):
        out[islands, 2] -= 0.025
        out[islands, 0] *= 0.75
        out[islands, 1] -= 0.010

    rim = ramp((z - 0.006) / 0.025) * ramp((0.735 - y) / 0.027) * cap * (~islands)
    out[:, 1] -= rim * (0.003 + 0.004 * ramp((np.abs(x) - 0.017) / 0.032))
    out[:, 2] += 0.001 * rim

    if style == 4:
        restore = ramp((y - 0.657) / 0.032) * ramp((0.746 - y) / 0.025)
        restore = np.maximum(restore, ramp((0.63 - y) / 0.03) * ramp((-z - 0.044) / 0.03))
        restore *= cap * (~islands)
        out += (0.0056 * restore)[:, None] * atlas["nrm_u"]

    # Bring loose forehead hairline into a clean natural arc
    front = ramp((z - 0.014) / 0.025) * ramp((0.732 - y) / 0.020) * cap * (~islands)
    curve = 0.702 - 0.010 * (x / 0.055) ** 2 + 0.0013 * np.sin(102.0 * x)
    out[:, 1] += 0.69 * front * (curve - out[:, 1])

    # Prevent lower temple flare
    temple = ramp((np.abs(x) - 0.046) / 0.02) * ramp((y - 0.652) / 0.018) * ramp((0.703 - y) / 0.019) * ramp((z + 0.028) / 0.028)
    out[:, 0] += 0.003 * np.sign(x) * temple * cap
    return out.astype(np.float32)


def tailor_garment_silhouette(
    atlas: Dict[str, np.ndarray],
    pos: np.ndarray,
    long_sleeve: bool = False,
) -> np.ndarray:
    """Add subtle match-fit athletic ease to canonical jersey hem & shorts (rest pose only)."""
    x, y, _ = atlas["pos_u"].T
    m = atlas["mat_u"]
    waist = ramp((0.35 - y) / 0.23) * ramp((0.216 - np.abs(x)) / 0.050) * (m == 2)
    hem = np.exp(-((y - 0.025) / 0.042) ** 2)
    side = ramp((np.abs(x) - 0.028) / 0.082)
    drape = (0.004 + 0.005 * side + 0.005 * hem) * waist
    drape += 0.004 * ramp((np.abs(x) - 0.175) / 0.12) * (m == 2)
    drape += 0.006 * ramp((0.02 - y) / 0.19) * (m == 3)
    if long_sleeve:
        drape += 0.0028 * ramp((np.abs(x) - 0.31) / 0.065) * ramp((0.67 - np.abs(x)) / 0.047) * (m == 1)
    out = pos + atlas["nrm_u"] * drape[:, None]
    out[:, 1] -= 0.009 * waist * hem
    return out.astype(np.float32)


def paint_pro_boots_1024(
    uv_rgb: np.ndarray,
    boot_rgb: tuple[int, int, int],
    accent_rgb: tuple[int, int, int],
) -> np.ndarray:
    """Paint high-detail laced football cleats onto Charts 12 & 13 of a 1024x1024 UV atlas."""
    out = uv_rgb.copy()
    base = np.array(boot_rgb, dtype=np.float32)
    accent = np.array(accent_rgb, dtype=np.float32)
    for l_col, r_col in ((22, 275), (298, 551)):
        roi = out[950:1007, l_col:r_col].astype(np.float32)
        yy, xx = np.indices(roi.shape[:2], dtype=np.float32)
        u = (xx / (r_col - l_col - 1) - 0.5) * 2.0
        toe = np.exp(-((yy - 31.0 - 12.0 * np.abs(u)) / 1.3) ** 2)
        heel = ramp((np.abs(u) - 0.60) / 0.31) * ramp((47.0 - yy) / 15.0)
        stripes = (
            np.exp(-((np.abs(u) - 0.30 - (yy - 27.0) * 0.008) / 0.032) ** 2)
            * ramp((yy - 13.0) / 8.0)
            * ramp((42.0 - yy) / 8.0)
        )
        micro = 0.015 * np.cos(1.94 * xx + 1.6 * yy) + 0.022 * np.cos(1.95 * xx - 1.6 * yy)
        field = 0.96 + 0.047 * np.cos(10.0 * u + 0.17 * yy) + micro - 0.18 * toe - 0.25 * heel
        boot = base[None, None, :] * field[..., None]
        boot = boot * (1.0 - 0.72 * stripes[..., None]) + accent[None, None, :] * (0.72 * stripes[..., None])
        tongue = ramp((0.159 - np.abs(u)) / 0.05) * ramp((yy - 3.0) / 6.0) * ramp((32.0 - yy) / 4.0)
        lace = np.maximum(np.cos(1.44 * yy + 13.0 * u), np.cos(1.44 * yy - 13.0 * u))
        laces = base * 0.72 + (235.0 - base * 0.72) * ramp((lace - 0.42) / 0.34)[..., None]
        boot = boot * (1.0 - tongue[..., None]) + laces * tongue[..., None]
        sole = ramp((yy - 38.0 - 1.2 * np.cos(6.0 * u)) / 2.3)[..., None]
        boot = boot * (1.0 - sole) + sole * np.maximum(24.0, base * 0.28 + accent * 0.18)
        w = ramp((yy - 1.0) / 3.0)[..., None]
        out[950:1007, l_col:r_col] = np.clip(roi * (1.0 - w) + boot * w, 0, 255).astype(np.uint8)
    return out
