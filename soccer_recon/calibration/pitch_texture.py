"""Build a ground-only pitch texture from registered source views.

The renderer supplies field markings and goal geometry. Only the grass surface
belongs in the mosaic. This also applies to static cameras and to old solves.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from soccer_recon.calibration.pitch_line_refiner import build_standard_pitch_primitives

VERSION = 2


def _exclude_foreground(mask, record):
    """Mask all tracked objects including the ball before bilinear sampling."""
    h, w = mask.shape
    for obj in [*(record.get("objects") or []), record.get("ball")]:
        box = (obj or {}).get("bbox_xyxy")
        if box is None or len(box) != 4 or not np.isfinite(box).all():
            continue
        x1, y1, x2, y2 = box
        margin = max(2, round(0.06 * max(y2 - y1, x2 - x1)))
        left, top = max(0, math.floor(x1) - margin), max(0, math.floor(y1) - margin)
        right, bottom = min(w, math.ceil(x2) + margin + 1), min(h, math.ceil(y2) + margin + 1)
        if left < right and top < bottom:
            mask[top:bottom, left:right] = 0


def _grass_mask(image, record, u, v, in_view):
    """Estimate the turf colour distribution inside this view of the field.

    Use excess green as well as BGR to reject low-chroma foreground missed by
    the detector. Sampling the field rather than the full image excludes stands.
    """
    mask = np.full(image.shape[:2], 255, np.uint8)
    _exclude_foreground(mask, record)
    grid = np.s_[::8, ::8]
    ys = v[grid][in_view[grid]].round().astype(int)
    xs = u[grid][in_view[grid]].round().astype(int)
    sample = image[ys, xs][mask[ys, xs] != 0].astype(np.float32)
    if not len(sample):
        return np.zeros_like(mask)
    excess = sample[:, 1] - (sample[:, 0] + sample[:, 2]) / 2
    # Estimate scale with MAD. A small noise floor handles uniform compressed fields.
    colours = np.column_stack((sample, excess))
    centre = np.median(colours, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(colours - centre), axis=0), 3.0)
    lower, upper = (centre - 3.5 * scale).astype(float), (centre + 3.5 * scale).astype(float)
    mask &= cv2.inRange(image, lower[:3], upper[:3])
    green = cv2.transform(image.astype(np.int16), np.array([[-1, 2, -1]], np.float32))
    mask &= cv2.inRange(green, int(max(1, 2 * lower[3])), int(2 * upper[3]))
    # Keep source interpolation footprints clear of jersey and scoreboard edges.
    return cv2.erode(mask, np.ones((3, 3), np.uint8))


def _temporal_median(samples, count):
    """Each missing sample is 255 in every channel. Only select from valid ranks."""
    h, w = count.shape
    result = np.zeros((h, w, 3), np.float32)
    if not samples:
        return result
    # Sort one strip at a time to bound scratch memory on full-size pitch maps.
    for y in range(0, h, 64):
        rows = slice(y, y + 64)
        n = count[rows].astype(np.int32)
        data = np.stack([s[rows] for s in samples], axis=-1)
        data.sort(axis=-1)
        lo, hi = np.maximum(n - 1, 0) // 2, n // 2
        a = np.take_along_axis(data, lo[..., None, None], axis=-1)[..., 0]
        b = np.take_along_axis(data, hi[..., None, None], axis=-1)[..., 0]
        result[rows] = (a.astype(np.float32) + b) * 0.5
    result[count == 0] = 0
    return result


def _fill_gaps(warped, valid, covered):
    """Interpolate only inside the observed footprint, using nearby accepted grass."""
    for sigma in (6.0, 16.0, 32.0):
        holes = covered & ~valid
        if not holes.any():
            break
        weights = valid.astype(np.float32)
        den = cv2.GaussianBlur(weights, (0, 0), sigma)
        num = cv2.GaussianBlur(warped * weights[:, :, None], (0, 0), sigma)
        fill = holes & (den > 1e-3)
        warped[fill] = num[fill] / den[fill, None]
        valid[fill] = True


def _markings(shape):
    """Leave a narrow band around the renderer's chalk geometry for grass interpolation."""
    mask = np.zeros(shape, np.uint8)
    h, w = shape
    scale = np.array([(w - 1) / 112, -(h - 1) / 76])
    origin = np.array([(w - 1) / 2, (h - 1) / 2])
    field = build_standard_pitch_primitives()
    for xyz, _, label, _ in field["segments"]:
        if label.startswith("goal_"):
            continue
        line = np.rint(xyz[:, :2] * scale + origin).astype(np.int32)
        # Include the blurred edges of the projected paint as well as the line itself.
        cv2.polylines(mask, [line], label == "center_circle", 1, round(0.50 * scale[0]))
    for x, y in np.rint(field["spots"][:, :2] * scale + origin).astype(int):
        cv2.circle(mask, (x, y), round(0.30 * scale[0]), 1, -1)
    return mask.astype(bool)


def _project_ground(gx, gy, camera, k1):
    K, R, C = camera
    transform = np.column_stack((R[:, 0], R[:, 1], -R @ C)).astype(np.float32)
    x, y, z = (a * gx + b * gy + c for a, b, c in transform)
    safe = np.maximum(z, 0.5)
    x /= safe
    y /= safe
    if abs(k1) > 1e-10:
        radial = 1 + float(k1) * (x * x + y * y)
        x *= radial
        y *= radial
    return float(K[0, 0]) * x + float(K[0, 2]), float(K[1, 1]) * y + float(K[1, 2]), z


def build_pitch_mosaic(out_dir, raw_dir, recs, cams, k1s=None):
    """Project all sampled views into one metric plane, then fuse visible grass."""
    n = len(recs)
    if not n or len(cams) != n or (k1s is not None and len(k1s) != n):
        raise ValueError("Expected aligned image and camera records for pitch reconstruction")
    gx, gy = np.meshgrid(
        np.linspace(-56, 56, 2240, dtype=np.float32), np.linspace(38, -38, 1520, dtype=np.float32)
    )
    pitch = (np.abs(gx) <= 53.2) & (np.abs(gy) <= 34.8)
    covered = np.zeros_like(pitch)
    count = np.zeros(pitch.shape, np.uint8)
    samples = []
    n_samples = min(n, max(24, min(44, round(n / 20))))
    for idx in np.linspace(0, n - 1, n_samples).round().astype(int):
        record = recs[idx]
        error = (record.get("camera_refined") or {}).get("line_dist_med_px")
        if isinstance(error, (int, float)) and math.isfinite(error) and error > 10.0:
            continue
        image = cv2.imread(str(raw_dir / record["image"]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        u, v, z = _project_ground(gx, gy, cams[idx], k1s[idx] if k1s is not None else 0.0)
        inside = pitch & (z > 1) & (u >= 2) & (u <= w - 3) & (v >= 2) & (v <= h - 3)
        if not inside.any():
            continue
        covered |= inside
        mask = _grass_mask(image, record, u, v, inside)
        accepted = inside & (cv2.remap(mask, u, v, cv2.INTER_LINEAR) == 255)
        if not accepted.any():
            continue
        colour = cv2.remap(image, u, v, cv2.INTER_LINEAR)
        colour[~accepted] = 255
        samples.append(colour)
        count += accepted

    warped = _temporal_median(samples, count)
    valid = (count > 0) & ~_markings(count.shape)
    measured = int(valid.sum())
    _fill_gaps(warped, valid, covered)
    core = valid & (np.abs(gx) <= 50) & (np.abs(gy) <= 31)
    base = np.median(warped[core], axis=0) if core.any() else np.array([50, 96, 68], np.float32)
    stripe = 0.5 + 0.5 * np.sin((gx / 5.833) * math.pi * 2)
    synth = base * (0.94 + 0.11 * stripe[:, :, None])
    synth[(np.abs(gx) > 52.6) | (np.abs(gy) > 34.1)] *= 0.80
    distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = cv2.GaussianBlur(np.clip(distance / 36, 0, 1), (0, 0), 6.0) * valid
    blended = synth + alpha[:, :, None] * (warped - synth)
    if not cv2.imwrite(
        str(out_dir / "pitch_rgb.jpg"),
        blended.clip(0, 255).astype(np.uint8),
        [int(cv2.IMWRITE_JPEG_QUALITY), 88],
    ):
        raise OSError("Could not write pitch texture")
    for old in ("ad_boards_near.jpg", "ad_boards_far.jpg"):
        (out_dir / old).unlink(missing_ok=True)
    return {
        "version": VERSION,
        "sampled_views": len(samples),
        "measured_pixels": measured,
        "interpolated_pixels": int(valid.sum()) - measured,
        "covered_pixels": int(covered.sum()),
    }


def rebuild_from_records(base: Path, web: Path, frames):
    """Rebuild just the surface, keeping all saved cameras, poses and ball estimates."""
    raw = base / "raw_jsons"
    records, cameras, k1s = [], [], []
    for frame in frames:
        filename = Path(frame["image"]).name
        record = json.loads((raw / Path(filename).with_suffix(".json")).read_text())
        records.append(
            {**{key: record.get(key) for key in ("objects", "ball", "camera_refined")}, "image": filename}
        )
        cam = frame["camera"]
        cameras.append(tuple(np.asarray(cam[key], float) for key in ("K", "R", "C")))
        k1s.append(cam.get("k1", 0))
    return build_pitch_mosaic(web, raw, records, cameras, k1s)
