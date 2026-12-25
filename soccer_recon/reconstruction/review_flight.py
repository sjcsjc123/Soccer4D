"""Refit one uninterrupted, visually reviewed long flight between measured contacts.

The coarse image landmarks in a review select a search corridor, never a substitute
for measured centres. Only the images confirmed in the review can be observations.
Run from repository root, with image paths in the original camera resolution.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.linalg import lstsq
from scipy.optimize import least_squares


def locate_ball(images, centre, velocity, half=30):
    """Warp nearby exposures into the centre image and measure the residual blob."""
    image = images[0][0]
    h, w = image.shape[:2]
    cx, cy = np.rint(centre).astype(int)
    left, top = max(0, cx - half), max(0, cy - half)
    right, bot = min(w, cx + half), min(h, cy + half)
    if not (left <= cx < right and top <= cy < bot):
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    mask[max(0, cy - 128) : cy + 128, max(0, cx - 144) : cx + 144] = 255
    cv2.circle(mask, (cx, cy), 20, 0, -1)
    ref = image[top:bot, left:right]
    corners = cv2.goodFeaturesToTrack(gray, 140, 0.005, 7, mask=mask)
    backgrounds = []
    if corners is not None and len(corners) >= 6:
        for step, (neighbor, transform) in images.items():
            if step == 0:
                continue
            homogeneous = np.c_[corners[:, 0, :], np.ones(len(corners))]
            guess = np.einsum("ij,nj->ni", transform, homogeneous)
            guess = (guess[:, :2] / guess[:, 2, None]).astype("f").reshape(-1, 1, 2)
            moved, ok, _ = cv2.calcOpticalFlowPyrLK(
                gray,
                cv2.cvtColor(neighbor, cv2.COLOR_BGR2GRAY),
                corners,
                guess,
                winSize=(15, 15),
                maxLevel=2,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            valid = ok[:, 0] > 0
            if valid.sum() < 6:
                continue
            m, _ = cv2.estimateAffinePartial2D(moved[valid], corners[valid], ransacReprojThreshold=2)
            if m is None:
                continue
            m[:, 2] -= [left, top]
            backgrounds.append(
                cv2.warpAffine(
                    neighbor,
                    m,
                    (right - left, bot - top),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            )
    if backgrounds:
        background = np.median(np.stack(backgrounds), axis=0)
    else:
        background = np.median(ref, axis=(0, 1))
    delta = np.sqrt(np.square(ref.astype(float) - background).mean(axis=2))
    yy, xx = np.mgrid[top:bot, left:right]
    coords = np.stack([xx, yy], axis=-1)
    shape = np.eye(2) * 4.5**2 + np.outer(velocity, velocity) / 6
    offsets = coords - centre
    distance = np.einsum("ijk,kl,ijl->ij", offsets, np.linalg.inv(shape), offsets)
    likelihood = np.exp(-0.25 * distance)
    weights = np.maximum(0, delta - 9) ** 0.7 * likelihood
    weights[distance > 5] = 0
    if weights.sum() < 1:
        return None
    pos = (weights[:, :, None] * coords).sum(axis=(0, 1)) / weights.sum()
    return pos.round(3), round(float(weights.sum() / likelihood.sum()), 2)


class Flight:
    def __init__(self, spec, replay):
        self.spec = spec
        self.fps = replay["meta"]["fps"]
        start, end = spec["contacts"]
        self.anchors = np.array([start["xyz"], end["xyz"]], float)
        self.ids = np.arange(start["frame_id"], end["frame_id"] + 1)
        self.t = (self.ids - self.ids[0]) / self.fps
        self.duration = self.t[-1]
        lookup = {f["frameId"]: f["camera"] for f in replay["frames"]}
        cameras = [lookup[i] for i in self.ids]
        self.k, self.r, self.c = [np.array([cam[k] for cam in cameras]) for k in ("K", "R", "C")]
        self.pm = self.k @ self.r
        self.k1 = np.array([cam.get("k1", 0.0) for cam in cameras])
        seeds = np.array(spec["image_landmarks"])
        self.corridor = CubicSpline(seeds[:, 0], seeds[:, 1:])(self.ids)
        self.support = np.zeros(len(self.ids), bool)
        self.confidence = np.ones(len(self.ids))
        self.uv = np.zeros((len(self.ids), 2))
        self.valid = np.zeros(len(self.ids), bool)
        for lo, hi in spec["accepted_from_visual_review"]:
            self.support |= (lo <= self.ids) & (self.ids <= hi)
        for f in spec.get("rejected_from_visual_review", {}):
            self.support[self.ids == int(f)] = False

    def observe(self, image_dir, pattern):
        cache = OrderedDict()

        def frame(fid):
            if fid not in cache:
                p = image_dir / pattern.format(int(fid))
                cache[fid] = cv2.imread(str(p))
                if cache[fid] is None:
                    raise FileNotFoundError(p)
                if len(cache) > 16:
                    cache.popitem(last=False)
            return cache[fid]

        velocity = np.gradient(self.corridor, axis=0)
        for i, fid in enumerate(self.ids):
            if not self.support[i]:
                continue
            images = {0: (frame(fid), None)}
            for shift in (-4, -3, 3, 4):
                if 0 <= i + shift < len(self.ids):
                    homography = self.pm[i + shift] @ np.linalg.inv(self.pm[i])
                    images[shift] = (frame(fid + shift), homography)
            found = locate_ball(images, self.corridor[i], velocity[i])
            if found is not None:
                point, mass = found
                self.uv[i] = point
                self.confidence[i] = np.clip(6.0 / max(0.01, mass), 0.6, 2.0)
                self.valid[i] = True

    def project(self, xyz):
        local = np.einsum("nij,nj->ni", self.r, xyz - self.c)
        xy = local[:, :2] / local[:, 2, None]
        xy *= (1.0 + self.k1 * (xy**2).sum(axis=1))[:, None]
        projected = np.einsum("nij,nj->ni", self.k, np.c_[xy, np.ones(len(xy))])
        return projected[:, :2], local[:, 2]

    def fit(self, drag=0.012, omit=()):
        span, anchors = self.duration, self.anchors
        degree = 4
        n = max(degree + 1, degree + round(4.5 * span))
        knots = np.r_[np.zeros(degree), np.linspace(0, span, n - degree + 1), np.full(degree, span)]
        basis = BSpline(knots, np.eye(n), degree)
        chord = (1 - self.t[:, None] / span) * anchors[0] + self.t[:, None] / span * anchors[1]
        chord[:, 2] += 0.5 * 8.0 * self.t * (span - self.t)
        init = np.r_[lstsq(basis(self.t), chord)[0][1:-1].ravel(), [0, 0, 0, 0.4, 0.1]]
        use = self.valid & ~np.isin(self.ids, omit)

        def path(x):
            controls = np.vstack([anchors[0], x[:-5].reshape(-1, 3), anchors[1]])
            delay, early = x[-2:] / self.fps
            rate = span / (span - delay - early)
            t = np.clip((self.t - delay) * rate, 0, span)
            return [basis(t, nu=i) @ controls * rate**i for i in range(4)]

        def residual(x):
            pos, v, acc, jerk = path(x)
            aero = x[-5:-2]
            expected = [0, 0, -9.81] - drag * v * np.linalg.norm(v, axis=1)[:, None] + np.cross(v, aero)
            norm = (self.project(pos)[0][use] - self.uv[use]) / self.confidence[use, None]
            image_loss = norm / np.sqrt(np.sqrt(1 + (norm / 2.5) ** 2))
            return np.r_[
                image_loss.ravel(),
                ((acc - expected) / 2.65).ravel(),
                (jerk / 7.5).ravel(),
                aero / 0.18,
                x[-2:] / 0.5,
            ]

        bounds = (
            np.r_[np.full(len(init) - 2, -np.inf), 0, 0],
            np.r_[np.full(len(init) - 2, np.inf), 0.95, 0.95],
        )
        fit = least_squares(residual, init, bounds=bounds, ftol=1e-8)
        if not fit.success:
            raise RuntimeError(fit.message)
        return path(fit.x)[0]

    def result(self):
        xyz = self.fit()
        uv, depth = self.project(xyz)
        error = np.linalg.norm(uv - self.uv, axis=-1)
        alt = np.stack([self.fit(drag=d) for d in (0.007, 0.016)])
        shifts = np.linalg.norm(alt - xyz, axis=-1).max(axis=0)
        uncertainty = np.linalg.norm(alt[0] - alt[1], axis=1)
        items = []
        for i, f in enumerate(self.ids):
            visible = self.valid[i]
            item = {
                "frame_id": int(f),
                "xyz": xyz[i].round(6).tolist(),
                "uv": self.uv[i].round(2).tolist() if visible else None,
                "status": "visible" if visible else "estimated",
                "reprojection": uv[i].round(2).tolist(),
                "reprojection_error_px": round(float(error[i]), 3) if visible else None,
                "source": "registered_motion_crop" if visible else "visual_flight_fit",
                "drag_sensitivity_m": round(float(shifts[i]), 3),
                "radius_px": round(float(self.k[i, 0, 0] * 0.11 / depth[i]), 2),
            }
            if not visible:
                item["reason"] = self.spec.get("rejected_from_visual_review", {}).get(
                    str(f), "无明确图像观测"
                )
            items.append(item)
        info = {
            "frame_span": self.ids[[0, -1]].tolist(),
            "fps": self.fps,
            "visibility": dict(Counter(x["status"] for x in items)),
            "peak_m": round(float(xyz[:, 2].max()), 3),
            "peak_frame": int(self.ids[xyz[:, 2].argmax()]),
            "comparison_drag_depth_range_m": round(float(uncertainty.max()), 3),
            "reprojection_p50_p95_max_px": np.percentile(error[self.valid], [50, 95, 100])
            .round(3)
            .tolist(),
        }
        return {"frames": items, "notes": self.spec["notes"], "statistics": info}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("input", "camera", "images", "output"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--pattern", default="{:06d}.jpg")
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    flight = Flight(json.loads(args.input.read_text()), json.loads(args.camera.read_text()))
    flight.observe(args.images, args.pattern)
    result = flight.result()
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(result["statistics"])
