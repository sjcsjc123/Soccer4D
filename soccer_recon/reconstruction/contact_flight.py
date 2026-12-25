"""Soft contact-to-contact constraints for long flights rejected by Fit-g."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from soccer_recon.reconstruction.ball3d_physics_wrapper import BALL_RADIUS_M, _reproj_vectorized, ray_plane_intersect_z


def _flight(x, a, b, ticks, fps):
    """Endpoint-preserving model with subframe contacts, drag and smooth bend."""
    delay, early, drag, bend, skew, gravity, asymmetry, curvature = x
    span = ticks[-1] - delay - early
    u = np.clip((ticks - delay) / span, 0., 1.)
    # Linear drag integrated in time, normalized to the observed horizontal range.
    s = np.expm1(-drag * u) / np.expm1(-drag)
    dx, dy = b[:2] - a[:2]
    lateral = s * (1 - s) * (bend + skew * (1 - 2 * s))
    xy = a[:2] + np.outer(s, [dx, dy]) + np.outer(lateral, [-dy, dx])
    # The first term is a gravity parabola. Low order corrections allow lift and
    # asymmetric drag without fitting an independent depth at each missing frame.
    q = u * (1 - u)
    z = a[2] + u * (b[2] - a[2]) + .5 * (span / fps)**2 * q * (
        gravity + asymmetry * (1 - 2 * u) + curvature * q)
    return np.column_stack((xy, z))


def contact_flight_prior(lo, hi, *, fps, fid_to_i, cams, k1s, uv, heights, missed,
                         kicks, bounces, blocked, skipped):
    """Use only filtered observations. Never promote a prior to a detection or Fit-g record."""
    report = dict(frames=[lo, hi], used=False)

    def reject(reason):
        return {}, dict(report, reason=reason)

    contacts = kicks.keys() | bounces
    if lo not in contacts or hi not in contacts:
        return reject("unbounded")
    if hi - lo < fps or hi - lo > 5 * fps:
        return reject("duration")
    if any(f not in fid_to_i for f in range(lo, hi + 1)):
        return reject("missing_frames")
    if any(f in contacts or f in blocked for f in range(lo + 1, hi)):
        return reject("intervening_contact_or_constraint")
    for skip in skipped:
        if skip["start"] < hi and skip["end"] > lo and any(
            word in skip["reason"].lower() for word in ("active", "hold", "control", "dribbl", "roll", "cut")
        ):
            return reject("intervening_play")

    ids = [f for f in range(lo, hi + 1) if f in uv or f in missed]
    if not ids or ids[0] != lo or ids[-1] != hi:
        return reject("missing_contact_pixel")
    direct = np.array([f in uv for f in ids])
    local = np.array(ids) - lo
    raw = local[direct]
    report.update(detections=len(raw), visual_anchors=len(ids) - len(raw),
                  max_gap_frames=int(np.max(np.diff(local))) - 1)
    if len(raw) < 8 or np.ptp(raw) < .36 * fps or local[1] > .2 * fps or hi - ids[-2] > .2 * fps:
        return reject("sparse_support")

    target = np.array([uv[f] if f in uv else missed[f][:2] for f in ids], dtype=float)
    indices = [fid_to_i[f] for f in ids]
    K, R, C = (np.stack([cams[i][k] for i in indices]) for k in range(3))
    radial = k1s[indices]
    if not all(np.isfinite(a).all() for a in (K, R, C, target, radial)):
        return reject("invalid_observation")

    def anchor(j, step):
        f = ids[j]
        z = BALL_RADIUS_M if f in bounces else max(BALL_RADIUS_M, kicks[f])
        # A raised contact (e.g. a catch) may have several adjacent estimates
        # outside the flight. Keep both the visual contact and this local median.
        if z >= 1.5:
            nearby = [heights[t] for t in range(f, f + step * (1 + round(.12 * fps)), step)
                      if t in heights and abs(heights[t] - z) <= .8]
            if len(nearby) >= 2:
                z = .5 * (z + np.median(nearby))
        return ray_plane_intersect_z(target[j], K[j], R[j], C[j], z, k1=radial[j])

    a, b = anchor(0, -1), anchor(-1, 1)
    if a is None or b is None or not np.isfinite([a, b]).all():
        return reject("invalid_contact_ray")
    if np.linalg.norm(b - a) * fps > 40 * (hi - lo):
        return reject("unreachable_contact")

    ticks = np.arange(hi - lo + 1, dtype=float)
    height_ids = [f for f in ids[1:-1] if f in heights and np.isfinite(heights[f])]
    ht = np.array([heights[f] for f in height_ids])
    h_idx = np.array(height_ids, dtype=int) - lo
    sigma = np.where(direct, 1.5, 6.)[:, None]

    def projection(points):
        return _reproj_vectorized(points, local, target, R, C, K[:, 0, 0], K[:, 1, 1],
                                  K[:, 0, 2], K[:, 1, 2], radial)

    center = np.array([0., 0., 1., 0., 0., 9.81, 0., 0.])
    scales = np.array([.5, .5, .7, .35, .12, 1.9, 1.6, 1.5])
    bounds = ([0, 0, .001, -.75, -.3, 4, -3, -6],
              [.95, .95, 3, .75, .3, 14, 3, 6])

    def residual(x, with_height):
        p = _flight(x, a, b, ticks, fps)
        diff, _ = projection(p)
        speed = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps
        terms = [(diff / sigma).ravel(), (x - center) / scales, 3 * np.maximum(speed - 38, 0.)]
        if with_height:
            terms.append((p[h_idx, 2] - ht) / .6)
        return np.concatenate(terms)

    # Test how far image-only depth can move once detector heights are admitted.
    # The difference is a sensitivity diagnostic, not a bound on absolute error.
    if len(ht) < 5:
        return reject("insufficient_height_support")
    candidates = []
    for with_height in (False, True):
        fit = least_squares(residual, center, args=(with_height,), bounds=bounds, x_scale="jac",
                            loss="soft_l1", f_scale=1.5, max_nfev=120)
        if not fit.success or not np.isfinite(fit.x).all():
            return reject("no_convergence")
        candidates.append(_flight(fit.x, a, b, ticks, fps))
    pixels_only, p = candidates
    _, errors = projection(p)
    rmse = float(np.sqrt(np.mean(errors[direct]**2)))
    gap = np.linalg.norm(p - pixels_only, axis=1)
    speed = float(np.linalg.norm(np.diff(p, axis=0), axis=1).max() * fps)
    apex = int(p[:, 2].argmax())
    report.update(hypothesis_gap_m=round(float(gap.max()), 3),
                  reproj_rmse_px=round(rmse, 3), max_speed_mps=round(speed, 3),
                  apex_frame=lo + apex, apex_m=round(float(p[apex, 2]), 3))
    if not np.isfinite(p).all() or speed > 40 or p[apex, 2] > 20:
        return reject("physical_limits")
    if (p[apex, 2] < max(1.5, a[2] + .25, b[2] + .25)
            or np.any(np.diff(p[:apex + 1, 2]) < 0) or np.any(np.diff(p[apex:, 2]) > 0)):
        return reject("invalid_apex")
    if rmse > 6 or np.any(errors[~direct] > 24):
        return reject("reprojection")
    return dict(zip(range(lo, hi + 1), p)), dict(report, used=True, reason="contact_constrained")
