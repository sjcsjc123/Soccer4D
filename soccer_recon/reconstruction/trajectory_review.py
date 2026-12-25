"""Monocular consistency checks. A warning describes disagreement, never a measured 3D error."""
from __future__ import annotations

import math

import numpy as np

from soccer_recon.reconstruction.ball3d_physics_wrapper import parse_frame_ball_2d, parse_frame_ball_height


def segment_rmse(bp: dict, default=None):
    """Per-frame physics records use seg_rmse_px. Older exports used reproj_rmse_px."""
    for key in ("seg_rmse_px", "reproj_rmse_px"):
        try:
            value = float(bp.get(key))
        except (ValueError, TypeError, OverflowError):
            continue
        if 0 <= value < 999:
            return value
    return default


def sustained_heights(records, fps, excluded=()):
    """Compact runs for the brief and the post-plan roll check. Ignore islands and long holes."""
    runs = []
    max_gap = max(1, round(0.08 * fps))
    for r in records:
        fid = int(r["frame_id"])
        h = parse_frame_ball_height(r)
        if fid in excluded or h is None or h < 0.9:
            continue
        obs = parse_frame_ball_2d(r)
        if obs is None or obs[3] < 0.15:
            continue
        if not runs or fid - runs[-1][-1][0] > max_gap:
            runs.append([])
        runs[-1].append((fid, h))
    minimum = max(5, math.ceil(0.32 * fps))
    return [{"frames": [run[0][0], run[-1][0]], "n": len(run),
             "median_m": round(float(np.median([h for _, h in run])), 2)}
            for run in runs if len(run) >= minimum and len(run) >= .75 * (run[-1][0] - run[0][0] + 1)]


def flag_roll_conflicts(reports, plan, recs, fps, excluded):
    """Also check plan-only rolls, which can constrain z even without a successful Fit-g fit."""
    pending = {f for a, b in plan["ground_roll_ranges"] for f in range(a, b + 1)}
    by_id = {int(r["frame_id"]): r for r in recs}

    def evidence(start, end):
        return sustained_heights((by_id[f] for f in range(start, end + 1) if f in by_id), fps, excluded)

    for report in reports:
        if report.get("requested_motion_type", report["motion_type"]) != "straight":
            continue
        a, b = report["frames"]
        pending.difference_update(range(a, b + 1))
        high = evidence(a, b)
        if high:
            report.update(flag_roll_height_conflict=True, height_evidence=high)
    for run in sustained_heights((by_id[f] for f in sorted(pending) if f in by_id), fps, excluded):
        reports.append(dict(segment_id=None, frames=run["frames"], motion_type="ground_constraint",
                            flag_roll_height_conflict=True, height_evidence=[run]))


def fallback_flights(plan, reports, fps):
    """Bound a rejected arc by the nearest real contacts. Only extend over supported aerial gaps."""
    contacts = sorted(set(plan["bounce_frames"]) | {k["frame_id"] for k in plan["kick_frames"]})
    rejected_arcs = [
        (r["frames"][0], r["frames"][1])
        for r in reports
        if r["motion_type"] == "rejected" and r.get("requested_motion_type") == "arc"
    ]
    blocked_tokens = (
        "active", "control", "dribbl", "hold", "roll",
        "bounce", "rebound", "out_of_bounds", "dead",
        "throw", "pre_entry", "post_exit",
    )
    aerial_tokens = (
        "airborne", "high_cross", "high_arc", "lofted", "cross",
        "descent", "flight", "lob", "offscreen", "false", "outlier", "spurious",
    )
    ranges = []
    seen = set()
    for a, b in rejected_arcs:
        lo = max((f for f in contacts if f <= a), default=a)
        hi = min((f for f in contacts if f >= b), default=b)
        # A missing observation is not a ground contact. Require explicit flight evidence
        # across a long hole, and never span an intervening touch, ground roll, bounce or hold.
        def supported(start, end):
            if start > end:
                return True
            if end - start > 3.0 * fps:
                return False
            if any(max(start, x) <= min(end, y) for x, y in plan["ground_roll_ranges"]):
                return False
            explained = set()
            for ra, rb in rejected_arcs:
                x, y = max(start, ra), min(end, rb)
                if x <= y:
                    explained.update(range(x, y + 1))
            for sk in plan["skipped_segments"]:
                x, y = max(start, sk["start"]), min(end, sk["end"])
                if x > y:
                    continue
                reason = sk["reason"].lower()
                if any(token in reason for token in blocked_tokens):
                    return False
                if any(token in reason for token in aerial_tokens):
                    explained.update(range(x, y + 1))
            return end - start + 1 - len(explained) <= round(.20 * fps)

        if not supported(lo + 1, a - 1):
            lo = a
        if not supported(b + 1, hi - 1):
            hi = b
        if (lo, hi) not in seen:
            seen.add((lo, hi))
            ranges.append([lo, hi])
    return ranges


def depth_diagnostics(frame_ids, status, xyz, alternative, reports, plan, flights):
    """Count only in-view predictions. Large separation of two solutions hints at ill-conditioned depth."""
    issues = {}
    def mark(start, end, reason):
        for fid in range(start, end + 1):
            if status.get(fid) in ("visible", "estimated"):
                issues.setdefault(fid, set()).add(reason)

    for report in reports:
        if report.get("motion_type") == "rejected":
            mark(*report["frames"], "rejected_fit")
        for run in report.get("height_evidence", []):
            mark(*run["frames"], "roll_height_conflict")
    for lo, hi in plan["uncertain_height_ranges"]:
        mark(lo, hi, "uncertain_height")
    for lo, hi in flights:
        # A directly observed touch bounding the flight has its own visual height.
        mark(lo + 1, hi - 1, "fallback_flight")
    delta = np.linalg.norm(xyz - alternative, axis=1)
    for fid, d in zip(frame_ids, delta):
        if d >= 3.0:
            mark(fid, fid, "solver_disagreement")
    spans = []
    for fid, d in zip(frame_ids, delta):
        if fid not in issues:
            continue
        reasons = sorted(issues[fid])
        if not spans or spans[-1]["frames"][1] != fid - 1 or spans[-1]["reasons"] != reasons:
            spans.append({"frames": [fid, fid], "reasons": reasons, "max_solution_gap_m": 0.0})
        spans[-1]["frames"][1] = fid
        spans[-1]["max_solution_gap_m"] = max(spans[-1]["max_solution_gap_m"], round(float(d), 3))
    return {"flagged_in_view_frames": len(issues), "ranges": spans}, issues
