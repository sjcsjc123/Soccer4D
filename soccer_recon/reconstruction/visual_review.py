"""Re-fit a reviewed replay to its source images, without modifying the original solve.

A review is data for one clip. Contacts, exceptions and visual targets are external
annotations indexed by source frame and original actor ID. No scene-specific
frames, team colours, or actions belong in this module.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from .player_pose_engine import load_canonical_smplx_rig
from .pose2d_ik import _so3_exp_torch

JOINTS = [
    "pelvis",
    "leftHip",
    "rightHip",
    "spine1",
    "leftKnee",
    "rightKnee",
    "spine2",
    "leftAnkle",
    "rightAnkle",
    "spine3",
    "leftToe",
    "rightToe",
    "neck",
    "leftCollar",
    "rightCollar",
    "head",
    "leftShoulder",
    "rightShoulder",
    "leftElbow",
    "rightElbow",
    "leftWrist",
    "rightWrist",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data, pretty=False):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
        ),
        encoding="utf-8",
    )


def prepare(base, work):
    """Associate native rotations by source detection and crop a silhouette loss for each observation."""
    cv2.setNumThreads(1)
    data = read(base / "web/data.json")
    frames = data["frames"]
    rest, parents, sole = load_canonical_smplx_rig()
    # Read initial skinning transforms to recover pelvis positions and bridge undetected frames.
    binary = (base / "web/smplx_anim.bin").read_bytes()
    n, total = struct.unpack_from("<II", binary)
    assert n == len(frames)
    offset = 8 + (n + 1) * 4
    mat = np.frombuffer(binary, "<f4", offset=offset + ((total + 3) // 4) * 4).reshape(total, 22, 3, 4)
    ids = np.frombuffer(binary, np.uint8, count=total, offset=offset)
    app = read(base / "web/players_appearance.json")["actors"]
    names = np.array([app[i]["id"] for i in ids])
    rr = mat[:, :, :3, :3].astype(float)
    roots = mat[:, 0, :, 3]
    relative = rr.copy()
    relative[:, 1:] = rr[:, parents[1:]].swapaxes(-1, -2) @ rr[:, 1:]
    grid = 80
    dt = np.zeros((total, grid, grid), np.uint8)
    crops = np.zeros((total, 3))
    pixels = np.zeros((total, 64, 2), np.float32)
    geom = np.zeros((total, 22, 2))
    ix = np.empty(total, int)
    valid = np.zeros(total, bool)
    idx = 0
    rng = np.random.default_rng(90)
    for i, f in enumerate(frames):
        path = base / "raw_jsons" / Path(f["image"]).name
        orig = read(path.with_suffix(".json"))
        det = {
            tuple(round(float(z), 1) for z in o["bbox_xyxy"]): o["mesh_3d"]
            for o in orig.get("objects", [])
            if o.get("mesh_3d") and o.get("bbox_xyxy") and o["mesh_3d"].get("rotvec") is not None
        }
        im = cv2.imread(str(path))
        if im is None:
            raise ValueError(f"Missing source image {path}")
        height, width = im.shape[:2]
        K = (orig.get("camera") or {}).get("K")
        if K is None:
            K = [[max(width, height), 0, width / 2], [0, max(width, height), height / 2], [0, 0, 1]]
        K = np.asarray(K)
        camera = np.asarray(f["camera"]["R"])
        for person in f["players"]:
            k = idx
            idx += 1
            ix[k] = i
            assert person["id"] == names[k]
            box = person.get("box")
            if box is None or tuple(box) not in det:
                continue
            native = det[tuple(box)]
            rot = Rotation.from_rotvec(np.array(native["rotvec"]).reshape(-1, 3)[:22]).as_matrix()
            rel = rot.copy()
            rel[0] = camera.T @ rot[0]
            relative[k] = rel
            pos = np.zeros((22, 3))
            pos[0] = native["transl_cam"]
            for j in range(1, 22):
                p = parents[j]
                pos[j] = pos[p] + rot[p] @ (rest[j] - rest[p])
                rot[j] = rot[p] @ rot[j]
            q = pos @ K.T
            geom[k] = q[:, :2] / q[:, 2:]
            valid[k] = True
            x, y, r, b = box
            size = max(b - y, r - x) * 1.24
            cx, cy = (x + r) / 2, (y + b) / 2
            scale = (grid - 1) / size
            crops[k] = [cx, cy, size]
            aff = np.array([[scale, 0, scale * (size / 2 - cx)], [0, scale, scale * (size / 2 - cy)]])
            crop = cv2.warpAffine(im, aff, (grid, grid), borderMode=cv2.BORDER_REPLICATE)
            # Within the local crop the playing surface is the dominant chromatic background.
            green = crop[:, :, 1].astype(float) - np.maximum(crop[:, :, 0], crop[:, :, 2])
            grass = max(10.0, np.percentile(green, 78))
            mask = (green < 0.44 * grass).astype(np.uint8)
            mask = cv2.medianBlur(mask, 3)
            coords = np.stack(np.nonzero(mask)[::-1], axis=1)
            coords = (coords - (grid - 1) / 2) / scale
            coords = coords[(abs(coords[:, 0]) < (r - x) / 2) & (abs(coords[:, 1]) < (b - y) / 2)]
            if len(coords):
                pixels[k] = coords[rng.integers(len(coords), size=len(pixels[k]))] + [cx, cy]
                distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
                dt[k] = np.minimum(cv2.GaussianBlur(distance, (5, 5), 0.95) * 8, 255).astype(np.uint8)
        if i % 150 == 0:
            print("Read source", i + 1, "/", n, flush=True)
    assert idx == total
    np.savez(
        work / "measurements.npz",
        native=relative,
        prev_R=rr,
        root=roots,
        dt=dt,
        crop=crops,
        pixels=pixels,
        target=geom,
        valid=valid,
        ix=ix,
        names=names,
        rest=rest,
        parents=parents,
        sole=sole,
    )
    print("Mesh detections", int(valid.sum()), "of", total)


def forward(local, root, bone_offsets, parents):
    """Articulate the original 22-joint template. Rigid rotations preserve bone lengths."""
    orient = [local[:, 0]]
    xyz = [root]
    for j, p in enumerate(parents[1:], 1):
        orient.append(orient[p] @ local[:, j])
        xyz.append(xyz[p] + orient[p] @ bone_offsets[j])
    return torch.stack(orient, 1), torch.stack(xyz, 1)


def time_neighbors(names, times, cuts):
    index = {(name, t): i for i, (name, t) in enumerate(zip(names, times))}
    return np.array(
        [
            (index[name, t - 1], i, index[name, t + 1])
            for i, (name, t) in enumerate(zip(names, times))
            if t not in cuts and t + 1 not in cuts and (name, t - 1) in index and (name, t + 1) in index
        ],
        dtype=int,
    ).reshape(-1, 3)


def camera_arrays(frames):
    return [np.stack([row["camera"][key] for row in frames]) for key in ("K", "R", "C", "k1")]


def prepare_ball(data, review, flight):
    frames = data["frames"]
    fid = {f["frameId"]: i for i, f in enumerate(frames)}
    prior = np.array([f["xyz"] or [0.0, 0.0, 0.0] for f in frames], float)
    uv = np.array([f.get("visualUv") or [np.nan, np.nan] for f in frames], float)
    source = np.array(
        ["detector" if f.get("ballObservation") == "visible" else f["ballObservation"] for f in frames],
        dtype="U24",
    )
    if not np.isfinite(prior).all():
        raise ValueError("The supplied ball prior contains non-finite coordinates")
    uv[source != "detector"] = np.nan
    for p in flight.get("frames", []):
        i = fid[p["frame_id"]]
        prior[i] = p["xyz"]
        uv[i] = p["uv"] if p.get("uv") is not None else np.nan
        source[i] = "flight_review" if p["status"] == "visible" else "estimated"
    for f, x, y, z in review.get("position_priors", []):
        prior[fid[f]] = [x, y, z]
        if source[fid[f]] == "offscreen":
            source[fid[f]] = "estimated"
    for f in review.get("unresolved", []):
        uv[fid[f]] = np.nan
        source[fid[f]] = "estimated"
    for f, u, v in review["image_centres"]:
        i = fid[f]
        uv[i] = [u, v]
        source[i] = "image_review"
    for f in review.get("offscreen", []):
        uv[fid[f]] = np.nan
        source[fid[f]] = "offscreen"
    return prior, uv, source


def projection(j, pm, center, intr, k):
    q = (j - center[:, None, :]) @ pm.transpose(1, 2)
    uv = q[:, :, :2] / q[:, :, 2:].clamp_min(0.5)
    pp = intr[:, :2, 2][:, None]
    d = uv - pp
    r2 = (d / torch.stack([intr[:, 0, 0], intr[:, 1, 1]], 1)[:, None]).square().sum(-1, keepdim=True)
    return uv + k[:, None, None] * r2 * d


def fit(base, folder, device, steps):
    a = dict(np.load(folder / "work/measurements.npz"))
    data = read(base / "web/data.json")
    frames = data["frames"]
    rev = read(folder / "evidence.json")
    plan = read(base / "vlm_plan.json")
    ann = read(folder / "pose_review/review.json")["annotations"]
    if steps < 1:
        raise ValueError("At least one fitting step is required")
    flight = read(folder / "flight/review.json") if (folder / "flight/review.json").exists() else {}
    prior, uv, source = prepare_ball(data, rev, flight)
    times = np.array([f["frameId"] for f in frames])
    fi = {fid: i for i, fid in enumerate(times)}
    ix = a["ix"]
    names = a["names"]
    lookup = {(t, name): i for i, (t, name) in enumerate(zip(times[ix], names))}
    fps = data["meta"]["fps"]

    def t(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def ints(x):
        return torch.as_tensor(x, dtype=torch.long, device=device)

    def mag(r):
        return (1 + r.square()).sqrt() - 1

    def tup(seq, n):
        return ints(np.asarray(seq, dtype=int).reshape(-1, n)).T

    cuts = set(rev["cuts"])
    prev, mid, nxt = tup(time_neighbors(names, times[ix], cuts), 3)
    bounces = (set(plan.get("bounce_frames", [])) - set(rev.get("rejected_bounces", []))) | set(
        rev.get("inferred_bounces", [])
    )
    events = bounces | {r[0] for r in rev["contacts"]} | set(rev.get("breaks", []))
    ball_prev, ball_mid, ball_next = tup(
        [
            (i - 1, i, i + 1)
            for i, f in enumerate(times[1:-1], 1)
            if f not in events
            and f not in cuts
            and f + 1 not in cuts
            and "offscreen" not in source[i - 1 : i + 2]
        ],
        3,
    )
    ci, bi, ji = tup(
        [(lookup[f, name], fi[f], JOINTS.index(joint)) for f, name, joint in rev["contacts"]], 3
    )
    oi, ob, sign = tup(
        [
            (lookup[f, name], fi[f], 1 if side == "front" else -1)
            for s, e, name, side in rev["occlusion_order"]
            for f in range(s, e + 1)
            if (f, name) in lookup
        ],
        3,
    )
    notes = [
        (lookup[p["frame_id"], p["id"]], JOINTS.index(j), xy) for p in ann for j, xy in p["joints"].items()
    ]
    ni, nj = tup([(i, j) for i, j, _ in notes], 2)
    image_notes = t([xy for _, _, xy in notes]).reshape(-1, 2)
    rest = t(a["rest"])
    parents = a["parents"].tolist()
    offsets = rest - rest[parents]
    K, R, C, k = map(t, camera_arrays(frames))
    pm = K @ R
    ix_t = ints(ix)
    player_cam = [z[ix_t] for z in (pm, C, K, k)]
    ro = t(a["root"])
    native = t(a["native"])
    init = t(a["prev_R"])
    target = t(a["target"])
    valid = t(a["valid"])
    # Initial frame rotations come from the predicted mesh, not from a motion library.
    # Use the previous solution as a soft regularizer during fitting.
    prev_local = init.clone()
    prev_local[:, 1:] = init[:, parents[1:]].transpose(2, 3) @ init[:, 1:]

    seed = native
    increment = native.new_zeros((len(ro), 22, 3), requires_grad=True)
    shift = torch.zeros_like(ro, requires_grad=True)
    xy0 = t(prior)
    obs = t(np.nan_to_num(uv))
    measured = t(np.isfinite(uv[:, 0]))
    hand = t(np.isin(source, ["image_review", "flight_review"]))
    ball_step = torch.zeros_like(xy0, requires_grad=True)
    height_scale = np.ones(len(times))
    for a0, b0, s0 in rev.get("height_guides", []):
        height_scale[fi[a0] : fi[b0] + 1] = s0
    height_weight = t(height_scale)
    clear = t(a["sole"])
    dist = t(a["dt"])[:, None] / 8
    crop = t(a["crop"])
    samples = t(a["pixels"])
    size = crop[:, 2:].clamp_min(30)
    confidence = t((a["crop"][:, 2] > 0) & (a["pixels"][:, 0, 0] > 0))
    edges = [(p, j) for j, p in enumerate(parents[1:], 1)]
    parent, child = tup(edges, 2)
    # Tighter distal limbs, broader torso. Radii are in units of normalized crop size.
    radius = t(
        [
            0.053,
            0.053,
            0.070,
            0.039,
            0.039,
            0.076,
            0.030,
            0.030,
            0.077,
            0.025,
            0.025,
            0.064,
            0.048,
            0.048,
            0.053,
            0.041,
            0.041,
            0.026,
            0.026,
            0.021,
            0.021,
        ]
    )
    bw = t(
        [
            0.65,
            0.7,
            0.7,
            1,
            0.40,
            0.40,
            1,
            0.4,
            0.4,
            1,
            0.28,
            0.28,
            1,
            1,
            1,
            0.9,
            0.5,
            0.5,
            0.35,
            0.35,
            0.3,
            0.3,
        ]
    )
    sig = t(
        [
            0.24,
            0.44,
            0.44,
            0.16,
            0.43,
            0.43,
            0.15,
            0.29,
            0.29,
            0.17,
            0.17,
            0.17,
            0.18,
            0.2,
            0.2,
            0.17,
            0.50,
            0.50,
            0.49,
            0.49,
            0.15,
            0.15,
        ]
    )
    # Review points override uncertain joint evidence locally, never across a cut.
    shot = np.cumsum(np.isin(times, list(cuts)))
    evidence = np.zeros((len(ro), 22))
    for n, j, _ in notes:
        for f in range(times[ix[n]] - round(0.16 * fps), times[ix[n]] + round(0.16 * fps) + 1):
            q = lookup.get((f, names[n]))
            if q is not None and shot[ix[q]] == shot[ix[n]]:
                evidence[q, j] = max(
                    evidence[q, j], np.exp(-0.5 * ((f - times[ix[n]]) / (0.065 * fps)) ** 2)
                )
    trust = 1.0 - 0.91 * t(evidence)
    mobility = 1.0 - 0.72 * t(evidence.max(1))
    ground = t(
        [
            0.075,
            0.065,
            0.065,
            0.065,
            0.060,
            0.060,
            0.06,
            0.060,
            0.060,
            0.07,
            float(clear),
            float(clear),
            0.06,
            0.06,
            0.06,
            0.095,
            0.06,
            0.06,
            0.05,
            0.05,
            0.04,
            0.04,
        ]
    )
    bounce = ints([fi[b] for b in sorted(bounces) if b in fi])

    opt = torch.optim.Adam(
        [
            {"params": [increment], "lr": 0.042},
            {"params": [shift], "lr": 0.019},
            {"params": [ball_step], "lr": 0.019},
        ],
        fused=device.startswith("cuda"),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00018)

    def evaluate():
        local = seed @ _so3_exp_torch(increment)
        orient, xyz = forward(local, ro + shift, offsets, parents)
        proj = projection(xyz, *player_cam)
        ball = xy0 + ball_step
        pix = projection(ball[:, None], pm, C, K, k)[:, 0]
        return local, orient, xyz, proj, ball, pix

    def outline(proj, backward):
        # Penalize projected bones outside the observed silhouette and uncovered foreground.
        A, B = proj[:, parent], proj[:, child]
        pt = torch.cat([proj, A * 0.5 + B * 0.5, A * 0.25 + B * 0.75, A * 0.75 + B * 0.25], 1)
        normal = (pt - crop[:, None, :2]) * 2 / size[:, None]
        miss = F.grid_sample(dist, normal[:, None], padding_mode="border", align_corners=True)[:, 0, 0]
        score = (mag(miss / 1.7) * confidence[:, None]).sum() * 0.45
        if backward:
            rel = (samples[:, :, None] - A[:, None]) / size[:, None, None]
            edge = ((B - A) / size[:, None])[:, None]
            along = ((rel * edge).sum(-1) / edge.square().sum(-1).clamp_min(1e-7)).clamp(0, 1)
            d = (rel - edge * along[..., None]).norm(dim=-1) - radius
            sep = d.amin(-1).clamp_min(0)
            score = score + (0.24 * torch.log1p((sep / 0.024).square()) * confidence[:, None]).sum()
        return score

    def accel(x, p, i, n):
        return x[p] + x[n] - 2 * x[i]

    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        local, g, j, pr, ball, pix = evaluate()
        # Pelvis, rotations, and ball centres are all free variables.
        pose = (
            mag((pr - target) / (size * 0.045).clamp_min(2.8)[:, None])
            * (valid[:, None] * trust * bw)[:, :, None]
        ).sum()
        skin = outline(pr, it % 2 == 0)
        rot = ((local - native).square().sum((-2, -1)) * mobility[:, None] / (sig.square() * 4)).sum()
        rot += (
            (local - prev_local).square().sum((-2, -1)) * mobility[:, None] / (sig.square() * 2.8)
        ).sum()
        spatial = (shift / 0.28).square().sum() + (
            (local[:, [4, 5], :, 0] - seed[:, [4, 5], :, 0]) / 0.15
        ).square().sum()
        support = j[:, :, 2] - ground
        floor = (support.amin(-1).clamp_max(0) / 0.009).square().sum() + (
            support.amin(-1).clamp_min(0) / 0.050
        ).square().sum()
        smooth = (accel(j, prev, mid, nxt) / (0.037 * (50 / fps) ** 1.5)).square().sum() * 0.32
        smooth += (accel(g, prev, mid, nxt) / (0.18 * (50 / fps))).square().sum() * 0.29
        smooth += ((j[prev, 0] - j[mid, 0]) / 0.24).square().sum()
        # Saturating individual residuals can strand a knee or hand on the wrong
        # side of an occluder. Keep a weak quadratic term on reviewed landmarks.
        offset = pr[ni, nj] - image_notes
        markers = 3.5 * mag(offset / 2.2).sum() + 0.095 * offset.square().sum()
        contact = (((j[ci, ji] - ball[bi]).norm(dim=1) - 0.145) / 0.021).square().sum()
        vec = F.normalize(j[oi, 0] - C[ob], dim=-1)
        depth = ((j[oi, 0] - ball[ob]) * vec).sum(1) * sign
        order = ((0.22 - depth).relu() / 0.038).square().sum()
        err = mag((pix - obs) / 1.35) * (measured * (1.0 + hand))[:, None]
        reproj = err.sum() * 2.8
        ballreg = (ball_step / 1.05).square().sum() + (
            (ball_step[:, 2] / 0.23).square() * height_weight
        ).sum()
        ballreg += ((ball[:, 2] - 0.11).clamp_max(0) / 0.004).square().sum()
        ballreg += ((ball[bounce, 2] - 0.11) / 0.012).square().sum()
        acc = accel(ball, ball_prev, ball_mid, ball_next)
        dyn = ((acc - acc.new_tensor([0, 0, -9.81 / fps**2])) / (0.014 * (50 / fps) ** 1.5)).square().sum()
        loss = (
            pose
            + skin
            + rot
            + spatial
            + floor
            + smooth
            + markers
            + contact
            + order
            + reproj
            + ballreg
            + dyn
        )
        loss.backward()
        opt.step()
        sched.step()
        if it % 40 == 0 or it == steps - 1:
            print(
                "Step",
                it,
                "loss",
                round(float(loss.detach())),
                "visual median px",
                round(float((pr[ni, nj] - image_notes).norm(dim=1).detach().median()), 2)
                if notes
                else None,
                "contact centre distances",
                (j[ci, ji] - ball[bi]).norm(dim=1).detach().cpu().numpy().round(2),
                flush=True,
            )
    with torch.no_grad():
        _, g, j, pr, ball, pix = evaluate()
        _, oldj = forward(prev_local, ro, offsets, parents)
        oldpr = projection(oldj, *player_cam)
        report = {}
        for key, x, z, points in (
            ("before", oldpr, oldj, t([f["xyz"] or [0.0, 0.0, 0.0] for f in frames])),
            ("after", pr, j, ball),
        ):
            error = (x[ni, nj] - image_notes).norm(dim=1)
            d = (z[ci, ji] - points[bi]).norm(dim=1)
            report[key] = {
                "manual_joint_count": len(notes),
                "manual_joint_fit_px_p50_p90_mean": [
                    round(float(y), 3) for y in [error.median(), error.quantile(0.9), error.mean()]
                ]
                if notes
                else None,
                "contact_center_distance_m": {
                    str(f): round(float(val), 3) for (f, _, _), val in zip(rev["contacts"], d)
                },
                "silhouette_cost": float(outline(x, True) / len(z)) if len(z) else None,
                "depth_in_front_of_pelvis_m": {
                    str(times[int(frame)]): round(float(val), 3)
                    for frame, val in zip(
                        ob, ((z[oi, 0] - points[ob]) * F.normalize(z[oi, 0] - C[ob], dim=-1)).sum(1)
                    )
                },
            }
        write(folder / "qa/pose_fit.json", report, True)
        np.savez(
            folder / "work/solution.npz",
            R=g.cpu().numpy(),
            xyz=j.cpu().numpy(),
            uv=pr.cpu().numpy(),
            prev_uv=oldpr.cpu().numpy(),
            ball=ball.cpu().numpy(),
            pix=pix.cpu().numpy(),
            observations=uv,
            source=source,
            names=names,
            ix=ix,
            rest=a["rest"],
        )


def identity_map(frame_ids, links):
    """Use simultaneous assignments at boundaries, including permutations at cuts."""
    by_time = {}
    for link in links:
        by_time.setdefault(link["frame_id"], []).append((link["from"], link["to"]))
    active = {}
    for fid in frame_ids:
        changes = {b: active.get(a, a) for a, b in by_time.get(fid, [])}
        if len(changes) != len(by_time.get(fid, [])):
            raise ValueError(f"Duplicate identity target in frame {fid}")
        active = {**active, **changes}
        yield active


def interpolate(a, b, frac, rest, parents):
    """Interpolate local joint rotations and pelvis location over a reviewed occlusion."""

    def local(r):
        m = r.copy()
        m[1:] = r[parents[1:]].transpose(0, 2, 1) @ r[1:]
        return m

    l, r = local(a[0]), local(b[0])
    angle = Rotation.from_matrix(l.transpose(0, 2, 1) @ r).as_rotvec()
    g = l @ Rotation.from_rotvec(frac * angle).as_matrix()
    x = np.empty_like(rest)
    x[0] = (1 - frac) * a[1][0] + frac * b[1][0]
    for j, p in enumerate(parents[1:], 1):
        x[j] = x[p] + g[p] @ (rest[j] - rest[p])
        g[j] = g[p] @ g[j]
    # Preserve clearance to the turf throughout the occlusion.
    x[:, 2] += (1 - frac) * a[1][:, 2].min() + frac * b[1][:, 2].min() - x[:, 2].min()
    return g, x


def pack_people(base, folder, frames, sol, rev, kits):
    team = read(folder / "team/review.json")
    frames_id = [f["frameId"] for f in frames]
    old = {a["id"]: a for a in read(base / "web/players_appearance.json")["actors"]}
    time_map = list(identity_map(frames_id, team["links"]))
    props, actors, rows = {}, {}, [{} for f in frames]
    ann = {(p["frame_id"], p["id"]): p for p in read(folder / "pose_review/review.json")["annotations"]}
    with np.load(folder / "work/measurements.npz") as cache:
        has_mesh, parents = cache["valid"], cache["parents"]
    rest = sol["rest"]
    # A tracking ID can be reassigned after a cut. Each appearance in the
    # animation needs one material, even when two people shared a raw ID.
    variants = {}
    by_alias = {}
    k = 0
    for i, f in enumerate(frames):
        fid = f["frameId"]
        for person in f["players"]:
            src = person["id"]
            name = time_map[i].get(src, src)
            if name in rows[i] or sol["ix"][k] != i or sol["names"][k] != src:
                raise ValueError(f"Inconsistent track {name} in frame {fid}")
            kit = old[src]["kit"]
            for u in team["assignments"]:
                if u["id"] == src and u["start"] <= fid <= u["end"]:
                    kit = u["kit"]
            alias = name
            if (alias, kit) not in variants:
                variants[alias, kit] = alias if alias not in props else f"{alias}_{kit}"
            name = variants[alias, kit]
            by_alias[i, alias] = name
            if name not in props:
                keeper = kit == "gk" or kit.startswith("gk_")
                props[name] = dict(old[src], id=name, actorIdx=len(props), kit=kit, gloves=keeper)
                group = "gk" if keeper else kit
                role = {"referee": "referee", "gk": "goalkeeper"}.get(group, group + "_player")
                if src in rev.get("staff", []):
                    group, role = "staff", "staff"
                label = ("场边人员" if role == "staff" else kits[kit]["label"]) + " · " + name
                actors[name] = {
                    "id": name,
                    "tid": len(props),
                    "team": group,
                    "role": role,
                    "label": label,
                    "firstFrame": fid,
                    "lastFrame": fid,
                }
            if props[name]["kit"] != kit:
                raise ValueError(f"Conflicting team review for {name} in frame {fid}")
            actors[name]["lastFrame"] = fid
            note = ann.get((fid, src), {}).get("note", "")
            rows[i][name] = (sol["R"][k], sol["xyz"][k], person.get("box"), src, note, bool(has_mesh[k]))
            k += 1
    filled = 0
    for link in team["links"]:
        fid = link["frame_id"]
        i = frames_id.index(fid)
        if fid in rev["cuts"]:
            continue
        alias = time_map[i][link["to"]]
        name = by_alias[i, alias]
        prev = max((j for j in range(i) if (j, alias) in by_alias), default=None)
        if prev is None or by_alias[prev, alias] != name:
            continue
        if any(x in rev["cuts"] for x in frames_id[prev + 1 : i + 1]):
            continue
        for q in range(prev + 1, i):
            rot, xyz = interpolate(rows[prev][name], rows[i][name], (q - prev) / (i - prev), rest, parents)
            rows[q][name] = (rot, xyz, None, None, "遮挡中，依据同一人的前后姿势估算。", False)
            filled += 1
    if len(props) > 256:
        raise ValueError("The animation format supports at most 256 identities")
    offsets, idx, matrices = [0], [], []
    motion = []
    for f, people in zip(frames, rows):
        f["players"] = []
        m = []
        for name, (rot, xyz, box, src, note, valid) in people.items():
            a = actors[name]
            idx.append(props[name]["actorIdx"])
            mat = np.concatenate([rot, (xyz - np.einsum("ijk,ik->ij", rot, rest))[:, :, None]], axis=-1)
            matrices.append(mat)
            person = {
                "id": name,
                "team": a["team"],
                "label": a["label"],
                "xy": xyz[0, :2].astype(float).round(4).tolist(),
                "box": box,
                "sourceId": src,
            }
            f["players"].append(person)
            pose = "mesh_visual_ik" if valid else "estimated"
            m.append(
                dict(
                    person,
                    role=a["role"],
                    heading=round(float(np.arctan2(rot[0, 1, 2], rot[0, 0, 2])), 4),
                    action=("原图关节复核" if note else "网格与轮廓拟合") if valid else "姿势估计",
                    note=note,
                    poseSource=pose,
                    joints=dict(zip(JOINTS, xyz.astype(float).round(4).tolist())),
                )
            )
        offsets.append(len(idx))
        motion.append({"frameId": f["frameId"], "players": m})
    web = folder / "web"
    with (web / "smplx_anim.bin").open("wb") as fp:
        fp.write(struct.pack("<II", len(frames), len(idx)))
        fp.write(np.asarray(offsets, dtype="<u4").tobytes())
        fp.write(bytes(idx) + bytes((-len(idx)) % 4))
        fp.write(np.asarray(matrices, dtype="<f4").tobytes())
    write(web / "players_appearance.json", {"actors": list(props.values())}, True)
    print("People", len(actors), "samples", len(idx), "interpolated", filled, flush=True)
    return list(props.values()), list(actors.values()), motion, filled


def install_viewer(web):
    import time

    tmpl = Path(__file__).resolve().parents[2] / "web_template"
    ver = f"v{time.time_ns()}"
    for name in ("index.html", "app.js", "motion-renderer.js", "webgl-renderer.js", "style.css"):
        (web / name).write_text((tmpl / name).read_text().replace("issia3", ver))


def prepare_assets(base, folder):
    web = folder / "web"
    web.mkdir(exist_ok=True)
    (web / "qa").mkdir(exist_ok=True)
    install_viewer(web)
    for old in ("ad_boards_far.jpg", "ad_boards_near.jpg"):
        (web / old).unlink(missing_ok=True)
    for pattern in (
        "kit_*.png",
        "pitch_rgb.jpg",
        "smplx_pbr_mesh.bin",
        "camera.json",
        "fitg_review.json",
    ):
        for p in (base / "web").glob(pattern):
            alt = folder / "team" / p.name
            shutil.copyfile(alt if alt.exists() else p, web / p.name)
    for p in (base / "web/frames").glob("*.jpg"):
        out = web / "frames" / p.name
        if not out.exists() or out.stat().st_size != p.stat().st_size:
            out.parent.mkdir(exist_ok=True)
            shutil.copyfile(p, out)


def export(
    base, folder, fast=False, *, sequence_id=None, glb=True, offline=True, videos=False, legacy_boards=False
):
    from collections import Counter

    from .export_bundle import (
        export_offline_replay_html,
        export_scene_glb,
        export_tracks_csv,
    )

    if base.resolve() == folder.resolve():
        raise ValueError("Write the reviewed replay to a separate folder")
    sequence_id = sequence_id or folder.name
    prepare_assets(base, folder)
    web = folder / "web"
    sol = dict(np.load(folder / "work/solution.npz"))
    data = read(base / "web/data.json")
    plan = read(base / "vlm_plan.json")
    rev = read(folder / "evidence.json")
    kits = plan["kits"].copy()
    keeper = base / "qa/goalkeeper_kits.json"
    if keeper.exists():
        kits.update({k: v["kit"] for k, v in read(keeper).items()})
    palette = read(folder / "team/review.json").get("kits", {})
    if palette:
        import tempfile

        from .stage_reconstruct import _generate_pbr_kits

        # Apply only explicitly reviewed materials. Preserve unrelated textures.
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            for key, spec in palette.items():
                if key not in {"home", "away", "referee", "gk", "gk_home", "gk_away"}:
                    raise ValueError(f"Unsupported kit {key}")
                basic = "gk" if key.startswith("gk_") else key
                kits[key] = {**kits[basic], **spec}
                _generate_pbr_kits(Path(tmp), {**kits, basic: kits[key]})
                shutil.copyfile(Path(tmp) / f"kit_{basic}.png", web / f"kit_{key}.png")
    meta, frames = data["meta"], data["frames"]
    meta["hasGlb"] = bool(glb and not fast)
    app, actors, motion, filled = pack_people(base, folder, frames, sol, rev, kits)
    ids = [f["frameId"] for f in frames]
    status = {}
    err = []
    shot = 0
    for i, f in enumerate(frames):
        fid = f["frameId"]
        visible = bool(np.isfinite(sol["observations"][i]).all())
        src = str(sol["source"][i])
        status[fid] = "visible" if visible else ("offscreen" if src == "offscreen" else "estimated")
        f["cutBefore"] = fid in rev["cuts"]
        shot += int(f["cutBefore"])
        f["shotId"] = shot
        f["ballSource"] = src
        f["ballObservation"] = status[fid]
        f["ballVisible"] = src != "offscreen"
        f["xyz"] = sol["ball"][i].astype(float).round(5).tolist() if f["ballVisible"] else None
        f["reprojection"] = sol["pix"][i].astype(float).round(3).tolist() if f["ballVisible"] else None
        f["visualUv"] = sol["observations"][i].round(3).tolist() if visible else None
        if visible:
            err.append(round(float(np.linalg.norm(sol["pix"][i] - sol["observations"][i])), 3))
        f["reprojectionError"] = err[-1] if visible else None
        warn = any(a <= fid <= b for a, b in rev["uncertain"])
        f["depthWarnings"] = ["uncertain_height"] if warn else []
        notes = []
        if f["cutBefore"]:
            notes.append("原片在此跳切，跨镜头的速度无意义。")
        if status[fid] == "estimated":
            notes.append("球心不可辨，依据前后轨迹与遮挡关系估算。")
        elif src in ("flight_review", "image_review"):
            notes.append("已从原图复核球心。")
        if warn:
            notes.append("单目纵深和高度存在不确定性。")
        f["reviewNote"] = "".join(notes)
    fps = meta["fps"]
    counts = dict(Counter(status.values()))
    flight_path = folder / "flight/review.json"
    flight = read(flight_path) if flight_path.exists() else {}
    evidence = {
        "review": rev,
        "people": read(folder / "team/review.json"),
        "joints": read(folder / "pose_review/review.json"),
        "flight": flight,
        "originalPlan": plan,
    }
    write(web / "visual_review.json", evidence, True)
    write(web / "vlm_plan.json", plan, True)
    if not legacy_boards:
        meta.pop("hasAdBoardsNear", None)
        meta.pop("hasAdBoardsFar", None)
    elif not rev.get("use_near_board", True):
        meta["hasAdBoardsNear"] = False
    meta.update(
        sequenceId=sequence_id,
        title=rev.get("title", meta.get("match")),
        defaultView="orig",
        ballRadiusM=0.11,
        visualReview=True,
        followDistanceM=11,
        showPath=False,
        showBallLabel=False,
        ballObservationCounts=counts,
        medianReprojectionPx=round(float(np.median(err)), 3) if err else None,
        reprojectionFrameCount=len(err),
        depthReview={
            "ranges": rev["uncertain"],
            "flagged_in_view_frames": sum(bool(f["depthWarnings"]) for f in frames),
        },
        method=[
            "逐帧相机标定，按原始帧号对齐原图和三维回放。",
            "对照原画复核球心、球衣和人物身份，遮挡段依据前后轨迹估算。",
            "以预测网格的关节旋转初始化同一骨架，结合可见关节、轮廓、地面和球脚接触优化动作。",
            "单目画面无法唯一确定纵深。重投影残差只反映二维拟合，原始检测与物理参考保留用于比较。",
        ],
    )
    write(
        web / "motion.json",
        {
            "meta": {"sequenceId": sequence_id, "fps": fps, "actorCount": len(actors), "actors": actors},
            "frames": motion,
        },
    )
    write(web / "data.json", data)
    summary = {
        "n_frames": len(frames),
        "fps": fps,
        "sequence": sequence_id,
        "actor_count": len(actors),
        "ball_observation_counts": counts,
        "ball_sources": dict(Counter(sol["source"].tolist())),
        "median_reproj_px": meta["medianReprojectionPx"],
        "reprojection_frame_count": len(err),
        "cut_before": rev["cuts"],
        "actor_gap_samples": filled,
        "notes": rev["notes"],
        "depth_review": meta["depthReview"],
        "reviewed_flight": flight.get("statistics"),
        "fitting": read(folder / "qa/pose_fit.json"),
    }
    for d in [folder, web]:
        write(d / "reconstruct_summary.json", summary, True)
    for fn in ["qa/pose_fit.json", "flight/qa_flight.jpg", "team/review.json", "evidence.json"]:
        if (folder / fn).exists():
            shutil.copyfile(folder / fn, web / "qa" / Path(fn).name)
    print("Replay", counts, meta["medianReprojectionPx"], flush=True)
    if fast:
        return
    K, R, C, k = camera_arrays(frames)
    cams = list(zip(K, R, C))
    people = [f["players"] for f in motion]
    with (web / "trajectory.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            ["frame_id", "time_s", "x", "y", "z", "observation", "source", "u_px", "v_px", "cut_before"]
        )
        for f in frames:
            w.writerow(
                [
                    f["frameId"],
                    f["time"],
                    *(f["xyz"] if f["ballVisible"] else [""] * 3),
                    f["ballObservation"],
                    f["ballSource"],
                    *(f["visualUv"] or ["", ""]),
                    int(f["cutBefore"]),
                ]
            )
    export_tracks_csv(web / "tracks.csv", ids, fps, sol["ball"], status, people, cams, k)
    if glb:
        # Only an exact pre-upgrade GLB replay needs the original image and material order.
        export_scene_glb(
            web / "scene.glb",
            web,
            ids,
            fps,
            cams,
            sol["ball"],
            status,
            people,
            app,
            kits,
            legacy_boards=legacy_boards,
            legacy_board_path=base / "web/ad_boards_far.jpg",
        )
    if videos:
        from .export_bundle import export_preview_videos

        export_preview_videos(
            web,
            web,
            ids,
            fps,
            cams,
            k,
            sol["ball"],
            status,
            people,
            kits,
            source_wh=frames[0].get("imageSize"),
        )
    if not offline:
        return
    name = Path(rev.get("offline_name", "replay_offline")).name
    html = export_offline_replay_html(folder / (name + ".html"), web, include_glb=False)
    import zipfile

    with zipfile.ZipFile(web / (name + ".zip"), "w", zipfile.ZIP_DEFLATED, compresslevel=3) as out:
        out.write(html, html.name)
    print("Exports ready", web, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stage", choices=["prepare", "fit", "preview", "export", "all"], default="all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=260)
    args = parser.parse_args()
    base, folder = args.base, args.folder
    if base.resolve() == folder.resolve():
        parser.error("Specify a new output folder for visual review")
    for sub in ["qa", "work"]:
        (folder / sub).mkdir(exist_ok=True, parents=True)
    if args.stage in ("prepare", "all"):
        prepare(base, folder / "work")
    if args.stage in ("fit", "all"):
        fit(base, folder, args.device, args.steps)
    if args.stage in ("preview", "export", "all"):
        export(base, folder, args.stage == "preview")


if __name__ == "__main__":
    main()
