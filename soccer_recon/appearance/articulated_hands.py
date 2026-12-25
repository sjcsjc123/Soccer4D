"""Bake SMPL-X finger articulation into the existing 22-bone soccer player rig.

Build the two bind shapes once, then blend the hand vertices before body DQS.
Neither the camera nor the player's identity enters the pose calculation. This
is a motion-conditioned prior, not measured finger tracking.
"""
from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hand_activity(speed_mps, swing_rad_s=0.0):
    """Map smoothed running speed and optional arm angular speed to [0,1].

    Accept scalars or broadcast-compatible arrays. No state or time oscillator:
    paused frames and random-access seeks give the same result. Arm motion on
    its own can only partially close the hand.
    """
    speed = np.asarray(speed_mps, dtype=float)
    swing = np.asarray(swing_rad_s, dtype=float)
    if not np.isfinite(speed).all() or not np.isfinite(swing).all():
        raise ValueError("hand activity requires finite speed and swing")
    run = _smoothstep((speed - 0.55) / (6.50 - 0.55))
    arm = _smoothstep((np.abs(swing) - 0.7) / (4.8 - 0.7))
    return run + (1.0 - run) * 0.30 * arm


def mix_hand_shapes(relaxed, active, amount):
    """Return a new float32 (V,3) array. Hand-only slices are also accepted."""
    a = np.asarray(relaxed, dtype=np.float32)
    b = np.asarray(active, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 3 or a.shape != b.shape:
        raise ValueError("expected matching (V,3) shapes")
    if np.ndim(amount) or not np.isfinite(amount):
        raise ValueError("expected one finite activity value")
    if amount <= 0:
        return a.copy()
    if amount >= 1:
        return b.copy()
    return a + np.float32(amount) * (b - a)


def _master_positions(path):
    """Read only the reference bind positions, before the old curl warp."""
    path = Path(path)
    with path.open("rb") as stream:
        header = stream.read(16)
        if len(header) != 16:
            raise ValueError("missing master PBRM header")
        tag, n, f, _ = struct.unpack("<4sIII", header)
        if tag != b"PBRM" or path.stat().st_size != 16 + n * 44 + f * 6:
            raise ValueError("unexpected master PBRM layout")
        return np.frombuffer(stream.read(12 * n), "<f4").reshape(n, 3)


def _opposites(triangles):
    """The third vertex of a consistently wound triangle for each directed edge."""
    edges = {}
    for i, j, k in triangles.tolist():
        edges[i, j], edges[j, k], edges[k, i] = k, i, j
    if len(edges) != 3 * len(triangles):
        raise ValueError("inconsistent hand triangle winding")
    return edges


def _correspondence(points, triangles, template, body_faces):
    # PBRM sorts by material. The master fingers have already been sculpted,
    # and Euclidean nearest neighbours on the fingertips would be ambiguous.
    # Seed only exact wrist matches (30 micrometres), then follow topology.
    dist, nearest = cKDTree(template).query(points)
    lookup = {i: int(nearest[i]) for i in np.flatnonzero(dist < 3e-5)}
    hand = _opposites(triangles)
    body = _opposites(body_faces)
    while True:
        count = len(lookup)
        for (i, j), k in hand.items():
            if i in lookup and j in lookup:
                match = body.get((lookup[i], lookup[j]))
                if match is None or lookup.setdefault(k, match) != match:
                    raise ValueError("hand topology differs from the SMPL-X template")
        if len(lookup) == count:
            break
    if len(lookup) != len(points) or len(set(lookup.values())) != len(points):
        raise ValueError("could not map the complete hand surface one-to-one")
    return np.array([lookup[i] for i in range(len(points))])


def _wrist_blend(points, triangles):
    """Lock the open wrist rings and feather across 43 mm of surface distance."""
    pairs = np.column_stack((triangles.ravel(), np.roll(triangles, -1, axis=1).ravel()))
    edges, count = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    boundary = np.unique(edges[count == 1])
    if not len(boundary):
        raise ValueError("missing wrist boundary")
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    graph = coo_matrix((lengths, edges.T), shape=(len(points), len(points))).tocsr()
    distance = dijkstra(graph, directed=False, indices=boundary, min_only=True)
    if not np.isfinite(distance).all():
        raise ValueError("disconnected component without a wrist boundary")
    return _smoothstep(distance / 0.043)[:, None]


def _bake(points, joints, parents, weights, mean, flex, adduction, thumb):
    # SMPL-X orders the rays as index, middle, little, ring, thumb. Its
    # left/right mean rotation vectors are already mirrored. Reflect only
    # our additional MCP yaw to bring the fingers slightly closer together.
    angles = np.zeros((55, 3))
    angles[25:] = mean * flex
    for start, sign in ((25, 1), (40, -1)):
        thumb_angles = mean.reshape(2, 15, 3)[0 if sign == 1 else 1, 12:]
        angles[start + 12:start + 15] = thumb_angles * thumb
        for j, degrees in zip((0, 3, 6, 9), (8.0, -2.0, -9.0, -4.0)):
            angles[start + j, 1] += sign * np.deg2rad(degrees) * adduction

    # FK and linear blend skinning in the pelvis-centred rest frame. No
    # new runtime skeleton or pose-corrective shape model is required.
    rotations = Rotation.from_rotvec(angles).as_matrix()
    pivots = joints.copy()
    for j in range(25, 55):
        p = parents[j]
        pivots[j] = pivots[p] + rotations[p] @ (joints[j] - joints[p])
        rotations[j] = rotations[p] @ rotations[j]
    translations = pivots - np.einsum("kij,kj->ki", rotations, joints)
    linear = (weights @ rotations.reshape(55, 9)).reshape(-1, 3, 3)
    return np.einsum("vij,vj->vi", linear, points) + weights @ translations


def build_hand_shapes(atlas, master_mesh_path, smplx_path, *, include_open=False):
    """Return relaxed and active full UV meshes, preserving all non-hand rows.

    Pass the original master smplx_pbr_mesh.bin and SMPLX_NEUTRAL.npz.
    Apply only mat_u == 6 to each actor's appearance, once before body skinning.
    The caller can then recompute normals using the welded surface.
    """
    base = np.asarray(atlas["pos_u"], dtype=np.float32)
    material = np.asarray(atlas["mat_u"])
    mapping = np.asarray(atlas["vmapping"])
    faces = np.asarray(atlas["faces_uv"])
    if (base.shape != (len(material), 3) or mapping.shape != (len(base),)
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.min() < 0 or faces.max() >= len(base)):
        raise ValueError("invalid UV atlas")
    mask = material == 6
    if not mask.any():
        raise ValueError("UV atlas has no hand material")
    master = _master_positions(master_mesh_path)
    ids, first, inverse = np.unique(mapping[mask], return_index=True, return_inverse=True)
    if ids.min() < 0 or ids.max() >= len(master):
        raise ValueError("atlas vertex mapping outside master mesh")
    triangles = np.searchsorted(ids, mapping[faces[mask[faces].all(axis=1)]])
    rest = base[mask][first]
    if not np.array_equal(rest[inverse], base[mask]):
        raise ValueError("unwelded hand seam in the input atlas")

    model_path = Path(smplx_path)
    if model_path.is_dir():
        if (model_path / "smplx").is_dir():
            model_path = model_path / "smplx"
        model_path = model_path / "SMPLX_NEUTRAL.npz"
    with np.load(model_path, allow_pickle=False) as model:
        template = model["v_template"].astype(float)
        joints = model["J_regressor"] @ template
        template -= joints[0]
        joints -= joints[0].copy()
        parents = model["kintree_table"][0].astype(np.int64)
        if joints.shape != (55, 3) or parents.shape != (55,) or np.any(parents[1:] >= np.arange(1, 55)):
            raise ValueError("expected the full SMPL-X body and finger skeleton")
        source = _correspondence(master[ids], triangles, template, model["f"])
        points = template[source]
        weights = model["weights"][source]
        mean = np.vstack([model["hands_meanl"].reshape(15, 3), model["hands_meanr"].reshape(15, 3)])
    if weights.shape != (len(ids), 55) or not set(range(25, 55)) <= set(weights.argmax(axis=1)):
        raise ValueError("missing finger-joint support")

    blend = _wrist_blend(points, triangles)

    def shape(flex, adduction, thumb):
        posed = _bake(points, joints, parents, weights, mean, flex, adduction, thumb)
        if not np.isfinite(posed).all():
            raise ValueError("invalid SMPL-X hand pose")
        result = base.copy()
        result[mask] = (rest + blend * (posed - rest))[inverse]
        return result

    result = shape(0.61, 1.0, 0.63), shape(0.93, 0.85, 0.90)
    if include_open:
        # Re-skin the individual finger joints from the original SMPL-X template.
        return (*result, shape(0.17, 0.75, 0.45))
    return result
