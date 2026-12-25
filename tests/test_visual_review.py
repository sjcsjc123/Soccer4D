"""Small synthetic inputs for the source-image review and replay export."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from soccer_recon.reconstruction.visual_review import (
    forward,
    identity_map,
    interpolate,
    prepare_ball,
    projection,
    time_neighbors,
)


def test_cut_can_swap_two_tracks_simultaneously():
    links = [
        {"from": "p1", "to": "p2", "frame_id": 35},
        {"from": "p2", "to": "p1", "frame_id": 35},
        {"from": "p1", "to": "p3", "frame_id": 36},
    ]
    pre, cut, after = identity_map([34, 35, 36], links)
    assert pre == {}
    assert cut == {"p2": "p1", "p1": "p2"}
    assert after["p3"] == "p2"


def test_smoothing_never_crosses_a_cut_or_absence():
    ids = ["A"] * 7 + ["B"] * 3
    times = [71, 72, 73, 74, 75, 76, 78, 71, 72, 73]
    np.testing.assert_array_equal(time_neighbors(ids, times, {74}), [[0, 1, 2], [3, 4, 5], [7, 8, 9]])


def test_inference_and_observation_are_separate():
    frames = [
        {"frameId": k, "xyz": [2.0, 3.0, 1.0], "visualUv": [1.0, 2.0], "ballObservation": status}
        for k, status in enumerate(["offscreen", "visible", "offscreen", "visible", "offscreen"], 201)
    ]
    data = {"frames": frames}
    evidence = {"image_centres": [[202, 18, 42]], "unresolved": [204], "position_priors": [[203, 5, 6, 1]]}
    flight = {"frames": [{"frame_id": 201, "uv": None, "xyz": [0, 0, 4], "status": "estimated"}]}
    xyz, uv, source = prepare_ball(data, evidence, flight)
    assert source.tolist() == ["estimated", "image_review", "estimated", "estimated", "offscreen"]
    assert np.isnan(uv[[0, 2, 3, 4]]).all()
    np.testing.assert_array_equal(uv[1], [18, 42])
    np.testing.assert_array_equal(xyz[0], [0, 0, 4])
    np.testing.assert_array_equal(xyz[2], [5, 6, 1])
    assert frames[1]["visualUv"] == [1, 2]


def test_occlusion_preserves_articulated_lengths():
    rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    parents = np.array([-1, 0, 1])
    rotations = np.tile(np.eye(3), (2, 3, 1, 1))
    rotations[1, 1] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    roots = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    g, xyz = forward(
        torch.tensor(rotations), torch.tensor(roots), torch.tensor(rest - rest[parents]), parents
    )
    g, xyz = g.numpy(), xyz.numpy()
    r, j = interpolate((g[0], xyz[0]), (g[1], xyz[1]), 0.5, rest, parents)
    np.testing.assert_allclose(j[0], [0.5, 0, 0])
    np.testing.assert_allclose(np.linalg.norm(np.diff(j, axis=0), axis=1), [1, 1])
    np.testing.assert_allclose(np.linalg.det(r), np.ones(3))
    np.testing.assert_allclose(j[2] - j[1], [np.sqrt(0.5), np.sqrt(0.5), 0])


def test_distortion_uses_camera_relative_depth_and_intrinsics():
    k = torch.tensor([[[100.0, 0.0, 34.0], [0.0, 200.0, 82.0], [0.0, 0.0, 1.0]]])
    c = torch.tensor([[2.0, 2.0, 1.0]])
    world = torch.tensor([[[3.0, 2.0, 3.0]]])
    uv = projection(world, k, c, k, torch.tensor([0.2]))
    torch.testing.assert_close(uv, torch.tensor([[[86.5, 82.0]]]))
