"""Regression tests for broadcasting foreground leaking into a static pitch map."""

import json

import cv2
import numpy as np
import pytest

from soccer_recon.calibration import pitch_texture as pitch


@pytest.mark.parametrize("turf", [(31, 56, 34), (41, 174, 92)])
def test_grass_mask_uses_visible_turf_and_excludes_people_and_ball(turf):
    # Stands dominate the image but are outside the projected ground footprint.
    image = np.full((192, 128, 3), (167, 60, 110), np.uint8)
    image[64:128] = turf
    v, u = np.indices(image.shape[:2], dtype=np.float32)
    inside = (v >= 64) & (v < 128)
    image[82:96, 14:28] = (240, 240, 240)  # Undetected shirt.
    image[82:96, 34:48] = (81, 32, 16)  # Undetected dark clothing.
    # A colour close in each channel can still have atypical excess green.
    image[82:96, 54:68] = np.add(turf, (8, -8, 8))
    record = {
        "objects": [{"bbox_xyxy": [74, 82, 85, 96]}],  # A grass-coloured kit.
        "ball": {"bbox_xyxy": [99, 90, 103, 94]},
    }
    mask = pitch._grass_mask(image, record, u, v, inside)
    assert np.all(mask[108:122] == 255)
    assert not mask[88, [18, 40, 60, 80]].any()
    assert not mask[92, 101]
    assert not mask[88, 13]  # Guard bilinear samples at a foreground edge.
    assert not pitch._grass_mask(image, record, u, v, np.zeros_like(inside)).any()


def test_temporal_median_ignores_missing_views_even_across_strip_boundaries():
    # Include zero, odd and even sample counts. High values catch uint8 overflow.
    samples = np.full((4, 67, 5, 3), 255, dtype=np.uint8)
    colours = [(230, 220, 50), (166, 179, 251), (3, 169, 46), (201, 177, 70)]
    for i, colour in enumerate(colours):
        samples[i, :, i + 1 :] = colour
    samples[:, 64:] = samples[::-1, 64:].copy()
    count = np.count_nonzero(samples[..., 0] != 255, axis=0)
    result = pitch._temporal_median(list(samples), count)
    expected = np.array([[0, 0, 0], *(np.median(colours[:n], axis=0) for n in range(1, 5))])
    np.testing.assert_array_equal(result, np.broadcast_to(expected, result.shape))
    assert not pitch._temporal_median([], np.zeros_like(count)).any()


def test_fill_gaps_only_interpolates_covered_turf():
    covered = np.zeros((96, 128), bool)
    covered[12:84, 10:118] = True
    valid = covered.copy()
    valid[24:72, 40:88] = False
    warped = np.zeros((*valid.shape, 3), np.float32)
    warped[valid] = (33, 110, 41)
    pitch._fill_gaps(warped, valid, covered)
    np.testing.assert_array_equal(valid, covered)
    np.testing.assert_allclose(warped[48, 64], [33, 110, 41], atol=1e-3)
    assert not warped[~covered].any()
    # A fully occluded view has no neighbours available to interpolate.
    warped.fill(0)
    valid.fill(False)
    pitch._fill_gaps(warped, valid, covered)
    assert not valid.any() and not warped.any()


def test_geometry_lines_are_filtered_without_removing_nearby_turf():
    markings = pitch._markings((761, 1121))
    # At ten pixels per metre, origin is (560, 380) and sidelines are y = ±34 m.
    assert markings[40, 760] and markings[720, 760]
    assert markings[380, 560] and markings[380, 652]
    assert not markings[530, 760] and not markings[710, 760]


@pytest.mark.parametrize("moving", [False, True], ids=["static", "moving"])
def test_pitch_export_and_legacy_rebuild_remove_board_and_foreground_ghosts(tmp_path, moving):
    raw, web = tmp_path / "raw_jsons", tmp_path / "web"
    raw.mkdir()
    web.mkdir()
    for name in ("ad_boards_near.jpg", "ad_boards_far.jpg"):
        (web / name).write_bytes(b"old broadcast texture")
    turf = (46, 129, 55)
    intrinsics = np.array([[200, 0, 128], [0, 200, 88], [0, 0, 1]], float)
    centre = np.array([0, 0, 100.0])
    records, cameras, frames = [], [], []
    for i, angle in enumerate([0.0, 0.1 if moving else 0.0]):
        rot = cv2.Rodrigues(np.array([0.0, 0.0, angle]))[0] @ np.diag([1, -1, -1])
        # Place an untracked bystander at (+20, -15) m, well clear of all lines.
        image = np.full((176, 256, 3), turf, np.uint8)
        point = intrinsics @ rot @ (np.array([20, -15, 0]) - centre)
        u, v = np.rint(point[:2] / point[2]).astype(int)
        image[v - 4 : v + 5, u - 5 : u + 6] = (230, 230, 230)
        path = raw / f"{i:06d}.png"
        assert cv2.imwrite(str(path), image)
        rec = {"image": path.name, "objects": []}
        path.with_suffix(".json").write_text(json.dumps(rec))
        records.append(rec)
        cameras.append((intrinsics, rot, centre))
        cam = {"K": intrinsics.tolist(), "R": rot.tolist(), "C": centre.tolist(), "k1": 0.01}
        frames.append({"image": "frames/" + path.name, "camera": cam})
    if moving:
        stats = pitch.rebuild_from_records(tmp_path, web, frames)
    else:
        stats = pitch.build_pitch_mosaic(web, raw, records, cameras)
    assert stats["sampled_views"] == 2
    assert 0 < stats["interpolated_pixels"] <= stats["covered_pixels"] - stats["measured_pixels"]
    assert not list(web.glob("ad_boards_*.jpg"))
    result = cv2.imread(str(web / "pitch_rgb.jpg"))
    h, w = result.shape[:2]
    x, y = round(76 / 112 * (w - 1)), round(53 / 76 * (h - 1))
    patch = result[y - 20 : y + 20, x - 30 : x + 30]
    np.testing.assert_allclose(patch, np.broadcast_to(turf, patch.shape), atol=4)
