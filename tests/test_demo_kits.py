"""Regression checks for the generic kit path used by new gallery scenes."""
import cv2
import numpy as np
from soccer_recon.appearance.upgrade_appearance import (
    _sample_kit_png_colors, build_kit_spec_for_role,
)
from soccer_recon.appearance.kit_uv_1024 import _segment_flatlay_jersey_half


def test_pale_kit_not_segmented_as_background(tmp_path):
    kit = {"shirt": (237, 238, 235), "shorts": (227, 225, 224), "socks": (32, 45, 79)}
    spec = build_kit_spec_for_role("generic", "away", "22", (12, 22, 32),
                                   (28, 30, 40), {"away": kit}, tmp_path)
    raw = cv2.imread(str(spec.kit_sheet_path))
    for panel in np.hsplit(raw, 2):
        mask, bounds = _segment_flatlay_jersey_half(panel)
        assert bounds["y1"] - bounds["y0"] > 420
        assert mask[320, 256] and not mask[5, 5]
        assert panel[320, 256].min() > 221
    assert spec.shorts_rgb == kit["shorts"]
    assert spec.sock_rgb == kit["socks"]
    assert not spec.print_back_name


def test_kit_atlas_uses_the_garment_regions(tmp_path):
    rgb = np.full((1024, 1024, 3), 244, dtype=np.uint8)
    rgb[20:493, 16:499] = (36, 50, 112)
    rgb[266:493, 534:1005] = (52, 44, 119)
    rgb[534:757, 22:495] = (78, 38, 68)
    cv2.imwrite(str(tmp_path / "kit_home.png"), rgb[:, :, ::-1])
    colors = _sample_kit_png_colors(tmp_path)["home"]
    assert colors == {"shirt": (36, 50, 112), "shorts": (52, 44, 119), "socks": (78, 38, 68)}
