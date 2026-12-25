#!/usr/bin/env python3
"""1024x1024 Broadcast-Grade Football Kit, Fabric Micro-Weave, Print & Cleat Upgrade Engine.

Replaces blurry 256px video-baked cloth smudges on our 11-chart Anatomical UV Atlas (`tools/uv_atlas_builder.py`)
with razor-sharp, EA FC-grade 1024x1024 athletic garments:
  - Chart 0 (Front Jersey) & Chart 1 (Back Jersey): exact planar-to-cylindrical tailoring from a studio flat-lay
    kit sheet (preserving authentic embroidered crests, swooshes, jacquard weave, & shoulder gradients!) +
    crisp TrueType heat-pressed back player name, back squad number, and front chest mini number.
  - Chart 8 & 9 (Sleeves + Forearms): seamless shoulder-to-cuff sleeve texture mapping + crisp stitched cuff +
    natural athletic forearm muscle shading matched 1:1 to the player's Starhead portrait skin tone.
  - Chart 4 & 5 (Shorts): tailored microfiber match shorts with waistband, subtle thigh drape folds, & side trim.
  - Chart 6 & 7 (Knees + Socks + Pro Cleats): harmonized athletic knee/calf skin, vertical-ribbed compression socks
    with contrasting top hoop band, and detailed pro laced football cleats with accent stripe & dark soleplate.
  - Chart 10 (Hands): harmonized realistic skin tone with gentle dorsal/palmar contour shading.

Also works gracefully in automatic video-only enhancement mode (`kit_sheet_path=None`) on any unseen match kit!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_fill_holes

FONT_CANDIDATES = [
    Path("/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Bold.otf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
]


@dataclass
class KitSpec:
    team_code: str
    player_name: str
    squad_number: str
    kit_sheet_path: Optional[Path]
    print_rgb: Tuple[int, int, int]           # back name/number + chest mini number RGB
    shorts_rgb: Tuple[int, int, int]          # base shorts RGB
    shorts_trim_rgb: Tuple[int, int, int]     # side stripe / hem accent RGB
    sock_rgb: Tuple[int, int, int]            # ribbed sock main RGB
    sock_band_rgb: Tuple[int, int, int]       # top turnover hoop band RGB
    sock_band2_rgb: Tuple[int, int, int]      # thin secondary hoop accent RGB
    boot_rgb: Tuple[int, int, int]            # pro cleat upper RGB
    boot_accent_rgb: Tuple[int, int, int]     # cleat side stripe & lace highlight RGB
    collar_rgb: Tuple[int, int, int]          # neck rib trim RGB
    print_front_number: bool = True
    print_back_number: bool = True
    print_back_name: bool = True
    print_shorts_number: bool = True


HERO_KIT_SPECS: Dict[str, KitSpec] = {
    "stones": KitSpec(
        team_code="ENG",
        player_name="STONES",
        squad_number="5",
        kit_sheet_path=Path("assets/appearance/reference_kits/eng_2022_home_jersey.jpg"),
        print_rgb=(22, 38, 82),        # England 2022 deep navy print
        shorts_rgb=(20, 34, 74),       # England 2022 navy shorts
        shorts_trim_rgb=(75, 165, 225),# sky-blue side accent
        sock_rgb=(238, 240, 244),      # crisp white match socks
        sock_band_rgb=(20, 36, 78),    # navy top hoop
        sock_band2_rgb=(72, 162, 225), # sky-blue thin stripe
        boot_rgb=(28, 32, 38),         # sleek dark-carbon pro cleats
        boot_accent_rgb=(85, 185, 240),# sky-blue accent stripe
        collar_rgb=(22, 36, 76),
    ),
    "giroud": KitSpec(
        team_code="FRA",
        player_name="GIROUD",
        squad_number="9",
        kit_sheet_path=Path("assets/appearance/reference_kits/fra_2022_home_jersey.jpg"),
        print_rgb=(208, 182, 114),     # France 2022 metallic gold print
        shorts_rgb=(240, 242, 246),    # crisp white match shorts
        shorts_trim_rgb=(22, 36, 72),  # midnight-navy side accent
        sock_rgb=(188, 30, 42),        # France vibrant match-red socks
        sock_band_rgb=(22, 36, 72),    # navy top hoop
        sock_band2_rgb=(240, 242, 246),# white thin stripe
        boot_rgb=(235, 238, 242),      # crisp white-gold pro cleats
        boot_accent_rgb=(205, 172, 92),# metallic gold swoosh/stripe
        collar_rgb=(22, 34, 66),
    ),
    "mbappe": KitSpec(
        team_code="FRA",
        player_name="MBAPPÉ",
        squad_number="10",
        kit_sheet_path=Path("assets/appearance/reference_kits/fra_2022_home_jersey.jpg"),
        print_rgb=(208, 182, 114),     # France 2022 metallic gold print
        shorts_rgb=(240, 242, 246),    # crisp white match shorts
        shorts_trim_rgb=(22, 36, 72),  # midnight-navy side accent
        sock_rgb=(188, 30, 42),        # France vibrant match-red socks
        sock_band_rgb=(22, 36, 72),    # navy top hoop
        sock_band2_rgb=(240, 242, 246),# white thin stripe
        boot_rgb=(198, 42, 56),        # iconic vibrant crimson-gold Mercurial cleats
        boot_accent_rgb=(220, 190, 112),
        collar_rgb=(22, 34, 66),
    ),
}


def _load_bold_font(size_px: int) -> ImageFont.FreeTypeFont:
    for fp in FONT_CANDIDATES:
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size=size_px)
            except Exception:
                pass
    return ImageFont.load_default()


def _segment_flatlay_jersey_half(half_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """Segment an upright flat-lay jersey panel from its uniform light-gray #D8D8D8 studio backdrop."""
    H, W = half_bgr.shape[:2]
    lab = cv2.cvtColor(half_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_samples = np.vstack([
        lab[:24, :24].reshape(-1, 3),
        lab[:24, -24:].reshape(-1, 3),
        lab[-24:, :24].reshape(-1, 3),
        lab[-24:, -24:].reshape(-1, 3),
    ])
    bg_lab = np.median(bg_samples, axis=0)
    d_bg = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

    # Flood-fill exterior studio background strictly from the 4 corners -> protects bright white England shirt interior!
    bg_cand = (d_bg < 11.5).astype(np.uint8)
    ff = np.zeros((H + 2, W + 2), dtype=np.uint8)
    bg_m = np.zeros((H, W), dtype=np.uint8)
    for sx, sy in ((2, 2), (W - 3, 2), (2, H - 3), (W - 3, H - 3), (W // 2, 2), (W // 2, H - 3)):
        if bg_cand[sy, sx] > 0:
            tmp = bg_cand.copy()
            ff[:] = 0
            cv2.floodFill(tmp, ff, (sx, sy), 2)
            bg_m |= (tmp == 2).astype(np.uint8)
    fg = binary_fill_holes(bg_m == 0).astype(np.uint8)
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n_cc > 1:
        fg = (lbl == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))).astype(np.uint8)

    ys, xs = np.where(fg > 0)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    # Locate the torso width cleanly from the lower 55% of the jersey (below the sleeves!)
    y_body_top = y0 + int(0.45 * (y1 - y0))
    y_body_bot = y1 - max(4, int(0.06 * (y1 - y0)))
    row_x0, row_x1 = [], []
    for yy in range(y_body_top, y_body_bot):
        rxs = np.where(fg[yy] > 0)[0]
        if len(rxs) > 30:
            row_x0.append(int(rxs.min()))
            row_x1.append(int(rxs.max()))
    tx0 = int(np.median(row_x0)) if row_x0 else x0 + int(0.22 * (x1 - x0))
    tx1 = int(np.median(row_x1)) if row_x1 else x1 - int(0.22 * (x1 - x0))
    # Inset torso slightly by 4px so zero gray backdrop ever leaks along torso side seam
    tx0 = min(W - 2, tx0 + 4)
    tx1 = max(tx0 + 16, tx1 - 4)
    return fg, {"y0": y0, "y1": y1, "x0": x0, "x1": x1, "tx0": tx0, "tx1": tx1}


def _fill_background_in_crop(crop_rgb: np.ndarray, mask_fg: np.ndarray) -> np.ndarray:
    """Replace any background pixels in a cropped jersey rectangle cleanly via nearest valid garment pixel."""
    out = crop_rgb.astype(np.float32).copy()
    valid = mask_fg > 0
    if valid.all() or not np.any(valid):
        return out
    inv = (~valid).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    vy, vx = np.where(valid)
    idx = np.clip(labels - 1, 0, len(vy) - 1)
    out[~valid] = out[vy[idx], vx[idx]][~valid]
    return out


def _add_fabric_micro_weave_and_folds(
    panel_rgb: np.ndarray,
    is_front: bool = True,
    fold_strength: float = 0.045,
    weave_strength: float = 0.016,
) -> np.ndarray:
    """Add authentic breathable athletic jersey micro-mesh knit weave & subtle natural torso cloth drape folds."""
    H, W = panel_rgb.shape[:2]
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, H, dtype=np.float32), np.linspace(0.0, 1.0, W, dtype=np.float32), indexing="ij")

    # 1. Fine breathable athletic diamond/mesh knit weave (high-frequency subtle luminance modulation)
    py_i = np.arange(H, dtype=np.float32)[:, None]
    px_i = np.arange(W, dtype=np.float32)[None, :]
    weave = 0.5 * (np.sin(px_i * 1.45 + py_i * 1.45) * np.sin(px_i * 1.45 - py_i * 1.45))
    weave_f = 1.0 + weave_strength * weave

    # 2. Subtle natural athletic torso drape folds (lower-chest/waist soft creases + gentle side-seam ambient wrap)
    waist_env = np.exp(-((yy - 0.72) / 0.24) ** 2) * (1.0 - 0.65 * np.exp(-((xx - 0.5) / 0.18) ** 2))
    if is_front:
        folds = np.sin((xx - 0.5) * 18.0 + yy * 6.5) * 0.55 + np.cos(yy * 22.0 + (xx - 0.5) * 9.0) * 0.45
    else:
        folds = np.sin((xx - 0.5) * 16.0 - yy * 5.5) * 0.55 + np.cos(yy * 20.0 - (xx - 0.5) * 8.0) * 0.45
    # Gentle natural wrap darkening right near the side seams (x near 0 or 1) + soft bottom hem shadow
    side_ao = 1.0 - 0.06 * (np.clip(np.abs(xx - 0.5) * 2.0 - 0.72, 0.0, 0.28) / 0.28) ** 2
    hem_stitch = 1.0 - 0.14 * np.exp(-((yy - 0.965) / 0.008) ** 2)
    mod = weave_f * (1.0 + fold_strength * waist_env * folds) * side_ao * hem_stitch
    return np.clip(panel_rgb * mod[:, :, None], 0.0, 255.0)


def _draw_heatpress_text(
    panel_rgb: np.ndarray,
    text: str,
    cx_frac: float,
    cy_frac: float,
    font_px: int,
    color_rgb: Tuple[int, int, int],
    tracking_px: int = 0,
    stroke_w: int = 0,
    stroke_rgb: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Render crisp anti-aliased heat-pressed jersey lettering/numbers blended with underlying fabric texture!"""
    H, W = panel_rgb.shape[:2]
    # Supersample 2x for razor-crisp anti-aliased typography
    mask_im = Image.new("L", (W * 2, H * 2), 0)
    draw = ImageDraw.Draw(mask_im)
    font = _load_bold_font(font_px * 2)

    if tracking_px > 0 and len(text) > 1:
        widths = [draw.textbbox((0, 0), ch, font=font)[2] - draw.textbbox((0, 0), ch, font=font)[0] for ch in text]
        heights = [draw.textbbox((0, 0), ch, font=font)[3] - draw.textbbox((0, 0), ch, font=font)[1] for ch in text]
        tot_w = sum(widths) + tracking_px * 2 * (len(text) - 1)
        max_h = max(heights) if heights else font_px * 2
        cur_x = int(round(cx_frac * W * 2 - tot_w * 0.5))
        top_y = int(round(cy_frac * H * 2 - max_h * 0.5))
        for ch, cw in zip(text, widths):
            bb = draw.textbbox((0, 0), ch, font=font)
            draw.text((cur_x - bb[0], top_y - bb[1]), ch, fill=255, font=font, stroke_width=stroke_w * 2, stroke_fill=255)
            cur_x += cw + tracking_px * 2
    else:
        bb = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_w * 2)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = int(round(cx_frac * W * 2 - tw * 0.5 - bb[0]))
        ty = int(round(cy_frac * H * 2 - th * 0.5 - bb[1]))
        draw.text((tx, ty), text, fill=255, font=font, stroke_width=stroke_w * 2, stroke_fill=255)

    alpha = cv2.resize(np.asarray(mask_im, dtype=np.float32) / 255.0, (W, H), interpolation=cv2.INTER_AREA)
    # Blend subtly with underlying cloth fold luminance (so print drapes naturally with jersey creases!)
    base_lum = (0.299 * panel_rgb[:, :, 0] + 0.587 * panel_rgb[:, :, 1] + 0.114 * panel_rgb[:, :, 2])
    med_lum = max(float(np.median(base_lum)), 25.0)
    fold_mod = np.clip(0.88 + 0.14 * (base_lum / med_lum), 0.90, 1.08)
    col = np.array(color_rgb, dtype=np.float32).reshape(1, 1, 3) * fold_mod[:, :, None]
    out = panel_rgb * (1.0 - alpha[:, :, None]) + col * alpha[:, :, None]
    return np.clip(out, 0.0, 255.0)


def upgrade_kit_uv_1024(
    base_uv_rgb: np.ndarray,
    atlas_npz: Dict[str, np.ndarray],
    kit_spec: Optional[KitSpec] = None,
    skin_rgb_ref: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Upgrade a 1024x1024 full-body anatomical UV atlas to broadcast/EA FC 26 clothing, sock, boot & skin quality!"""
    S = 1024
    out = cv2.resize(base_uv_rgb, (S, S), interpolation=cv2.INTER_CUBIC).astype(np.float32) if base_uv_rgb.shape[0] != S else base_uv_rgb.astype(np.float32).copy()

    mat_map = atlas_npz["canon_mat_map"]
    xyz_map = atlas_npz["canon_xyz_map"]
    valid_map = atlas_npz["tex_valid"]
    if mat_map.shape[0] != S:
        mat_map = cv2.resize(mat_map, (S, S), interpolation=cv2.INTER_NEAREST)
        xyz_map = cv2.resize(xyz_map, (S, S), interpolation=cv2.INTER_NEAREST)
        valid_map = cv2.resize(valid_map.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0

    # Derive skin tone reference if not explicitly passed
    if skin_rgb_ref is None:
        sk_m = valid_map & (mat_map == 1) & (xyz_map[:, :, 1] > 0.55)
        skin_rgb_ref = np.median(out[sk_m], axis=0).astype(np.float32) if np.any(sk_m) else np.array([205.0, 155.0, 130.0], dtype=np.float32)

    # Helper: UV [u0..u1, v0..v1] -> image pixel slice [r0:r1, c0:c1] (row = (1 - v)*(S-1))
    def uv_box(u0: float, u1: float, v0: float, v1: float) -> Tuple[int, int, int, int]:
        c0 = max(0, int(math.floor(u0 * (S - 1))))
        c1 = min(S, int(math.ceil(u1 * (S - 1))) + 1)
        r0 = max(0, int(math.floor((1.0 - v1) * (S - 1))))
        r1 = min(S, int(math.ceil((1.0 - v0) * (S - 1))) + 1)
        return r0, r1, c0, c1

    # =========================================================================
    # 1. CHART 0 (FRONT JERSEY), CHART 1 (BACK JERSEY), & CHART 8/9 (SLEEVES)
    # =========================================================================
    if kit_spec is not None and kit_spec.kit_sheet_path is not None and kit_spec.kit_sheet_path.exists():
        sheet_bgr = cv2.imread(str(kit_spec.kit_sheet_path))
        Hs, Ws = sheet_bgr.shape[:2]
        front_half_bgr = sheet_bgr[:, : Ws // 2]
        back_half_bgr = sheet_bgr[:, Ws // 2 :]
        fg_f, bb_f = _segment_flatlay_jersey_half(front_half_bgr)
        fg_b, bb_b = _segment_flatlay_jersey_half(back_half_bgr)
        front_rgb = cv2.cvtColor(front_half_bgr, cv2.COLOR_BGR2RGB)
        back_rgb = cv2.cvtColor(back_half_bgr, cv2.COLOR_BGR2RGB)

        # Extract clean upright Front Torso & Back Torso panels (with slight horizontal shoulder padding so side-seams wrap cleanly!)
        def _crop_torso(rgb_img, fg_m, bb, is_back: bool = False):
            y0, y1, tx0, tx1 = bb["y0"], bb["y1"], bb["tx0"], bb["tx1"]
            tw = tx1 - tx0
            # On back panel stay strictly inside torso width so contrasting sleeve cuffs never bleed onto side ribs!
            pad_f = -0.02 if is_back else 0.04
            x_a = max(0, tx0 - int(pad_f * tw))
            x_b = min(rgb_img.shape[1], tx1 + int(pad_f * tw))
            crop = rgb_img[y0:y1, x_a:x_b]
            cm = cv2.erode(fg_m[y0:y1, x_a:x_b], np.ones((9, 9), np.uint8), iterations=1)
            return _fill_background_in_crop(crop, cm)

        torso_f_raw = _crop_torso(front_rgb, fg_f, bb_f, is_back=False)
        torso_b_raw = _crop_torso(back_rgb, fg_b, bb_b, is_back=True)

        # Chart 0: Front Jersey [0.022..0.278, 0.482..0.972] (padded slightly to avoid UV island edge bleed)
        r0, r1, c0, c1 = uv_box(0.014, 0.286, 0.474, 0.980)
        ch_h, ch_w = r1 - r0, c1 - c0
        # Account for cylindrical wrap: front torso flat width covers center ~76% of Chart 0 width, while sides wrap around ribs!
        pan_f = np.zeros((ch_h, ch_w, 3), dtype=np.float32)
        side_pad = int(round(ch_w * 0.11))
        inner_w = ch_w - 2 * side_pad
        pan_f[:, side_pad : side_pad + inner_w] = cv2.resize(torso_f_raw, (inner_w, ch_h), interpolation=cv2.INTER_AREA)
        # Seamlessly mirror/extend left & right torso fabric edges into the underarm/side-seam wrap
        pan_f[:, :side_pad] = pan_f[:, side_pad : side_pad + 1]
        pan_f[:, side_pad + inner_w :] = pan_f[:, side_pad + inner_w - 1 : side_pad + inner_w]
        # Crisp stitched crew-neck collar rib right at top (y = 0..5% of panel)
        col_c = np.array(kit_spec.collar_rgb, dtype=np.float32).reshape(1, 1, 3)
        yy_f = np.linspace(0.0, 1.0, ch_h, dtype=np.float32)[:, None]
        col_w = np.clip((0.065 - yy_f) / 0.025, 0.0, 1.0)
        pan_f = pan_f * (1.0 - 0.72 * col_w[:, :, None]) + col_c * (0.72 * col_w[:, :, None])
        # Print authentic mini front chest number cleanly at center-chest (just below collar, between swoosh & crest!)
        pan_f = _add_fabric_micro_weave_and_folds(pan_f, is_front=True, fold_strength=0.042, weave_strength=0.015)
        if kit_spec.print_front_number and kit_spec.squad_number:
            pan_f = _draw_heatpress_text(pan_f, kit_spec.squad_number, cx_frac=0.50, cy_frac=0.33, font_px=26, color_rgb=kit_spec.print_rgb)
        out[r0:r1, c0:c1] = pan_f

        # Chart 1: Back Jersey [0.302..0.558, 0.482..0.972]
        r0b, r1b, c0b, c1b = uv_box(0.294, 0.566, 0.474, 0.980)
        bh, bw = r1b - r0b, c1b - c0b
        pan_b = np.zeros((bh, bw, 3), dtype=np.float32)
        sp_b = int(round(bw * 0.11))
        iw_b = bw - 2 * sp_b
        pan_b[:, sp_b : sp_b + iw_b] = cv2.resize(torso_b_raw, (iw_b, bh), interpolation=cv2.INTER_AREA)
        pan_b[:, :sp_b] = pan_b[:, sp_b : sp_b + 1]
        pan_b[:, sp_b + iw_b :] = pan_b[:, sp_b + iw_b - 1 : sp_b + iw_b]
        yy_b = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]
        col_wb = np.clip((0.060 - yy_b) / 0.024, 0.0, 1.0)
        pan_b = pan_b * (1.0 - 0.72 * col_wb[:, :, None]) + col_c * (0.72 * col_wb[:, :, None])
        pan_b = _add_fabric_micro_weave_and_folds(pan_b, is_front=False, fold_strength=0.042, weave_strength=0.015)
        # Razor-sharp official back player name & bold squad number!
        if kit_spec.print_back_name and kit_spec.player_name:
            pan_b = _draw_heatpress_text(pan_b, kit_spec.player_name, cx_frac=0.50, cy_frac=0.22, font_px=22, color_rgb=kit_spec.print_rgb, tracking_px=2)
        if kit_spec.print_back_number and kit_spec.squad_number:
            pan_b = _draw_heatpress_text(pan_b, kit_spec.squad_number, cx_frac=0.50, cy_frac=0.49, font_px=132, color_rgb=kit_spec.print_rgb)
        out[r0b:r1b, c0b:c1b] = pan_b

        # Chart 8 & 9: Left & Right Sleeves (extract authentic shoulder->cuff gradient strip from flat-lay left & right sleeves!)
        # Sample left-side sleeve of flat-lay front photo (horizontal x from tx0 outward to x0, vertical upper 45%)
        sy0 = bb_f["y0"] + int(0.06 * (bb_f["y1"] - bb_f["y0"]))
        sy1 = bb_f["y0"] + int(0.42 * (bb_f["y1"] - bb_f["y0"]))
        # Right-of-image sleeve (wearer's left sleeve, x from tx1 to x1) -> clean shoulder-to-cuff gradient strip!
        sl_crop = front_rgb[sy0:sy1, max(bb_f["tx1"] - 12, 0) : min(front_rgb.shape[1], bb_f["x1"])]
        sl_fg = fg_f[sy0:sy1, max(bb_f["tx1"] - 12, 0) : min(front_rgb.shape[1], bb_f["x1"])]
        # Compute per-column median garment color along shoulder -> cuff axis (gives exact iconic England 3-band blue gradient!)
        n_sc = max(sl_crop.shape[1], 1)
        sl_profile = np.zeros((n_sc, 3), dtype=np.float32)
        last_valid = np.median(torso_f_raw[: max(10, torso_f_raw.shape[0] // 5)], axis=(0, 1))
        for ci in range(n_sc):
            m_col = sl_fg[:, ci] > 0
            if m_col.sum() >= 6:
                last_valid = np.median(sl_crop[m_col, ci], axis=0).astype(np.float32)
            sl_profile[ci] = last_valid

        # Paint Chart 8 (L arm: u in [0.592..0.772]) & Chart 9 (R arm: u in [0.802..0.980]), v in [0.142..0.282]
        # Recall v = (|x| - 0.190) / (0.695 - 0.190): v=0 (bottom of chart) = shoulder, v=1 (top of chart) = wrist!
        # Short sleeve ends around |x| = 0.375 -> v_cuff ≈ 0.366!
        for u0a, u1a in ((0.586, 0.778), (0.796, 0.986)):
            ra0, ra1, ca0, ca1 = uv_box(u0a, u1a, 0.136, 0.288)
            ah, aw = ra1 - ra0, ca1 - ca0
            # Build clean sleeve-to-forearm panel:
            # Map row index -> physical |x| along arm (row ra1-1 = shoulder |x|=0.190, row ra0 = wrist |x|=0.695)
            v_arm = np.linspace(1.0, 0.0, ah, dtype=np.float32)  # top=1 (wrist), bottom=0 (shoulder)
            x_arm = 0.190 + v_arm * (0.695 - 0.190)
            # Identify exact sleeve boundary from canonical mat_map in this panel (typically |x| <= 0.375)
            sub_mat = mat_map[ra0:ra1, ca0:ca1]
            sub_val = valid_map[ra0:ra1, ca0:ca1]
            sl_rows = np.where((sub_mat == 2) & sub_val)[0]
            r_cuff = int(np.percentile(sl_rows, 5)) if len(sl_rows) > 20 else int(round(ah * 0.62))
            # Sleeve occupies rows [r_cuff .. ah-1] (shoulder at bottom ah-1 -> cuff at r_cuff)
            arm_pan = np.zeros((ah, aw, 3), dtype=np.float32)
            # Clean athletic forearm skin above r_cuff (0 .. r_cuff) with subtle bicep/forearm shading!
            uu_a = np.linspace(-math.pi, math.pi, aw, dtype=np.float32)[None, :]
            arm_shade = (0.94 + 0.08 * np.cos(uu_a)) * (0.96 + 0.04 * np.linspace(0.0, 1.0, ah, dtype=np.float32)[:, None])
            arm_pan[:] = np.clip(skin_rgb_ref[None, None, :] * arm_shade[:, :, None], 0.0, 255.0)
            # Subtle shadow cast right under the short-sleeve cuff onto the upper forearm skin!
            cuff_ao = 1.0 - 0.14 * np.exp(-((np.arange(ah, dtype=np.float32) - (r_cuff - 3.0)) / 3.5) ** 2) * (np.arange(ah) < r_cuff)
            arm_pan *= cuff_ao[:, None, None]

            # Paint sleeve fabric from shoulder (bottom) up to r_cuff!
            sl_h = max(1, ah - r_cuff)
            # Resample `sl_profile` (shoulder -> cuff) to `sl_h` rows (bottom -> top)
            sl_strip = cv2.resize(sl_profile[::-1, None, :], (1, sl_h), interpolation=cv2.INTER_LINEAR)[:, 0, :]  # top=cuff, bottom=shoulder
            # Add breathable micro-weave + stitched sleeve hem cuff (3px dark trim right at cuff edge!)
            sl_block = np.repeat(sl_strip[:, None, :], aw, axis=1)
            sl_block = _add_fabric_micro_weave_and_folds(sl_block, is_front=True, fold_strength=0.025, weave_strength=0.014)
            cuff_band = min(6, sl_h // 4)
            sl_block[:cuff_band] = sl_block[:cuff_band] * 0.78 + col_c * 0.22
            arm_pan[r_cuff:] = sl_block
            out[ra0:ra1, ca0:ca1] = arm_pan

    else:
        # Automatic video-only cloth enhancement (when no studio kit sheet is given)
        for u0j, u1j, is_f in ((0.018, 0.282, True), (0.298, 0.562, False)):
            r0, r1, c0, c1 = uv_box(u0j, u1j, 0.478, 0.976)
            out[r0:r1, c0:c1] = _add_fabric_micro_weave_and_folds(out[r0:r1, c0:c1], is_front=is_f)

    # =========================================================================
    # 2. CHART 4 & 5: TAILORED ATHLETIC MATCH SHORTS (mat == 3)
    # =========================================================================
    if kit_spec is not None:
        sh_col = np.array(kit_spec.shorts_rgb, dtype=np.float32)
        tr_col = np.array(kit_spec.shorts_trim_rgb, dtype=np.float32)
        for is_left, (u0s, u1s) in ((True, (0.586, 0.778)), (False, (0.796, 0.986))):
            rs0, rs1, cs0, cs1 = uv_box(u0s, u1s, 0.296, 0.538)
            sh_h, sh_w = rs1 - rs0, cs1 - cs0
            yy_s, xx_s = np.meshgrid(np.linspace(0.0, 1.0, sh_h, dtype=np.float32), np.linspace(0.0, 1.0, sh_w, dtype=np.float32), indexing="ij")
            pan_s = np.tile(sh_col.reshape(1, 1, 3), (sh_h, sh_w, 1))
            # Subtle breathable athletic shorts weave & natural thigh-drape folds
            pan_s = _add_fabric_micro_weave_and_folds(pan_s, is_front=True, fold_strength=0.045, weave_strength=0.012)
            # Crisp elastic waistband shading at top (yy < 0.11) + stitched lower shorts hem (yy > 0.93)
            wb_sh = 1.0 - 0.14 * np.exp(-((yy_s - 0.08) / 0.025) ** 2)
            hem_sh = 1.0 - 0.16 * np.exp(-((yy_s - 0.94) / 0.018) ** 2)
            pan_s *= (wb_sh * hem_sh)[:, :, None]
            # Crisp thin side-seam accent stripe along outer thigh (theta ≈ +pi/2 on L -> xx ≈ 0.75; -pi/2 on R -> xx ≈ 0.75 since R uses -x!)
            stripe = np.exp(-((xx_s - 0.75) / 0.022) ** 2) * (yy_s > 0.10) * (yy_s < 0.92)
            pan_s = pan_s * (1.0 - 0.85 * stripe[:, :, None]) + tr_col.reshape(1, 1, 3) * (0.85 * stripe[:, :, None])
            # Print crisp mini squad number on wearer's right thigh front (is_left==False, front is xx ≈ 0.50, lower thigh yy ≈ 0.74!)
            if not is_left and kit_spec.print_shorts_number and kit_spec.squad_number:
                num_col = kit_spec.print_rgb if float(sh_col.mean()) > 120 else (238, 240, 244)
                pan_s = _draw_heatpress_text(pan_s, kit_spec.squad_number, cx_frac=0.52, cy_frac=0.72, font_px=22, color_rgb=num_col)
            out[rs0:rs1, cs0:cs1] = np.clip(pan_s, 0.0, 255.0)

    # =========================================================================
    # 3. CHART 6 & 7: KNEES/LEGS (mat 1) + RIBBED SOCKS (mat 4) + PRO CLEATS (mat 5)
    # =========================================================================
    if kit_spec is not None:
        sk_col = np.array(kit_spec.sock_rgb, dtype=np.float32)
        sb1 = np.array(kit_spec.sock_band_rgb, dtype=np.float32)
        sb2 = np.array(kit_spec.sock_band2_rgb, dtype=np.float32)
        bt_col = np.array(kit_spec.boot_rgb, dtype=np.float32)
        bt_acc = np.array(kit_spec.boot_accent_rgb, dtype=np.float32)

        for u0l, u1l in ((0.016, 0.274), (0.286, 0.544)):
            rl0, rl1, cl0, cl1 = uv_box(u0l, u1l, 0.014, 0.458)
            lh, lw = rl1 - rl0, cl1 - cl0
            # Recall v = (y + 0.966) / (-0.180 + 0.966): top (row 0) = knee y=-0.180, bottom (row lh-1) = boot sole y=-0.966!
            # Exact physical height y_leg(row) across Chart 6/7:
            v_l = np.linspace(1.0, 0.0, lh, dtype=np.float32)
            y_l = -0.966 + v_l * (-0.180 + 0.966)
            sub_m = mat_map[rl0:rl1, cl0:cl1]
            sub_v = valid_map[rl0:rl1, cl0:cl1]

            # Find exact row boundaries between knee skin (mat 1), sock (mat 4), and boot (mat 5)
            sock_rows = np.where((sub_m == 4) & sub_v)[0]
            boot_rows = np.where((sub_m == 5) & sub_v)[0]
            r_sock_top = int(np.percentile(sock_rows, 2)) if len(sock_rows) > 30 else int(round(lh * 0.41))
            r_boot_top = int(np.percentile(boot_rows, 2)) if len(boot_rows) > 30 else int(round(lh * 0.85))

            xx_l = np.linspace(0.0, 1.0, lw, dtype=np.float32)[None, :]
            yy_l = np.linspace(0.0, 1.0, lh, dtype=np.float32)[:, None]
            leg_pan = np.zeros((lh, lw, 3), dtype=np.float32)

            # (a) Athletic knee/lower-thigh skin (rows 0 .. r_sock_top)
            knee_sh = (0.93 + 0.09 * np.cos((xx_l - 0.5) * 2.0 * math.pi)) * (
                1.0 - 0.08 * np.exp(-((np.arange(lh, dtype=np.float32)[:, None] - r_sock_top * 0.55) / 18.0) ** 2)
            )
            # Subtle shorts-hem cast shadow right at top of exposed thigh (rows 0..16)
            sh_cast = 1.0 - 0.16 * np.exp(-((np.arange(lh, dtype=np.float32)[:, None]) / 12.0) ** 2)
            leg_pan[:] = np.clip(skin_rgb_ref.reshape(1, 1, 3) * (knee_sh * sh_cast)[:, :, None], 0.0, 255.0)

            # (b) Vertical-ribbed compression match socks (rows r_sock_top .. r_boot_top)
            sock_h = max(1, r_boot_top - r_sock_top)
            sy = np.linspace(0.0, 1.0, sock_h, dtype=np.float32)[:, None]
            # Authentic fine vertical knit ribbing + horizontal ankle compression bands + subtle shin-guard contour!
            rib = 1.0 + 0.032 * np.sin(xx_l * 2.0 * math.pi * 42.0) + 0.015 * np.sin(sy * 2.0 * math.pi * 24.0)
            shin_contour = 1.0 + 0.05 * np.exp(-((xx_l - 0.50) / 0.16) ** 2) * np.exp(-((sy - 0.45) / 0.30) ** 2)
            sock_blk = np.tile(sk_col.reshape(1, 1, 3), (sock_h, lw, 1)) * (rib * shin_contour)[:, :, None]
            # Crisp contrasting turnover top band (0..13%) + thin accent hoop (16..20%) + ankle tape seam
            b1 = (sy >= 0.00) & (sy <= 0.13)
            b2 = (sy >= 0.16) & (sy <= 0.20)
            sock_blk = np.where(b1[:, :, None], sb1.reshape(1, 1, 3) * rib[:, :, None], sock_blk)
            sock_blk = np.where(b2[:, :, None], sb2.reshape(1, 1, 3) * rib[:, :, None], sock_blk)
            # Crisp top cuff crease
            sock_blk[:4] *= 0.85
            leg_pan[r_sock_top:r_boot_top] = np.clip(sock_blk, 0.0, 255.0)

            # (c) Pro Laced Football Cleats (rows r_boot_top .. lh)
            bt_h = max(1, lh - r_boot_top)
            by = np.linspace(0.0, 1.0, bt_h, dtype=np.float32)[:, None]
            # Matte-satin synthetic knitted cleat upper + crisp darker heel counter + contrasting side speed-stripe + tongue laces + soleplate!
            bt_blk = np.tile(bt_col.reshape(1, 1, 3), (bt_h, lw, 1))
            # Subtle knit speed-texture on upper
            bt_blk *= (1.0 + 0.025 * np.sin(xx_l * 60.0 + by * 35.0))[:, :, None]
            # Dynamic diagonal accent stripe along BOTH outer and inner boot flanks (xx near 0.26 & 0.74)
            s_flank = np.exp(-((np.abs(xx_l - 0.50) - 0.24) / 0.065) ** 2) * np.exp(-((by - 0.42) / 0.18) ** 2)
            bt_blk = bt_blk * (1.0 - 0.88 * s_flank[:, :, None]) + bt_acc.reshape(1, 1, 3) * (0.88 * s_flank[:, :, None])
            # Crisp laced vamp/tongue right down front center (xx near 0.50, by in 0.08..0.52)
            tongue_m = (np.abs(xx_l - 0.50) < 0.085) & (by > 0.06) & (by < 0.54)
            laces = tongue_m & (np.sin(by * 78.0) > 0.45)
            bt_blk = np.where(tongue_m[:, :, None], bt_blk * 0.78, bt_blk)
            bt_blk = np.where(laces[:, :, None], bt_acc.reshape(1, 1, 3) * 0.92 + 20.0, bt_blk)
            # Crisp dark soleplate & cleat stud base along bottom (by > 0.76)
            sole_w = np.clip((by - 0.74) / 0.08, 0.0, 1.0)
            sole_col = np.array([26.0, 28.0, 32.0], dtype=np.float32).reshape(1, 1, 3)
            bt_blk = bt_blk * (1.0 - 0.92 * sole_w[:, :, None]) + sole_col * (0.92 * sole_w[:, :, None])
            # Ankle collar rim right at top of boot (by < 0.10)
            bt_blk[: max(3, bt_h // 12)] = bt_blk[: max(3, bt_h // 12)] * 0.75 + bt_acc.reshape(1, 1, 3) * 0.25
            leg_pan[r_boot_top:] = np.clip(bt_blk, 0.0, 255.0)

            out[rl0:rl1, cl0:cl1] = leg_pan

    # =========================================================================
    # 4. CHART 10: CLEAN ATHLETIC HANDS (mat == 6)
    # =========================================================================
    rh0, rh1, ch0, ch1 = uv_box(0.586, 0.986, 0.014, 0.126)
    hh, hw_ = rh1 - rh0, ch1 - ch0
    yy_h = np.linspace(0.0, 1.0, hh, dtype=np.float32)[:, None]
    xx_h = np.linspace(0.0, 1.0, hw_, dtype=np.float32)[None, :]
    hand_sh = 0.94 + 0.06 * np.sin(xx_h * math.pi * 4.0) * np.cos(yy_h * math.pi * 2.0)
    out[rh0:rh1, ch0:ch1] = np.clip(skin_rgb_ref.reshape(1, 1, 3) * hand_sh[:, :, None], 0.0, 255.0)

    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
