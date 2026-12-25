#!/usr/bin/env python3
"""Pure Player Appearance Upgrader for dkw Visual-Review Web Bundles (ZERO motion changes).

Upgrades ONLY the mannequin avatar appearance inside any dkw `web/` bundle:
  1. Canonical mesh upgrade (`smplx_uv_mesh.bin` + `smplx_pbr_mesh.bin`):
     - SMPL-X 55-joint relaxed athletic hands (`tools/articulated_hands.py`) — zero claw fingers
     - Sculpted athletic hair silhouette & subtle garment tailoring (`tools/appearance_mesh_detail.py`)
     - Welded smooth normals & verified corneal eye globes (`tools/portrait_shader.py`)
  2. Real broadcast color sampling (`frames/*.jpg` + `data.json` player boxes):
     - Replaces dkw's hardcoded `actorIdx % 4` skin/hair/boot cycling with broadcast-sampled colors
  3. 1024x1024 Photorealistic per-player UV textures (`player_uv_textures.json` + `uv_p*.jpg`):
     - Validated real-photo face library (25 portraits) with seamless LAB skin harmonization
     - Corneal iris swatch at (615, 193) for WebGL2 & Blender corneal eye globe shading
     - Multi-frequency directional hair strands matched to each player's broadcast hair tone
     - Authentic 1024x1024 match kits auto-matched to `web/kit_*.png` + theme (WC2022 / UCL25 / generic)
     - Pro laced cleats & goalkeeper latex gloves + seam-free UV gutter padding
  4. Strict Motion Invariance Verification:
     - Computes SHA256 of `smplx_anim.bin`, `motion.json`, and `data.json` before and after;
       guarantees 0 bytes modified in reconstructed poses, cameras, or ball trajectory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soccer_recon.appearance.mesh_detail import (
    paint_pro_boots_1024,
    sculpt_hair_silhouette,
    tailor_garment_silhouette,
)
from soccer_recon.appearance.articulated_hands import build_hand_shapes
from soccer_recon.appearance.portrait_shader import SWATCH, VERTEX_RUNS, verify_globes
from soccer_recon.appearance.kit_uv_1024 import KitSpec, upgrade_kit_uv_1024
from soccer_recon.appearance.uv_atlas_builder import build_anatomical_uv_atlas, export_uvbm_bin, load_pbrm_mesh

DEFAULT_PBRM = ROOT / "assets/appearance/smplx_pbr_mesh.bin"
DEFAULT_ORIG_PBRM = ROOT / "assets/appearance/smplx_pbr_mesh_orig.bin"
DEFAULT_SMPLX_NPZ = ROOT / "assets/smplx/SMPLX_NEUTRAL.npz"
DEFAULT_FACE_LIB = ROOT / "assets/appearance/face_library"
DEFAULT_REF_KITS = ROOT / "assets/appearance/reference_kits"
DEFAULT_TEMPLATE_DIR = ROOT / "web_template"

DEFAULT_SQUAD_NUMS = [
    "10", "7", "9", "11", "8", "17", "20", "4", "5", "22", "6", "14",
    "19", "2", "3", "18", "16", "21", "15", "24", "12", "23", "25", "13",
]


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _recompute_welded_normals(
    pos: np.ndarray, faces: np.ndarray, vmapping: Optional[np.ndarray] = None
) -> np.ndarray:
    v0 = pos[faces[:, 0]]
    v1 = pos[faces[:, 1]]
    v2 = pos[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0).astype(np.float64)
    if vmapping is not None:
        base_n = np.zeros((int(vmapping.max()) + 1, 3), dtype=np.float64)
        for k in range(3):
            np.add.at(base_n, vmapping[faces[:, k]], fn)
        nrm = base_n[vmapping]
    else:
        nrm = np.zeros((len(pos), 3), dtype=np.float64)
        for k in range(3):
            np.add.at(nrm, faces[:, k], fn)
    l2 = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(l2 > 1e-12, nrm / np.maximum(l2, 1e-12), np.array([0.0, 1.0, 0.0]))
    return nrm.astype(np.float32)


def build_upgraded_canonical_meshes(
    cache_dir: Path,
    pbrm_path: Path = DEFAULT_PBRM,
    orig_pbrm_path: Path = DEFAULT_ORIG_PBRM,
    smplx_npz: Path = DEFAULT_SMPLX_NPZ,
) -> Tuple[Dict[str, np.ndarray], bytes, bytes]:
    """Build or load cached canonical real-human UVBM & PBRM meshes (relaxed hands + sculpted hair)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    atlas_cache = cache_dir / "canonical_atlas_512.npz"
    uvbm_cache = cache_dir / "canonical_smplx_uv_mesh.bin"
    pbrm_cache = cache_dir / "canonical_smplx_pbr_mesh.bin"

    pbrm_src = pbrm_path
    hand_ref = orig_pbrm_path if orig_pbrm_path.is_file() else pbrm_path
    if atlas_cache.is_file() and uvbm_cache.is_file() and pbrm_cache.is_file():
        with np.load(atlas_cache) as d:
            atlas = {k: d[k] for k in d.files}
        return atlas, uvbm_cache.read_bytes(), pbrm_cache.read_bytes()

    t0 = time.time()
    print(f"[Canonical Mesh] Building anatomical UV atlas + 55-joint relaxed hands from {pbrm_src.name}...", flush=True)
    pbrm_mesh = load_pbrm_mesh(pbrm_src)
    atlas = build_anatomical_uv_atlas(pbrm_mesh, uv_size=512, cache_path=cache_dir / "raw_atlas_512.npz")
    verify_globes(atlas)

    pos_u = atlas["pos_u"].astype(np.float32).copy()
    if smplx_npz.is_file():
        relaxed_h, active_h = build_hand_shapes(atlas, hand_ref, smplx_npz)
        hand_mask = atlas["mat_u"] == 6
        pos_u[hand_mask] = (0.55 * relaxed_h[hand_mask] + 0.45 * active_h[hand_mask]).astype(np.float32)
    else:
        print(f"[Canonical Mesh] Warning: {smplx_npz} missing; skipping 55-joint hand bake", flush=True)

    pos_u = tailor_garment_silhouette(atlas, pos_u, long_sleeve=False)
    pos_u = sculpt_hair_silhouette(atlas, pos_u, style=1)
    # Seal forehead hairline rim flush onto skull (zero gap under bangs)
    cap_m = atlas["mat_u"] == 0
    y_u, z_u = pos_u[:, 1], pos_u[:, 2]
    rim_front = cap_m & (z_u > 0.005) & (y_u < 0.728)
    if rim_front.any():
        t_rim = np.clip((0.728 - y_u[rim_front]) / 0.055, 0.0, 1.0)
        pos_u[rim_front, 2] -= 0.0055 * t_rim
        pos_u[rim_front, 1] -= 0.0025 * t_rim
        pos_u[rim_front, 0] *= 1.0 - 0.025 * t_rim

    # Preserve corneal eye globe vertices untouched for sub-millimeter iris alignment
    eye_mask = np.zeros(len(pos_u), dtype=bool)
    for lo, hi in VERTEX_RUNS:
        eye_mask[lo:hi] = True
    pos_u[eye_mask] = atlas["pos_u"][eye_mask]

    nrm_u = _recompute_welded_normals(pos_u, atlas["faces_uv"], atlas["vmapping"])
    atlas["pos_u"] = pos_u.astype(np.float32)
    atlas["nrm_u"] = nrm_u.astype(np.float32)

    export_uvbm_bin(uvbm_cache, atlas)
    uvbm_bytes = uvbm_cache.read_bytes()

    # Also bake relaxed hands into PBRM fallback mesh
    raw_p = bytearray(pbrm_src.read_bytes())
    magic_p, Vp, Fp, _ = struct.unpack_from("<4sIII", raw_p, 0)
    assert magic_p == b"PBRM"
    pbrm_pos = np.frombuffer(raw_p, np.float32, Vp * 3, 16).reshape(Vp, 3).copy()
    vm = atlas["vmapping"]
    sum_p = np.zeros((Vp, 3), dtype=np.float64)
    cnt_p = np.zeros(Vp, dtype=np.int32)
    np.add.at(sum_p, vm, pos_u.astype(np.float64))
    np.add.at(cnt_p, vm, 1)
    valid_v = cnt_p > 0
    pbrm_pos[valid_v] = (sum_p[valid_v] / cnt_p[valid_v, None]).astype(np.float32)
    faces_off = 16 + Vp * (12 + 12 + 8 + 4 + 4 + 4)
    pbrm_faces = np.frombuffer(raw_p, np.uint16, Fp * 3, faces_off).reshape(Fp, 3).astype(np.int32)
    pbrm_nrm = _recompute_welded_normals(pbrm_pos, pbrm_faces)
    raw_p[16 : 16 + Vp * 12] = pbrm_pos.astype(np.float32).tobytes()
    raw_p[16 + Vp * 12 : 16 + Vp * 24] = pbrm_nrm.astype(np.float32).tobytes()
    pbrm_bytes = bytes(raw_p)
    pbrm_cache.write_bytes(pbrm_bytes)

    np.savez_compressed(atlas_cache, **atlas)
    print(f"[Canonical Mesh] Built UVBM ({len(uvbm_bytes)//1024} KB) + PBRM in {time.time()-t0:.1f}s", flush=True)
    return atlas, uvbm_bytes, pbrm_bytes


def _make_studio_flatlay_sheet(
    out_path: Path,
    base_rgb: Tuple[int, int, int],
    stripe_rgb: Optional[Tuple[int, int, int]] = None,
    n_stripes: int = 0,
    collar_rgb: Tuple[int, int, int] = (24, 28, 34),
    cuff_rgb: Tuple[int, int, int] = (24, 28, 34),
    crest_rgb: Tuple[int, int, int] = (220, 185, 68),
    shoulder_stripe_rgb: Optional[Tuple[int, int, int]] = None,
    sponsor_band_rgb: Optional[Tuple[int, int, int]] = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1024, 576
    # Keep pale fabric separate from the background in the Lab flood-fill.
    # Otherwise only the dark collar survives and fills the entire torso.
    bg = (112, 116, 122) if min(base_rgb) >= 203 else (232, 232, 232)
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    for panel_idx, cx in enumerate((256, 768)):
        poly = [
            (cx - 104, 515), (cx + 104, 515),
            (cx + 106, 224), (cx + 154, 224),
            (cx + 193, 140), (cx + 145, 76),
            (cx + 66, 54),   (cx + 42, 42),
            (cx - 42, 42),   (cx - 66, 54),
            (cx - 145, 76),  (cx - 193, 140),
            (cx - 154, 224), (cx - 106, 224),
        ]
        draw.polygon(poly, fill=base_rgb)

        if stripe_rgb is not None and n_stripes > 0:
            mask_im = Image.new("L", (W, H), 0)
            ImageDraw.Draw(mask_im).polygon(poly, fill=255)
            st_im = Image.new("RGB", (W, H), base_rgb)
            sd = ImageDraw.Draw(st_im)
            sw = int(208 / n_stripes)
            x0 = cx - 104
            for si in range(n_stripes):
                if si % 2 == 1:
                    sd.rectangle([x0 + si * sw, 40, x0 + (si + 1) * sw, 515], fill=stripe_rgb)
            img.paste(st_im, mask=mask_im)
            draw = ImageDraw.Draw(img)

        if shoulder_stripe_rgb is not None:
            for sgn in (-1, 1):
                for k in range(3):
                    off_k = k * 7
                    draw.line(
                        [(cx + sgn * (68 + off_k), 62 + off_k), (cx + sgn * (172 + off_k * 0.4), 134 + off_k)],
                        fill=shoulder_stripe_rgb,
                        width=4,
                    )

        draw.line([(cx - 193, 140), (cx - 154, 224)], fill=cuff_rgb, width=10)
        draw.line([(cx + 193, 140), (cx + 154, 224)], fill=cuff_rgb, width=10)
        draw.arc([cx - 56, 32, cx + 56, 102], start=0, end=180, fill=collar_rgb, width=14)
        if panel_idx == 0:
            draw.ellipse([cx + 30, 142, cx + 64, 180], fill=crest_rgb, outline=collar_rgb, width=2)
            draw.rectangle([cx - 60, 154, cx - 34, 166], fill=collar_rgb)
            if sponsor_band_rgb is not None:
                draw.rectangle([cx - 64, 232, cx + 64, 250], fill=sponsor_band_rgb)

    arr = np.array(img, dtype=np.float32)
    rng = np.random.default_rng(42 + int(base_rgb[0]) * 7 + int(base_rgb[1]))
    grain = rng.normal(0.0, 2.2, arr.shape[:2]).astype(np.float32)
    arr = np.clip(arr + grain[:, :, None], 0, 255).astype(np.uint8)
    cv2.imwrite(str(out_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return out_path


def _sample_kit_png_colors(web_dir: Path) -> Dict[str, Dict[str, Tuple[int, int, int]]]:
    """Read dominant shirt/shorts RGB from existing dkw `kit_*.png` textures."""
    out: Dict[str, Dict[str, Tuple[int, int, int]]] = {}
    for p in sorted(web_dir.glob("kit_*.png")):
        role = p.stem[4:].lower()
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        shirt = np.median(rgb[int(h * 0.18) : int(h * 0.36), int(w * 0.15) : int(w * 0.35)].reshape(-1, 3), axis=0)
        # _generate_pbr_kits writes shorts at right centre and socks at lower left.
        shorts = np.median(rgb[int(h * 0.30) : int(h * 0.44), int(w * 0.62) : int(w * 0.88)].reshape(-1, 3), axis=0)
        socks = np.median(rgb[int(h * 0.61) : int(h * 0.72), int(w * 0.15) : int(w * 0.35)].reshape(-1, 3), axis=0)
        out[role] = {
            "shirt": tuple(int(np.clip(c, 10, 250)) for c in shirt),
            "shorts": tuple(int(np.clip(c, 10, 250)) for c in shorts),
            "socks": tuple(int(np.clip(c, 10, 250)) for c in socks),
        }
    return out


def infer_match_theme(web_dir: Path, dat: Dict[str, Any], kit_colors: Dict[str, Dict[str, Tuple[int, int, int]]]) -> str:
    meta = dat.get("meta", {})
    blob = " ".join(str(meta.get(k, "")) for k in ("sequenceId", "match", "competition")).lower()
    if any(k in blob for k in ("阿根廷", "法国", "迪马利亚", "梅西", "洛里", "arg_fra", "arg_", "di_maria", "worldcup", "wc2022")):
        return "wc2022"
    if any(k in blob for k in ("曼城", "那不勒斯", "mci", "nap", "ucl", "s0043", "s0029", "s0058", "s0066", "s0074", "s0077", "s0082")):
        return "ucl25"
    h_rgb = kit_colors.get("home", {}).get("shirt", (200, 200, 200))
    a_rgb = kit_colors.get("away", {}).get("shirt", (40, 40, 80))
    if h_rgb[0] > 215 and h_rgb[1] > 215 and h_rgb[2] > 215 and a_rgb[2] > a_rgb[0] + 20:
        return "wc2022"
    if h_rgb[2] > h_rgb[0] + 60 and h_rgb[1] > 160:
        return "ucl25"
    return "generic"


def _contrast_color(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (24, 28, 36) if lum > 155 else (244, 246, 248)


def _darken(rgb: Tuple[int, int, int], factor: float = 0.72) -> Tuple[int, int, int]:
    return tuple(int(np.clip(c * factor, 10, 250)) for c in rgb)


def build_kit_spec_for_role(
    theme: str,
    kit_role: str,
    squad_num: str,
    boot_rgb: Tuple[int, int, int],
    boot_acc: Tuple[int, int, int],
    kit_colors: Dict[str, Dict[str, Tuple[int, int, int]]],
    sheet_dir: Path,
    ref_kit_dir: Path = DEFAULT_REF_KITS,
) -> KitSpec:
    role = kit_role.lower()
    kc = kit_colors.get(role) or kit_colors.get("gk" if "gk" in role else "home") or {
        "shirt": (230, 232, 236),
        "shorts": (230, 232, 236),
        "socks": (230, 232, 236),
    }
    sh_rgb = kc["shirt"]
    st_rgb = kc["shorts"]
    sk_rgb = kc["socks"]

    # Goalkeepers: ALWAYS honor actual kit_gk / kit_gk_home color (fixes yellow Lloris vs lime/green Martinez!)
    if role in ("gk", "gk_home", "gk_away"):
        r, g, b = sh_rgb
        if r >= 175 and g >= 175 and b <= 115 and (r >= g - 25):
            base = (234, 210, 44)
            sheet = _make_studio_flatlay_sheet(
                sheet_dir / "gk_yellow_clean.jpg",
                base_rgb=base,
                collar_rgb=(28, 30, 34),
                cuff_rgb=(28, 30, 34),
                crest_rgb=(24, 34, 62),
                shoulder_stripe_rgb=(206, 182, 34),
            )
            return KitSpec(
                "GK", "GK", squad_num or "1", sheet,
                (26, 30, 38), base, (28, 32, 40), (226, 202, 40), (28, 32, 40),
                (230, 206, 42), boot_rgb, boot_acc, (242, 244, 248), print_front_number=False,
            )
        if g > r + 15 or (g > 180 and r < 195 and b < 110):
            base = (int(np.clip(r * 0.92, 42, 185)), int(np.clip(g * 0.96, 155, 228)), int(np.clip(b, 35, 92)))
            dark = _darken(base, 0.36)
            sheet = _make_studio_flatlay_sheet(
                sheet_dir / f"gk_green_{base[0]}_{base[1]}.jpg",
                base_rgb=base,
                collar_rgb=dark,
                cuff_rgb=dark,
                crest_rgb=(226, 198, 72),
                shoulder_stripe_rgb=dark,
            )
            return KitSpec(
                "GK", "GK", squad_num or "1", sheet,
                _contrast_color(base), base, dark, _darken(base, 0.92), dark,
                _darken(base, 0.95), boot_rgb, boot_acc, (242, 244, 248), print_front_number=False,
            )
        dark = _darken(sh_rgb, 0.45)
        sheet = _make_studio_flatlay_sheet(
            sheet_dir / f"gk_custom_{sh_rgb[0]}_{sh_rgb[1]}_{sh_rgb[2]}.jpg",
            base_rgb=sh_rgb, collar_rgb=dark, cuff_rgb=dark, crest_rgb=_contrast_color(sh_rgb),
        )
        return KitSpec(
            "GK", "GK", squad_num or "1", sheet,
            _contrast_color(sh_rgb), sh_rgb, dark, st_rgb, dark,
            sk_rgb, boot_rgb, boot_acc, (242, 244, 248), print_front_number=False,
        )

    # Referee: ALWAYS honor kit_referee.png (WC2022 coral-orange, UCL crimson-red, or custom)
    if role == "referee":
        r, g, b = sh_rgb
        if r >= 180 and g >= 70 and g <= 155 and b <= 115:
            base = (228, 108, 40)
            sheet = _make_studio_flatlay_sheet(
                sheet_dir / "ref_coral_orange.jpg",
                base_rgb=base, collar_rgb=(24, 26, 32), cuff_rgb=(24, 26, 32),
                crest_rgb=(242, 242, 244), shoulder_stripe_rgb=(24, 26, 32),
            )
            return KitSpec(
                "REF", "REF", "", sheet,
                (244, 246, 248), base, (22, 24, 30), (24, 26, 32), base,
                (26, 28, 34), (24, 26, 30), (232, 236, 242), (240, 242, 246), print_front_number=False,
            )
        if r >= 165 and g <= 85 and b <= 85:
            base = (206, 38, 42)
            sheet = _make_studio_flatlay_sheet(
                sheet_dir / "ref_crimson_red.jpg",
                base_rgb=base, collar_rgb=(22, 24, 30), cuff_rgb=(22, 24, 30),
                crest_rgb=(242, 242, 244), shoulder_stripe_rgb=(22, 24, 30),
            )
            return KitSpec(
                "REF", "REF", "", sheet,
                (244, 246, 248), base, (22, 24, 30), (24, 26, 32), base,
                (26, 28, 34), (24, 26, 30), (232, 236, 242), (240, 242, 246), print_front_number=False,
            )
        base = sh_rgb
        sheet = _make_studio_flatlay_sheet(
            sheet_dir / f"ref_custom_{base[0]}_{base[1]}_{base[2]}.jpg",
            base_rgb=base, collar_rgb=(24, 26, 32), cuff_rgb=(24, 26, 32), crest_rgb=_contrast_color(base),
        )
        return KitSpec(
            "REF", "REF", "", sheet,
            _contrast_color(base), base, (24, 26, 32), (26, 28, 34), _contrast_color(base),
            (28, 30, 36), (24, 26, 30), (232, 236, 242), (240, 242, 246), print_front_number=False,
        )

    # Match-specific authentic home/away studio sheets
    if theme == "wc2022":
        if role == "home":
            sheet = _make_studio_flatlay_sheet(
                sheet_dir / "arg_2022_home_sheet.jpg",
                base_rgb=(242, 245, 248),
                stripe_rgb=(106, 174, 224),
                n_stripes=5,
                collar_rgb=(24, 28, 34),
                cuff_rgb=(24, 28, 34),
                crest_rgb=(218, 184, 72),
                shoulder_stripe_rgb=(26, 30, 36),
            )
            return KitSpec(
                "ARG", "ARG", squad_num, sheet,
                (22, 26, 32), (108, 174, 224), (242, 245, 248), (242, 244, 248), (92, 162, 218),
                (240, 243, 247), boot_rgb, boot_acc, (244, 246, 248), print_front_number=False,
            )
        fra_ref = ref_kit_dir / "fra_2022_home_jersey.jpg"
        sheet = fra_ref if fra_ref.is_file() else _make_studio_flatlay_sheet(
            sheet_dir / "fra_2022_navy_sheet.jpg",
            base_rgb=(20, 34, 74), collar_rgb=(220, 192, 92), cuff_rgb=(20, 34, 74),
            crest_rgb=(226, 198, 96),
        )
        return KitSpec(
            "FRA", "FRA", squad_num, sheet,
            (238, 224, 170), (20, 34, 74), (226, 210, 152), (22, 36, 76), (226, 210, 152),
            (24, 38, 82), boot_rgb, boot_acc, (242, 244, 248), print_front_number=False,
        )

    if theme == "ucl25":
        if role == "home":
            sheet = _make_studio_flatlay_sheet(
                sheet_dir / "mci_25_home_sheet.jpg",
                base_rgb=(114, 184, 232),
                collar_rgb=(246, 248, 250),
                cuff_rgb=(246, 248, 250),
                crest_rgb=(32, 74, 138),
            )
            return KitSpec(
                "MCI", "MCI", squad_num, sheet,
                (246, 248, 252), (114, 184, 232), (246, 248, 252), (246, 248, 250), (114, 184, 232),
                (118, 186, 232), boot_rgb, boot_acc, (244, 246, 248), print_front_number=False,
            )
        sheet = _make_studio_flatlay_sheet(
            sheet_dir / "nap_25_away_sheet.jpg",
            base_rgb=(24, 34, 62),
            collar_rgb=(98, 178, 228),
            cuff_rgb=(98, 178, 228),
            crest_rgb=(110, 190, 236),
        )
        return KitSpec(
            "NAP", "NAP", squad_num, sheet,
            (242, 246, 250), (24, 34, 62), (112, 188, 232), (24, 34, 62), (112, 188, 232),
            (26, 36, 66), boot_rgb, boot_acc, (240, 244, 248), print_front_number=False,
        )

    trim = _contrast_color(sh_rgb)
    stripe = kc.get("vertical")
    shoulder = kc.get("shoulders")
    sheet = _make_studio_flatlay_sheet(
        sheet_dir / f"generic_{role}_{sh_rgb[0]}_{sh_rgb[1]}_{sh_rgb[2]}.jpg",
        base_rgb=sh_rgb, collar_rgb=trim, cuff_rgb=trim, crest_rgb=trim,
        stripe_rgb=stripe, n_stripes=5 if stripe else 0, shoulder_stripe_rgb=shoulder,
    )
    return KitSpec(
        role.upper()[:3], "", squad_num, sheet,
        trim, st_rgb, trim, sk_rgb, trim,
        sh_rgb, boot_rgb, boot_acc, sh_rgb, print_front_number=False, print_back_name=False,
    )


def sample_broadcast_appearance(
    web_dir: Path, dat: Dict[str, Any], actors: List[Dict[str, Any]], max_samples_per_actor: int = 12
) -> Dict[str, Dict[str, Any]]:
    """Sample real broadcast skin, hair, and boot RGB from web/frames/*.jpg + data.json player boxes."""
    frames = dat.get("frames", [])
    if not frames:
        return {}
    by_actor: Dict[str, List[Tuple[str, List[float], Tuple[float, float]]]] = {str(a.get("id")): [] for a in actors}
    for fr in frames:
        img_rel = fr.get("image")
        if not img_rel:
            continue
        im_sz = fr.get("imageSize") or [1920, 1080]
        ref_wh = (float(im_sz[0]), float(im_sz[1]))
        for pl in fr.get("players", []):
            pid = str(pl.get("id", ""))
            box = pl.get("box")
            if pid in by_actor and isinstance(box, (list, tuple)) and len(box) == 4:
                x1, y1, x2, y2 = [float(v) for v in box]
                if (y2 - y1) >= 30.0 and (x2 - x1) >= 12.0:
                    by_actor[pid].append((img_rel, [x1, y1, x2, y2], ref_wh))

    needed_obs: Dict[str, List[Tuple[str, List[float], Tuple[float, float]]]] = {}
    for pid, obs in by_actor.items():
        if not obs:
            continue
        if len(obs) > max_samples_per_actor:
            idxs = np.linspace(0, len(obs) - 1, max_samples_per_actor, dtype=int)
            obs = [obs[i] for i in idxs]
        for img_rel, box, ref_wh in obs:
            needed_obs.setdefault(img_rel, []).append((pid, box, ref_wh))

    skin_pix: Dict[str, List[np.ndarray]] = {str(a.get("id")): [] for a in actors}
    hair_pix: Dict[str, List[np.ndarray]] = {str(a.get("id")): [] for a in actors}
    boot_pix: Dict[str, List[np.ndarray]] = {str(a.get("id")): [] for a in actors}

    for img_rel, items in needed_obs.items():
        p_img = web_dir / img_rel
        if not p_img.is_file():
            continue
        bgr = cv2.imread(str(p_img))
        if bgr is None:
            continue
        rgb_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb_img.shape[:2]

        for pid, (x1, y1, x2, y2), (ref_w, ref_h) in items:
            sx_img = W / max(ref_w, 1.0)
            sy_img = H / max(ref_h, 1.0)
            ix1, iy1 = max(0, int(round(x1 * sx_img))), max(0, int(round(y1 * sy_img)))
            ix2, iy2 = min(W, int(round(x2 * sx_img))), min(H, int(round(y2 * sy_img)))
            bw, bh = ix2 - ix1, iy2 - iy1
            if bw < 6 or bh < 16:
                continue

            # 1) Hair: top 1%..13%, center 28%..72%
            hx1, hx2 = ix1 + int(bw * 0.28), ix1 + int(bw * 0.72)
            hy1, hy2 = iy1 + int(bh * 0.01), iy1 + int(bh * 0.13)
            if hx2 > hx1 and hy2 > hy1:
                crop = rgb_img[hy1:hy2, hx1:hx2].reshape(-1, 3).astype(np.float32)
                r, g, b = crop[:, 0], crop[:, 1], crop[:, 2]
                not_grass = (r >= g - 2.0) & ~((g > r) & (g > b + 4.0))
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                valid = not_grass & (lum > 14.0) & (lum < 185.0)
                if valid.sum() >= 3:
                    hair_pix[pid].append(crop[valid])

            # 2) Skin: face (8%..22%) + lower legs (66%..84%) with YCrCb skin filter
            for y_a, y_b, x_a, x_b in ((0.08, 0.22, 0.26, 0.74), (0.66, 0.84, 0.20, 0.80)):
                sx1, sx2 = ix1 + int(bw * x_a), ix1 + int(bw * x_b)
                sy1, sy2 = iy1 + int(bh * y_a), iy1 + int(bh * y_b)
                if sx2 <= sx1 or sy2 <= sy1:
                    continue
                crop_rgb = rgb_img[sy1:sy2, sx1:sx2]
                ycrcb = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2YCrCb)
                cr = ycrcb[:, :, 1].astype(np.float32).ravel()
                cb = ycrcb[:, :, 2].astype(np.float32).ravel()
                yy = ycrcb[:, :, 0].astype(np.float32).ravel()
                c_flat = crop_rgb.reshape(-1, 3).astype(np.float32)
                r, g, b = c_flat[:, 0], c_flat[:, 1], c_flat[:, 2]
                mask = (
                    (cr >= 132.0) & (cr <= 178.0)
                    & (cb >= 75.0) & (cb <= 130.0)
                    & (yy >= 45.0) & (yy <= 238.0)
                    & (r > g + 5.0) & (r > b + 10.0)
                )
                if mask.sum() >= 4:
                    skin_pix[pid].append(c_flat[mask])

            # 3) Boots: bottom 86%..99%, width 14%..86%
            bx1, bx2 = ix1 + int(bw * 0.14), ix1 + int(bw * 0.86)
            by1, by2 = iy1 + int(bh * 0.86), iy1 + int(bh * 0.99)
            if bx2 > bx1 and by2 > by1:
                crop = rgb_img[by1:by2, bx1:bx2].reshape(-1, 3).astype(np.float32)
                r, g, b = crop[:, 0], crop[:, 1], crop[:, 2]
                not_grass = ~((g > r + 12.0) & (g > b + 10.0))
                if not_grass.sum() >= 4:
                    boot_pix[pid].append(crop[not_grass])

    sampled: Dict[str, Dict[str, Any]] = {}
    for a in actors:
        pid = str(a.get("id"))
        rec: Dict[str, Any] = {}
        if skin_pix[pid]:
            pts = np.concatenate(skin_pix[pid], axis=0)
            if len(pts) >= 10:
                med = np.clip(np.median(pts, axis=0), [88.0, 62.0, 44.0], [228.0, 188.0, 160.0])
                rec["skin"] = (med / 255.0).round(4).tolist()
        if hair_pix[pid]:
            pts = np.concatenate(hair_pix[pid], axis=0)
            if len(pts) >= 8:
                lum = 0.299 * pts[:, 0] + 0.587 * pts[:, 1] + 0.114 * pts[:, 2]
                dark_pts = pts[lum <= np.percentile(lum, 45)]
                med = np.median(dark_pts if len(dark_pts) >= 5 else pts, axis=0)
                med = np.clip(med, [22.0, 18.0, 14.0], [185.0, 148.0, 108.0])
                # Natural human hair never has green > red (eliminates broadcast turf bleed!)
                med[1] = min(med[1], med[0] * 0.88)
                med[2] = min(med[2], med[1] * 0.86)
                rec["hair"] = (med / 255.0).round(4).tolist()
        if boot_pix[pid]:
            pts = np.concatenate(boot_pix[pid], axis=0)
            if len(pts) >= 10:
                med = np.clip(np.median(pts, axis=0), [24.0, 24.0, 28.0], [240.0, 240.0, 242.0])
                rec["boot"] = (med / 255.0).round(4).tolist()
        if rec:
            sampled[pid] = rec
    return sampled


def load_real_face_library(face_lib_dir: Path = DEFAULT_FACE_LIB) -> List[Dict[str, Any]]:
    """Load validated photorealistic 1024x1024 anatomical UV faces."""
    lib: List[Dict[str, Any]] = []
    for p in sorted(face_lib_dir.glob("p*.jpg")):
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (1024, 1024):
            rgb = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_CUBIC)
        cheek = rgb[268:308, 762:842].astype(np.float32)
        lum = float(np.median(0.299 * cheek[:, :, 0] + 0.587 * cheek[:, :, 1] + 0.114 * cheek[:, :, 2]))
        lib.append({"name": p.stem, "rgb": rgb, "lum": lum, "skin_med": np.median(cheek.reshape(-1, 3), axis=0)})
    if not lib:
        raise FileNotFoundError(f"No photorealistic UV face textures found in {face_lib_dir}")
    return lib


def _harmonize_face_and_hair_1024(
    uv_rgb: np.ndarray,
    face_src_rgb: np.ndarray,
    target_skin_rgb: np.ndarray,
    target_hair_rgb: np.ndarray,
    beard_amt: float,
    actor_seed: int,
) -> np.ndarray:
    """Transfer real-photo face onto Chart 2 with seamless skin harmony + corneal iris + organic hair."""
    out = uv_rgb.copy()
    src_face = face_src_rgb[180:451, 600:1010].astype(np.float32)
    src_skin = np.median(src_face[88:128, 162:242].reshape(-1, 3), axis=0)
    ratio = np.clip(target_skin_rgb / np.maximum(src_skin, 30.0), 0.72, 1.32)

    h, w = src_face.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    a = np.abs(xx - 201.2)
    lum_f = (0.299 * src_face[:, :, 0] + 0.587 * src_face[:, :, 1] + 0.114 * src_face[:, :, 2]) / 255.0
    feat_keep = np.clip((lum_f - 0.16) / 0.25, 0.25, 1.0)
    adj_face = src_face * (1.0 + (ratio.reshape(1, 1, 3) - 1.0) * (0.78 * feat_keep[:, :, None]))

    if beard_amt > 0.22:
        rng = np.random.default_rng(7711 + actor_seed)
        hair_n = rng.normal(0, 1, (h, w)).astype(np.float32)
        stubble = (
            np.exp(-(((a - 36.0) / 20.0) ** 2) - ((yy - 139.0) / 28.0) ** 2)
            + np.exp(-(((a - 15.0) / 22.0) ** 2) - ((yy - 162.0) / 14.0) ** 2)
            + 0.60 * np.exp(-(((a - 9.0) / 11.0) ** 2) - ((yy - 129.0) / 4.5) ** 2)
        )
        stubble *= 1.0 - 0.88 * np.exp(-((a / 19.0) ** 2) - ((yy - 139.0) / 8.0) ** 2)
        s_w = min(0.50, beard_amt * 0.42) * stubble * (0.24 + 0.10 * np.maximum(hair_n, 0.0))
        adj_face *= 1.0 - s_w[:, :, None] * np.array([0.88, 1.00, 1.08], dtype=np.float32)

    fore_sh = np.clip((42.0 - yy) / 34.0, 0.0, 1.0)
    adj_face *= 1.0 - 0.26 * fore_sh[:, :, None]
    edge_y = np.clip((yy - 210.0) / 45.0, 0.0, 1.0)
    adj_face = adj_face * (1.0 - 0.55 * edge_y[:, :, None]) + target_skin_rgb.reshape(1, 1, 3) * (0.55 * edge_y[:, :, None])
    out[180:451, 600:1010] = np.clip(adj_face, 0, 255).astype(np.uint8)

    # Corneal iris color swatch at SWATCH (615, 193)
    iris_src = face_src_rgb[SWATCH[1], SWATCH[0]].astype(np.float32)
    if float(iris_src.mean()) < 25.0 or float(iris_src.mean()) > 190.0:
        iris_src = np.array([84.0, 62.0, 48.0], dtype=np.float32)
    out[SWATCH[1] - 2 : SWATCH[1] + 3, SWATCH[0] - 2 : SWATCH[0] + 3] = np.clip(iris_src, 28, 175).astype(np.uint8)

    # Chart 3: Real directional hair texture softly tinted toward actor's broadcast hair RGB
    rh0, rh1, ch0, ch1 = 6, 178, 594, 1018
    src_hair = face_src_rgb[rh0:rh1, ch0:ch1].astype(np.float32)
    src_h_med = np.maximum(np.median(src_hair[30:130, 60:360].reshape(-1, 3), axis=0), 22.0)
    hair_tgt = np.clip(target_hair_rgb, 24.0, 195.0)
    h_ratio = np.clip(hair_tgt / src_h_med, 0.45, 2.10)
    tinted_hair = src_hair * (0.35 + 0.65 * h_ratio.reshape(1, 1, 3))
    out[rh0:rh1, ch0:ch1] = np.clip(tinted_hair, 10.0, 240.0).astype(np.uint8)
    return out


def _paint_gk_gloves_1024(
    uv_rgb: np.ndarray, primary: Tuple[int, int, int] = (238, 240, 244), accent: Tuple[int, int, int] = (28, 36, 48)
) -> np.ndarray:
    """Paint padded goalkeeper latex gloves onto Chart 10 (Hands)."""
    out = uv_rgb.copy()
    roi = out[888:938, 594:1016].astype(np.float32)
    hh, ww = roi.shape[:2]
    yy, xx = np.indices((hh, ww), dtype=np.float32)
    palm = np.full_like(roi, np.array(primary, dtype=np.float32))
    strap = (yy > hh - 10).astype(np.float32)[:, :, None]
    palm = palm * (1.0 - strap) + np.array(accent, dtype=np.float32) * strap
    ribs = (0.94 + 0.06 * np.sin(xx * 0.42))[:, :, None]
    out[888:938, 594:1016] = np.clip(palm * ribs, 0, 255).astype(np.uint8)
    return out


def upgrade_web_bundle_appearance(
    web_dir: Path,
    theme: str = "auto",
    cache_dir: Optional[Path] = None,
    face_lib_dir: Path = DEFAULT_FACE_LIB,
    sample_broadcast: bool = True,
    sync_web_template: bool = True,
) -> Dict[str, Any]:
    """Upgrade a dkw `web/` bundle with photorealistic player avatars without altering any motion."""
    t0 = time.time()
    web_dir = web_dir.resolve()
    if cache_dir is None:
        cache_dir = ROOT / "outputs/_appearance_cache"
    sheet_dir = cache_dir / "kit_sheets"

    # Snapshot SHA256 of ALL motion & trajectory files BEFORE touching anything
    immutable_files = ("smplx_anim.bin", "motion.json", "data.json")
    sha_before = {name: _sha256_file(web_dir / name) for name in immutable_files}

    dat = json.loads((web_dir / "data.json").read_text(encoding="utf-8"))
    app_path = web_dir / "players_appearance.json"
    app = json.loads(app_path.read_text(encoding="utf-8"))
    actors = app.get("actors", [])

    mot_roles: Dict[str, Dict[str, Any]] = {}
    mot_p = web_dir / "motion.json"
    if mot_p.is_file():
        mot = json.loads(mot_p.read_text(encoding="utf-8"))
        for ma in mot.get("meta", {}).get("actors", []):
            mot_roles[str(ma.get("id"))] = ma

    atlas, uvbm_bytes, pbrm_bytes = build_upgraded_canonical_meshes(cache_dir=cache_dir)
    face_lib = load_real_face_library(face_lib_dir)
    kit_colors = _sample_kit_png_colors(web_dir)
    resolved_theme = infer_match_theme(web_dir, dat, kit_colors) if theme == "auto" else theme

    plan_path = web_dir / "vlm_plan.json"
    if resolved_theme == "generic" and plan_path.is_file():
        # Keep measured colours, using the reviewed plan for the fabric pattern.
        patterns = json.loads(plan_path.read_text(encoding="utf-8")).get("kits", {})
        for role, colors in kit_colors.items():
            spec = patterns.get(role, {})
            style, rgb = spec.get("stripe_style"), spec.get("stripe_rgb")
            if style in ("vertical", "shoulders") and isinstance(rgb, list) and len(rgb) == 3:
                colors[style] = tuple(int(np.clip(c, 0, 255)) for c in rgb)

    sampled_colors = sample_broadcast_appearance(web_dir, dat, actors) if sample_broadcast else {}

    # Precompute 1024x1024 UV island valid mask & 10px gutter bleed-fill indices (protecting corneal iris SWATCH!)
    valid_1024 = cv2.resize(atlas["tex_valid"].astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_NEAREST) > 0
    valid_pad = valid_1024.copy()
    valid_pad[SWATCH[1] - 4 : SWATCH[1] + 5, SWATCH[0] - 4 : SWATCH[0] + 5] = True
    dist_g, inds_g = distance_transform_edt(~valid_pad, return_indices=True)
    gutter_fill = (~valid_pad) & (dist_g <= 10.0)

    (web_dir / "smplx_uv_mesh.bin").write_bytes(uvbm_bytes)
    (web_dir / "smplx_pbr_mesh.bin").write_bytes(pbrm_bytes)

    tex_files: List[str] = []
    actor_tex_map: List[int] = []
    role_counts: Dict[str, int] = {}
    n_sampled = 0

    for ai, act in enumerate(actors):
        aid = str(act.get("id", f"p{ai + 1}"))
        ma = mot_roles.get(aid, {})
        kit_role = str(act.get("kit", ma.get("team", "home"))).lower()
        role_str = str(ma.get("role", "")).lower()
        if kit_role not in ("gk", "gk_home", "gk_away", "referee"):
            if "gk" in role_str:
                kit_role = "gk"
            elif "ref" in role_str:
                kit_role = "referee"
        role_counts[kit_role] = role_counts.get(kit_role, 0) + 1

        sc = sampled_colors.get(aid, {})
        if sc:
            n_sampled += 1
            for k in ("skin", "hair", "boot"):
                if k in sc:
                    act[k] = sc[k]

        sk_f = np.asarray(act.get("skin", [0.80, 0.62, 0.48]), dtype=np.float32) * 255.0
        hr_f = np.asarray(act.get("hair", [0.18, 0.13, 0.10]), dtype=np.float32) * 255.0
        bt_f = np.asarray(act.get("boot", [0.16, 0.18, 0.22]), dtype=np.float32) * 255.0
        ba_f = np.asarray(act.get("bootAccent", [0.92, 0.94, 0.96]), dtype=np.float32) * 255.0

        sk_f = np.clip(sk_f, [74.0, 52.0, 38.0], [230.0, 190.0, 162.0])
        sk_lum = float(0.299 * sk_f[0] + 0.587 * sk_f[1] + 0.114 * sk_f[2])
        beard = float(act.get("beard", 0.0))

        ranked = sorted(face_lib, key=lambda x: abs(x["lum"] - sk_lum))
        pool = ranked[: min(5, len(ranked))]
        face_entry = pool[ai % len(pool)]

        sq_num = str(act.get("jerseyNumber") or act.get("number") or DEFAULT_SQUAD_NUMS[ai % len(DEFAULT_SQUAD_NUMS)])
        if kit_role in ("gk", "gk_home", "gk_away"):
            sq_num = "1"
            act["gloves"] = True
        elif kit_role == "referee":
            sq_num = ""

        boot_t = tuple(int(np.clip(c, 18, 245)) for c in bt_f)
        acc_t = tuple(int(np.clip(c, 20, 248)) for c in ba_f)

        kspec = build_kit_spec_for_role(
            resolved_theme, kit_role, sq_num, boot_t, acc_t, kit_colors, sheet_dir
        )
        uv_1024 = upgrade_kit_uv_1024(face_entry["rgb"], atlas, kit_spec=kspec, skin_rgb_ref=sk_f)
        uv_1024 = _harmonize_face_and_hair_1024(uv_1024, face_entry["rgb"], sk_f, hr_f, beard, ai + 1)
        uv_1024 = paint_pro_boots_1024(uv_1024, boot_t, acc_t)
        if kit_role in ("gk", "gk_home", "gk_away") or act.get("gloves"):
            uv_1024 = _paint_gk_gloves_1024(uv_1024)
        uv_1024[gutter_fill] = uv_1024[inds_g[0][gutter_fill], inds_g[1][gutter_fill]]

        fname = f"uv_{aid}.jpg"
        cv2.imwrite(str(web_dir / fname), cv2.cvtColor(uv_1024, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        tex_files.append(fname)
        actor_tex_map.append(len(tex_files) - 1)

    app["appearanceVersion"] = "dkw-realism-v1"
    app["theme"] = resolved_theme
    app["uvTexturesManifest"] = "player_uv_textures.json"
    app_path.write_text(json.dumps(app, indent=2, ensure_ascii=False), encoding="utf-8")

    meta_uv = {
        "textures": tex_files,
        "actor_tex": actor_tex_map,
        "version": "dkw-realism-v1",
        "theme": resolved_theme,
    }
    (web_dir / "player_uv_textures.json").write_text(json.dumps(meta_uv, indent=2), encoding="utf-8")

    if sync_web_template:
        for tpl_name in ("webgl-renderer.js", "index.html", "app.js"):
            src = DEFAULT_TEMPLATE_DIR / tpl_name
            if src.is_file():
                shutil.copy2(src, web_dir / tpl_name)

    sha_after = {name: _sha256_file(web_dir / name) for name in immutable_files}
    for name in immutable_files:
        if sha_before[name] != sha_after[name]:
            raise RuntimeError(f"INVARIANT VIOLATION: {name} changed during appearance upgrade!")

    summary = {
        "web_dir": str(web_dir),
        "theme": resolved_theme,
        "actors": len(tex_files),
        "broadcast_sampled_actors": n_sampled,
        "roles": role_counts,
        "elapsed_sec": round(time.time() - t0, 2),
        "immutable_sha256": sha_after,
    }
    print(
        f"[Player Appearance] {web_dir.parent.name}: theme={resolved_theme} actors={len(tex_files)} "
        f"(broadcast_sampled={n_sampled}) roles={role_counts} in {summary['elapsed_sec']}s "
        f"| smplx_anim.bin SHA256 unchanged={sha_after['smplx_anim.bin'][:12]}...",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Upgrade mannequin player appearance on a dkw web bundle (zero motion edits).")
    ap.add_argument("--web-dir", required=True, help="Path to dkw web/ directory")
    ap.add_argument("--theme", choices=["auto", "wc2022", "ucl25", "generic"], default="auto")
    ap.add_argument("--cache-dir", default="", help="Optional cache directory for canonical meshes and kit sheets")
    ap.add_argument("--face-lib-dir", default=str(DEFAULT_FACE_LIB))
    ap.add_argument("--no-broadcast-sample", action="store_true", help="Skip sampling skin/hair/boot from web/frames/")
    ap.add_argument("--no-web-sync", action="store_true", help="Do not copy upgraded webgl-renderer.js/index.html into web_dir")
    args = ap.parse_args()

    upgrade_web_bundle_appearance(
        web_dir=Path(args.web_dir),
        theme=args.theme,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        face_lib_dir=Path(args.face_lib_dir),
        sample_broadcast=not args.no_broadcast_sample,
        sync_web_template=not args.no_web_sync,
    )


if __name__ == "__main__":
    main()
