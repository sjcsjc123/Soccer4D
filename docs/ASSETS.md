# Categorized Large Assets & Model Weights

To keep Git history fast and under repository size limits on CodeHub / GitHub, all binary model checkpoints, SMPL-X assets, high-resolution textures, and pre-rendered demo videos are excluded from Git and distributed as **5 modular `.tar.gz` archives**.

## Release Package Manifest (v1.0.0-rc.3)

Total combined size: **1,200.15 MiB** (1.17 GiB).

| Package | Size | Files | Extracts To | SHA256 |
|---|---:|---:|---|---|
| `01_weights_perception_calib.tar.gz` | 842.75 MiB | 4 | `weights/` | `627270f5e8acbc8f9190c43fe915d99d9a89e041379fae4e4ccd77490f142ce8` |
| `02_weights_smplx_body.tar.gz` | 103.70 MiB | 2 | `assets/smplx/` & `assets/smpl_mean_params.npz` | `00dcba88bf5a8bbc0fca7f445a45113fcbf41ef4fb3a79d319a079b6ec1fd394` |
| `03_assets_player_appearance.tar.gz` | 13.57 MiB | 34 | `assets/appearance/` | `ee17f1d4510d341439faf403da010a7bcb25d8aa2ae601710285e7f150201ad0` |
| `04_assets_blender_stadium.tar.gz` | 1.13 MiB | 3 | `assets/stadium/` | `6eb2b24582459ec54a38896cdd88586031b5e01315e55bf7a5810e4782c930bf` |
| `05_demo_clips_bundle.tar.gz` | 239.01 MiB | 561 | `demo/assets/` | `6f8ef6392ce6180ac7a80264d326e1309b3654af27908989322d17471079ba51` |

### Package Contents

1. **`01_weights_perception_calib.tar.gz`**
   - `weights/soccer_yolo_unified.pt` — Unified detector + 3D SMPL-X mesh head + ball-height head
   - `weights/pnlcalib/SV_kp` & `weights/pnlcalib/SV_lines` — PnLCalib HRNetv2-W48 keypoint & line weights
   - `weights/yolo11l-pose.pt` — Optional 2D pose IK model
2. **`02_weights_smplx_body.tar.gz`**
   - `assets/smplx/SMPLX_NEUTRAL.npz` — Neutral SMPL-X body model *(users must comply with the official SMPL-X license)*
   - `assets/smpl_mean_params.npz` — Canonical mean pose parameters
3. **`03_assets_player_appearance.tar.gz`**
   - `assets/appearance/smplx_uv_mesh.bin`, `smplx_pbr_mesh.bin`, `smplx_pbr_mesh_orig.bin` — Canonical UV-mapped & relaxed-hand SMPL-X meshes
   - `assets/appearance/kit_template.png` — Base 1024 px kit UV layout
   - `assets/appearance/face_library/` (`p1.jpg`–`p25.jpg`) — 25 real-photo 1024 px UV facial textures
   - `assets/appearance/reference_kits/` — High-resolution reference kit sheets
4. **`04_assets_blender_stadium.tar.gz`**
   - `assets/stadium/lusail_led_v21.png` — 2022 World Cup Final LED perimeter board
   - `assets/stadium/ucl_led_v21.png` — UEFA Champions League LED perimeter board
   - `assets/stadium/wc2022_crowd_stands.png` — Multi-tier stadium crowd texture
5. **`05_demo_clips_bundle.tar.gz`**
   - Six match clips (`clip2_arg_goal`, `wc22_mbappe_volley`, `wc22_martinez_save`, `clip3_ucl_s0043`, `ucl_s0077_attack`, `ucl_s0074_counter`)
   - For each clip: `videos/{source.mp4, style3_webgl.mp4, style5_blender_v1.mp4, style6_blender_raytrace.mp4}` + `web3d/` interactive 3D WebGL2 assets
   - All six scenes also contain `reviewed/` and `videos/reviewed.mp4`. Use the six-scene archive matching the checksum above. RC3 also contains the four animated figures under `demo/assets/principles/`. Earlier packages have different hashes. In the distributed copy each review bundle path is relative to its audit folder. Only the matching review log digest in each lock changed. The original and published digests are recorded in `demo/assets/clips/audit/publication.json`. The audit directory includes the two review rounds, QA frames, browser checks, export metadata and motion digests.
   - `demo/assets/clips/stadium/{lusail_led.png, ucl_led.png, stands.png}` & `demo/assets/clips/thumbs/*.jpg`

## Verification & Extraction

```bash
# Verify SHA256 checksums only
python scripts/setup_assets.py --packages-dir /path/to/release_packages --verify-only

# Verify and extract all packages into the repository root
python scripts/setup_assets.py --packages-dir /path/to/release_packages

# Selectively extract only specific packages (e.g. Demo only, or Appearance + Blender)
python scripts/setup_assets.py --packages-dir /path/to/release_packages --only 05_
python scripts/setup_assets.py --packages-dir /path/to/release_packages --only 03_ 04_
```

## External Training Datasets (Not Bundled)

See [Dataset preparation](DATASETS.md) for the required layout, annotations and feature caches. The checked-in [release checksums](../configs/asset_checksums.txt) pin archive content even when local package names are reused.

Training the unified detector/mesh head (`soccer_recon/perception/train.py`) uses public research datasets that must be downloaded from their official sources under their respective licenses:

- **WorldPose**: Monocular football 3D human pose & camera calibration dataset
- **SoccerNet-v3**: Broadcast football detection and tracking
- **ISSIA-CNR Soccer**: Multi-camera 3D ball trajectory benchmark
