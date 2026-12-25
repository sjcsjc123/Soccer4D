<div align="center">

# Soccer4D: Monocular 4D Match Reconstruction via VLM-Guided Physics

[![Licenses](https://img.shields.io/badge/Licenses-See%20notices-blue.svg)](third_party/README.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Interactive Demo](https://img.shields.io/badge/Demo-Interactive_3D_Portal-7c3aed.svg)](demo/index.html)
[![Assets](https://img.shields.io/badge/Assets-5_Categorized_Packs-059669.svg)](docs/ASSETS.md)

<p>
  <a href="#-interactive-demo">Interactive 3D Demo</a> •
  <a href="#-repository-structure">Directory Structure</a> •
  <a href="#-download-categorized-asset-packs">Asset Packs</a> •
  <a href="#-quickstart">Quickstart</a> •
  <a href="#-rendering-styles">Rendering Styles</a> •
  <a href="#-testing">Testing</a>
</p>

The interactive demo includes four illustrated pipeline steps after installing asset pack 05.

</div>

---

## Overview

**Soccer 3D Reconstruction** recovers full 3D stadium geometry, broadcast camera intrinsics/extrinsics, 3D ball trajectories, and SMPL-X player meshes from a **single monocular broadcast soccer video**, then upgrades player visuals with real-human UV textures and supports synchronized multi-style rendering:

1. **Unified Monocular Perception (`soccer_recon/perception/`)**: Single-pass 2D detection (players, goalkeepers, referees, ball), box-guided 3D SMPL-X mesh estimation, and causal monocular ball-height prediction.
2. **Pitch-Line Camera Calibration (`soccer_recon/calibration/`)**: PnLCalib keypoint/line calibration with 17-item geometric QC, radial distortion line refinement, and automatic pitch-texture extraction.
3. **Physics-Guided 3D Reconstruction & Visual Review (`soccer_recon/reconstruction/`)**: Ball flight/bounce physics (`ball3d` Fit-g), ground contact optimization, optional 2D pose IK, and windowed visual review (`.agents/skills/soccer-3d-reconstruction/`).
4. **Photorealistic Player Appearance (`soccer_recon/appearance/`)**: Drop-in 1024 px UV kit & portrait texture upgrade, relaxed articulated hands, corneal iris shader, and 1:1 FIFA standard 32-panel ball — **strictly preserving reconstructed player motion and ball trajectories**.
5. **Multi-Style Rendering & Live 3D Web Portal (`soccer_recon/rendering/`, `demo/`)**:
   - **WebGL2 Real-Time**: Real-time interactive browser rendering with 360° free-orbit drag, zoom, and pan.
   - **Blender Studio**: Clean stadium-lit 4K mowed turf with 11 cm FIFA markings and symmetric floodlights.
   - **Blender Raytracing (Cinema v2.2)**: Cycles path-traced grass relief, soft shadows, LED perimeter boards, and multi-tier stadium stands.

---

## Interactive Demo

Install the six-scene [demo asset pack](docs/ASSETS.md) and start the player from the repository root.

```bash
python scripts/setup_assets.py --packages-dir /path/to/release_packages --only 05_
python demo/serve.py 8765 --local
```

Open [Soccer4D on localhost](http://127.0.0.1:8765/). The bilingual gallery takes inspiration from [Depth Anything 3](https://depth-anything-3.github.io/). Selecting a thumbnail changes the current scene in place. The browser loads one match at a time.

- Drag the 3D scene to orbit, scroll to zoom and right-drag to pan. Select the broadcast camera for alignment or the overhead view for positioning.
- The left panel wipes between the broadcast and the same-camera render every 4.8 seconds. Drag the divider to inspect a particular region or switch auto wipe back on to resume. The right-hand 3D scene stays interactive on the same timeline. Narrow screens stack the two panels.
- Use the key moment button to pause at a selected touch or pass, then step one frame at a time.
- Choose **Original ↔ Revised** in any of the six scenes to wipe between WebGL versions while inspecting the revised mesh on the right. The [six-scene report](demo/acceptance.html) links to the visual checks and fitting records in pack 05. Blender videos show the original motion. The interactive WebGL camera uses a separate stadium shader.
- Direct links accept a one-based scene number and a zero-based frame offset. Try [the volley at frame 114](http://127.0.0.1:8765/?scene=2&frame=114&camera=orig) or [the save at frame 137](http://127.0.0.1:8765/?scene=3&view=revision&frame=137).
- For a local package check, run `python scripts/check_demo.py --decode-all` with OpenCV installed. With the site running and Node.js and Playwright available, run `node scripts/check_demo_browser.cjs http://127.0.0.1:8765/index.html` to verify the active WebGL animation buffers. For scene 4 the displayed source frame starts at F150 while playback starts at 0 s.

---

## Repository Structure

```text
.
├── soccer_recon/                # Core Python package organized by functional stage
│   ├── perception/              # Unified YOLO + 3D SMPL-X mesh head + ball-height head
│   ├── calibration/             # PnLCalib wrapper, pitch-line refiner, pitch texture extractor
│   ├── reconstruction/          # Ball physics, player pose engine, visual review & export bundle
│   ├── appearance/              # Real-human UV atlas, portrait/iris shader, kit generator, hands
│   └── rendering/               # WebGL2 video renderer, Blender v1, Blender Cinema v2.2 raytracing
├── scripts/                     # Clean CLI entrypoints & asset verification/unpacker
│   ├── setup_assets.py          # Verify SHA256 checksums and unpack categorized release packages
│   ├── preprocess.py            # Stage 0: monocular detection + PnLCalib + pitch refinement
│   ├── reconstruct.py           # Stage 1: 3D ball trajectory & player pose reconstruction
│   ├── visual_review.py         # Windowed source / mesh review and frozen-fit replay
│   ├── api_reconstruct.py       # End-to-end VLM-assisted API reconstruction pipeline
│   ├── upgrade_appearance.py    # Photorealistic player UV/face/kit upgrade (motion-preserving)
│   ├── render_webgl.py          # Render WebGL2 real-time MP4 videos
│   ├── render_blender.py        # Multi-GPU Blender Studio / Raytracing launcher
│   ├── review_frames.py         # Optional diagnostic outside the standard Chat workflow
│   └── verify_perception.py     # Optional GPU smoke verification for perception modules
├── configs/
│   ├── detector/                # YOLO11x P2/P3 detector architecture configs
│   └── vlm_api_config.example.yaml
├── web_template/                # Standalone per-clip WebGL2 3D viewer template
├── demo/                        # Depth-Anything-3-style interactive showcase portal + Range HTTP server
├── .agents/skills/              # Workspace Skill and visual review instructions
├── docs/                        # Pipeline guide, visual review docs, assets & Blender guides
├── tests/                       # Pytest regression tests
└── third_party/                 # PnLCalib inference subset, attribution and licenses
```

---

## Download Categorized Asset Packs

For training data and extra annotation inputs see [Dataset preparation](docs/DATASETS.md). For new video reconstruction use packs 01, 02 and 03. Extract the packs in the source checkout before following the quickstart. Pack 04 supplies Blender stadium assets. Pack 05 is a separate six-scene reference demo. Its historical playback checks do not establish pose accuracy.


To keep the Git repository lightweight and CodeHub/GitHub friendly, all large model weights, SMPL-X binaries, appearance libraries, and demo videos are packaged separately by category. See [`docs/ASSETS.md`](docs/ASSETS.md) for full SHA256 checksums, contents and verification instructions. Public download URLs are pending. Use the matching RC3 archives from your project maintainer.

| # | Package Archive | Size | Extracts To | Required For |
|---|---|---:|---|---|
| 01 | `01_weights_perception_calib.tar.gz` | 842.8 MiB | `weights/` | Monocular video preprocessing (`soccer_yolo_unified.pt`, PnLCalib `SV_kp`/`SV_lines`, `yolo11l-pose.pt`) |
| 02 | `02_weights_smplx_body.tar.gz` | 103.7 MiB | `assets/smplx/` | 3D SMPL-X rigging & mean params *(requires [SMPL-X license](https://smpl-x.is.tue.mpg.de/))* |
| 03 | `03_assets_player_appearance.tar.gz` | 13.6 MiB | `assets/appearance/` | Photorealistic UV meshes, 25-face library & reference kits |
| 04 | `04_assets_blender_stadium.tar.gz` | 1.1 MiB | `assets/stadium/` | Lusail / UCL LED boards & crowd stand textures for Blender |
| 05 | `05_demo_clips_bundle.tar.gz` | 239.0 MiB | `demo/assets/` | Six broadcasts, original renders and meshes, six reviewed WebGL replays and their audit records |

### Verify & Unpack Automatically

Place any subset (or all 5) of the downloaded `.tar.gz` archives alongside `SHA256SUMS.txt` in a folder and run:

```bash
# Unpack all downloaded packages with SHA256 verification
python scripts/setup_assets.py --packages-dir /path/to/release_packages

# Example: unpack ONLY the interactive web demo bundle (239.01 MiB)
python scripts/setup_assets.py --packages-dir /path/to/release_packages --only 05_
```

---

## Quickstart

### 1. Environment Setup

```bash
conda create -n soccer python=3.10 -y
conda activate soccer
python -m pip install -e ".[review]"
python -m playwright install chromium
```

The review extra provides Python Playwright. Install Chromium once as shown above. For the test suite use `python -m pip install -e ".[dev]"`. Video encoding also uses FFmpeg. Blender is only needed for the two offline Blender styles. The tested Linux environment used Python 3.10, PyTorch 2.4.0, torchvision 0.19.0, Ultralytics 8.4.229 and NumPy 2.2.6. Match the PyTorch build to your hardware.

### 2. Reconstruct with a Chat agent

Run the source checkout from its root. The export templates, detector configs and calibration sources are repository files. Keep the paper site in `demo/` separate from the runtime viewer in `web_template/`.

Use the [workspace Skill](.agents/skills/soccer-3d-reconstruction/SKILL.md) and its [visual review guide](.agents/skills/soccer-3d-reconstruction/visual-review.md). In a new chat, replace the four placeholders below.

> 请按照 `soccer-3d-reconstruction` Skill 重建 `<视频或帧目录>` 第 `<起始帧>` 到 `<结束帧>` 帧（`<fps>` fps）的 3D 足球场景。逐窗对比原画、预测骨架与原机位渲染，完成两轮视觉复核，保存复现包并启动本地网页预览。

For a single planning window, the agent creates `vlm_plan.json` after inspecting the Stage 0 visual pack. Longer inputs require per-window plans and the merge step described in the Skill.

```bash
W=outputs/my_clip
V=outputs/my_clip_reviewed
python scripts/preprocess.py --video /path/to/clip.mp4 --fps 25 --work-dir "$W"
# Inspect the Stage 0 sheets and write the plan before continuing.
python scripts/reconstruct.py --work-dir "$W" --fps 25 --plan "$W/vlm_plan.json" --fitg-check
python scripts/reconstruct.py --work-dir "$W" --fps 25 --plan "$W/vlm_plan.json"
python scripts/visual_review.py --review-base "$W" --work-dir "$V" --review-window 60 --review-rounds 2 --review-steps 260
```

Review up to 60 source frames per window. The agent reads both prompt files and the four image sheets listed in `review_requests/pending.json`. The ball sheet includes a crop from every source frame. The original-camera WebGL comparison starts with up to eight selected frames per window, prioritizing contacts and nearby frames. Short player tracks can add more frames. Request `detail_frames` for ambiguous motion, contacts or occlusions.

Save the visual findings in each window's `reply.json` and repeat the same command to apply them. Review the updated renders in the second round. If no change is made the runner can stop early. Report the actual rounds in `review_run.json` and inspect the final QA images. Keep the initial replay and the reviewed replay separate.

For alternative entry points see [the guide](docs/GUIDE.md) and [review and reproduction](docs/VISUAL_REVIEW.md).

### 3. Upgrade Player Appearance (Zero Motion Change)

The Skill ends with the reviewed replay. To apply the optional high-resolution kits and faces, copy that replay to a fresh folder. Keep the original review and its checksums intact. Check the upgraded version against the source before sharing it.

```bash
python -c "import shutil; shutil.copytree('outputs/my_clip_reviewed/web', 'outputs/my_clip_presentation/web')"
python scripts/upgrade_appearance.py \
  --web-dir outputs/my_clip_presentation/web \
  --theme auto
```

### 4. Render Multi-Style Videos

```bash
# WebGL2 Real-Time Video
python scripts/render_webgl.py --web-dir outputs/my_clip_presentation/web --out-mp4 outputs/my_clip_presentation/webgl_realtime.mp4

# Blender Studio Render (requires Blender 4.2+)
python scripts/render_blender.py --renderer v1 --web-dir outputs/my_clip_presentation/web --out-dir outputs/my_clip_presentation/blender_v1

# Blender Raytracing (Cinema v2.2) (multi-GPU Cycles)
python scripts/render_blender.py --renderer raytrace --web-dir outputs/my_clip_presentation/web --out-dir outputs/my_clip_presentation/blender_rt
```

See [`docs/BLENDER_RENDERING.md`](docs/BLENDER_RENDERING.md) for GPU flags, lighting presets, and render speed tips.

---

## Rendering Styles

| Style | Engine | Highlights |
|---|---|---|
| **WebGL2 Real-Time** | Browser / Headless WebGL2 | Interactive 360° camera, 1024 px UV jerseys & real faces, corneal iris highlights, 1:1 FIFA ball |
| **Blender Studio** | Blender 4.2 Cycles (Fast) | 4K mowed turf stripes, 11 cm FIFA markings, symmetric stadium floodlights |
| **Blender Raytracing** | Blender 4.2 Cinema v2.2 | Physically based grass bump & contact shadows, Lusail/UCL LED perimeter boards, tiered crowd stands |

---

## Testing

```bash
python -m pytest -q tests/
```

Run the core tests without a GPU. Some integration checks require the asset packs or a working Chromium WebGL2 context. Check the skip report with `python -m pytest -q -rs tests/`.

---

## Acknowledgements & License

- Original project code uses the [MIT License](LICENSE). Read the [distribution boundaries](docs/DATASETS.md#distribution-boundaries) before sharing bundled components.
- Camera calibration builds upon [PnLCalib](third_party/PnLCalib/LICENSE); 3D ball trajectory optimization builds upon [ball3d](third_party/ball3d/LICENSE).
- SMPL-X body model files (`02_weights_smplx_body.tar.gz`) remain subject to the official [SMPL-X license](https://smpl-x.is.tue.mpg.de/).
