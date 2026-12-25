# Multi-Style Rendering Guide (WebGL2, Blender v1 & Cinema v2.2 Raytracing)

All three rendering styles consume the exact same `web/` reconstruction bundle (`data.json`, `smplx_uv_mesh.bin`, `smplx_anim.bin`, `players_appearance.json`, `player_uv_textures.json`, `uv_*.jpg`) without altering player motion or 3D ball trajectories.

## Prerequisites

- **WebGL2 Real-Time**: Modern Chromium/Chrome or Node.js Playwright/headless capture (`scripts/render_webgl.py`).
- **Blender Studio & Blender Raytracing (Cinema v2.2)**: Blender **4.2+** with CUDA/OptiX GPU support (CPU fallback supported but slower).
- Unpacked stadium textures from `04_assets_blender_stadium.tar.gz` into `assets/stadium/`.

## CLI Usage

```bash
# Blender Studio (clean stadium lighting, 4K turf, 11 cm FIFA markings)
python scripts/render_blender.py \
  --renderer v1 \
  --web-dir outputs/my_clip/web \
  --out-dir outputs/my_clip/blender_v1 \
  --out-mp4 outputs/my_clip/blender_studio.mp4 \
  --theme auto \
  --gpus 0,1,2,3

# Blender Raytracing (Cinema v2.2) (Cycles PBR turf relief, LED boards, tiered stands)
python scripts/render_blender.py \
  --renderer raytrace \
  --web-dir outputs/my_clip/web \
  --out-dir outputs/my_clip/blender_rt \
  --out-mp4 outputs/my_clip/blender_raytrace.mp4 \
  --theme auto \
  --gpus 0,1,2,3
```

## Themes & Lighting Notes

- `--theme auto` inspects clip metadata and automatically selects `wc2022` (Lusail FIFA World Cup LEDs) or `ucl25` (UEFA Champions League LEDs).
- Both renderers use symmetric 10-bank full-pitch floodlights to guarantee uniform left/right illumination across wide broadcast pans.
- All ball meshes use exact FIFA Size 5 geometry (`r = 0.115 m`, 32-panel truncated icosahedron), matching the broadcast source and WebGL2 viewer 1:1.
