#!/usr/bin/env python3
"""Multi-GPU Blender 4.2 Scene-Only Renderer Launcher (v1 & Cinema v2.2 Raytracing).

Renders any upgraded dkw `web/` bundle with 100% untouched `smplx_anim.bin` & `data.json`
poses/ball trajectories across all available NVIDIA CUDA GPUs in parallel and encodes H.264 MP4.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BLENDER_CANDIDATES = (
    os.environ.get("BLENDER_BIN", ""),
    shutil.which("blender") or "",
)
DEFAULT_SHARED_TEX = ROOT / "assets/stadium"


def find_blender() -> str:
    for cand in DEFAULT_BLENDER_CANDIDATES:
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError("Blender 4.2 executable not found. Set BLENDER_BIN or install Blender 4.2.")


def detect_gpus(gpus_arg: str) -> List[int]:
    if gpus_arg:
        return [int(x.strip()) for x in gpus_arg.split(",") if x.strip()]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        ids = [int(line.strip()) for line in out.splitlines() if line.strip()]
        if ids:
            return ids
    except Exception:
        pass
    return [0]


def seed_tex_cache(tex_cache: Path) -> None:
    tex_cache.mkdir(parents=True, exist_ok=True)
    stadium_assets = ROOT / "assets/stadium"
    if stadium_assets.is_dir():
        for sf in stadium_assets.iterdir():
            dst_sf = tex_cache / sf.name
            if sf.is_file() and not dst_sf.exists():
                shutil.copy2(sf, dst_sf)
    if DEFAULT_SHARED_TEX.is_dir():
        for fname in ("lusail_led_v21.png", "ucl_led_v21.png", "wc2022_crowd_stands.png"):
            src = DEFAULT_SHARED_TEX / fname
            dst = tex_cache / fname
            if src.is_file() and not dst.is_file():
                shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-GPU Blender v1 / Cinema v2.2 Raytracing launcher for dkw bundles.")
    ap.add_argument("--web-dir", required=True, help="Path to upgraded dkw web/ directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for frames, logs, and MP4")
    ap.add_argument("--renderer", choices=["v1", "raytrace"], required=True, help="v1 or raytrace (Cinema v2.2 Cycles)")
    ap.add_argument("--camera-mode", choices=["broadcast", "orbit"], default="broadcast")
    ap.add_argument("--theme", choices=["auto", "wc2022", "ucl25"], default="auto")
    ap.add_argument("--anim-bin", default="", help="Override animation bin (default: web_dir/smplx_anim.bin)")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--end-frame", type=int, default=0, help="0 means all frames")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--gpus", default="", help="Comma-separated GPU IDs (default: auto-detect all)")
    ap.add_argument("--out-mp4", default="", help="Optional output MP4 path (default: out_dir/blender_<renderer>.mp4)")
    ap.add_argument("--no-motion-blur", action="store_true", help="Disable motion blur in raytrace mode")
    args = ap.parse_args()

    t0 = time.time()
    blender_bin = find_blender()
    web_dir = Path(args.web_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    frames_dir = out_dir / "frames"
    logs_dir = out_dir / "logs"
    tex_cache = out_dir / "tex_cache"
    frames_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    seed_tex_cache(tex_cache)

    dat = json.loads((web_dir / "data.json").read_text(encoding="utf-8"))
    total_n = len(dat["frames"])
    fps = float(dat.get("meta", {}).get("fps", 25.0))
    f0 = max(0, args.start_frame)
    f1 = total_n if args.end_frame <= 0 else min(total_n, args.end_frame)
    n_render = max(0, f1 - f0)
    if n_render == 0:
        raise ValueError(f"Empty frame range [{f0}, {f1}) for total_n={total_n}")

    script_path = ROOT / ("soccer_recon/rendering/blender_v1.py" if args.renderer == "v1" else "soccer_recon/rendering/blender_raytrace.py")
    if not script_path.is_file():
        raise FileNotFoundError(script_path)

    gpus = detect_gpus(args.gpus)
    n_workers = min(len(gpus), n_render)
    chunk = int(math.ceil(n_render / n_workers))

    # Clean stale PNGs in target range
    for fi in range(f0, f1):
        p = frames_dir / f"frame_{fi:04d}.png"
        if p.exists():
            p.unlink()

    print(
        f"[Blender {args.renderer}] Launching {n_workers} GPU workers ({gpus[:n_workers]}) "
        f"for frames [{f0}, {f1}) ({args.width}x{args.height}, samples={args.samples}, cam={args.camera_mode}, theme={args.theme})...",
        flush=True,
    )

    # Pre-warm procedural pitch texture once on GPU 0 if missing? Each script handles atomic tmp replace cleanly!
    procs = []
    for wi in range(n_workers):
        sf = f0 + wi * chunk
        ef = min(f1, sf + chunk)
        if sf >= ef:
            continue
        gpu_id = gpus[wi]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [
            blender_bin, "--background", "--python", str(script_path), "--",
            "--web-dir", str(web_dir),
            "--out-dir", str(out_dir),
            "--tex-cache-dir", str(tex_cache),
            "--mode", "video",
            "--camera-mode", args.camera_mode,
            "--theme", args.theme,
            "--start-frame", str(sf),
            "--end-frame", str(ef),
            "--samples", str(args.samples),
            "--width", str(args.width),
            "--height", str(args.height),
        ]
        if args.anim_bin:
            cmd.extend(["--anim-bin", str(Path(args.anim_bin).resolve())])
        if args.no_motion_blur and args.renderer == "raytrace":
            cmd.append("--no-motion-blur")

        log_f = (logs_dir / f"gpu_{gpu_id}.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((gpu_id, sf, ef, proc, log_f))

    failed = []
    for gpu_id, sf, ef, proc, log_f in procs:
        rc = proc.wait()
        log_f.close()
        if rc != 0:
            failed.append((gpu_id, rc))

    missing = [fi for fi in range(f0, f1) if not (frames_dir / f"frame_{fi:04d}.png").is_file()]
    if failed or missing:
        for gpu_id, rc in failed:
            log_p = logs_dir / f"gpu_{gpu_id}.log"
            tail = "\n".join(log_p.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:])
            print(f"--- GPU {gpu_id} failed (rc={rc}) ---\n{tail}", file=sys.stderr)
        raise RuntimeError(f"Blender render incomplete: failed={failed}, missing={len(missing)}/{n_render}")

    out_mp4 = Path(args.out_mp4).resolve() if args.out_mp4 else (out_dir / f"blender_{args.renderer}_{args.camera_mode}.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd_ff = [
        "ffmpeg", "-y",
        "-framerate", f"{fps:.4f}",
        "-start_number", str(f0),
        "-i", str(frames_dir / "frame_%04d.png"),
        "-frames:v", str(n_render),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd_ff, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"[Blender {args.renderer}] Done {n_render} frames -> {out_mp4} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
