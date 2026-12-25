#!/usr/bin/env python3
"""Render real WebGL2 PBR / UVTex 1080p MP4 video from any dkw `web/` bundle using review_images + ffmpeg."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soccer_recon.reconstruction.review_images import capture_frames


def render_webgl_video(
    web_dir: Path,
    out_mp4: Path,
    side_by_side_mp4: Path | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
    step: int = 1,
    fps_override: float | None = None,
    keep_frames_dir: Path | None = None,
    left_label: str = "Original Broadcast",
    right_label: str = "WebGL2 3D Real-Avatar",
) -> None:
    t0 = time.time()
    web_dir = web_dir.resolve()
    out_mp4 = out_mp4.resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    dat = json.loads((web_dir / "data.json").read_text(encoding="utf-8"))
    frames = dat["frames"]
    hi = len(frames) if end_idx is None else min(len(frames), end_idx)
    sel = frames[start_idx:hi:step]
    ids = [int(fr["frameId"]) for fr in sel]
    fps = fps_override or (float(dat.get("meta", {}).get("fps", 25.0)) / float(step))

    tmp_ctx = None
    if keep_frames_dir is not None:
        frames_dir = keep_frames_dir.resolve()
        frames_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="webgl_capture_")
        frames_dir = Path(tmp_ctx.name)

    try:
        capture_frames(web_dir, frames_dir, ids)

        seq_dir = frames_dir / "_seq_render"
        seq_dir.mkdir(exist_ok=True)
        for p in seq_dir.glob("*.jpg"):
            p.unlink()
        for idx, fid in enumerate(ids):
            src = frames_dir / f"{fid}.jpg"
            if not src.is_file():
                raise FileNotFoundError(f"Missing captured WebGL frame {src}")
            (seq_dir / f"f_{idx:06d}.jpg").symlink_to(src)

        cmd = [
            "ffmpeg", "-y", "-framerate", f"{fps:.4f}",
            "-i", str(seq_dir / "f_%06d.jpg"),
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        if side_by_side_mp4 is not None:
            side_by_side_mp4 = side_by_side_mp4.resolve()
            side_by_side_mp4.parent.mkdir(parents=True, exist_ok=True)
            src_seq = frames_dir / "_seq_src"
            src_seq.mkdir(exist_ok=True)
            for p in src_seq.glob("*.jpg"):
                p.unlink()
            for idx, fr in enumerate(sel):
                sp = web_dir / fr["image"]
                (src_seq / f"f_{idx:06d}.jpg").symlink_to(sp)
            filt = (
                f"[0:v]scale=960:540,drawbox=x=0:y=0:w=960:h=34:color=black@0.55:t=fill,"
                f"drawtext=text='{left_label}':x=16:y=8:fontsize=20:fontcolor=white[l];"
                f"[1:v]scale=960:540,drawbox=x=0:y=0:w=960:h=34:color=black@0.55:t=fill,"
                f"drawtext=text='{right_label}':x=16:y=8:fontsize=20:fontcolor=0x90f0a0[r];"
                f"[l][r]hstack=inputs=2"
            )
            cmd_sbs = [
                "ffmpeg", "-y",
                "-framerate", f"{fps:.4f}", "-i", str(src_seq / "f_%06d.jpg"),
                "-framerate", f"{fps:.4f}", "-i", str(seq_dir / "f_%06d.jpg"),
                "-filter_complex", filt,
                "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(side_by_side_mp4),
            ]
            subprocess.run(cmd_sbs, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        print(f"[WebGL Video] Captured {len(ids)} frames @ {fps:.1f}fps -> {out_mp4.name} in {time.time()-t0:.1f}s", flush=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture real WebGL2 MP4 video from a dkw web/ bundle.")
    ap.add_argument("--web-dir", required=True)
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--side-by-side-mp4", default="")
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=0, help="0 means all frames")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--fps", type=float, default=0.0)
    ap.add_argument("--keep-frames-dir", default="")
    ap.add_argument("--left-label", default="Original Broadcast")
    ap.add_argument("--right-label", default="WebGL2 3D Real-Avatar")
    args = ap.parse_args()

    render_webgl_video(
        web_dir=Path(args.web_dir),
        out_mp4=Path(args.out_mp4),
        side_by_side_mp4=Path(args.side_by_side_mp4) if args.side_by_side_mp4 else None,
        start_idx=args.start_idx,
        end_idx=args.end_idx if args.end_idx > 0 else None,
        step=args.step,
        fps_override=args.fps if args.fps > 0 else None,
        keep_frames_dir=Path(args.keep_frames_dir) if args.keep_frames_dir else None,
        left_label=args.left_label,
        right_label=args.right_label,
    )


if __name__ == "__main__":
    main()
