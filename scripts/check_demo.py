"""Check the six-scene Soccer4D media pack. Requires OpenCV, no GPU or model weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import cv2

SCENES = [
    ("clip2_arg_goal", 158, True),
    ("wc22_mbappe_volley", 167, True),
    ("wc22_martinez_save", 192, True),
    ("clip3_ucl_s0043", 200, True),
    ("ucl_s0077_attack", 200, True),
    ("ucl_s0074_counter", 180, True),
]
STYLES = ["style3_webgl", "style5_blender_v1", "style6_blender_raytrace"]


def check(condition: bool, path: Path, problem: str) -> None:
    if not condition:
        raise ValueError(f"{path}: {problem}")


def check_image(path: Path) -> None:
    check(cv2.imread(str(path)) is not None, path, "image did not decode")


def check_scene(path: Path, frames: int) -> list[int]:
    data = json.loads((path / "data.json").read_bytes())
    ids = [f["frameId"] for f in data["frames"]]
    check(len(ids) == frames, path, "incorrect scene length")
    check(ids == list(range(ids[0], ids[0] + frames)), path, "missing or duplicate frames")
    if path.parent.name == "wc22_mbappe_volley" and path.name == "reviewed":
        for row in data["frames"][124:]:
            keepers = [p for p in row["players"] if p["id"] == "p19"]
            check(len(keepers) == 1 and keepers[0].get("poseSource") == "estimated",
                  path, f"missing or unmarked keeper at frame {row['frameId']}")
    with (path / "smplx_anim.bin").open("rb") as f:
        count, total = struct.unpack("<II", f.read(8))
        check(count == frames, path, "animation length differs from timeline")
        offsets = struct.unpack(f"<{count + 1}I", f.read(4 * (count + 1)))
        check(offsets[0] == 0 and offsets[-1] == total and sorted(offsets) == list(offsets),
              path, "invalid actor offsets")
        indices = f.read(total)
        actors = set(indices)
        for i, row in enumerate(data["frames"]):
            sample = indices[offsets[i]:offsets[i + 1]]
            check(len(set(sample)) == len(row["players"]) == len(sample), path,
                  f"actor count mismatch at frame {row['frameId']}")
        expected = 8 + (count + 1) * 4 + ((total + 3) // 4) * 4 + total * 22 * 12 * 4
        check(f.seek(0, 2) == expected, path, "unexpected animation byte count")
    with (path / "smplx_uv_mesh.bin").open("rb") as f:
        magic, vertices, faces = struct.unpack("<4sII", f.read(12))
        check(magic == b"UVBM" and f.seek(0, 2) >= 16 + vertices * 44 + faces * 6,
              path, "invalid UV mesh")
    uv = json.loads((path / "player_uv_textures.json").read_bytes())
    for actor in actors:
        check(0 <= uv["actor_tex"][actor] < len(uv["textures"]), path, "missing player kit")
    for file in ["pitch_rgb.jpg", *uv["textures"]]:
        check_image(path / file)
    return ids


def check_video(path: Path, frames: int, decode_all: bool) -> None:
    video = cv2.VideoCapture(str(path))
    try:
        check(video.isOpened(), path, "could not open video")
        check(abs(video.get(cv2.CAP_PROP_FPS) - 25) < .001, path, "expected 25 Hz")
        check(round(video.get(cv2.CAP_PROP_FRAME_COUNT)) == frames, path, "video length mismatch")
        if decode_all:
            count = 0
            while video.grab():
                count += 1
            check(count == frames, path, f"decoded {count} of {frames} frames")
        else:
            video.set(cv2.CAP_PROP_POS_FRAMES, frames - 1)
            check(video.read()[0], path, "last frame did not decode")
    finally:
        video.release()


def check_review(root: Path, key: str, pins: dict[str, str]) -> None:
    audit = root / "audit" / key

    def read(name):
        return json.loads((audit / name).read_bytes())

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    checks = {name: value for value, name in
              (line.split() for line in (audit / "prediction_lock.sha256").read_text().splitlines())}
    run = read("review_run.json")
    cfg = read("review_requests/config.json")
    check(run["mode"] == "chat" and not cfg["mock"] and cfg["steps"] == 260
          and cfg["rounds"] == len(run["rounds"]) == 2, audit, "incomplete review")
    manifest = read("review_bundle/manifest.json")
    check(digest(audit / "review_bundle/manifest.json") == run["bundle_sha256"]
          and digest(audit / "review_run.json") == checks["review_run.json"], audit, "invalid review lock")
    for i, step in enumerate(run["rounds"], 1):
        sub = f"review_requests/round_{i:02d}"
        check(step["round"] == i and step["changed"] and step == read(sub + "/done.json")
              and step["windows"] == step["responses"] == (cfg["last_frame"]-cfg["first_frame"]+60)//60,
              audit, "review windows or refit missing")
        for j in range(1, step["windows"] + 1):
            name = f"{sub}/window_{j:04d}/reply.json"
            check(digest(audit / name) == manifest["review_sha256"][name], audit, "reply digest mismatch")
    for name in ("qa/qa_verify.jpg", "qa/qa_pose_mesh.jpg"):
        check_image(audit / name)
        check(digest(audit / name) == manifest["review_sha256"][name], audit, "QA digest mismatch")
    for name, expected in pins.items():
        path = root / key / name
        check(digest(path) == expected, path, "unexpected asset revision")
    live, film = read("browser.json"), read("render.json")
    check(checks["web/smplx_anim.bin"] == pins["reviewed/smplx_anim.bin"]
          == live["buffer_sha256"] == film["animation_sha256"]
          == manifest["reference_sha256"]["web/smplx_anim.bin"], audit, "motion SHA256 mismatch")
    check(checks["web/data.json"] == pins["reviewed/data.json"] == film["data_sha256"]
          and film["video_sha256"] == pins["videos/reviewed.mp4"] == live["video_sha256"],
          audit, "film or scene metadata differs from reviewed version")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "demo/assets/clips")
    parser.add_argument("--decode-all", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for file in ["ucl_led.png", "lusail_led.png", "stands.png"]:
        check_image(args.root / "stadium" / file)
    for style in STYLES:
        check_image(args.root / "thumbs" / (style + ".jpg"))
    pins = json.loads((args.root / "audit/index.json").read_bytes())
    for scene, frames, revised in SCENES:
        check_review(args.root, scene, pins[scene])
        check_image(args.root / "thumbs" / (scene + ".jpg"))
        path = args.root / scene
        ids = check_scene(path / "web3d", frames)
        videos = ["source", *STYLES]
        if revised:
            check(check_scene(path / "reviewed", frames) == ids, path, "revision uses a different timeline")
            videos.append("reviewed")
        for video in videos:
            check_video(path / "videos" / (video + ".mp4"), frames, args.decode_all)
        print(f"{scene}: {frames} frames, {len(videos)} videos OK")


if __name__ == "__main__":
    main()
