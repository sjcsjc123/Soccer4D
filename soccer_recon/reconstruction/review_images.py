"""Create the same source / WebGL review sheets for Chat and API reviewers.

The browser runs offline. Crops and proposals are for inspection, never additional
measurements. Pixel coordinates and actor IDs always refer to the initial solve.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _web(folder):
    return folder / "web" if (folder / "web").is_dir() else folder


def _playwright():
    env = os.environ.copy()
    node = env.get("SOCCER_PLAYWRIGHT_NODE")
    if not node and not env.get("SOCCER_PLAYWRIGHT_PACKAGE"):
        pw = importlib.util.find_spec("playwright")
        folders = []
        if pw and pw.origin:
            folders.insert(0, Path(pw.origin).parent / "driver")
        for folder in folders:
            if (folder / "node").is_file() and (folder / "package").is_dir():
                node = str(folder / "node")
                env["SOCCER_PLAYWRIGHT_PACKAGE"] = str(folder / "package")
                break
    node = node or shutil.which("node")
    if not node:
        raise RuntimeError(
            "Review requires Playwright + Chromium. Set SOCCER_PLAYWRIGHT_NODE and SOCCER_PLAYWRIGHT_PACKAGE."
        )
    return node, env


def capture_frames(replay: Path, output: Path, ids: Sequence[int]):
    """Capture full-resolution original-camera frames without opening a local port."""
    node, env = _playwright()
    output.mkdir(parents=True, exist_ok=True)
    command = [node, str(Path(__file__).with_name("review_capture.cjs"))]
    request = {"web": str(_web(replay).resolve()), "output": str(output.resolve()), "ids": list(ids)}
    process = subprocess.run(
        command,
        check=False,
        input=json.dumps(request),
        text=True,
        capture_output=True,
        env=env,
        timeout=90 + len(ids) * 10,
    )
    if process.returncode:
        raise RuntimeError(f"Local WebGL review failed: {process.stderr.strip()}")


def _windows(frames, size, frame_ids):
    if size <= 0:
        raise ValueError("frames_per_window must be positive")
    ids = list(frames)
    if frame_ids is not None:
        ids = sorted(set(frame_ids))
        if not ids or set(ids) - frames.keys():
            raise ValueError("Requested review frame IDs must be present in the source")
        size = min(size, 12)
    if not ids:
        raise ValueError("Cannot review an empty replay")
    return [ids[i : i + size] for i in range(0, len(ids), size)]


def _source_id(player):
    # A new sample filling an occlusion has no source ID at this frame.
    return player.get("sourceId", player["id"])


def _sample(ids, frames, kicks, fps):
    """Select comparison frames. All frames still receive source ball crops."""
    if len(ids) <= 8:
        return ids
    chosen = {ids[0], ids[-1]}
    hits = [i for i in ids if i in kicks]
    radius = max(1, round(0.06 * fps))
    for f in [*hits, *(j for i in hits for j in (i - radius, i + radius))]:
        if len(chosen) < 8 and f in ids:
            chosen.add(f)
    if len(chosen) < 8:
        chosen.add(max(ids, key=lambda i: frames[i].get("reprojectionError") or 0))
    while len(chosen) < 8:
        chosen.add(max(ids, key=lambda i: min(abs(i - s) for s in chosen)))
    # Include short tracks falling between comparison frames for the kit sheet.
    actors = {
        i: {_source_id(p) for p in frames[i]["players"] if p.get("box") and _source_id(p)} for i in ids
    }
    missing = set.union(*actors.values()) - set.union(*(actors[i] for i in chosen))
    while missing:
        extra = max(ids, key=lambda i: len(actors[i] & missing))
        chosen.add(extra)
        missing -= actors[extra]
    return sorted(chosen)


def _joints(actor, cam):
    names = list(actor.get("joints", {}))
    if not names:
        return {}
    xyz = np.array([actor["joints"][j] for j in names])
    q = (xyz - np.asarray(cam["C"])) @ np.asarray(cam["R"]).T
    xy = q[:, :2] / q[:, 2:].clip(0.25)
    k = np.asarray(cam["K"])
    uv = xy * (1 + cam.get("k1", 0.0) * (xy**2).sum(axis=1, keepdims=True)) * k.diagonal()[:2] + k[:2, 2]
    return {name: pt for name, pt, depth in zip(names, uv.round(1).tolist(), q[:, 2]) if depth > 0.25}


def _rect(size, center, width, aspect=1):
    sw, sh = size
    width = max(1, min(round(width), sw, int(sh * aspect)))
    height = max(1, min(sh, round(width / aspect)))
    x = int(np.clip(round(center[0] - width / 2), 0, sw - width))
    y = int(np.clip(round(center[1] - height / 2), 0, sh - height))
    return [x, y, width, height]


def _crop(image, rect, shape):
    x, y, w, h = rect
    return cv2.resize(
        image[y : y + h, x : x + w],
        shape,
        interpolation=cv2.INTER_AREA if w > shape[0] else cv2.INTER_CUBIC,
    )


def _tile_xy(uv, rect, shape):
    x, y, w, h = rect
    return round((uv[0] - x) * shape[0] / w), round((uv[1] - y) * shape[1] / h)


_BG = (32, 26, 15)
_LABEL = (224, 235, 234)
_LIME = (167, 235, 172)
_GOLD = (64, 224, 251)
_BLUE = (253, 168, 62)


def _pad(h, w):
    return np.full((h, w, 3), _BG, dtype=np.uint8)


def _text(img, text, xy=(5, 17), scale=0.45, color=_LABEL):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _grid(path, title, tiles, cols, *, strips=()):
    if not tiles:
        tiles = [_pad(72, 560)]
        _text(tiles[0], "No matching source actors in this sample.", (8, 38))
    h, w = tiles[0].shape[:2]
    cols = min(cols, len(tiles))
    width = max(690, (w + 7) * cols + 7)
    footer = 34 + (h + 7) * math.ceil(len(tiles) / cols)
    strip_h = 60
    strip_row = 22 + strip_h + 7
    canvas = _pad(footer + len(strips) * strip_row, width)
    _text(canvas, title, (8, 21), 0.53, _LIME)
    for i, tile in enumerate(tiles):
        x, y = 7 + (i % cols) * (w + 7), 34 + (i // cols) * (h + 7)
        canvas[y : y + h, x : x + w] = tile
    for i, (label, tex) in enumerate(strips):
        y = footer + i * strip_row
        _text(canvas, label, (8, y + 16), 0.48, _LIME)
        canvas[y + 22 : y + 22 + strip_h, 7:-7] = cv2.resize(
            tex, (width - 14, strip_h), interpolation=cv2.INTER_AREA
        )
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(path)


def _turf_edges(web):
    """The pitch runs from +Y to -Y. Include both sides of each touchline."""
    path = web / "pitch_rgb.jpg"
    turf = cv2.imread(str(path)) if path.is_file() else None
    if turf is None:
        return ()
    edge = max(1, round(0.1 * turf.shape[0]))
    return (("FAR (+Y)    /    turf edge", turf[:edge]), ("NEAR (-Y)    /    turf edge", turf[-edge:]))


def _comparison(source, render, f, width):
    h = round(width * source.shape[0] / source.shape[1])
    tile = _pad(h + 24, 2 * width + 4)
    tile[24:, :width] = cv2.resize(source, (width, h), interpolation=cv2.INTER_AREA)
    tile[24:, width + 4 :] = cv2.resize(render, (width, h), interpolation=cv2.INTER_AREA)
    _text(tile, f"f{f['frameId']}   {f['ballObservation']}")
    _text(tile, "WebGL", (width + 9, 17), color=_LIME)
    return tile


def _ball(source, f, shape):
    size = f["imageSize"]
    uv = f.get("reprojection")
    center = uv or f.get("visualUv") or np.array(size) / 2
    status = f["ballObservation"]
    width = size[0] * (0.45 if status == "offscreen" else 0.12)
    if uv is None and f.get("visualUv") is None:
        width = size[0]
    rect = _rect(size, center, width, shape[0] / shape[1])
    tile = _pad(shape[1] + 22, shape[0])
    tile[22:] = _crop(source, rect, shape)
    if uv:
        x, y = _tile_xy(uv, rect, shape)
        for dx in (-1, 1):
            cv2.line(tile[22:], (x + dx * 9, y), (x + dx * 16, y), _GOLD, 1, cv2.LINE_AA)
        for dy in (-1, 1):
            cv2.line(tile[22:], (x, y + dy * 9), (x, y + dy * 16), _GOLD, 1, cv2.LINE_AA)
    _text(
        tile, f"f{f['frameId']} {status[0].upper()}   {rect[0]},{rect[1]} +{rect[2]}x{rect[3]}", scale=0.395
    )
    return tile, [f["frameId"], *rect, *(uv or [None, None]), status]


def _actor_rect(size, p, scale=1.4):
    x, y, r, b = p["box"]
    return _rect(size, ((x + r) / 2, (y + b) / 2), max(b - y, r - x, 8) * scale)


def _actor_tile(source, render, p, fid, kit):
    rect = _actor_rect([source.shape[1], source.shape[0]], p, 1.16)
    tile = _pad(155, 268)
    tile[23:, :132] = _crop(source, rect, (132, 132))
    tile[23:, 136:] = _crop(render, rect, (132, 132))
    _text(tile, f"{_source_id(p)}    {kit}    f{fid}")
    return tile


def _focus(frame, people, used):
    """Order candidates by proximity in the source view, then vary ordinary running samples."""
    uv = frame.get("visualUv") or frame.get("reprojection")

    def cost(p):
        x, y, r, b = p["box"]
        if uv and frame["ballObservation"] != "offscreen":
            # Distance to the actor's box; use the lower torso for overlapping boxes.
            dx = max(x - uv[0], 0, uv[0] - r)
            dy = max(y - uv[1], 0, uv[1] - b)
            return math.hypot(dx, dy) + 0.15 * math.hypot(uv[0] - (x + r) / 2, uv[1] - (y + b * 2) / 3)
        return (1 + used.count(_source_id(p))) / max(b - y, 1)

    return sorted(people, key=cost)


def _pose_tile(source, render, frame, p, kit):
    cam = frame["camera"]
    points = _joints(p, cam)
    rect = _actor_rect(frame["imageSize"], p, 1.55)
    size = 192
    shape = (size, size)
    raw = _crop(source, rect, shape)
    overlay = (0.72 * raw).astype(np.uint8)

    def draw(names, color):
        for j, k in itertools.pairwise(names):
            if j in points and k in points:
                a, b = [_tile_xy(points[n], rect, shape) for n in (j, k)]
                cv2.line(overlay, a, b, color, 2, cv2.LINE_AA)
                cv2.circle(overlay, b, 2, (60, 60, 250), -1, cv2.LINE_AA)

    for side, color in [("left", _GOLD), ("right", _BLUE)]:
        draw(["pelvis", side + "Hip", side + "Knee", side + "Ankle", side + "Toe"], color)
        draw(["neck", side + "Shoulder", side + "Elbow", side + "Wrist"], color)
    draw(["pelvis", "neck", "head"], _LABEL)
    tile = _pad(size + 46, 3 * size + 48)
    labels = [raw, overlay, _crop(render, rect, shape)]
    for i, image in enumerate(labels):
        x = 36 + i * (size + 4)
        tile[24 : 24 + size, x : x + size] = image
    for offset in range(0, size, 32):
        u = round(rect[0] + rect[2] * offset / size)
        v = round(rect[1] + rect[3] * offset / size)
        _text(tile, str(u), (28 + offset, size + 40), 0.34)
        _text(tile, str(v), (0, 28 + offset), 0.34)
        cv2.line(tile, (36 + offset, size + 24), (36 + offset, size + 28), _LIME)
        cv2.line(tile, (30, 24 + offset), (35, 24 + offset), _LIME)
    depth = None
    pelvis = p.get("joints", {}).get("pelvis")
    if pelvis and frame.get("xyz") and frame.get("ballVisible", True):
        ray = np.array(pelvis) - cam["C"]
        depth = round(
            float((np.array(pelvis) - frame["xyz"]) @ (ray / max(np.linalg.norm(ray), 1.0e-8))), 3
        )
    f = frame["frameId"]
    sid = _source_id(p)
    _text(tile, f"f{f}   {sid}  {kit}     crop {rect[0]},{rect[1]} +{rect[2]}x{rect[3]}")
    if depth is not None:
        _text(tile, f"ball front {depth:+.2f} m", (445, 17), 0.43, _LIME)
    return tile, {
        "frame_id": f,
        "id": sid,
        "kit": kit,
        "crop": rect,
        "joints": points,
        "depth_to_ball_m": depth,
    }


_GUIDE = {
    "comparison.jpg": "Rows show source and actual WebGL in the original camera. Advertising boards are omitted. Optional bottom strips show the +Y and -Y edges of the turf texture. Check for ghost players, doubled or misaligned lines and seams. Record scene issues with frame IDs in evidence.notes.",
    "pose.jpg": "Each group is source / projected skeleton / WebGL. Anatomical left yellow, right blue. Source edge ticks are native pixel coordinates. joints are model projections, not labels. depth_to_ball_m is positive when the ball is closer to the camera than the pelvis.",
    "ball.jpg": "All source crops in frame order. V/E/O = current visible/estimated/offscreen labels. Yellow brackets only mark the predicted projection. Look for missed balls away from these markers.",
    "actors.jpg": "Each pair shows the same crop in source / WebGL. IDs always refer to the initial tracks. Read shirt colours on the source side.",
    "coordinates": "Source pixels from top-left, x right and y down. For crop [x,y,w,h] and fractional position [a,b] inside the image excluding labels use u=x+w*a and v=y+h*b.",
    "balls": "[frame_id,x,y,w,h,predicted_u,predicted_v,status]",
    "actors": "[initial_actor_id,current_kit,first_seen,last_seen,example_frame]. A null example means there was no source box.",
    "all_contacts": "Initial plan hypotheses across all windows, with initial world positions. Confirm contact and height from the source.",
}


def _pack_window(
    base,
    output,
    cache,
    window_id,
    ids,
    samples,
    frames,
    motion,
    kits,
    fps,
    contacts,
    bounces,
    actor_ids,
    turf_edges,
):
    folder = output / f"window_{window_id:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    size = frames[ids[0]]["imageSize"]
    overview, pose, ball, actors = [], [], [], []
    rows, poses = [], []
    actor_list = {}
    examples = {}
    for fid in ids:
        for p in motion[fid]:
            sid = _source_id(p)
            if sid is None:
                continue
            kit = kits.get(p["id"], p["team"])
            key = (sid, kit)
            actor_list.setdefault(key, [sid, kit, fid, fid, None])[3] = fid
            if fid in samples and p.get("box"):
                x, y, r, b = p["box"]
                score = (b - y) * (r - x)
                if key not in examples or score > examples[key][0]:
                    examples[key] = (score, fid, p)
                    actor_list[key][4] = fid
    galleries = {}
    for (sid, kit), (_, fid, p) in examples.items():
        galleries.setdefault(fid, []).append((kit, p))
    shape = (304, 171) if len(ids) <= 24 else (220, 124)
    used = []
    for fid in ids:
        frame = frames[fid]
        path = base / "raw_jsons" / Path(frame["image"]).name
        source = cv2.imread(str(path))
        if source is None or list(source.shape[1::-1]) != size:
            raise ValueError(f"Missing source image or inconsistent resolution at {path}")
        tile, row = _ball(source, frame, shape)
        rows.append(row)
        ball.append(tile)
        if fid not in samples:
            continue
        rendered = cv2.imread(str(cache / f"{fid}.jpg"))
        if rendered is None or rendered.shape != source.shape:
            raise ValueError(f"Missing or misaligned WebGL image for frame {fid}")
        overview.append(
            _comparison(
                source, rendered, frame, min(620, max(240, int(1640 * size[0] / size[1] / len(samples))))
            )
        )
        for kit, p in galleries.get(fid, []):
            actors.append(_actor_tile(source, rendered, p, fid, kit))
        people = [p for p in motion[fid] if _source_id(p) and p.get("box")]
        ordered = _focus(frame, people, used)
        if actor_ids:
            targets = [p for p in ordered if _source_id(p) in actor_ids]
        else:
            targets = ordered[: 2 if len(samples) <= 6 else 1]
        for p in targets:
            used.append(_source_id(p))
            tile, row = _pose_tile(source, rendered, frame, p, kits.get(p["id"], p["team"]))
            pose.append(tile)
            poses.append(row)
    images = [folder / k for k in ("comparison.jpg", "pose.jpg", "ball.jpg", "actors.jpg")]
    _grid(images[0], "01   SOURCE    /    WEBGL     +     original camera", overview, 1, strips=turf_edges)
    _grid(
        images[1],
        "02   SOURCE    /    PROJECTED JOINTS    /    WEBGL       left yellow   +   right blue",
        pose,
        2,
    )
    _grid(
        images[2],
        "03   BALL SEARCH     V visible   E estimated   O offscreen    +    yellow ticks = model",
        ball,
        4 if len(ids) <= 24 else 7,
    )
    _grid(images[3], "04   TRACKS     source   /   WebGL     +     original ID and current kit", actors, 5)
    brief = {
        "window_id": window_id,
        "source_size": size,
        "fps": fps,
        "frame_range": [ids[0], ids[-1]],
        "sampled_frames": samples,
        "cuts": [i for i in ids if frames[i].get("cutBefore")],
        "kicks": [c["frame_id"] for c in contacts if c["frame_id"] in ids],
        "bounces": [i for i in bounces if i in ids],
        "all_contacts": contacts,
        "guide": _GUIDE,
        "poses": poses,
        "balls": rows,
        "actors": list(actor_list.values()),
    }
    (folder / "brief.json").write_text(
        json.dumps(brief, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8"
    )
    return {"window_id": window_id, "frame_ids": ids, "images": images, "brief": brief}


def make_review_pack(
    base: Path,
    replay: Path,
    output: Path,
    *,
    frames_per_window: int = 60,
    frame_ids: Sequence[int] | None = None,
    actor_ids: Sequence[str] | None = None,
) -> list[dict]:
    """Review the initial or revised replay against the *initial* source JPEGs.

    Explicit source frame IDs render every requested frame, up to 12 per sheet.
    Supplying actor_ids focuses pose sheets on those initial track IDs.
    """
    base, replay, output = map(Path, (base, replay, output))
    web = _web(replay)
    raw = _read(_web(base) / "data.json")
    current = raw if _web(base).resolve() == web.resolve() else _read(web / "data.json")
    frames = {f["frameId"]: f for f in current["frames"]}
    motion = {f["frameId"]: f["players"] for f in _read(web / "motion.json")["frames"]}
    fps = raw["meta"]["fps"]
    if (
        fps != current["meta"]["fps"]
        or list(frames) != sorted(motion)
        or list(frames) != [f["frameId"] for f in raw["frames"]]
        or len(frames) != len(current["frames"])
    ):
        raise ValueError("Expected identical, ordered source and replay frame IDs and fps")
    initial = {f["frameId"]: f for f in raw["frames"]}
    kits = {p["id"]: p["kit"] for p in _read(web / "players_appearance.json")["actors"]}
    plan_file = base / "vlm_plan.json"
    plan = _read(plan_file) if plan_file.is_file() else {}
    kicks = [k["frame_id"] for k in plan.get("kick_frames", []) if k["frame_id"] in initial]
    contacts = [{"frame_id": fid, "xyz": initial[fid].get("xyz")} for fid in kicks]
    windows = _windows(frames, frames_per_window, frame_ids)
    samples = [ids if frame_ids is not None else _sample(ids, frames, kicks, fps) for ids in windows]
    turf_edges = _turf_edges(web)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        cache = Path(temp)
        capture_frames(replay, cache, [fid for group in samples for fid in group])
        return [
            _pack_window(
                base,
                output,
                cache,
                i,
                ids,
                group,
                frames,
                motion,
                kits,
                fps,
                contacts,
                plan.get("bounce_frames", []),
                actor_ids,
                turf_edges,
            )
            for i, (ids, group) in enumerate(zip(windows, samples), 1)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames-per-window", type=int, default=60)
    parser.add_argument("--frame-ids", type=int, nargs="+")
    parser.add_argument("--actor-ids", nargs="+")
    packs = make_review_pack(**vars(parser.parse_args()))
    for p in packs:
        print(p["window_id"], p["frame_ids"][0], p["frame_ids"][-1], p["images"][0].parent)


if __name__ == "__main__":
    main()
