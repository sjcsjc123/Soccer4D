"""Shared source/render review for Chat, headless model calls and frozen replays.

Chat and API differ only in who fills each reply.json. No provider is resolved
when reproducing a frozen bundle. Never overwrite the initial reconstruction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path

from .review_bundle import freeze_review, restore_review, source_digest
from .visual_review import export, fit, install_viewer, prepare, read, write


def add_review_arguments(parser):
    parser.add_argument(
        "--review-base",
        "--base-dir",
        type=Path,
        help="Initial solve to review, skipping perception and planning",
    )
    parser.add_argument(
        "--review-bundle",
        type=Path,
        help="Restore validated observations and solution, without model calls",
    )
    parser.add_argument(
        "--refit-review", action="store_true", help="Recompute the fit from the bundle observations"
    )
    parser.add_argument(
        "--refresh-pitch",
        action="store_true",
        help="Rebuild turf and remove perimeter boards from a bundle, preserving its solved motion",
    )
    parser.add_argument(
        "--review-rounds",
        type=int,
        default=2,
        help="Source/render comparison rounds, including the initial review",
    )
    parser.add_argument("--review-window", type=int, default=60, help="Source frames per review window")
    parser.add_argument(
        "--review-steps", type=int, help="Fitting iterations (default 260 or archived count)"
    )
    parser.add_argument(
        "--freeze-review",
        type=Path,
        help="Destination for the portable bundle (default WORK_DIR/review_bundle)",
    )


def _check_clip(meta, args):
    for arg, key in (("frame_start", "first_frame"), ("frame_end", "last_frame"), ("fps", "fps")):
        want = getattr(args, arg, None)
        if want is not None and want != meta[key]:
            raise ValueError(f"{arg}={want} differs from the source value {meta[key]}")


def _sha(path: Path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def _export(base, folder, args, *, sequence_id=None, legacy_boards=False):
    export(
        base,
        folder,
        sequence_id=sequence_id,
        glb=not args.no_glb,
        offline=args.export_offline_html,
        videos=args.render_videos,
        legacy_boards=legacy_boards,
    )
    if args.export_offline_html:
        name = Path(read(folder / "evidence.json").get("offline_name", "replay_offline")).name
        shutil.copyfile(folder / (name + ".html"), folder / "web/offline_replay.html")
    if not (folder / "vlm_plan.json").exists():
        shutil.copyfile(base / "vlm_plan.json", folder / "vlm_plan.json")
    for img in (folder / "qa").glob("*.jpg"):
        shutil.copyfile(img, folder / "web/qa" / img.name)


def _complete(folder, report):
    write(folder / "review_run.json", report, True)
    files = [
        "web/" + name
        for name in (
            "data.json",
            "motion.json",
            "tracks.csv",
            "trajectory.csv",
            "camera.json",
            "smplx_anim.bin",
            "players_appearance.json",
            "scene.glb",
            "pitch_rgb.jpg",
            "visual_review.json",
        )
    ]
    files += [
        "evidence.json",
        "team/review.json",
        "pose_review/review.json",
        "flight/review.json",
        "review_run.json",
    ]
    lines = [f"{_sha(folder / name)}  {name}\n" for name in files if (folder / name).is_file()]
    (folder / "prediction_lock.sha256").write_text("".join(lines), encoding="utf-8")
    print(f"[review] {report['mode']} complete. Serve {folder / 'web'}", flush=True)
    return report


def _has_legacy_pitch(meta):
    return "hasAdBoardsFar" in meta or "hasAdBoardsNear" in meta


def _updated_base(base, folder):
    """Give old solves the current pitch and viewer without touching the original files."""
    from soccer_recon.calibration.pitch_texture import rebuild_from_records

    dest = folder / "work/pitch_initial"
    web = dest / "web"
    complete = dest / "pitch_report.json"
    if complete.is_file():
        return dest, read(complete)
    web.mkdir(exist_ok=True, parents=True)
    for name in (
        "raw_jsons",
        "qa",
        "vlm_plan.json",
        "fitg_review.json",
        "web/frames",
        "web/motion.json",
        "web/camera.json",
        "web/smplx_anim.bin",
        "web/smplx_pbr_mesh.bin",
        "web/players_appearance.json",
        "web/fitg_review.json",
        *(
            p.relative_to(base)
            for pat in ("vlm_plan_chunk_*.json", "web/kit_*.png")
            for p in base.glob(pat)
        ),
    ):
        if (base / name).exists() and not (dest / name).exists():
            (dest / name).symlink_to((base / name).resolve())
    data = read(base / "web/data.json")
    print("[review] Rebuilding the playing surface from calibrated source frames", flush=True)
    report = rebuild_from_records(base, web, data["frames"])
    meta = data["meta"]
    for key in ("hasAdBoardsFar", "hasAdBoardsNear"):
        meta.pop(key, None)
    meta.update(pitchTextureVersion=report["version"], hasGlb=False)
    install_viewer(web)
    write(web / "data.json", data)
    _save(complete, report)
    return dest, report


def reproduce(args):
    """Re-export frozen transforms by default. Optional re-fitting keeps its own numerical comparison."""
    bundle = args.review_bundle.resolve()
    folder = args.work_dir.resolve()
    manifest = read(bundle / "manifest.json")
    _check_clip(manifest, args)
    if getattr(args, "video", None) or getattr(args, "raw_dir", None):
        raise ValueError("Use --images-dir for the original frames or --review-base for an existing solve")
    base = args.review_base.resolve() if args.review_base else folder.with_name(folder.name + "_initial")
    if not args.review_base and base.exists():
        raise FileExistsError(f"Use a new --work-dir or explicitly supply --review-base {base}")
    frozen = not args.refit_review
    refresh = args.refresh_pitch
    if refresh and not frozen:
        raise ValueError("--refresh-pitch keeps the frozen motion, omit --refit-review")
    if not frozen and args.review_steps is not None and args.review_steps < 1:
        raise ValueError("Solver steps must be positive")
    print(
        f"[review] Checking inputs and {'restoring the frozen fit' if frozen else 'refitting reviewed observations'}",
        flush=True,
    )
    manifest = restore_review(bundle, base, folder, images_dir=args.images_dir, reuse_solution=frozen)
    for d in ("qa", "work"):
        (folder / d).mkdir(exist_ok=True)
    if not frozen:
        settings = folder / "review_requests/config.json"
        steps = args.review_steps or (read(settings)["steps"] if settings.is_file() else 260)
        prepare(base, folder / "work")
        fit(base, folder, args.device, steps)
    if "web/scene.glb" not in manifest["reference_sha256"]:
        args.no_glb = True
    legacy_pitch = _has_legacy_pitch(read(base / "web/data.json")["meta"])
    rebuild_surface = refresh or (legacy_pitch and not frozen)
    if rebuild_surface:
        base, surface = _updated_base(base, folder)
        # Discard only restored copies. A saved team override would mask the new turf.
        for old in ("pitch_rgb.jpg", "ad_boards_near.jpg", "ad_boards_far.jpg"):
            (folder / "team" / old).unlink(missing_ok=True)
        # Old QA screenshots are observations of the previous surface.
        for image in (folder / "qa").glob("*.jpg"):
            image.unlink()
    legacy = legacy_pitch and not rebuild_surface
    _export(base, folder, args, sequence_id=manifest.get("sequence_id"), legacy_boards=legacy)
    checks = {}
    for name, expected in manifest["reference_sha256"].items():
        if refresh and name in ("web/data.json", "web/scene.glb", "web/pitch_rgb.jpg"):
            continue
        if name == "web/scene.glb" and args.no_glb:
            continue
        if not name.startswith("web/") or ".." in Path(name).parts:
            raise ValueError("Invalid output path in reference")
        path = folder / name
        if name == "web/data.json" and args.no_glb and "web/scene.glb" in manifest["reference_sha256"]:
            # The only intentional difference is the visibility of the GLB download.
            data = read(path)
            data["meta"]["hasGlb"] = True
            canonical = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
            checks[name] = hashlib.sha256(canonical).hexdigest() == expected
        else:
            checks[name] = path.is_file() and _sha(path) == expected
    mismatched = [k for k, ok in checks.items() if not ok]
    report = {
        "mode": "frozen" if frozen else "refit",
        "model_calls": 0,
        "bundle_format": manifest["format"],
        "bundle_sha256": _sha(bundle / "manifest.json"),
        "source_frames": manifest["frame_count"],
        "fps": manifest["fps"],
        "checked_files": checks,
        "different_files": mismatched,
    }
    if frozen and mismatched:
        write(folder / "review_run.json", report, True)
        raise ValueError(f"Re-export differs from the frozen reference: {mismatched}")
    if rebuild_surface:
        state = {
            "evidence": read(folder / "evidence.json"),
            "pose_review": read(folder / "pose_review/review.json"),
        }
        report.update(pitch_texture=surface, qa_frames=_qa(base, folder, state))
    if refresh:
        target = args.freeze_review or folder / "review_bundle"
        freeze_review(base, folder, target, portable=True)
        report.update(
            mode="pitch_refresh",
            source_bundle_sha256=report["bundle_sha256"],
            review_bundle=str(target),
            bundle_sha256=_sha(target / "manifest.json"),
        )
    if not frozen:
        report["steps"] = steps
    print(f"[review] {sum(checks.values())}/{len(checks)} files match the reference", flush=True)
    return _complete(folder, report)


def _save(path: Path, value):
    """Publish a checkpoint only after its complete JSON has reached disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    write(tmp, value, True)
    tmp.replace(path)


def _packs(base, replay, dest, window, ids=None):
    from .review_images import make_review_pack

    index = dest / "windows.json"
    if index.exists():
        entries = read(index)
        if ids is not None and [f for row in entries for f in row["frame_ids"]] != ids:
            raise ValueError("Detail requests changed after capture. Use a fresh review directory.")
        return [{**row, "images": [dest / p for p in row["images"]]} for row in entries]
    packs = make_review_pack(base, replay, dest, frames_per_window=window, frame_ids=ids)
    _save(index, [{**p, "images": [str(i.relative_to(dest)) for i in p["images"]]} for p in packs])
    return packs


def _collect(packs, source, previous, request, tag, detail=False):
    """Expose the exact model input on disk, including for headless reviews."""
    from .review_schema import REVIEW_SYSTEM_PROMPT, review_user_prompt, validate_review

    patches, missing = [], []
    for pack in packs:
        path = pack["images"][0].parent
        text = review_user_prompt(pack, previous=previous)
        if detail:
            text += (
                "\n本次是增补细图。请直接给出有依据的修订，仍不可辨认的位置保留不确定性。请勿再次请求细图。"
            )
        system = REVIEW_SYSTEM_PROMPT
        for filename, body in (("system.txt", system), ("prompt.txt", text)):
            prompt = path / filename
            if prompt.exists() and prompt.read_text(encoding="utf-8") != body:
                raise ValueError(f"Prompt changed during review: {prompt}. Start a fresh review.")
            prompt.write_text(body, encoding="utf-8")
        reply = path / "reply.json"
        if reply.exists():
            try:
                patches.append(validate_review(reply.read_text(encoding="utf-8"), pack, source))
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"Invalid saved evidence {reply}: {exc}") from exc
        elif request is None:
            missing.append(str(reply))
        else:
            request_id = f"{tag}/{path.name}"
            for attempt in (1, 2):
                raw = request(system, text, pack["images"], f"{request_id}/{attempt}")
                (path / f"response_{attempt}.txt").write_text(raw, encoding="utf-8")
                try:
                    patch = validate_review(raw, pack, source)
                except (TypeError, KeyError, ValueError) as exc:
                    if attempt == 2:
                        raise ValueError(f"Invalid visual review {request_id}: {exc}") from exc
                    text += "\n上次 JSON 校验未通过。请依据原图重新输出合规的完整 JSON。\n" + str(exc)[:450]
                    (path / "retry_prompt.txt").write_text(text, encoding="utf-8")
                    continue
                _save(reply, patch)
                patches.append(patch)
                break
    return patches, missing


def _pending(folder, missing):
    path = folder / "review_requests/pending.json"
    _save(path, missing)
    print(
        f"[review] Chat: inspect the four images, system.txt and prompt.txt in each listed folder. "
        f"Write {len(missing)} reply.json file(s), then repeat this command. List: {path}",
        flush=True,
    )
    return {"mode": "pending", "replies": missing}


def _qa(base, folder, state):
    from .review_images import make_review_pack

    ev = state["evidence"]
    ids = sorted(
        {f for f, _, _ in ev["contacts"]} | {a["frame_id"] for a in state["pose_review"]["annotations"]}
    )
    if not ids:
        frames = read(base / "web/data.json")["frames"]
        ids = [f["frameId"] for f in frames]
    count = min(8, len(ids))
    selected = [ids[round(i * (len(ids) - 1) / max(1, count - 1))] for i in range(count)]
    pack = make_review_pack(base, folder, folder / "qa/final", frame_ids=selected)[0]
    for original, name in zip(
        pack["images"], ("qa_verify.jpg", "qa_pose_mesh.jpg", "qa_ball.jpg", "qa_actors.jpg")
    ):
        for directory in (folder / "qa", folder / "web/qa"):
            shutil.copyfile(original, directory / name)
    return selected


def run_review(args, *, request: Callable | None = None, mock=False):
    """Resume a review from source-aligned requests, then seal the approved inputs and fit."""
    from .review_schema import merge_reviews, write_review

    base, folder = args.review_base.resolve(), args.work_dir.resolve()
    if base == folder or (folder / "prediction_lock.sha256").exists():
        raise ValueError("Keep the initial replay and locked predictions in separate directories")
    steps = 260 if args.review_steps is None else args.review_steps
    if min(args.review_window, args.review_rounds, steps) < 1:
        raise ValueError("Window size, round count and solver steps must be positive")
    source = read(base / "web/data.json")
    frames = source["frames"]
    clip = {
        "first_frame": frames[0]["frameId"],
        "last_frame": frames[-1]["frameId"],
        "fps": source["meta"]["fps"],
    }
    _check_clip(clip, args)
    root = folder / "review_requests"
    config = {
        **clip,
        "initial_data": _sha(base / "web/data.json"),
        "initial_mesh": _sha(base / "web/smplx_anim.bin"),
        "initial_plan": _sha(base / "vlm_plan.json"),
        "source": source_digest(base, frames),
        "window": args.review_window,
        "steps": steps,
        "rounds": args.review_rounds,
        "mock": mock,
    }
    checkpoint = root / "config.json"
    if checkpoint.exists():
        if read(checkpoint) != config:
            raise ValueError("The input, window or fitting settings changed. Use a new review folder.")
    elif any((folder / name).exists() for name in ("web/data.json", "evidence.json", "work/solution.npz")):
        raise FileExistsError(f"Existing reconstruction in {folder}, specify a fresh review directory")
    _save(checkpoint, config)
    for name in ("work", "qa"):
        (folder / name).mkdir(exist_ok=True)
    if _has_legacy_pitch(source["meta"]):
        base, _ = _updated_base(base, folder)
    previous = None
    history = []
    for number in range(1, args.review_rounds + 1):
        tag = f"round_{number:02d}"
        path = root / tag
        done = path / "done.json"
        if done.exists():
            previous = read(path / "merged.json")
            history.append(read(done))
            if not history[-1]["changed"]:
                break
            continue
        current = folder if previous else base
        print(f"[review] {tag}: comparing source images and original-camera WebGL render", flush=True)
        packs = _packs(base, current, path, args.review_window)
        patches, missing = _collect(packs, source, previous, request, tag)
        if missing:
            return _pending(folder, missing)
        wanted = sorted({fid for patch in patches for fid in patch["detail_frames"]})
        if wanted:
            more = _packs(base, current, path / "detail", args.review_window, wanted)
            details, missing = _collect(more, source, previous, request, tag + "/detail", detail=True)
            if missing:
                return _pending(folder, missing)
            patches.extend(details)
        state = merge_reviews(patches, source, previous=previous)
        state = write_review(state, base, folder)
        changed = previous != state
        if changed:
            cache = folder / "work"
            if not (cache / "measurements.npz").exists():
                prepare(base, cache)
            fit(base, folder, args.device, steps)
            export(base, folder, fast=True)
        _save(path / "merged.json", state)
        entry = {
            "round": number,
            "windows": len(packs),
            "detail_frames": wanted,
            "responses": len(patches),
            "changed": changed,
            "fit": read(folder / "qa/pose_fit.json")["after"],
        }
        _save(done, entry)
        previous = state
        history.append(entry)
        if not changed:
            break
    (root / "pending.json").unlink(missing_ok=True)
    # Directory names must not change exported scene files for the same reviewed source.
    sequence = f"{clip['first_frame']}_{clip['last_frame']}_{config['source'][:16]}"
    _export(base, folder, args, sequence_id=sequence)
    selected = _qa(base, folder, previous)
    mode = "mock" if mock else ("api" if request is not None else "chat")
    target = args.freeze_review or folder / "review_bundle"
    freeze_review(base, folder, target, portable=True)
    return _complete(
        folder,
        {
            "mode": mode,
            **clip,
            "rounds": history,
            "qa_frames": selected,
            "review_bundle": str(target),
            "bundle_sha256": _sha(target / "manifest.json"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--frame-start", type=int)
    parser.add_argument("--frame-end", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-glb", action="store_true")
    parser.add_argument("--export-offline-html", action="store_true")
    parser.add_argument("--render-videos", action="store_true")
    add_review_arguments(parser)
    args = parser.parse_args()
    if args.refit_review and not args.review_bundle:
        parser.error("--refit-review requires --review-bundle")
    if args.refresh_pitch and not args.review_bundle:
        parser.error("--refresh-pitch requires --review-bundle")
    if args.review_bundle:
        reproduce(args)
    elif args.review_base:
        run_review(args)
    else:
        parser.error("Provide --review-base for a new visual pass, or --review-bundle for reproduction")


if __name__ == "__main__":
    main()
