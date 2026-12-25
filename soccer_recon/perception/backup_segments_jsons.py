#!/usr/bin/env python3
"""Safely back up ALL JSON / JSONL / metadata files from `data/self/segments`
(strictly skipping `*.jpg` hardlinks) to a dedicated backup root, verifying 100%
file-count and byte-size parity before any original JSON is modified.

Usage:
  python -m soccer_recon.perception.backup_segments_jsons \
    --src data/self/segments \
    --dst data/self/segments_json_backup_yoloh_v3 \
    --workers 48
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Tuple
from zoneinfo import ZoneInfo

SPLITS = ("train", "validation", "test")


def _now_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def _copy_one_sequence(args: Tuple[str, str, str, str]) -> Dict[str, Any]:
    src_root_s, dst_root_s, split_name, seq_name = args
    src_seq = Path(src_root_s) / split_name / seq_name
    dst_seq = Path(dst_root_s) / split_name / seq_name
    dst_seq.mkdir(parents=True, exist_ok=True)

    frame_jsons = 0
    seq_jsons = 0
    frames_jsonls = 0
    other_files = 0
    copied_bytes = 0
    skipped_existing = 0
    mismatches = 0

    with os.scandir(src_seq) as it:
        for entry in it:
            if not entry.is_file():
                continue
            name = entry.name
            if name.endswith(".jpg") or name.endswith(".jpeg") or name.endswith(".png"):
                continue
            if not (name.endswith(".json") or name.endswith(".jsonl") or name.endswith(".txt")):
                continue

            src_p = Path(entry.path)
            dst_p = dst_seq / name
            src_sz = entry.stat().st_size

            if dst_p.is_file() and dst_p.stat().st_size == src_sz:
                skipped_existing += 1
            else:
                tmp_p = dst_seq / f".{name}.tmp.{os.getpid()}"
                shutil.copy2(src_p, tmp_p)
                os.replace(tmp_p, dst_p)

            if not dst_p.is_file() or dst_p.stat().st_size != src_sz:
                mismatches += 1

            copied_bytes += src_sz
            if name == "sequence.json":
                seq_jsons += 1
            elif name == "frames.jsonl":
                frames_jsonls += 1
            elif name.endswith(".json"):
                frame_jsons += 1
            else:
                other_files += 1

    return {
        "split": split_name,
        "sequence_id": seq_name,
        "frame_jsons": frame_jsons,
        "sequence_jsons": seq_jsons,
        "frames_jsonls": frames_jsonls,
        "other_files": other_files,
        "bytes": copied_bytes,
        "skipped_existing": skipped_existing,
        "mismatches": mismatches,
    }


def backup_segments_jsons(
    src_root: Path,
    dst_root: Path,
    *,
    workers: int = 48,
    include_annotation_runs: bool = True,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    src_root = src_root.resolve()
    dst_root = dst_root.resolve()
    if src_root == dst_root or str(dst_root).startswith(str(src_root) + os.sep):
        raise ValueError(f"Backup destination {dst_root} must be outside source {src_root}")
    dst_root.mkdir(parents=True, exist_ok=True)

    # 1. Copy top-level metadata files
    top_copied: List[str] = []
    top_bytes = 0
    for item in sorted(src_root.iterdir()):
        if item.is_file():
            dst_p = dst_root / item.name
            sz = item.stat().st_size
            if not (dst_p.is_file() and dst_p.stat().st_size == sz):
                shutil.copy2(item, dst_p)
            assert dst_p.stat().st_size == sz, f"Top-level size mismatch: {item.name}"
            top_copied.append(item.name)
            top_bytes += sz

    # 2. Copy annotation_runs metadata (small JSON/log files, skipping huge sqlite3 if desired, or all)
    ann_runs_files = 0
    ann_runs_bytes = 0
    ann_src = src_root / "annotation_runs"
    if include_annotation_runs and ann_src.is_dir():
        for root, _, files in os.walk(ann_src):
            rel = Path(root).relative_to(src_root)
            dst_dir = dst_root / rel
            dst_dir.mkdir(parents=True, exist_ok=True)
            for fn in files:
                # Preserve all json/jsonl/txt/log/sqlite3 files inside annotation_runs
                sp = Path(root) / fn
                dp = dst_dir / fn
                sz = sp.stat().st_size
                if not (dp.is_file() and dp.stat().st_size == sz):
                    shutil.copy2(sp, dp)
                ann_runs_files += 1
                ann_runs_bytes += sz

    # 3. Discover all sequence directories across train / validation / test
    tasks: List[Tuple[str, str, str, str]] = []
    for sp_name in SPLITS:
        sp_dir = src_root / sp_name
        if not sp_dir.is_dir():
            continue
        for seq_dir in sorted(sp_dir.iterdir()):
            if seq_dir.is_dir():
                tasks.append((str(src_root), str(dst_root), sp_name, seq_dir.name))

    print(
        f"[backup] Starting JSON backup: {len(tasks)} sequences from {src_root} -> {dst_root} "
        f"(workers={workers}, top_files={len(top_copied)}, ann_runs_files={ann_runs_files})",
        flush=True,
    )

    split_stats: Dict[str, Dict[str, int]] = {
        sp: {"sequences": 0, "frame_jsons": 0, "sequence_jsons": 0, "frames_jsonls": 0, "bytes": 0, "mismatches": 0}
        for sp in SPLITS
    }
    done = 0
    total_frame_jsons = 0
    total_mismatches = 0
    total_bytes = top_bytes + ann_runs_bytes

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_copy_one_sequence, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            sp = res["split"]
            st = split_stats[sp]
            st["sequences"] += 1
            st["frame_jsons"] += res["frame_jsons"]
            st["sequence_jsons"] += res["sequence_jsons"]
            st["frames_jsonls"] += res["frames_jsonls"]
            st["bytes"] += res["bytes"]
            st["mismatches"] += res["mismatches"]
            total_frame_jsons += res["frame_jsons"]
            total_mismatches += res["mismatches"]
            total_bytes += res["bytes"]
            done += 1
            if done % 100 == 0 or done == len(tasks):
                elapsed = time.monotonic() - t0
                print(
                    f"  [backup] {done}/{len(tasks)} sequences | frame_jsons={total_frame_jsons:,} "
                    f"| bytes={total_bytes / (1024**3):.2f} GiB | mismatches={total_mismatches} | {elapsed:.1f}s",
                    flush=True,
                )

    elapsed = time.monotonic() - t0
    passed = total_mismatches == 0 and total_frame_jsons > 0
    manifest = {
        "created": _now_iso(),
        "passed": passed,
        "source_root": str(src_root),
        "backup_root": str(dst_root),
        "elapsed_seconds": round(elapsed, 2),
        "top_level_files": top_copied,
        "annotation_runs_files": ann_runs_files,
        "total_sequences": len(tasks),
        "total_frame_jsons": total_frame_jsons,
        "total_sequence_jsons": sum(s["sequence_jsons"] for s in split_stats.values()),
        "total_frames_jsonls": sum(s["frames_jsonls"] for s in split_stats.values()),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024 ** 3), 3),
        "mismatches": total_mismatches,
        "splits": split_stats,
    }
    manifest_path = dst_root / "backup_manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    print(f"[backup] DONE passed={passed} -> {manifest_path}", flush=True)
    if not passed:
        raise RuntimeError(f"Backup verification failed with {total_mismatches} mismatches!")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, default=Path("data/self/segments"))
    p.add_argument("--dst", type=Path, default=Path("data/self/segments_json_backup_yoloh_v3"))
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--skip-annotation-runs", action="store_true")
    args = p.parse_args()
    backup_segments_jsons(
        args.src,
        args.dst,
        workers=args.workers,
        include_annotation_runs=not args.skip_annotation_runs,
    )


if __name__ == "__main__":
    main()
