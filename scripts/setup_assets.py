#!/usr/bin/env python3
"""Verify SHA256 checksums and unpack categorized release asset packages into the repository."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checksums(sums_path: Path) -> dict[str, str]:
    if not sums_path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[1].lstrip("*").strip()] = parts[0].strip().lower()
    return out


def safe_extract(tar_path: Path, dest: Path) -> int:
    dest_resolved = dest.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        seen = set()
        for member in members:
            parts = Path(member.name).parts
            if (not parts or ".." in parts or "\\" in member.name or ":" in member.name
                    or Path(member.name).is_absolute() or not (member.isfile() or member.isdir())):
                raise RuntimeError(f"Invalid archive entry: {member.name}")
            target = dest_resolved.joinpath(*parts)
            if target.resolve() != target or not target.is_relative_to(dest_resolved):
                raise RuntimeError(f"Refusing to write through a link: {member.name}")
            if target in seen:
                raise RuntimeError(f"Duplicate archive entry: {member.name}")
            seen.add(target)
        # Never restore archive ownership or mode bits. Only write data files.
        for member in members:
            if member.isdir():
                continue
            target = dest_resolved / member.name
            target.parent.mkdir(exist_ok=True, parents=True)
            with tf.extractfile(member) as reader, target.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
        return sum(m.isfile() for m in members)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Verify and unpack downloaded Soccer 3D Reconstruction release packages."
    )
    ap.add_argument(
        "--packages-dir",
        type=Path,
        required=True,
        help="Directory containing downloaded *.tar.gz release packages (and optional SHA256SUMS.txt).",
    )
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional package prefix/name filter, e.g. --only 01_ 02_ 05_",
    )
    ap.add_argument("--verify-only", action="store_true", help="Only verify SHA256 checksums without extracting.")
    ap.add_argument("--skip-checksum", action="store_true", help="Skip SHA256 verification.")
    ap.add_argument("--dest", type=Path, default=ROOT, help="Repository root destination (default: repo root).")
    args = ap.parse_args()

    pkg_dir = args.packages_dir.resolve()
    if not pkg_dir.is_dir():
        print(f"[setup_assets] ERROR: package directory not found: {pkg_dir}", file=sys.stderr)
        return 1

    checksums = load_checksums(ROOT / "configs/asset_checksums.txt")
    supplied = load_checksums(pkg_dir / "SHA256SUMS.txt")
    tarballs = sorted(pkg_dir.glob("*.tar.gz"))
    if args.only:
        tarballs = [p for p in tarballs if any(p.name.startswith(tok) or tok in p.name for tok in args.only)]

    if not tarballs:
        print(f"[setup_assets] No matching *.tar.gz archives found in {pkg_dir}", file=sys.stderr)
        return 1

    if args.skip_checksum and args.verify_only:
        ap.error("--skip-checksum conflicts with --verify-only")
    if args.only and any(not any(tok in f.name for f in tarballs) for tok in args.only):
        print("[setup_assets] At least one requested package is missing.", file=sys.stderr)
        return 1

    for tb in tarballs:
        size_mb = tb.stat().st_size / (1024 * 1024)
        print(f"[setup_assets] Checking {tb.name} ({size_mb:.1f} MB)...", flush=True)
        if not args.skip_checksum:
            if tb.name not in checksums or supplied.get(tb.name, checksums[tb.name]) != checksums[tb.name]:
                print(f"[setup_assets] No matching release digest for {tb.name}", file=sys.stderr)
                return 2
            got = sha256_file(tb)
            exp = checksums[tb.name]
            if got != exp:
                print(f"[setup_assets] CHECKSUM MISMATCH for {tb.name}: got {got}, expected {exp}", file=sys.stderr)
                return 2
            print(f"  SHA256 OK ({got[:16]}...)", flush=True)
    if not args.verify_only:
        for tb in tarballs:
            n_files = safe_extract(tb, args.dest)
            print(f"  Extracted {n_files} files from {tb.name} -> {args.dest}", flush=True)

    manifest = pkg_dir / "MANIFEST.json"
    if manifest.is_file():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        print(f"[setup_assets] Done. Release manifest version: {info.get('version', 'unknown')}")
    else:
        print("[setup_assets] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
