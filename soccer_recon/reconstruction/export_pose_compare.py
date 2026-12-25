#!/usr/bin/env python3
"""Export aligned 2D Pose + Raw SMPL-X + Final 2D-IK SMPL-X comparison assets for interactive web inspection.

Generates two companion files inside `<work_dir>/web/` without modifying any existing files:
  - `smplx_anim_raw.bin`: 22-bone 3x4 LBS skinning matrices for Raw monocular SMPL-X (`raw_jsons/*.json`),
    matching the exact binary layout and player-frame slot ordering of `smplx_anim.bin`.
  - `pose_compare_data.json`: Canonical SMPL-X 22-joint rest rig, COCO-17 2D keypoints per tracked actor/frame,
    per-frame 2D reprojection errors (Raw vs Final), 3D joint displacement (cm), posture metrics, and actor audit metadata.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from soccer_recon.reconstruction.player_pose_engine import (
    LEFT_EDGES,
    RIGHT_EDGES,
    SMPLX_22_EDGES,
    _build_standing_root,
    _fk_joints_world,
    load_canonical_smplx_rig,
)
from soccer_recon.reconstruction.pose2d_ik import (
    COCO17_EDGES,
    COCO_TO_SMPLX_PAIRS,
    compute_mesh_vs_kpt2d_error,
)

SMPLX_22_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]

SMPLX_22_ZH = [
    "骨盆", "左髋", "右髋", "下脊柱", "左膝", "右膝",
    "中脊柱", "左踝", "右踝", "上脊柱", "左脚尖", "右脚尖",
    "颈部", "左锁骨", "右锁骨", "头部", "左肩", "右肩",
    "左肘", "右肘", "左腕", "右腕",
]

COCO17_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


def _posture_metrics(jw: np.ndarray) -> Tuple[float, float, float]:
    """Return (skeleton_height_m, torso_tilt_deg, min_foot_z_m)."""
    h_m = float(np.max(jw[:, 2]) - np.min(jw[:, 2]))
    torso = jw[12] - jw[0]
    tlen = max(float(np.linalg.norm(torso)), 1e-6)
    tilt_deg = math.degrees(math.acos(float(np.clip(torso[2] / tlen, -1.0, 1.0))))
    min_z = float(min(jw[7, 2], jw[8, 2], jw[10, 2], jw[11, 2]))
    return h_m, tilt_deg, min_z


def export_pose_compare(work_dir: Path) -> Dict[str, Any]:
    work_dir = work_dir.resolve()
    web_dir = work_dir / "web"
    raw_dir = work_dir / "raw_jsons"

    data_json = json.loads((web_dir / "data.json").read_text(encoding="utf-8"))
    motion_json = json.loads((web_dir / "motion.json").read_text(encoding="utf-8"))
    summary_path = work_dir / "reconstruct_summary.json"
    summary_json = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    vlm_plan_path = work_dir / "vlm_plan.json"
    vlm_plan = json.loads(vlm_plan_path.read_text(encoding="utf-8")) if vlm_plan_path.is_file() else {}

    with (web_dir / "smplx_anim.bin").open("rb") as f:
        N, tot_pf = struct.unpack("<2I", f.read(8))
        offsets = np.frombuffer(f.read((N + 1) * 4), dtype=np.uint32).copy()
        aidxs = np.frombuffer(f.read(tot_pf), dtype=np.uint8).copy()
        pad = (4 - (tot_pf % 4)) % 4
        if pad:
            f.read(pad)
        mats_final = np.frombuffer(f.read(tot_pf * 22 * 12 * 4), dtype=np.float32).reshape(tot_pf, 22, 3, 4).copy()

    j_rest, parents, sole_drop = load_canonical_smplx_rig()
    mats_raw = mats_final.copy()

    actors_meta = motion_json["meta"]["actors"]
    summary_by_id = {p["id"]: p for p in (summary_json.get("player_pose_summary") or [])}

    actor_best_score: Dict[str, Tuple[float, int]] = {}
    frames_out: List[Dict[str, Any]] = []

    matched_raw_count = 0
    matched_pose2d_count = 0

    for fi in range(N):
        df = data_json["frames"][fi]
        mf = motion_json["frames"][fi]
        fid = int(mf["frameId"])
        cam_d = df["camera"]
        K = np.asarray(cam_d["K"], dtype=np.float64)
        R_cam = np.asarray(cam_d["R"], dtype=np.float64)
        C_cam = np.asarray(cam_d["C"], dtype=np.float64)
        cam_tup = (K, R_cam, C_cam)

        raw_path = raw_dir / f"{fid:011d}.json"
        raw_objs: List[Dict[str, Any]] = []
        if raw_path.is_file():
            rj = json.loads(raw_path.read_text(encoding="utf-8"))
            raw_objs = [
                o for o in (rj.get("objects") or [])
                if str(o.get("cls", "")).lower() != "ball" and o.get("bbox_xyxy")
            ]

        s0, s1 = int(offsets[fi]), int(offsets[fi + 1])
        players_map: Dict[str, Any] = {}

        for local_idx, pl in enumerate(mf["players"]):
            slot = s0 + local_idx
            pid = str(pl["id"])
            box = pl.get("box")
            xy = np.asarray(pl["xy"], dtype=np.float64)

            # Final 22 joints recovered directly from smplx_anim.bin (exact sub-mm match)
            mf_slot = mats_final[slot].astype(np.float64)
            jw_final = np.einsum("jkl,jl->jk", mf_slot[:, :, :3], j_rest) + mf_slot[:, :, 3]
            final_h, final_tilt, final_minz = _posture_metrics(jw_final)

            matched_obj = None
            if box is not None and raw_objs:
                best_d = 1e9
                for o in raw_objs:
                    ob = [round(float(v), 1) for v in o["bbox_xyxy"]]
                    d = sum(abs(a - b) for a, b in zip(box, ob))
                    if d < best_d:
                        best_d = d
                        matched_obj = o
                if best_d >= 1.5:
                    matched_obj = None

            kpt17: Optional[np.ndarray] = None
            pose2d_out = None
            if matched_obj is not None:
                kp_raw = matched_obj.get("pose_2d")
                if isinstance(kp_raw, list) and len(kp_raw) == 17:
                    kpt17 = np.asarray(kp_raw, dtype=np.float64)
                    pose2d_out = [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 2)] for p in kpt17]
                    matched_pose2d_count += 1

            has_raw = False
            raw_h = final_h
            raw_tilt = final_tilt
            raw_minz = final_minz
            err_raw_px: Optional[float] = None
            err_final_px: Optional[float] = None
            joint_diff_cm: Optional[float] = None

            if matched_obj is not None and (matched_obj.get("mesh_3d") or {}).get("rotvec") is not None:
                rv = np.asarray(matched_obj["mesh_3d"]["rotvec"], dtype=np.float64)
                if rv.shape == (22, 3):
                    R_c = Rotation.from_rotvec(rv[0]).as_matrix()
                    R_w = R_cam.T @ R_c
                    fwd = R_w[:, 2]
                    yaw_mesh = math.atan2(fwd[1], fwd[0])
                    lean_mesh = float(np.clip(math.asin(np.clip(fwd[2], -0.6, 0.6)), -0.45, 0.45))
                    R_root_raw = _build_standing_root(yaw_mesh, lean_mesh * 0.5)
                    R_body_raw = np.stack([Rotation.from_rotvec(rv[j]).as_matrix() for j in range(1, 22)], axis=0)
                    jw_raw, G_raw = _fk_joints_world(R_root_raw, R_body_raw, xy, j_rest, parents, sole_drop)
                    for j in range(22):
                        mats_raw[slot, j, :, :3] = G_raw[j, :3, :3].astype(np.float32)
                        mats_raw[slot, j, :, 3] = (G_raw[j, :3, 3] - G_raw[j, :3, :3] @ j_rest[j]).astype(np.float32)
                    has_raw = True
                    matched_raw_count += 1
                    raw_h, raw_tilt, raw_minz = _posture_metrics(jw_raw)
                    joint_diff_cm = round(float(np.mean(np.linalg.norm(jw_final - jw_raw, axis=1)) * 100.0), 1)
                    if kpt17 is not None and box is not None:
                        _, e_r, _, nv_r = compute_mesh_vs_kpt2d_error(jw_raw, cam_tup, kpt17, box)
                        if nv_r >= 5:
                            err_raw_px = round(float(e_r), 2)

            if kpt17 is not None and box is not None:
                _, e_f, _, nv_f = compute_mesh_vs_kpt2d_error(jw_final, cam_tup, kpt17, box)
                if nv_f >= 5:
                    err_final_px = round(float(e_f), 2)

            # Pick an interesting representative frame per actor (largest Raw-vs-Final diff or Raw error)
            interest = (joint_diff_cm or 0.0) * 0.6 + (err_raw_px or 0.0) * 2.5
            prev = actor_best_score.get(pid)
            if prev is None or interest > prev[0]:
                actor_best_score[pid] = (interest, fid)

            players_map[pid] = {
                "hasRaw": has_raw,
                "pose2d": pose2d_out,
                "errRawPx": err_raw_px,
                "errFinalPx": err_final_px,
                "jointDiffCm": joint_diff_cm,
                "rawH": round(raw_h, 3),
                "rawTilt": round(raw_tilt, 1),
                "rawMinZ": round(raw_minz, 3),
                "finalH": round(final_h, 3),
                "finalTilt": round(final_tilt, 1),
                "finalMinZ": round(final_minz, 3),
            }

        frames_out.append({"frameId": fid, "players": players_map})

    # Write smplx_anim_raw.bin in exact same format as smplx_anim.bin
    raw_anim_path = web_dir / "smplx_anim_raw.bin"
    with raw_anim_path.open("wb") as f:
        f.write(struct.pack("<2I", N, tot_pf))
        f.write(offsets.astype(np.uint32).tobytes())
        f.write(aidxs.astype(np.uint8).tobytes())
        if pad:
            f.write(b"\x00" * pad)
        f.write(mats_raw.astype(np.float32).tobytes())

    enriched_actors = []
    for a_idx, a in enumerate(actors_meta):
        pid = a["id"]
        ps = summary_by_id.get(pid) or {}
        ov = ps.get("vlm_override")
        best_fid = (ov.get("event_frame") if isinstance(ov, dict) and ov.get("event_frame") else None)
        if best_fid is None:
            best_fid = actor_best_score.get(pid, (0.0, a["firstFrame"]))[1]
        enriched_actors.append({
            "actorIdx": a_idx,
            "id": pid,
            "label": a.get("label", pid),
            "team": a.get("team", "home"),
            "role": a.get("role", "player"),
            "firstFrame": a["firstFrame"],
            "lastFrame": a["lastFrame"],
            "bestFrame": int(best_fid),
            "anomScore": ps.get("anom_score"),
            "kpt2dRawPx": ps.get("kpt2d_raw_px"),
            "issues": ps.get("issues") or [],
            "poseSource": ps.get("pose_source", "smplx_refined"),
            "action": ps.get("action", "比赛跑动"),
            "ikStats": ps.get("ik_stats") or {},
            "vlmOverride": ov,
        })

    out_payload = {
        "meta": {
            "workDirName": work_dir.name,
            "fps": float(motion_json["meta"].get("fps", 50.0)),
            "nFrames": N,
            "nActors": len(enriched_actors),
            "clipSummary": vlm_plan.get("clip_summary") or "",
            "poseIkSummary": summary_json.get("pose_ik_summary") or {},
            "keyframes": vlm_plan.get("keyframes") or data_json.get("meta", {}).get("keyframes") or [],
            "matchedRawSlots": matched_raw_count,
            "matchedPose2dSlots": matched_pose2d_count,
            "totalSlots": tot_pf,
        },
        "rig": {
            "jRest": np.round(j_rest, 5).tolist(),
            "parents": parents.tolist(),
            "soleDrop": round(float(sole_drop), 5),
            "jointNames": SMPLX_22_NAMES,
            "jointLabelsZh": SMPLX_22_ZH,
            "smplxEdges": [list(e) for e in SMPLX_22_EDGES],
            "leftEdges": [list(e) for e in sorted(LEFT_EDGES)],
            "rightEdges": [list(e) for e in sorted(RIGHT_EDGES)],
            "coco17Names": COCO17_NAMES,
            "coco17Edges": [list(e) for e in COCO17_EDGES],
            "cocoToSmplx": [[int(c), int(s), float(w)] for (c, s, w) in COCO_TO_SMPLX_PAIRS],
        },
        "actors": enriched_actors,
        "frames": frames_out,
    }

    out_json_path = web_dir / "pose_compare_data.json"
    out_json_path.write_text(json.dumps(out_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    return {
        "raw_anim_bin": str(raw_anim_path),
        "raw_anim_bytes": raw_anim_path.stat().st_size,
        "pose_compare_json": str(out_json_path),
        "pose_compare_bytes": out_json_path.stat().st_size,
        "matched_raw_slots": matched_raw_count,
        "matched_pose2d_slots": matched_pose2d_count,
        "total_slots": tot_pf,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export skeleton vs 3D mesh comparison assets for a recon output dir.")
    parser.add_argument("--work-dir", type=Path, required=True, help="Path to outputs/recon_* directory")
    args = parser.parse_args()
    res = export_pose_compare(args.work_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
