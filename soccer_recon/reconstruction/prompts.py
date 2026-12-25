"""Compact, schema-enforced VLM prompts shared by Mode 1 (Chat Agent) and Mode 2 (API Pipeline).

Inputs are four compact sheets and one numeric brief per window.
Use absolute source frame IDs throughout, including for poses in overlapping windows.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple


SYSTEM_PROMPT = """You are a 3D sports vision & football ballistics specialist.
Given 4 compact visual sheets (1: overview, 2: 2D ball u/v & height curve, 3: zoomed candidate event crops, 4: side-by-side player image vs projected SMPL-X 3D mesh skeleton comparison) and a compact JSON brief of a monocular soccer clip, output ONE strict JSON object (`vlm_plan.json`) with NO markdown fences outside JSON.

Core physical & visual rules you MUST obey:
1. Image vertical axis `v` points DOWNWARD:
   - A sharp local MAXIMUM of `v(t)` (ball moving down `dv>0` then abruptly up `dv<0`) is a GROUND BOUNCE (`Z=0.11m`) whenever `u(t)` continues smoothly in the SAME direction (only slight turf-friction deceleration, no sudden horizontal reversal/acceleration) and vertical rebound ratio `|dv_out/dv_in| ≈ 0.5-0.85` — EVEN IF a watching/jogging player nearby (`near_player_px ~ 15-35`) caused the heuristic to label it `K:`!
   - A genuine KICK / VOLLEY / TRAP shows an abrupt sustained kink in `u(t)` velocity/direction (or sharp upward acceleration faster than incoming fall) right next to a striking player. Read contact height (`z_est` in meters: ground=0.11, knee=0.5, hip=0.95, chest=1.35, head=1.75) directly from the zoomed crop!
   - On broadcast views, high airborne arcs often cross background players' 2D bboxes (`near_player_px == 0` for 10+ frames) and produce 2-3 px jersey-crossing jitter / false `K:` tags or `auto_passive_proposals` rejections. NEVER split a smooth parabola on `near_player_px == 0` or a candidate `K:` tag alone — require a true sustained velocity/direction kink!
   - GROUND ROLL (Z=0.11 m) needs contact evidence (attached shadow, turf, previous decaying rebounds or feet). A straight image path alone is ambiguous. Cross-check sustained high height_m runs in the brief. If the height signal and image conflict and ground contact is unclear, put that interval in uncertain_height_ranges, omit straight/ground_roll there. Height estimates alone also cannot prove flight.
   - Follow a high cross across windows. Record each visually supported release and next touch in kick_frames with z_est_m at the ball centre. For reception use the actual contact at the hands, head or foot. Leave unseen contacts unknown. Never invent a touch, bounce or apex at an image or window boundary.
   - Keep qualifying visible passive parts as arcs. In skipped_segments use airborne_occlusion for in-frame occlusion, offscreen_high_cross only while outside the image and descent_sparse_observations for sparse sightings on return. Keep visible centres outside offscreen ranges. Mark held balls and throw preparation as active_hold.
2. Passive-motion segmentation for `ball3d Fit-g` physics & micro-bounce cascade:
   - Include in `fitg_segments` ONLY genuine passive free-flight (`"arc"`) or ground-roll (`"straight"`) segments between kicks/bounces that are LONG ENOUGH: duration >= 0.36 s AND >= 8 frames (and >= 2.5 m travel). High-air incoming/outgoing arcs without a ground bounce at one end SHOULD still be included as `"arc"` (the solver handles ungrounded high-air arcs via ray-anchored `g=9.81` + neighbor chaining).
   - SPLIT consecutive bounces into separate `"arc"` segments (Fit-g solves single continuous arcs between ground touches, e.g., `[1196,1206,"arc"]`, `[1206,1219,"arc"]`).
   - Still list ALL visible ground bounces (INCLUDING rapid decaying trailing micro-bounces < 0.36 s, e.g. `[1206, 1219, 1229, 1235, 1240]`) inside `bounce_frames`! The downstream Micro-Bounce Cascade solver automatically solves short bounce-to-bounce hops (`< 0.36 s`) analytically with exact `g=9.81` without needing them in `fitg_segments`.
   - DO NOT include active dribbling, SHORT/RAPID passive bursts (< 0.36 s or < 8 frames), or offscreen/false-positive detections in `fitg_segments`; list them under `skipped_segments`. IMPORTANT: reserve keywords `"offscreen"`, `"outlier"`, `"false"`, `"noise"`, `"spurious"`, `"pre_entry"`, `"post_exit"` in `skipped_segments[].reason` STRICTLY for genuine false-positive/offscreen YOLO detections (the solver hides those frames as `offscreen` and strips 2D obs); for real visible short hops, active touches, or brief player-occlusion gaps where the ball IS in play, use safe reasons like `"short_hop_0.24s"`, `"active_challenge"`, or `"occluded_by_player"` so interior occlusions are smoothly bridged and marked `estimated`!
3. Missed-ball frames:
   - Preserve visible centres on ascent and descent, including overlap frames. Check contacts and the last and first sightings around a gap. Add frame_id, u, v and z_est_m to missed_ball_obs only when YOLO missed a centre identifiable in that frame. Never interpolate an observation across a gap.
4. Team kits (for Solution 2 PBR clothed 3D players):
   - Estimate approximate realistic RGB [0-255] colors from the overview & zoomed crops for `home` (brighter/primary team), `away` (darker/opposing team), `gk` (goalkeeper), and `referee` (official/linesman). Approximate kit colors are sufficient (no fine logos needed).
5. Pure `soccer_yolo` 3D-mesh + original-image player reconstruction (`player_pose_overrides` optional):
   - Stage 4 reconstructs every player's 3D motion strictly from `soccer_yolo`'s authentic 3D mesh (`R_w = R_cam^T @ R_c`, full 21 body rotations `rotvec[1..21]` with per-joint SO(3) glitch despiking, fps-invariant geodesic temporal smoothing, and pelvis-ray image-aligned grounding onto `Z=0` — ZERO YOLO11-Pose and ZERO procedural running-template overwrites).
   - Inspect image #4. Use exact actor IDs. Provide an array per actor with a SEPARATE event for every distinct action. Use absolute source event_frame and specify the striking side only when visible. Use optional start/end for sustained poses, and role ("goalkeeper" or "referee") only when clear. Scoped overrides drive bounded local rotations around the event. Leave uncertain actors out.
     - `mesh_trust`: `0.0`–`0.25` when 3D mesh is broken (rely on image-guided biomechanical pose), `0.35`–`0.6` for mild drift; omit actors whose 3D mesh already matches the image well.
     - `action`: one of `"auto"|"stand"|"walk"|"jog"|"run"|"sprint"|"linesman_flag"|"referee_run"|"kick_left"|"kick_right"|"volley_left"|"volley_right"|"pass_left"|"pass_right"|"gk_ready"|"gk_rush"|"gk_catch"|"gk_dive_left"|"gk_dive_right"|"header"`.
     - `facing`: `"velocity"|"ball"|"left"|"right"|"up"|"down"|"mesh"` (or yaw angle in deg).
     - `upper_body`: `"natural"|"upright"|"upright_arm_right"|"upright_arm_left"|"arm_raised_right"|"arm_raised_left"|"arms_out"`.
     - `event_frame`: integer source frame_id at contact or peak action. Use the same contact frame as in kick_frames.

Output MUST follow this exact JSON structure:
{
  "clip_summary": "1-sentence Chinese summary of the play",
  "kick_frames": [{"frame_id": 1195, "z_est_m": 1.0, "note": "左脚凌空斜传"}],
  "bounce_frames": [1206, 1219, 1229, 1235],
  "ground_roll_ranges": [[1235, 1266]],
  "uncertain_height_ranges": [],
  "fitg_segments": [
    {"start": 1196, "end": 1206, "motion_type": "arc", "reason": "一跳空中飞行(0.40s)"},
    {"start": 1235, "end": 1266, "motion_type": "straight", "reason": "禁区草皮滚球(1.24s)"}
  ],
  "skipped_segments": [
    {"start": 1192, "end": 1195, "reason": "active_kick_contact"},
    {"start": 1230, "end": 1234, "reason": "short_rapid_hop_0.24s"}
  ],
  "missed_ball_obs": [
    {"frame_id": 1194, "u": 420.0, "v": 452.0, "z_est_m": 1.05}
  ],
  "kits": {
    "home": {"label": "主队", "shirt_rgb": [244,246,248], "stripe_style": "vertical|chest_band|shoulders|none", "stripe_rgb": [32,34,38], "shorts_rgb": [244,246,248], "socks_rgb": [244,246,248]},
    "away": {"label": "客队", "shirt_rgb": [28,46,112], "stripe_style": "chest_band", "stripe_rgb": [238,198,36], "shorts_rgb": [24,38,92], "socks_rgb": [24,38,92]},
    "gk": {"label": "门将", "shirt_rgb": [42,46,52], "stripe_style": "shoulders", "stripe_rgb": [165,172,180], "shorts_rgb": [32,34,38], "socks_rgb": [36,38,44]},
    "referee": {"label": "裁判", "shirt_rgb": [208,36,34], "stripe_style": "none", "stripe_rgb": [28,30,34], "shorts_rgb": [28,30,34], "socks_rgb": [28,30,34]}
  },
  "player_pose_overrides": {
    "p4": [{"start": 1194, "end": 1220, "role": "referee", "mesh_trust": 0.10, "action": "linesman_flag", "facing": "velocity", "upper_body": "upright_arm_right", "note": "原图边裁直立持旗向右跑，3D mesh 骨架佝偻异常"}],
    "p2": [{"mesh_trust": 0.35, "action": "volley_left", "facing": "ball", "event_frame": 1195, "note": "左脚抬腿凌空垫传"}]
  },
  "keyframes": [
    {"frame_id": 1195, "label": "起脚传球", "note": "简要中文动作说明"}
  ]
}"""


def build_user_prompt(brief: Dict[str, Any]) -> str:
    """Build text prompt pairing the four visual sheets with `llm_brief.json`."""
    compact_json = json.dumps(brief, ensure_ascii=False, separators=(",", ":"))
    chunk_hint = ""
    if brief.get("num_chunks", 1) > 1:
        cid = brief.get("chunk_id", 1)
        nch = brief.get("num_chunks", 1)
        cfr = brief.get("core_frame_range")
        chunk_hint = (
            f"NOTE: This is Chunk {cid}/{nch} (window {brief.get('frame_range')}, core ownership {cfr}) "
            f"of a longer clip with overlapping boundaries. Annotate ALL events & passive segments visible inside "
            f"this chunk's frame_range accurately (adjacent chunks will be merged seamlessly across the overlap).\n"
        )
    return (
        f"{chunk_hint}"
        "Analyze the attached 4 images (1: overview 3x3 grid, 2: 2D ball u/v & height_m curve with candidate kinks, "
        "3: zoomed crops around candidate events, 4: side-by-side real player image vs projected SMPL-X 3D mesh skeleton) "
        "together with this compact preprocessing brief:\n"
        f"{compact_json}\n\n"
        "Return ONLY valid JSON matching the required `vlm_plan.json` schema (include `player_pose_overrides` for any actor whose 3D mesh clearly conflicts with the real image or performs a key kick/volley/dive)."
    )


REFLECTION_SYSTEM_PROMPT = """Review only the flagged parts of the monocular soccer plan. Return ONE JSON object.
Use the attached event crops and curves when available. Source frame IDs are absolute.
- For high residuals or saturated g on ACCEPTED arcs, check boundaries and strong lateral curve. Use trust_scale 0.25-0.55 for a suspect accepted fit. allow_lateral_spin flags curvature for lower trust.
- A rejected fit has no usable physics samples. Never rescue it by changing trust, inventing ground hits or deleting a genuine arc. Preserve real visible arcs for contact-constrained fallback.
- For roll_height_conflict, check the shadow, feet, bounce history and curve. If the image cannot establish ground contact, put only the disputed interval in uncertain_height_ranges. This releases both straight and ground constraints. Height_m alone is insufficient to declare an arc.
- Leave uncertain changes null. If adjusting a boundary, return the COMPLETE segment/bounce list, retaining all unrelated events. Use no segment overrides when renumbering.
{"diagnosis":"short Chinese diagnosis","updated_fitg_segments":null,"updated_bounce_frames":null,"uncertain_height_ranges":[],"segment_overrides":{}}"""


def build_reflection_prompt(plan: Dict[str, Any], fitg_segments_report: List[Dict[str, Any]]) -> str:
    payload = {
        "current_fitg_segments": plan.get("fitg_segments", []),
        "current_bounce_frames": plan.get("bounce_frames", []),
        "current_ground_roll_ranges": plan.get("ground_roll_ranges", []),
        "contact_heights": [[k["frame_id"], k["z_est_m"]] for k in plan.get("kick_frames", [])],
        "fitg_solver_report": [r for r in fitg_segments_report if needs_review(r)],
    }
    return "Review these motion and depth warnings. Return strict JSON.\n" + json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    )


def needs_review(report: Dict[str, Any]) -> bool:
    return bool(report.get("flag_high_rmse") or report.get("flag_g_saturated")
                or report.get("motion_type") == "rejected" or report.get("flag_roll_height_conflict"))


def _subtract_ranges(start: int, end: int, excluded: List[List[int]]) -> List[Tuple[int, int]]:
    """Keep inclusive subranges outside the excluded intervals."""
    out = []
    for lo, hi in sorted(excluded):
        if hi < start or lo > end:
            continue
        if start < lo:
            out.append((start, lo - 1))
        start = hi + 1
    if start <= end:
        out.append((start, end))
    return out


def pose_events(value: Any) -> List[dict]:
    """Accept a single legacy override or an ordered list of events."""
    return [v for v in (value if isinstance(value, list) else [value]) if isinstance(v, dict)]


def _repair_truncated_json(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort recovery when an open-source VLM hits max_tokens mid-JSON or leaves trailing commas."""
    s = text.strip()
    i0 = s.find("{")
    if i0 < 0:
        return None
    s = s[i0:]
    # Strip trailing commas before } or ]
    s = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Iteratively trim trailing truncated tail back to last safe delimiter and close open brackets
    for _ in range(40):
        # Compute open bracket stack outside strings
        in_str = False
        esc = False
        stack: List[str] = []
        for ch in s:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    stack.append("}")
                elif ch == "[":
                    stack.append("]")
                elif ch in ("}", "]") and stack and stack[-1] == ch:
                    stack.pop()
        cand = re.sub(r",\s*$", "", s.rstrip())
        cand = re.sub(r",\s*([}\]])", r"\1", cand)
        if not in_str:
            closing = "".join(reversed(stack))
            try:
                obj = json.loads(cand + closing)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
        # Cut back to previous newline or comma/brace
        cut = max(s.rfind("\n"), s.rfind(","), s.rfind("}"), s.rfind("]"))
        if cut <= 1:
            break
        s = s[:cut].rstrip()
        if s.endswith(","):
            s = s[:-1].rstrip()
    return None


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from LLM text (strips ```json fences, trailing commas, or truncation)."""
    text = raw_text.replace("<|begin_of_box|>", "").replace("<|end_of_box|>", "").strip()
    if "</think>" in text:
        after = text.split("</think>", 1)[1].strip()
        if "{" in after:
            text = after
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if m:
        candidate = m.group(1).strip()
    else:
        # Handle unclosed ```json fence too
        m2 = re.search(r"```(?:json)?\s*(\{.*)", text, flags=re.DOTALL)
        if m2:
            candidate = m2.group(1).strip()
        else:
            i0 = text.find("{")
            i1 = text.rfind("}")
            candidate = text[i0 : i1 + 1] if (i0 >= 0 and i1 > i0) else text

    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    _TOP_PLAN_KEYS = (
        "fitg_segments",
        "kick_frames",
        "bounce_frames",
        "clip_summary",
        "updated_fitg_segments",
        "uncertain_height_ranges",
        "segment_overrides",
        "ground_roll_ranges",
        "skipped_segments",
        "missed_ball_obs",
        "verdict",
        "issues",
        "segment_adjustments",
    )

    def _plan_hits(d: Any) -> int:
        return sum(1 for k in _TOP_PLAN_KEYS if isinstance(d, dict) and k in d)

    # Scan for the largest valid JSON dict via raw_decode (handles Extra data / multiple {...} blocks)
    dec = json.JSONDecoder()
    best_obj: Optional[Dict[str, Any]] = None
    best_hits = 0
    best_score = -1
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end_idx = dec.raw_decode(text, idx)
            if isinstance(obj, dict):
                # Prefer dicts containing VLM plan keys, breaking ties by character span
                plan_hits = _plan_hits(obj)
                score = plan_hits * 100000 + (end_idx - idx)
                if score > best_score:
                    best_score = score
                    best_hits = plan_hits
                    best_obj = obj
            pos = max(idx + 1, end_idx)
        except Exception:
            pos = idx + 1
    if best_obj is not None and best_hits >= 1:
        return best_obj

    repaired = _repair_truncated_json(candidate)
    if repaired is None or _plan_hits(repaired) == 0:
        rep2 = _repair_truncated_json(text)
        if rep2 is not None and _plan_hits(rep2) >= _plan_hits(repaired):
            repaired = rep2
    if repaired is not None and _plan_hits(repaired) >= 1:
        return repaired
    if best_obj is not None:
        return best_obj
    if repaired is not None:
        return repaired

    # Final attempt raises original json.JSONDecodeError for logging
    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("Parsed VLM plan is not a JSON object")
    return obj


def validate_and_normalize_plan(
    plan: Dict[str, Any],
    *,
    frame_start: int,
    frame_end: int,
    fps: float,
    min_duration_s: float = 0.36,
    min_frames: int = 8,
) -> Dict[str, Any]:
    """Enforce schema invariants, frame bounds, and passive-segment gating on a VLM plan."""
    out: Dict[str, Any] = {
        "clip_summary": str(plan.get("clip_summary") or "单目足球片段 3D 重建"),
        "kick_frames": [],
        "bounce_frames": [],
        "ground_roll_ranges": [],
        "uncertain_height_ranges": [],
        "fitg_segments": [],
        "skipped_segments": [],
        "missed_ball_obs": [],
        "kits": {},
        "player_pose_overrides": {},
        "keyframes": [],
        "segment_overrides": {},
    }

    def _safe_int(val: Any) -> Optional[int]:
        if val is None or isinstance(val, bool):
            return None
        try:
            return int(round(float(val)))
        except (TypeError, ValueError, OverflowError):
            return None

    def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
        if val is None or isinstance(val, bool):
            return default
        try:
            f = float(val)
            return f if math.isfinite(f) else default
        except (TypeError, ValueError, OverflowError):
            return default

    def _items(key: str) -> list:
        value = plan.get(key)
        return value if isinstance(value, list) else []

    overrides = plan.get("segment_overrides")
    for sid, value in (overrides.items() if isinstance(overrides, dict) else []):
        if str(sid).isdigit() and isinstance(value, dict):
            trust = _safe_float(value.get("trust_scale"), 1.0)
            out["segment_overrides"][str(sid)] = {
                "trust_scale": max(0.0, min(1.0, trust)),
                "allow_lateral_spin": value.get("allow_lateral_spin") is True,
            }

    for k in _items("kick_frames"):
        if isinstance(k, dict) and "frame_id" in k:
            fid = _safe_int(k.get("frame_id"))
            if fid is not None and frame_start <= fid <= frame_end:
                z_val = _safe_float(k.get("z_est_m"), 0.5)
                out["kick_frames"].append(
                    {
                        "frame_id": fid,
                        "z_est_m": float(max(0.11, min(4.0, z_val if z_val is not None else 0.5))),
                        "note": str(k.get("note") or "触球/传球"),
                    }
                )
        else:
            fid = _safe_int(k)
            if fid is not None and frame_start <= fid <= frame_end:
                out["kick_frames"].append({"frame_id": fid, "z_est_m": 0.5, "note": "触球/传球"})

    b_set = set()
    for b in _items("bounce_frames"):
        bf = _safe_int(b.get("frame_id") if isinstance(b, dict) else b)
        if bf is not None and frame_start <= bf <= frame_end:
            b_set.add(bf)
    out["bounce_frames"] = sorted(b_set)

    for name in ("uncertain_height_ranges", "ground_roll_ranges"):
        for rr in _items(name):
            if not isinstance(rr, (list, tuple)) or len(rr) != 2:
                continue
            r0, r1 = _safe_int(rr[0]), _safe_int(rr[1])
            if r0 is None or r1 is None:
                continue
            s, e = max(frame_start, r0), min(frame_end, r1)
            if s > e:
                continue
            if name == "uncertain_height_ranges":
                out[name].append([s, e])
            else:
                out[name].extend([a, b] for a, b in _subtract_ranges(s, e, out["uncertain_height_ranges"]) if b > a)

    for sk in _items("skipped_segments"):
        if isinstance(sk, dict) and "start" in sk and "end" in sk:
            s0, e0 = _safe_int(sk.get("start")), _safe_int(sk.get("end"))
            if s0 is not None and e0 is not None and max(frame_start, s0) <= min(frame_end, e0):
                out["skipped_segments"].append(
                    {
                        "start": max(frame_start, s0),
                        "end": min(frame_end, e0),
                        "reason": str(sk.get("reason") or "short_or_active"),
                    }
                )

    # A contradictory active or hidden interval must also be excluded on a re-merge.
    block_fit = [[sk["start"], sk["end"]] for sk in out["skipped_segments"]
                 if any(token in sk["reason"].lower() for token in
                        ("active", "dribbl", "hold", "offscreen", "outlier", "false", "noise", "spurious", "pre_entry", "post_exit"))]
    # Gate fitg_segments strictly against user's passive-duration rule (>= min_duration_s & >= min_frames)
    for seg in _items("fitg_segments"):
        if not isinstance(seg, dict) or "start" not in seg or "end" not in seg:
            continue
        s0, e0 = _safe_int(seg.get("start")), _safe_int(seg.get("end"))
        if s0 is None or e0 is None:
            continue
        s = max(frame_start, s0)
        e = min(frame_end, e0)
        mtype = str(seg.get("motion_type", "arc")).lower()
        if mtype not in ("arc", "straight") or e < s:
            continue
        excluded = block_fit + (out["uncertain_height_ranges"] if mtype == "straight" else [])
        pivots = b_set | {k["frame_id"] for k in out["kick_frames"]}
        for lo, hi in _subtract_ranges(s, e, excluded):
            edges = [lo, *sorted(f for f in pivots if lo < f < hi), hi]
            for a, b in zip(edges, edges[1:]):
                dur_s = (b - a) / max(fps, 1.0)
                if b - a + 1 < min_frames or dur_s < min_duration_s - 1e-6:
                    out["skipped_segments"].append(
                        {"start": a, "end": b, "reason": f"auto_gated_short ({dur_s:.2f}s)"}
                    )
                    continue
                out["fitg_segments"].append(
                    {"start": a, "end": b, "motion_type": mtype, "reason": str(seg.get("reason") or f"passive_{mtype}")}
                )
    out["fitg_segments"].sort(key=lambda x: (x["start"], x["end"]))

    for obs in _items("missed_ball_obs"):
        if isinstance(obs, dict) and all(k in obs for k in ("frame_id", "u", "v")):
            fid = _safe_int(obs.get("frame_id"))
            u_val = _safe_float(obs.get("u"))
            v_val = _safe_float(obs.get("v"))
            if fid is not None and u_val is not None and v_val is not None and frame_start <= fid <= frame_end:
                z_val = _safe_float(obs.get("z_est_m"), 0.6)
                out["missed_ball_obs"].append(
                    {
                        "frame_id": fid,
                        "u": u_val,
                        "v": v_val,
                        "z_est_m": float(max(0.11, min(15.0, z_val if z_val is not None else 0.6))),
                    }
                )

    default_kits = {
        "home": {"label": "主队", "shirt_rgb": [240, 242, 246], "stripe_style": "none", "stripe_rgb": [32, 34, 38], "shorts_rgb": [240, 242, 246], "socks_rgb": [240, 242, 246]},
        "away": {"label": "客队", "shirt_rgb": [32, 54, 118], "stripe_style": "none", "stripe_rgb": [235, 200, 42], "shorts_rgb": [28, 44, 96], "socks_rgb": [28, 44, 96]},
        "gk": {"label": "门将", "shirt_rgb": [46, 52, 60], "stripe_style": "shoulders", "stripe_rgb": [170, 178, 186], "shorts_rgb": [34, 38, 44], "socks_rgb": [38, 42, 48]},
        "referee": {"label": "裁判", "shirt_rgb": [208, 38, 36], "stripe_style": "none", "stripe_rgb": [28, 30, 34], "shorts_rgb": [28, 30, 34], "socks_rgb": [28, 30, 34]},
    }
    raw_kits = plan.get("kits") if isinstance(plan.get("kits"), dict) else {}

    def _rgb(val: Any, fallback: List[int]) -> List[int]:
        if isinstance(val, (list, tuple)) and len(val) == 3:
            nums = [_safe_float(c) for c in val]
            if all(c is not None for c in nums):
                return [int(max(0, min(255, round(c)))) for c in nums]
        return list(fallback)

    for kname, dflt in default_kits.items():
        rk = raw_kits.get(kname) if isinstance(raw_kits.get(kname), dict) else {}
        style = str(rk.get("stripe_style", dflt["stripe_style"])).lower()
        if style not in ("vertical", "chest_band", "shoulders", "none"):
            style = "none"
        out["kits"][kname] = {
            "label": str(rk.get("label") or dflt["label"]),
            "shirt_rgb": _rgb(rk.get("shirt_rgb"), dflt["shirt_rgb"]),
            "stripe_style": style,
            "stripe_rgb": _rgb(rk.get("stripe_rgb"), dflt["stripe_rgb"]),
            "shorts_rgb": _rgb(rk.get("shorts_rgb"), dflt["shorts_rgb"]),
            "socks_rgb": _rgb(rk.get("socks_rgb"), dflt["socks_rgb"]),
        }

    raw_po = plan.get("player_pose_overrides") if isinstance(plan.get("player_pose_overrides"), dict) else {}
    for aid, raw in raw_po.items():
        events = []
        for pov in pose_events(raw):
            clean_ov: Dict[str, Any] = {}
            mt_val = _safe_float(pov.get("mesh_trust"))
            if mt_val is not None:
                clean_ov["mesh_trust"] = round(float(max(0.0, min(1.0, mt_val))), 2)
            if pov.get("action"):
                clean_ov["action"] = str(pov["action"]).strip().lower()
            if pov.get("facing") is not None:
                clean_ov["facing"] = str(pov["facing"]).strip().lower()
            if pov.get("upper_body"):
                clean_ov["upper_body"] = str(pov["upper_body"]).strip().lower()
            lo = _safe_int(pov.get("start", frame_start))
            hi = _safe_int(pov.get("end", frame_end))
            if lo is None or hi is None:
                continue
            lo, hi = max(frame_start, lo), min(frame_end, hi)
            ef = _safe_int(pov.get("event_frame"))
            if hi < lo or (pov.get("event_frame") is not None and (ef is None or not lo <= ef <= hi)):
                continue
            if ef is not None:
                clean_ov["event_frame"] = ef
            if "start" in pov or "end" in pov:
                clean_ov.update(start=lo, end=hi)
            if pov.get("role") in ("goalkeeper", "referee"):
                clean_ov["role"] = pov["role"]
            if pov.get("note"):
                clean_ov["note"] = str(pov["note"])
            if clean_ov:
                events.append(clean_ov)
        if events:
            out["player_pose_overrides"][str(aid).strip()] = events if isinstance(raw, list) else events[0]

    for kf in _items("keyframes"):
        if isinstance(kf, dict) and "frame_id" in kf:
            fid = _safe_int(kf.get("frame_id"))
            if fid is not None and frame_start <= fid <= frame_end:
                out["keyframes"].append(
                    {
                        "frame_id": fid,
                        "label": str(kf.get("label") or f"帧 {fid}"),
                        "note": str(kf.get("note") or ""),
                    }
                )
    out["keyframes"].sort(key=lambda x: x["frame_id"])
    return out


def merge_chunk_plans(
    chunk_plans: List[Dict[str, Any]],
    chunk_specs: List[Dict[str, Any]],
    *,
    frame_start: int,
    frame_end: int,
    fps: float,
    min_duration_s: float = 0.36,
    min_frames: int = 8,
) -> Dict[str, Any]:
    """Deterministically stitch per-chunk `vlm_plan` dicts across overlapping sliding windows.

    Handles:
      - Deduplication of kicks, bounces, missed-ball obs & keyframes inside overlap regions (preferring core ownership).
      - Seamless cross-boundary stitching of continuous arcs / ground rolls that straddle a chunk edge without
        accidentally merging two separate arcs separated by a bounce or kick.
      - Median RGB consensus for team kits across the full clip.
    """
    if not chunk_plans:
        return validate_and_normalize_plan({}, frame_start=frame_start, frame_end=frame_end, fps=fps)
    if len(chunk_plans) == 1:
        return validate_and_normalize_plan(
            chunk_plans[0], frame_start=frame_start, frame_end=frame_end, fps=fps,
            min_duration_s=min_duration_s, min_frames=min_frames,
        )

    # Normalize each chunk within its own window first
    norm_chunks: List[Tuple[Dict[str, Any], int, int, int, int]] = []
    for plan_c, spec_c in zip(chunk_plans, chunk_specs):
        ws, we = int(spec_c["frame_range"][0]), int(spec_c["frame_range"][1])
        cfr = spec_c.get("core_frame_range") or [ws, we]
        cs, ce = int(cfr[0]), int(cfr[1])
        # Allow slightly shorter edge segments inside a chunk (they may stitch across boundary to >= min_duration_s!)
        np_c = validate_and_normalize_plan(
            plan_c, frame_start=ws, frame_end=we, fps=fps,
            min_duration_s=0.16, min_frames=4,
        )
        norm_chunks.append((np_c, ws, we, cs, ce))

    def _priority(fid: int, ws: int, we: int, cs: int, ce: int) -> Tuple[int, int]:
        in_core = 1 if (cs <= fid <= ce) else 0
        edge_dist = min(fid - ws, we - fid)
        return (in_core, edge_dist)

    dedup_tol = max(2, int(round(0.12 * fps)))

    # 1. Merge kicks (cluster within dedup_tol frames, keep highest core/interior priority)
    raw_kicks: List[Tuple[int, Tuple[int, int], Dict[str, Any]]] = []
    for np_c, ws, we, cs, ce in norm_chunks:
        for k in np_c["kick_frames"]:
            fid = int(k["frame_id"])
            raw_kicks.append((fid, _priority(fid, ws, we, cs, ce), k))
    raw_kicks.sort(key=lambda x: x[0])
    merged_kicks: List[Dict[str, Any]] = []
    i = 0
    while i < len(raw_kicks):
        j = i + 1
        while j < len(raw_kicks) and raw_kicks[j][0] - raw_kicks[j - 1][0] <= dedup_tol:
            j += 1
        best = max(raw_kicks[i:j], key=lambda x: x[1])
        merged_kicks.append(best[2])
        i = j

    # 2. Merge bounces (cluster within dedup_tol frames)
    raw_bounces: List[Tuple[int, Tuple[int, int]]] = []
    for np_c, ws, we, cs, ce in norm_chunks:
        for bf in np_c["bounce_frames"]:
            raw_bounces.append((int(bf), _priority(int(bf), ws, we, cs, ce)))
    raw_bounces.sort(key=lambda x: x[0])
    merged_bounces: List[int] = []
    i = 0
    while i < len(raw_bounces):
        j = i + 1
        while j < len(raw_bounces) and raw_bounces[j][0] - raw_bounces[j - 1][0] <= dedup_tol:
            j += 1
        best = max(raw_bounces[i:j], key=lambda x: x[1])
        merged_bounces.append(best[0])
        i = j

    event_splits = set(merged_bounces) | {int(k["frame_id"]) for k in merged_kicks}

    # 3. Merge ground_roll_ranges (union overlapping/adjacent <= 3 frames)
    raw_rolls = sorted(
        (int(rr[0]), int(rr[1]))
        for np_c, _, _, _, _ in norm_chunks
        for rr in np_c["ground_roll_ranges"]
    )
    merged_rolls: List[List[int]] = []
    for s, e in raw_rolls:
        if merged_rolls and s <= merged_rolls[-1][1] + 3:
            merged_rolls[-1][1] = max(merged_rolls[-1][1], e)
        else:
            merged_rolls.append([s, e])

    # 4. Stitch `fitg_segments` seamlessly across overlapping boundaries
    raw_segs: List[Dict[str, Any]] = []
    for np_c, ws, we, cs, ce in norm_chunks:
        for seg in np_c["fitg_segments"]:
            raw_segs.append(
                {
                    "start": int(seg["start"]),
                    "end": int(seg["end"]),
                    "motion_type": str(seg["motion_type"]),
                    "reason": str(seg.get("reason") or ""),
                    "_ws": ws,
                    "_we": we,
                    "_cs": cs,
                    "_ce": ce,
                }
            )
    raw_segs.sort(key=lambda x: (x["start"], -x["end"]))

    merged_segs: List[Dict[str, Any]] = []
    for seg in raw_segs:
        if not merged_segs:
            merged_segs.append(dict(seg))
            continue
        prev = merged_segs[-1]
        # Disjoint with gap > 2 frames
        if seg["start"] > prev["end"] + 2:
            merged_segs.append(dict(seg))
            continue

        # Overlapping or touching segments from adjacent chunks!
        u_s = min(prev["start"], seg["start"])
        u_e = max(prev["end"], seg["end"])
        same_type = (prev["motion_type"] == seg["motion_type"])
        interior_events = [e for e in event_splits if (u_s + 2) <= e <= (u_e - 2)]

        if same_type and not interior_events:
            # Same continuous passive arc or ground roll crossing a chunk boundary -> fuse!
            prev["start"] = u_s
            prev["end"] = u_e
            if seg["reason"] and seg["reason"] not in prev["reason"]:
                prev["reason"] = f"{prev['reason']} + {seg['reason']}" if prev["reason"] else seg["reason"]
            prev["_we"] = max(prev["_we"], seg["_we"])
            prev["_ce"] = max(prev["_ce"], seg["_ce"])
        else:
            # Separate motions or separated by an event: split cleanly at an event inside overlap if present
            ov_s, ov_e = max(prev["start"], seg["start"]), min(prev["end"], seg["end"])
            ov_events = [e for e in sorted(event_splits) if ov_s <= e <= ov_e]
            if ov_events:
                cut = ov_events[0]
                prev["end"] = cut
                seg_copy = dict(seg)
                seg_copy["start"] = cut
                if seg_copy["end"] > seg_copy["start"]:
                    merged_segs.append(seg_copy)
            else:
                # One chunk's truncated edge fragment overlapped a longer interior segment: keep longer / trim at midpoint
                if seg["start"] >= prev["start"] and seg["end"] <= prev["end"]:
                    continue  # fully contained inside prev
                mid = (ov_s + ov_e) // 2
                prev["end"] = mid
                seg_copy = dict(seg)
                seg_copy["start"] = mid
                if seg_copy["end"] > seg_copy["start"]:
                    merged_segs.append(seg_copy)

    clean_segs = [
        {"start": s["start"], "end": s["end"], "motion_type": s["motion_type"], "reason": s["reason"]}
        for s in merged_segs
    ]

    # 5. Merge skipped_segments (drop chunk-edge short-clip artifacts that got merged into valid fitg_segments)
    outlier_kw = ("offscreen", "outlier", "false", "noise", "spurious", "pre_entry", "post_exit")
    merged_skips: List[Dict[str, Any]] = []
    for np_c, _, _, _, _ in norm_chunks:
        for sk in np_c["skipped_segments"]:
            s_k, e_k = int(sk["start"]), int(sk["end"])
            rsn = str(sk.get("reason") or "")
            is_outlier = any(kw in rsn.lower() for kw in outlier_kw)
            if not is_outlier:
                # Skip if >50% covered by a merged valid fitg_segment
                covered = 0
                for ms in clean_segs:
                    ov = max(0, min(e_k, ms["end"]) - max(s_k, ms["start"]) + 1)
                    covered += ov
                if covered > 0.5 * max(1, e_k - s_k + 1):
                    continue
            merged_skips.append({"start": s_k, "end": e_k, "reason": rsn})
    merged_skips.sort(key=lambda x: (x["start"], x["end"]))

    # 6. Merge missed_ball_obs (prefer core ownership on duplicate frame_ids)
    obs_best: Dict[int, Tuple[Tuple[int, int], Dict[str, Any]]] = {}
    for np_c, ws, we, cs, ce in norm_chunks:
        for obs in np_c["missed_ball_obs"]:
            fid = int(obs["frame_id"])
            pr = _priority(fid, ws, we, cs, ce)
            if fid not in obs_best or pr > obs_best[fid][0]:
                obs_best[fid] = (pr, obs)
    merged_obs = [obs_best[f][1] for f in sorted(obs_best.keys())]

    # 7. Merge team kits via median RGB & majority stripe_style
    merged_kits: Dict[str, Any] = {}
    for kname in ("home", "away", "gk", "referee"):
        entries = [np_c["kits"][kname] for np_c, _, _, _, _ in norm_chunks if kname in np_c["kits"]]
        if not entries:
            continue
        styles = [e["stripe_style"] for e in entries]
        best_style = max(styles, key=styles.count)
        kit_m: Dict[str, Any] = {"label": entries[0]["label"], "stripe_style": best_style}
        for ckey in ("shirt_rgb", "stripe_rgb", "shorts_rgb", "socks_rgb"):
            vals = [e[ckey] for e in entries]
            kit_m[ckey] = [int(sorted(v[ch] for v in vals)[len(vals) // 2]) for ch in range(3)]
        merged_kits[kname] = kit_m

    # 7b. Preserve separate actions for each actor, deduplicating only across overlapping windows.
    matched: Dict[str, list] = {}
    for np_c, ws, we, cs, ce in norm_chunks:
        for aid, raw in np_c["player_pose_overrides"].items():
            kept = matched.setdefault(aid, [])
            for event in pose_events(raw):
                ef = event.get("event_frame")
                if ef is None:
                    lo, hi = max(cs, event.get("start", ws)), min(ce, event.get("end", we))
                    if lo <= hi:
                        kept.append((ws, we, (1, 0), dict(event, start=lo, end=hi)))
                    continue
                pr = _priority(ef, ws, we, cs, ce)
                for j, (prev_ws, prev_we, prev_pr, prev_event) in enumerate(kept):
                    prev_fid = prev_event.get("event_frame")
                    if (prev_ws == ws or prev_fid is None or abs(prev_fid - ef) > dedup_tol
                            or not (prev_ws <= ef <= prev_we and ws <= prev_fid <= we)):
                        continue
                    if pr > prev_pr:
                        kept[j] = (ws, we, pr, event)
                    break
                else:
                    kept.append((ws, we, pr, event))
    merged_po = {
        aid: sorted((row[3] for row in rows), key=lambda v: v.get("event_frame", v.get("start")))
        for aid, rows in matched.items() if rows
    }
    uncertain = [[max(cs, lo), min(ce, hi)] for c, _, _, cs, ce in norm_chunks
                 for lo, hi in c["uncertain_height_ranges"] if max(cs, lo) <= min(ce, hi)]

    # 8. Merge keyframes (deduplicate within 0.2s, preferring core)
    kf_tol = max(4, int(round(0.20 * fps)))
    raw_kfs: List[Tuple[int, Tuple[int, int], Dict[str, Any]]] = []
    for np_c, ws, we, cs, ce in norm_chunks:
        for kf in np_c["keyframes"]:
            fid = int(kf["frame_id"])
            raw_kfs.append((fid, _priority(fid, ws, we, cs, ce), kf))
    raw_kfs.sort(key=lambda x: x[0])
    merged_kfs: List[Dict[str, Any]] = []
    i = 0
    while i < len(raw_kfs):
        j = i + 1
        while j < len(raw_kfs) and raw_kfs[j][0] - raw_kfs[j - 1][0] <= kf_tol:
            j += 1
        best = max(raw_kfs[i:j], key=lambda x: x[1])
        merged_kfs.append(best[2])
        i = j

    # 9. Combine summaries
    summaries = [np_c["clip_summary"].strip("。 ") for np_c, _, _, _, _ in norm_chunks if np_c.get("clip_summary")]
    clip_summary = "；".join(summaries) + ("。" if summaries else "")

    merged_raw = {
        "clip_summary": clip_summary,
        "kick_frames": merged_kicks,
        "bounce_frames": merged_bounces,
        "ground_roll_ranges": merged_rolls,
        "uncertain_height_ranges": uncertain,
        "fitg_segments": clean_segs,
        "skipped_segments": merged_skips,
        "missed_ball_obs": merged_obs,
        "kits": merged_kits,
        "player_pose_overrides": merged_po,
        "keyframes": merged_kfs,
    }
    return validate_and_normalize_plan(
        merged_raw,
        frame_start=frame_start,
        frame_end=frame_end,
        fps=fps,
        min_duration_s=min_duration_s,
        min_frames=min_frames,
    )


def apply_reflection(plan, reply, reports, *, frame_start, frame_end, fps):
    """Apply a conservative review patch to a normalized plan, shared by Chat and API.

    Truncated model replies must not erase unrelated segments. Clip height releases to
    actual warnings. IDs refer to fitted segments, so invalidate overrides after recutting.
    """
    flagged = [r for r in reports if needs_review(r)]
    if not flagged:
        return plan

    def normalize(obj):
        return validate_and_normalize_plan(obj, frame_start=frame_start, frame_end=frame_end, fps=fps)

    def nearby(fid):
        return any(a - 3 <= fid <= b + 3 for a, b in (r["frames"] for r in flagged))

    proposal = dict(plan)
    updates = reply.get("updated_fitg_segments")
    if isinstance(updates, list) and updates:
        segments = normalize({"fitg_segments": updates})["fitg_segments"]
        # Accept only small boundary edits. A plan rewrite requires a new visual review.
        if len(segments) == len(plan["fitg_segments"]) and all(
            new["motion_type"] == old["motion_type"] and all(
                new[k] == old[k] or (nearby(old[k]) and abs(new[k] - old[k]) <= 3)
                for k in ("start", "end"))
            for new, old in zip(segments, plan["fitg_segments"])
        ):
            proposal["fitg_segments"] = segments
    updates = reply.get("updated_bounce_frames")
    if isinstance(updates, list) and updates:
        bounces = normalize({"bounce_frames": updates})["bounce_frames"]
        if len(bounces) == len(plan["bounce_frames"]) and all(
            a == b or (nearby(a) and abs(a - b) <= 3) for a, b in zip(plan["bounce_frames"], bounces)
        ):
            proposal["bounce_frames"] = bounces
            # A moved bounce shared by adjacent arcs must move both boundaries.
            moves = {old: new for old, new in zip(plan["bounce_frames"], bounces) if old != new}
            proposal["fitg_segments"] = [
                dict(seg, start=moves.get(seg["start"], seg["start"]), end=moves.get(seg["end"], seg["end"]))
                for seg in proposal["fitg_segments"]
            ]
    checked = normalize(proposal)
    segments = checked["fitg_segments"]
    if (len(segments) != len(plan["fitg_segments"])
            or any(left["end"] > right["start"] for left, right in zip(segments, segments[1:]))):
        # A one-frame edit can drop a legal arc under the duration threshold.
        proposal = dict(plan)
    releases = list(plan["uncertain_height_ranges"])
    requested = reply.get("uncertain_height_ranges")
    if isinstance(requested, list):
        for lo, hi in normalize({"uncertain_height_ranges": requested})["uncertain_height_ranges"]:
            for report in flagged:
                for run in report.get("height_evidence", []):
                    a, b = run["frames"]
                    if max(a, lo) <= min(b, hi):
                        releases.append([max(a, lo), min(b, hi)])
    proposal["uncertain_height_ranges"] = releases
    result = normalize(proposal)

    def boundaries(obj):
        return [(s["start"], s["end"]) for s in obj["fitg_segments"]]

    if boundaries(result) != boundaries(plan) or result["bounce_frames"] != plan["bounce_frames"]:
        result["segment_overrides"] = {}
    else:
        acceptable = {str(r["segment_id"]) for r in flagged if r["motion_type"] == "arc"}
        for sid, ov in normalize({"segment_overrides": reply.get("segment_overrides")})["segment_overrides"].items():
            if sid in acceptable:
                result["segment_overrides"][sid] = ov
    return result
