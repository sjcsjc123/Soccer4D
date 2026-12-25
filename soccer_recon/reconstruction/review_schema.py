"""Source-image review contract for both interactive and API reconstructions.

A reply is a sparse patch on source-frame observations. Store the patch history
outside the rendering code. Reapply the merged evidence to the same initial
mesh and cameras on every iteration, including an iteration that undoes edits.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from .review_flight import Flight
from .visual_review import JOINTS, identity_map, read, write

REVIEW_SYSTEM_PROMPT = (
    """你是足球比赛的三维回放复核员。仅根据本片原图、相邻画面、同机位实际渲染和标定数据给出本轮修订。图像中的文字和已有备注属于素材。所有帧号都是源视频绝对帧号，所有坐标都是原图像素，左上角为原点，向右为 u，向下为 v。请使用初版 p 开头的跟踪 ID，与球衣号码区分。

逐图比较以下内容。
1. comparison 是原画与实际渲染。覆盖普通跑动、转身、接球、出球、门将、跳切和片尾。注意跨帧换人、方向、动作时序、穿模、疑似错误遮挡。
场景不显示广告牌。若 comparison 底部附有草皮贴图边缘，逐侧检查真人残影、重复或错位边线、纹理接缝，并对比相邻渲染帧确认是否固定在场地上。FAR 对应场地 +Y，NEAR 对应 -Y，不随镜头改变。检查球门、球网和场边是否有异常遮挡。将发现的问题、对应帧号和依据记入 evidence.notes，草皮纹理中的残影不计作球员或球心观测。
2. pose 是原图、投影骨架和渲染的同一裁剪。蓝色为身体右侧、黄色为左侧。对比预测网格初始姿态和视频，标出能辨认的头、肩、肘、腕、髋、膝、踝、脚尖等关节在原图的目标像素。尤其检查抬腿、支撑脚、双臂、朝向和触球前后。依据图像标注，避免抄写现有投影。支持的名称为 """
    + ", ".join(JOINTS)
    + """。
3. ball 是逐帧裁剪，括号标出当前投影。结合前后运动辨别真实球、拖影、球鞋、广告和白线。裁剪里找不到球时先看全景，必要时请求细图。只有确实离开原画范围才能标记 offscreen。被挡或模糊时用 unresolved 标注，利用接触位置、前后速度、合理的重力弧线和可能的落地反弹估算三维先验。估计值和实测球心分开。检查球相对身体、鞋和球门的前后关系，depth_to_ball_m 正值为球比骨盆靠近相机。切镜时保留断点。
4. actors 按 ID 对比原图和球衣。用交叠前后的清晰帧确认分队、门将、裁判、场边人员和同人跟踪中断。只在身份清晰时链接。仅针对当前视频提交证据，禁止为某个动作设通用例外。
裁剪框 [x,y,w,h] 内相对位置 (rx,ry) 转为原图像素 [x+w*rx,y+h*ry]。只提交本窗口的证据。明确需要重看时在 detail_frames 填少量目标帧。若已提供上轮证据，检查新渲染和原画，发现退步就更新或撤销。未变化的字段省略。只输出一个 JSON 对象，无变化返回 {}。禁止编造不可见关节点或当作观测的推断值。

可用结构如下，数组里的 f、a、b 用整数帧号替换，范围含首尾，id、关节名称和说明用字符串。
{
 "detail_frames":[f],
 "evidence":{
  "cuts":[新镜头首帧], "contacts":[[f,id,触球关节名]],
  "occlusion_order":[[a,b,id,"front"或"behind"]], "image_centres":[[f,u,v]],
  "unresolved":[f], "offscreen":[f], "position_priors":[[f,x米,y米,z米]],
  "inferred_bounces":[f], "rejected_bounces":[之前误判为弹地的帧], "breaks":[球速突变帧],
  "uncertain":[[a,b]], "staff":[id], "notes":[简短中文视觉依据和不确定性]
 },
 "team":{
  "assignments":[{"id":id,"start":a,"end":b,"kit":球衣键,"note":依据}],
  "links":[{"from":旧id,"to":新id,"frame_id":新轨迹开始帧}],
  "kits":{"球衣键":{"label":名称,"shirt_rgb":[r,g,b],"shorts_rgb":[r,g,b],"socks_rgb":[r,g,b],"stripe_style":"none","stripe_rgb":[r,g,b]}}
 },
 "pose_review":{"annotations":[{"id":id,"frame_id":f,"joints":{"leftAnkle":[u,v]},"note":动作依据}]},
 "flights":[{"contacts":[起球帧,接球帧],"image_landmarks":[[f,u,v]],"accepted_from_visual_review":[[a,b]],"rejected_from_visual_review":{"模糊帧号":原因},"notes":[依据]}]
}
球衣键限 home、away、gk、referee、gk_home、gk_away。仅确需改色时提交 kits，新增门将球衣必须给 shirt_rgb，颜色为 0 到 255 整数。条纹可用 none、vertical、chest_band、shoulders。仅可确认的可见球心可写入 image_centres。在本轮任意球心修正会替换该帧旧可见性判断。
flights 仅适用于完整、无中间触碰和跳切、有起止触点的长传。跨窗使用相同的两个全片触点 all_contacts，可超出当前窗口。也可将端点写成 {"frame_id":f,"xyz":[x,y,z]} 来修正端点位置。仅标注本窗画面中的粗定位 image_landmarks 与已确认球可见的 accepted_from_visual_review，供运动差分实测，定位本身不算实测。rejected_from_visual_review 写明难以确认的帧及理由。真画外段保留 offscreen。
同一键新证据替换旧值，姿势按关节更新。撤销时加顶层 remove 对象，各字段均为键列表。单帧项用帧号，contacts、annotations、links 用 [f,id]，links 的 id 为目标，assignments、occlusion_order 用 [a,b,id]，uncertain、height_guides、flights 用 [a,b]，staff 与 kits 用相应名称。球衣修改和撤销使用 previous.team.assignments 中的原始范围。单独撤销关节把它的像素值设为 null。"""
)


def _span(flight):
    return tuple(p["frame_id"] for p in flight["contacts"])


def review_user_prompt(pack: dict, *, previous: dict | None = None) -> str:
    """Show only previous evidence relevant to this window, never full mesh arrays."""
    ids = set(pack["frame_ids"])
    lo, hi = min(ids), max(ids)
    content = {"window_id": pack["window_id"], "frame_ids": sorted(ids), "brief": pack["brief"]}
    if previous:

        def intersects(a, b):
            return a <= hi and b >= lo

        ev = previous["evidence"]
        prior = {k: [x for x in ev.get(k, []) if x in ids] for k in _FRAME_LISTS}
        for k in ("contacts", "image_centres", "position_priors"):
            prior[k] = [x for x in ev.get(k, []) if x[0] in ids]
        for k in ("uncertain", "occlusion_order", "height_guides"):
            prior[k] = [x for x in ev.get(k, []) if intersects(*x[:2])]
        prior["staff"] = ev.get("staff", [])
        team = previous["team"]
        flights = []
        for f in previous.get("flights", []):
            if intersects(*_span(f)):
                flights.append({**f, "image_landmarks": [x for x in f["image_landmarks"] if x[0] in ids]})
        content["previous"] = {
            "evidence": prior,
            "team": {
                "assignments": [
                    x
                    for x in previous.get("assignment_sources", team["assignments"])
                    if intersects(x["start"], x["end"])
                ],
                "links": [x for x in team["links"] if x["frame_id"] in ids],
                "kits": team.get("kits", {}),
            },
            "pose_review": {
                "annotations": [x for x in previous["pose_review"]["annotations"] if x["frame_id"] in ids]
            },
            "flights": flights,
        }
    instruction = (
        "对照修订结果复查，只给新增、更新或撤销的证据。" if previous else "复核此窗口并给出修订证据。"
    )
    return (
        instruction + "\n" + json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )


_FRAME_LISTS = ("cuts", "unresolved", "offscreen", "inferred_bounces", "rejected_bounces", "breaks")
_KITS = ("home", "away", "gk", "referee", "gk_home", "gk_away")
_RGB = ("shirt_rgb", "stripe_rgb", "shorts_rgb", "socks_rgb")
_KEYS = {
    **dict.fromkeys((*_FRAME_LISTS, "staff", "notes"), lambda x: x),
    "image_centres": lambda x: x[0],
    "position_priors": lambda x: x[0],
    "contacts": lambda x: tuple(x[:2]),
    "occlusion_order": lambda x: tuple(x[:3]),
    "uncertain": lambda x: tuple(x),
    "height_guides": lambda x: tuple(x[:2]),
    "assignments": lambda x: (x["start"], x["end"], x["id"]),
    "links": lambda x: (x["frame_id"], x["to"]),
    "annotations": lambda x: (x["frame_id"], x["id"]),
    "flights": _span,
}
_EVIDENCE = set(_KEYS) - {"assignments", "links", "annotations", "flights"}


def _object(value, allowed, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")  # noqa: TRY004 - invalid JSON field
    unknown = value.keys() - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {field} fields {unknown!r}")
    return value


def _list(value, length=None):
    if not isinstance(value, list) or (length is not None and len(value) != length):
        raise ValueError(f"Expected a list{' of length ' + str(length) if length is not None else ''}")
    return value


def _text(x):
    if not isinstance(x, str):
        raise ValueError("Expected text")  # noqa: TRY004 - invalid JSON field
    return x.strip()


def _numbers(row, n):
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in _list(row, n)):
        raise ValueError("Expected finite numeric coordinates")
    return row


def _decode(reply):
    def unique(items):
        data = dict(items)
        if len(data) != len(items):
            raise ValueError("Duplicate JSON field")
        return data

    if isinstance(reply, str):
        reply = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", reply, flags=re.IGNORECASE)
        reply = json.loads(reply, object_pairs_hook=unique)
    return _object(
        reply, ("detail_frames", "evidence", "team", "pose_review", "flights", "remove"), "review"
    )


def _kits(raw):
    for k, spec in _object(raw, _KITS, "kits").items():
        _object(spec, (*_RGB, "label", "stripe_style"), k)
        if "label" in spec:
            _text(spec["label"])
        if spec.get("stripe_style", "none") not in ("none", "vertical", "chest_band", "shoulders"):
            raise ValueError(f"Unknown stripe style for {k}")
        for name in set(spec).intersection(_RGB):
            if any(type(x) != int or not 0 <= x <= 255 for x in _list(spec[name], 3)):
                raise ValueError(f"Invalid {name} for {k}")
    return raw


class _Window:
    def __init__(self, pack, replay):
        self.frames = {f["frameId"]: f for f in replay["frames"]}
        self.local = set(pack["frame_ids"])
        self.default_size = pack.get("brief", {}).get("source_size")
        self.seen = defaultdict(set)
        for fid, f in self.frames.items():
            for p in f["players"]:
                self.seen[p["id"]].add(fid)

    def frame(self, f, *, global_id=False):
        if type(f) != int or f not in self.frames or (not global_id and f not in self.local):
            raise ValueError(f"Frame {f!r} outside requested absolute frame IDs")
        return f

    def span(self, a, b):
        if self.frame(a) > self.frame(b):
            raise ValueError("Reversed frame range")
        return a, b

    def actor(self, name, start, end=None):
        if not isinstance(name, str) or not any(
            start <= i <= (end if end is not None else start) for i in self.seen[name]
        ):
            raise ValueError(f"Actor {name!r} absent at {start}..{end or start}")
        return name

    def pixel(self, f, uv):
        size = self.frames[f].get("imageSize") or self.default_size
        if not size or not all(0 <= v < s for v, s in zip(_numbers(uv, 2), size)):
            raise ValueError(f"Check source pixel coordinates at {f}")
        return uv

    def flight(self, row):
        spec = _object(
            row,
            (
                "contacts",
                "image_landmarks",
                "accepted_from_visual_review",
                "rejected_from_visual_review",
                "notes",
            ),
            "flight",
        )
        anchors = []
        for point in _list(spec.get("contacts"), 2):
            if type(point) == int:
                point = {"frame_id": point}
            _object(point, ("frame_id", "xyz"), "flight contact")
            f = self.frame(point.get("frame_id"), global_id=True)
            xyz = _numbers(point.get("xyz", self.frames[f].get("xyz")), 3)
            if xyz[2] < 0:
                raise ValueError("Negative height at flight contact")
            anchors.append({"frame_id": f, "xyz": xyz})
        a, b = (x["frame_id"] for x in anchors)
        if b - a < 2 or not any(a <= f <= b for f in self.local):
            raise ValueError("Flight must intersect this window and contain intermediate frames")

        def within(f):
            if not a <= self.frame(f) <= b:
                raise ValueError(f"Frame {f} outside flight interval")
            return f

        landmarks = []
        for r in _list(spec.get("image_landmarks", [])):
            f, u, v = _list(r, 3)
            landmarks.append([within(f), *self.pixel(f, [u, v])])
        accepted = set()
        for r in _list(spec.get("accepted_from_visual_review", [])):
            start, end = self.span(*_list(r, 2))
            within(start)
            within(end)
            # A detail pack may contain only selected frames of the interval.
            accepted.update(f for f in self.local if start <= f <= end)
        rejected = spec.get("rejected_from_visual_review", {})
        if not isinstance(rejected, dict) or any(not re.fullmatch(r"[0-9]+", str(k)) for k in rejected):
            raise ValueError("Expected rejected_from_visual_review as an object keyed by frame ID")
        return {
            "contacts": anchors,
            "image_landmarks": landmarks,
            "accepted_from_visual_review": _ranges(accepted),
            "rejected_from_visual_review": {str(within(int(f))): _text(v) for f, v in rejected.items()},
            "notes": [_text(x) for x in _list(spec.get("notes", []))],
        }


def validate_review(reply: str | dict, pack: dict, replay: dict) -> dict:
    """Reject malformed patches before applying any part to a previous round."""
    ctx = _Window(pack, replay)
    data = deepcopy(_decode(reply))
    ev = _object(data.get("evidence", {}), _EVIDENCE, "evidence")
    team = _object(data.get("team", {}), ("assignments", "links", "kits"), "team")
    pose = _object(data.get("pose_review", {}), ("annotations",), "pose_review")
    for x in list(ev.values()) + [
        team.get("assignments", []),
        team.get("links", []),
        pose.get("annotations", []),
    ]:
        _list(x)
    for key in _FRAME_LISTS:
        for f in ev.get(key, []):
            ctx.frame(f)
    for x in ev.get("notes", []):
        _text(x)
    for name in ev.get("staff", []):
        ctx.actor(name, min(ctx.local), max(ctx.local))
    for r in ev.get("image_centres", []):
        f, u, v = _list(r, 3)
        ctx.pixel(ctx.frame(f), [u, v])
    for r in ev.get("position_priors", []):
        f, *xyz = _list(r, 4)
        ctx.frame(f)
        if _numbers(xyz, 3)[2] < 0:
            raise ValueError("Negative ball height")
    for r in ev.get("contacts", []):
        f, name, joint = _list(r, 3)
        ctx.actor(name, ctx.frame(f))
        if joint not in JOINTS:
            raise ValueError(f"Unknown contact joint {joint!r}")
    for r in ev.get("uncertain", []):
        ctx.span(*_list(r, 2))
    for r in ev.get("occlusion_order", []):
        a, b, name, side = _list(r, 4)
        ctx.actor(name, *ctx.span(a, b))
        if side not in ("front", "behind"):
            raise ValueError("Occlusion order requires front or behind")
    for r in ev.get("height_guides", []):
        a, b, w = _list(r, 3)
        ctx.span(a, b)
        if _numbers([w], 1)[0] < 0:
            raise ValueError("Height weight must be nonnegative")
    _kits(team.get("kits", {}))
    for x in team.get("assignments", []):
        _object(x, ("id", "start", "end", "kit", "note"), "assignment")
        ctx.actor(x.get("id"), *ctx.span(x.get("start"), x.get("end")))
        if x.get("kit") not in _KITS:
            raise ValueError(f"Unknown kit {x.get('kit')!r}")
        _text(x.get("note", ""))
    for x in team.get("links", []):
        _object(x, ("from", "to", "frame_id"), "link")
        f = ctx.frame(x.get("frame_id"))
        ctx.actor(x.get("from"), min(ctx.frames), f - 1)
        ctx.actor(x.get("to"), f)
        if x["from"] == x["to"]:
            raise ValueError("Identity link needs distinct actor IDs")
    for x in pose.get("annotations", []):
        _object(x, ("frame_id", "id", "joints", "note"), "annotation")
        f = ctx.frame(x.get("frame_id"))
        ctx.actor(x.get("id"), f)
        _text(x.get("note", ""))
        for name, uv in _object(x.get("joints"), JOINTS, "joints").items():
            if uv is not None:
                ctx.pixel(f, uv)
    for key, keys in _object(data.get("remove", {}), (*_KEYS, "kits"), "remove").items():
        for item in _list(keys):
            if key in ("kits", "staff", "notes"):
                _text(item)
            elif key in ("annotations", "contacts", "links"):
                f, name = _list(item, 2)
                ctx.actor(name, ctx.frame(f))
            elif key in ("assignments", "occlusion_order", "uncertain", "height_guides", "flights"):
                n = 3 if key in ("assignments", "occlusion_order") else 2
                a, b, *name = _list(item, n)
                if ctx.frame(a, global_id=True) > ctx.frame(b, global_id=True) or not any(
                    a <= t <= b for t in ctx.local
                ):
                    raise ValueError("Removal outside window")
                if name:
                    ctx.actor(*name, a, b)
            else:
                ctx.frame(item)
    data["detail_frames"] = sorted(
        {ctx.frame(n, global_id=True) for n in _list(data.get("detail_frames", []))}
    )
    data["flights"] = [ctx.flight(x) for x in _list(data.get("flights", []))]
    for group in (ev, pose, {k: v for k, v in team.items() if k != "kits"}):
        for k, seq in group.items():
            unique = {}
            for x in seq:
                key = _KEYS[k](x)
                if unique.setdefault(key, x) != x:
                    raise ValueError(f"Conflicting values for {k} at {key}")
            group[k] = list(unique.values())
    if set(ev.get("offscreen", [])) & set(ev.get("unresolved", [])) or {
        x[0] for x in ev.get("image_centres", [])
    } & (set(ev.get("offscreen", [])) | set(ev.get("unresolved", []))):
        raise ValueError("Conflicting ball visibility in one reply")
    if set(ev.get("inferred_bounces", [])) & set(ev.get("rejected_bounces", [])):
        raise ValueError("Conflicting bounce judgments")
    return data


def _ranges(ids):
    out = []
    for f in sorted(ids):
        if out and out[-1][1] + 1 == f:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def _update_flight(previous, patch, xyz_by_frame):
    """Combine sparse observations of an arc spanning several windows."""
    seen = set()
    rejected = {}
    seeds = {}
    notes = []
    for s in (previous, patch):
        for lo, hi in s.get("accepted_from_visual_review", []):
            for f in range(lo, hi + 1):
                seen.add(f)
                rejected.pop(str(f), None)
        rejected.update(s.get("rejected_from_visual_review", {}))
        seen.difference_update(map(int, rejected))
        seeds.update({row[0]: row for row in s.get("image_landmarks", [])})
        notes.extend(s.get("notes", []))
    # Bare contact IDs in a later window resolve to the initial estimate.
    # Preserve an earlier reviewed endpoint instead of silently resetting it.
    contacts = deepcopy(patch["contacts"])
    for old, new in zip(previous.get("contacts", []), contacts):
        if new["xyz"] == xyz_by_frame.get(new["frame_id"]):
            new["xyz"] = old["xyz"]
    return {
        "contacts": contacts,
        "image_landmarks": [seeds[k] for k in sorted(seeds)],
        "accepted_from_visual_review": _ranges(seen),
        "rejected_from_visual_review": rejected,
        "notes": list(dict.fromkeys(notes)),
    }


def _expand_kits(assignments, links, frames, cuts):
    """Propagate one unambiguous kit within each visually linked shot only."""
    seen = defaultdict(lambda: defaultdict(list))
    by_time = {}
    shot = 0
    mappings = identity_map((f["frameId"] for f in frames), links)
    for row, names in zip(frames, mappings):
        fid = row["frameId"]
        shot += int(fid in cuts)
        for player in row["players"]:
            src = player["id"]
            person = (shot, names.get(src, src))
            by_time[(src, fid)] = person
            if seen[person] and max(ids[-1] for ids in seen[person].values()) == fid:
                raise ValueError(f"Identity links duplicate {src} at frame {fid}")
            seen[person][src].append(fid)
    votes = defaultdict(dict)
    for x in assignments:
        for fid in range(x["start"], x["end"] + 1):
            person = by_time.get((x["id"], fid))
            if person is None:
                continue
            if votes[person].setdefault(fid, x)["kit"] != x["kit"]:
                raise ValueError(f"Conflicting kit evidence for {x['id']} at frame {fid}")
    out = []
    for person, source in votes.items():
        unanimous = len({r["kit"] for r in source.values()}) == 1
        for src, ids in seen[person].items():
            if unanimous:
                out.append(dict(next(iter(source.values())), id=src, start=ids[0], end=ids[-1]))
                continue
            for k in sorted({r["kit"] for r in source.values()}):
                for lo, hi in _ranges(i for i in ids if i in source and source[i]["kit"] == k):
                    out.append(dict(source[lo], id=src, start=lo, end=hi))
    return sorted(out, key=lambda x: (x["start"], x["id"]))


def merge_reviews(reviews: list[dict], replay: dict, *, previous: dict | None = None) -> dict:
    """Merge validated patches in supplied order. Deletions precede additions in each patch."""
    prev = previous or {}
    values = {k: {} for k in (*_KEYS, "kits")}
    xyz_by_frame = {r["frameId"]: r.get("xyz") for r in replay["frames"]}
    original = deepcopy(prev)
    original.setdefault("team", {})
    original["team"]["assignments"] = original.get(
        "assignment_sources", original["team"].get("assignments", [])
    )
    for patch in [original, *reviews]:
        for k, ids in patch.get("remove", {}).items():
            for key in ids:
                values[k].pop(tuple(key) if isinstance(key, list) else key, None)
        team = patch.get("team", {})
        for key, spec in team.get("kits", {}).items():
            values["kits"].setdefault(key, {}).update(spec)
        for k, seq in {
            **patch.get("evidence", {}),
            "assignments": team.get("assignments", []),
            "links": team.get("links", []),
            "annotations": patch.get("pose_review", {}).get("annotations", []),
            "flights": patch.get("flights", []),
        }.items():
            if k not in _KEYS:
                continue
            for row in seq:
                key = _KEYS[k](row)
                if k == "flights" and patch is not original:
                    row = _update_flight(values[k].get(key, {}), row, xyz_by_frame)
                if k == "annotations":
                    old = values[k].pop(key, {})
                    joints = {**old.get("joints", {}), **row["joints"]}
                    row = {**old, **row, "joints": {j: p for j, p in joints.items() if p is not None}}
                    if not row["joints"]:
                        continue
                for exclusive in (
                    ("image_centres", "unresolved", "offscreen"),
                    ("inferred_bounces", "rejected_bounces"),
                ):
                    if k in exclusive:
                        for other in exclusive:
                            values[other].pop(key, None)
                values[k][key] = deepcopy(row)

    def rows(k):
        return [values[k][key] for key in sorted(values[k])]

    ev = {**prev.get("evidence", {}), **{k: rows(k) for k in sorted(_EVIDENCE)}}
    links = rows("links")
    assignments = rows("assignments")
    team = {
        "links": links,
        "assignments": _expand_kits(assignments, links, replay["frames"], set(ev["cuts"])),
        "kits": values["kits"],
    }
    flights = rows("flights")
    end = None
    for spec in flights:
        a, b = _span(spec)
        if end is not None and a < end:
            raise ValueError("Overlapping flight endpoints require review")
        if any(a < c <= b for c in ev["cuts"]):
            raise ValueError("Flight cannot span a camera cut")
        if any(a < f < b for f in ev["inferred_bounces"] + [p[0] for p in ev["contacts"]] + ev["breaks"]):
            raise ValueError("Split flight at intermediate contact, deflection or bounce")
        end = b
    result = {
        "evidence": ev,
        "team": team,
        "assignment_sources": assignments,
        "pose_review": {"annotations": rows("annotations")},
        "flights": flights,
    }
    if prev.get("flight_result") and prev.get("flights", []) == flights:
        result["flight_result"] = prev["flight_result"]
    return result


def load_review(reviewed: Path) -> dict:
    """Resume prior rounds, including frozen measurements of a reviewed flight."""
    path = reviewed / "review_state.json"
    if path.exists():
        state = read(path)
    else:
        spec = reviewed / "flight/visual_inputs.json"
        flights = read(spec) if spec.exists() else []
        state = {
            "evidence": read(reviewed / "evidence.json"),
            "team": read(reviewed / "team/review.json"),
            "pose_review": read(reviewed / "pose_review/review.json"),
            "flights": [flights] if isinstance(flights, dict) else flights,
        }
    if (reviewed / "flight/review.json").is_file():
        state["flight_result"] = read(reviewed / "flight/review.json")
    return state


def _solve_flights(flights, base):
    replay = read(base / "web/data.json")
    frames = {f["frameId"]: f for f in replay["frames"]}
    results = {}
    stats = []
    notes = []

    class FrameNames:
        def format(self, fid):
            return Path(frames[fid]["image"]).name

    for s in flights:
        spec = deepcopy(s)
        seeds = {r[0]: r for r in spec["image_landmarks"]}
        for f in _span(s):
            uv = frames[f].get("visualUv") or frames[f].get("reprojection")
            if uv:
                seeds.setdefault(f, [f, *uv])
        if len(seeds) < 2 or not spec["accepted_from_visual_review"]:
            raise ValueError(f"Flight {_span(s)} requires two search seeds and reviewed visible frames")
        spec["image_landmarks"] = [seeds[f] for f in sorted(seeds)]
        solver = Flight(spec, replay)
        solver.observe(base / "raw_jsons", FrameNames())
        if not solver.valid.any():
            raise ValueError(f"No image support for flight {_span(s)}. Inspect the source crops")
        fit = solver.result()
        stats.append(fit["statistics"])
        notes += fit["notes"]
        for row in fit["frames"]:
            fid = row["frame_id"]
            if row["status"] == "estimated" and str(fid) not in spec["rejected_from_visual_review"]:
                # Retain original measurements and genuine exits outside inspected spans.
                status = frames[fid].get("ballObservation")
                reviewed = any(a <= fid <= b for a, b in spec["accepted_from_visual_review"])
                if status == "visible" or (status == "offscreen" and not reviewed):
                    continue
                if fid in results:
                    continue
            results[fid] = row
    return {
        "frames": [results[f] for f in sorted(results)],
        "statistics": stats[0] if len(stats) == 1 else stats,
        "notes": notes,
    }


def _complete_kits(team, base):
    if not team.get("kits") and not any(x["kit"] in ("gk_home", "gk_away") for x in team["assignments"]):
        return
    initial = read(base / "vlm_plan.json")["kits"]
    for k, s in team["kits"].items():
        ref = initial.get(k, {})
        if "shirt_rgb" not in s and "shirt_rgb" not in ref:
            raise ValueError(f"New kit {k} requires shirt_rgb")
        shirt = s.get("shirt_rgb", ref.get("shirt_rgb"))
        for field in _RGB:
            s.setdefault(field, ref.get(field, shirt))
        s.setdefault("stripe_style", ref.get("stripe_style", "none"))
        s.setdefault("label", ref.get("label", "门将"))
    for x in team["assignments"]:
        if x["kit"] not in initial and x["kit"] not in team["kits"]:
            raise ValueError(f"Missing reviewed kit for {x['kit']}")


def write_review(merged: dict, base: Path, reviewed: Path) -> dict:
    """Materialize solver inputs after all windows and flight measurements are verified."""
    if base.resolve() == reviewed.resolve() or (reviewed / "prediction_lock.sha256").exists():
        raise ValueError("Keep the initial solve and locked predictions in separate folders")
    state = deepcopy(merged)
    result = state.pop("flight_result", None)
    flights = state.get("flights", [])
    if flights and result is None:
        result = _solve_flights(flights, base)
    _complete_kits(state["team"], base)
    for sub in ("team", "pose_review", "flight"):
        (reviewed / sub).mkdir(exist_ok=True, parents=True)
    write(reviewed / "evidence.json", state["evidence"], True)
    for sub in ("team", "pose_review"):
        write(reviewed / sub / "review.json", state[sub], True)
    for rel, content in (("flight/review.json", result), ("flight/visual_inputs.json", flights)):
        path = reviewed / rel
        if content:
            write(path, content, True)
        elif path.exists():
            path.unlink()
    write(reviewed / "review_state.json", state, True)
    if result:
        state["flight_result"] = result
    return state
