"""Streaming line-command grammar for embodied manipulation (profile-aware, adapted from Freefall).

Every complete line emitted by a Planner (or UI/control client) is parsed into a typed
RobotCommand immediately while the model keeps streaming. Single-arm profiles allow omitting
`<arm>` while dual-arm profiles require explicit `left`/`right`.
"""

from __future__ import annotations

import math
import re
import shlex
from dataclasses import dataclass, field
from typing import Any

from .profiles import EmbodimentProfile, ROBODOJO_PROFILE

ARMS = ("left", "right")
CAMS = ("head", "left_wrist", "right_wrist", "all", "left", "right")
MAX_SCAN_QUERIES = 8
MUTATING = frozenset({
    "goto", "grip", "home", "wait",
    "pick", "place", "handoff", "press", "push", "pour", "pull", "swing", "turn_knob",
    "align", "insert",
    "drive", "arc", "push_arc", "rim_pick",
})
TERMINAL = frozenset({"done", "ask"})
VERBS = frozenset({
    "look", "find", "measure", "scan", "refine", "to_world", "to_pixel",
    "goto", "move", "grip", "gripper", "home", "wait",
    "pick", "place", "handoff", "press", "push", "pour", "pull", "swing", "turn_knob",
    "align", "insert", "inspect_fixture",
    "drive", "arc", "push_arc", "rim_pick",
    "say", "note", "ask", "done",
})


def _lookup_skill_spec(verb: str) -> Any | None:
    from .skills import DEFAULT_SKILL_REGISTRY

    return DEFAULT_SKILL_REGISTRY.get(verb)


def is_motion_verb(verb: str) -> bool:
    """True when `verb` moves the robot or runs a mutating skill / active wrist refinement."""
    v = (verb or "").strip().lower()
    if v in MUTATING or v in ("move", "gripper", "refine"):
        return True
    spec = _lookup_skill_spec(v)
    return bool(spec is not None and spec.mutating)


def _coerce_generic_val(val: str) -> Any:
    low = val.strip().lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    try:
        if re.fullmatch(r"[-+]?\d+", low):
            return int(low)
        num = float(low)
        if math.isfinite(num):
            return num
    except ValueError:
        pass
    return val.strip().strip("\"'")


@dataclass(frozen=True)
class RobotCommand:
    verb: str
    args: dict[str, Any] = field(default_factory=dict)
    raw: str = ""

    @property
    def mutating(self) -> bool:
        if self.verb in ("goto", "drive", "arc", "push_arc", "rim_pick") and self.args.get("dry_run") is True:
            return False
        if self.verb in MUTATING:
            return True
        spec = _lookup_skill_spec(self.verb)
        return bool(spec is not None and spec.mutating)

    def describe(self) -> str:
        return self.raw.strip() or f"{self.verb} {self.args}"


@dataclass(frozen=True)
class Rejected:
    raw: str
    reason: str


Parsed = RobotCommand | Rejected


def _finite(val: str, name: str) -> float:
    try:
        num = float(val)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {val!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite")
    return num


def _bool(val: str, name: str) -> bool:
    low = val.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be true/false, got {val!r}")


def _split_kv(tokens: list[str]) -> tuple[list[str], dict[str, str]]:
    pos: list[str] = []
    kw: dict[str, str] = {}
    for tok in tokens:
        if "=" in tok and not tok.startswith("@") and not tok.startswith("="):
            k, v = tok.split("=", 1)
            key = k.strip().lower()
            if key.isidentifier():
                kw[key] = v
                continue
        pos.append(tok)
    return pos, kw


def _parse_cam(val: str, *, allow_all: bool = False, profile: EmbodimentProfile | None = None) -> str:
    prof = profile or ROBODOJO_PROFILE
    return prof.resolve_cam(val, allow_all=allow_all)


def _extract_arm(pos: list[str], prof: EmbodimentProfile, *, allow_both: bool = False) -> tuple[str, list[str]]:
    """Extract `<arm>` from positional tokens; single-arm profiles allow omitting it."""
    if prof.is_single_arm:
        if pos and pos[0].lower() in (*prof.arms, "arm", "both"):
            return prof.default_arm, pos[1:]
        return prof.default_arm, pos
    if not pos:
        if allow_both:
            return "both", []
        raise ValueError(f"missing arm ({'|'.join(prof.arms)})")
    cand = pos[0].lower()
    valid = (*prof.arms, "both") if allow_both else prof.arms
    if cand not in valid:
        raise ValueError(f"arm must be {'/'.join(valid)}, got {cand!r}")
    return cand, pos[1:]


def _parse_nums(val: str, name: str) -> list[float]:
    clean = val.strip().strip("()[]")
    if not clean:
        raise ValueError(f"{name} cannot be empty")
    return [_finite(p.strip(), name) for p in clean.split(",") if p.strip() != ""]


def _parse_marks(val: str) -> list[Any]:
    out: list[Any] = []
    for raw_item in val.split(";"):
        item = raw_item.strip()
        if not item:
            continue
        label: str | None = None
        if ":" in item:
            coord_part, lbl_part = item.rsplit(":", 1)
            label = lbl_part.strip() or None
        else:
            coord_part = item
        nums = _parse_nums(coord_part, "marks")
        if len(nums) == 2:
            out.append((nums[0], nums[1], label) if label is not None else (nums[0], nums[1]))
        elif len(nums) == 3:
            out.append(("world", (nums[0], nums[1], nums[2]), label))
        else:
            raise ValueError(f"mark must be x,y[:label] or wx,wy,wz[:label], got {item!r}")
    return out


def _parse_grip(val: str, *, allow_light: bool = False) -> str | float:
    low = val.strip().lower()
    if low in ("open", "close"):
        return low
    if low == "closed":
        return "close"
    if allow_light and low == "light":
        return "light"
    num = _finite(low, "grip")
    if not (0.0 <= num <= 1.0):
        raise ValueError(f"grip must be open, close, or 0..1, got {val!r}")
    return num


def _clean_ref_token(tok: str) -> str:
    """Strip accidental BNF pipe decorations like `@T1|"bowl"|0.39` -> `T1`."""
    s = tok.strip()
    if s.startswith("@"):
        s = s[1:]
    if "|" in s:
        s = s.split("|", 1)[0]
    return s.strip()


def _parse_pipe_target(tgt: list[str]) -> tuple[str | None, tuple[float, float, float] | None]:
    """Handle accidental BNF pipe combos like `@T2|0.331 -0.386 1.162` or `@T1|"bowl"|0.39 -0.13 0.04`."""
    if not tgt or not tgt[0].startswith("@") or "|" not in tgt[0]:
        return None, None
    head, tail = tgt[0].split("|", 1)
    last_seg = tail.rsplit("|", 1)[-1].strip()
    cand_nums = ([last_seg] if last_seg else []) + list(tgt[1:])
    if len(cand_nums) == 3 and "|" not in tail and '"' not in tail and "'" not in tail and len(tgt) >= 3:
        try:
            xyz = (_finite(cand_nums[0], "x"), _finite(cand_nums[1], "y"), _finite(cand_nums[2], "z"))
            return None, xyz
        except Exception:
            pass
    ref = head[1:].strip()
    return (ref or None), None


def _parse_xy_or_ref(val: str, name: str) -> tuple[float, float] | str:
    s = val.strip()
    if s.startswith("@"):
        ref = s[1:].strip()
        if not ref:
            raise ValueError(f"{name}: empty @ref")
        return f"@{ref}"
    nums = _parse_nums(s, name)
    if len(nums) != 2:
        raise ValueError(f"{name} must be x,y or @T<id>, got {val!r}")
    return (nums[0], nums[1])


_BR_SPLIT_RE = re.compile(r"</?\s*br\s*/?>", re.IGNORECASE)
_LEAKED_TAG_RE = re.compile(
    r"(?:</?\s*[｜|]\s*DSML\s*[｜|][^\n]*|</?\s*(?:parameter|invoke|function_calls|antml:[a-z0-9_:-]+)[^>]*>)",
    re.IGNORECASE,
)


def sanitize_command_line(line: str) -> str:
    """Strip leaked HTML/DSML closing markup tokens from LLM-emitted command lines."""
    s = _LEAKED_TAG_RE.sub("", line or "")
    s = _BR_SPLIT_RE.sub(" ", s)
    return s.strip()


def parse_line(
    raw: str, *, profile: EmbodimentProfile | None = None, enable_skills: bool = True,
) -> Parsed | None:
    """Parse one line. Returns None for blank lines or comments, Rejected for invalid syntax."""
    prof = profile or ROBODOJO_PROFILE
    text = sanitize_command_line(raw)
    if not text or text.startswith("#") or text.startswith("//") or text.startswith("```"):
        return None
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        return Rejected(text, f"unclosed quote: {exc}")
    if not tokens:
        return None

    verb = tokens[0].lower()
    skill = _lookup_skill_spec(verb)
    if skill is not None:
        if not enable_skills:
            return Rejected(text, f"skill {verb!r} is disabled (use raw goto/grip)")
        if not prof.supports_verb(verb):
            return Rejected(text, f"skill {verb!r} is not supported on {prof.name}")
    custom_skill_spec = None if verb in VERBS else skill
    if verb not in VERBS and custom_skill_spec is None:
        return Rejected(text, f"unknown verb {tokens[0]!r}")

    rest = tokens[1:]
    try:
        if custom_skill_spec is not None:
            if custom_skill_spec.parser is not None:
                return custom_skill_spec.parser(rest, prof, text)
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            cargs: dict[str, Any] = {"arm": arm}
            if tgt:
                _pref, _pxyz = _parse_pipe_target(tgt)
                if _pxyz is not None:
                    cargs["xyz"] = _pxyz
                elif _pref is not None:
                    cargs["ref"] = _pref
                elif len(tgt) == 1 and tgt[0].startswith("@"):
                    ref = _clean_ref_token(tgt[0])
                    if not ref:
                        raise ValueError("empty @ref")
                    cargs["ref"] = ref
                elif len(tgt) == 3:
                    try:
                        cargs["xyz"] = (_finite(tgt[0], "x"), _finite(tgt[1], "y"), _finite(tgt[2], "z"))
                    except ValueError:
                        cargs["query"] = " ".join(tgt).strip()
                else:
                    cargs["query"] = " ".join(tgt).strip()
            for k, v in kw.items():
                cargs[k] = _coerce_generic_val(v)
            return RobotCommand(verb, cargs, text)
        if verb in ("say", "note", "ask", "done"):
            msg = " ".join(rest).strip()
            if verb in ("say", "note", "ask") and not msg:
                raise ValueError(f"{verb} requires a message")
            return RobotCommand(verb, {"text": msg}, text)

        if verb == "wait":
            pos, kw = _split_kv(rest)
            if len(pos) != 1:
                raise ValueError("usage: wait <steps> [sample=1..6]")
            steps = int(pos[0])
            if steps < 1:
                raise ValueError("wait steps must be >= 1")
            w_args: dict[str, Any] = {"steps": steps}
            for k, v in kw.items():
                if k == "sample":
                    samp = int(v)
                    if not (1 <= samp <= 6):
                        raise ValueError("wait sample must be 1..6")
                    w_args["sample"] = samp
                else:
                    raise ValueError(f"unknown wait option {k!r}")
            return RobotCommand("wait", w_args, text)

        if verb == "home":
            if prof.is_single_arm:
                if rest and rest[0].lower() not in (*prof.arms, "arm", "both"):
                    raise ValueError(f"unexpected home argument {rest[0]!r}")
                return RobotCommand("home", {"arm": prof.default_arm}, text)
            arm = rest[0].lower() if rest else "both"
            if arm not in (*prof.arms, "both"):
                raise ValueError(f"home arm must be {'/'.join(prof.arms)} or both, got {arm!r}")
            return RobotCommand("home", {"arm": arm}, text)

        if verb in ("grip", "gripper"):
            if prof.is_single_arm:
                if len(rest) == 1:
                    arm, opening_tok = prof.default_arm, rest[0]
                elif len(rest) == 2 and rest[0].lower() in (*prof.arms, "arm"):
                    arm, opening_tok = prof.default_arm, rest[1]
                else:
                    raise ValueError("usage: grip <open|close|light|0..1>")
                return RobotCommand(
                    "grip",
                    {"arm": arm, "opening": _parse_grip(opening_tok, allow_light=prof.supports_light_grip)},
                    text,
                )
            if len(rest) != 2:
                raise ValueError(f"usage: grip <{'|'.join(prof.arms)}> <open|close|0..1>")
            arm = rest[0].lower()
            if arm not in prof.arms:
                raise ValueError(f"arm must be {'/'.join(prof.arms)}, got {arm!r}")
            return RobotCommand(
                "grip",
                {"arm": arm, "opening": _parse_grip(rest[1], allow_light=prof.supports_light_grip)},
                text,
            )

        if verb == "look":
            pos, kw = _split_kv(rest)
            cams = prof.primary_cam
            l_args: dict[str, Any] = {"grid": False, "marks": None, "masks": False, "tile": False}
            for tok in pos:
                low = tok.lower()
                if low in ("grid", "masks", "tile"):
                    l_args[low] = True
                elif low == "marks":
                    l_args["marks"] = None
                else:
                    cams = _parse_cam(low, allow_all=True, profile=prof)
            for k, v in kw.items():
                if k in ("grid", "tile"):
                    l_args[k] = _bool(v, k)
                elif k == "masks":
                    low = v.strip().lower()
                    if low in ("1", "true", "yes", "on", "0", "false", "no", "off"):
                        l_args["masks"] = _bool(v, k)
                    else:
                        refs = [p.strip() for p in v.split(",") if p.strip()]
                        if not refs:
                            raise ValueError("masks ref list cannot be empty")
                        l_args["masks"] = refs
                elif k == "marks":
                    l_args["marks"] = _parse_marks(v)
                elif k == "crop":
                    nums = _parse_nums(v, "crop")
                    if len(nums) != 4:
                        raise ValueError("crop must be x0,y0,x1,y1")
                    l_args["crop"] = tuple(nums)
                elif k == "zoom":
                    z = _finite(v, "zoom")
                    if z <= 0.0:
                        raise ValueError("zoom must be > 0")
                    l_args["zoom"] = min(8.0, max(0.25, z))
                elif k in ("cam", "cams"):
                    cams = _parse_cam(v, allow_all=True, profile=prof)
                elif k == "note":
                    l_args["note"] = v
                else:
                    raise ValueError(f"unknown look option {k!r}")
            l_args["cams"] = cams
            return RobotCommand("look", l_args, text)

        if verb == "find":
            pos, kw = _split_kv(rest)
            if not pos:
                raise ValueError('usage: find <cam> "<query>" | find <cam> at=x,y | box=x0,y0,x1,y1')
            cam = _parse_cam(pos[0], profile=prof)
            query = " ".join(pos[1:]).strip()
            args: dict[str, Any] = {"cam": cam}
            for k in kw:
                if k not in ("at", "box", "points", "labels"):
                    raise ValueError(f"unknown find option {k!r}")
            if "at" in kw:
                nums = _parse_nums(kw["at"], "at")
                if len(nums) != 2:
                    raise ValueError("at must be x,y")
                args["at"] = (nums[0], nums[1])
            if "box" in kw:
                nums = _parse_nums(kw["box"], "box")
                if len(nums) != 4:
                    raise ValueError("box must be x0,y0,x1,y1")
                args["box"] = tuple(nums)
            if "points" in kw:
                raw_pts = kw["points"].strip().strip("[]()")
                pts: list[tuple[float, float]] = []
                if ";" in raw_pts:
                    for seg in raw_pts.split(";"):
                        nums = _parse_nums(seg, "points")
                        if len(nums) != 2:
                            raise ValueError("each point must be x,y")
                        pts.append((nums[0], nums[1]))
                else:
                    nums = _parse_nums(raw_pts, "points")
                    if len(nums) < 2 or len(nums) % 2 != 0:
                        raise ValueError("points must have even x,y pairs")
                    for i in range(0, len(nums), 2):
                        pts.append((nums[i], nums[i + 1]))
                args["points"] = pts
            if "labels" in kw:
                lbls = [int(round(v)) for v in _parse_nums(kw["labels"], "labels")]
                if "points" in args and len(lbls) != len(args["points"]):
                    raise ValueError("labels length must match points length")
                if not any(v > 0 for v in lbls):
                    raise ValueError("labels must include at least one positive (1) foreground point")
                args["labels"] = lbls
            elif "points" in args:
                args["labels"] = [1] * len(args["points"])
            if query:
                args["query"] = query
            if not any(k in args for k in ("query", "at", "box", "points")):
                raise ValueError("find requires a query, at=x,y, box=x0,y0,x1,y1, or points=...")
            return RobotCommand("find", args, text)

        if verb == "to_world":
            pos, kw = _split_kv(rest)
            if len(pos) < 2:
                raise ValueError("usage: to_world <cam> <x,y> [z=...] [pair=cam2,x2,y2]")
            cam = _parse_cam(pos[0], profile=prof)
            if len(pos) == 2:
                nums = _parse_nums(pos[1], "xy")
                if len(nums) != 2:
                    raise ValueError("to_world pixel must be x,y")
                xy = (nums[0], nums[1])
            elif len(pos) == 3:
                xy = (_finite(pos[1].strip("(),"), "x"), _finite(pos[2].strip("(),"), "y"))
            else:
                raise ValueError("usage: to_world <cam> <x,y> [z=...] [pair=cam2,x2,y2]")
            tw_args: dict[str, Any] = {"cam": cam, "xy": xy}
            for k, v in kw.items():
                if k == "z":
                    tw_args["z"] = _finite(v, "z")
                elif k == "pair":
                    parts = [p.strip().strip("()[]") for p in v.split(",") if p.strip().strip("()[]") != ""]
                    if len(parts) != 3:
                        raise ValueError("pair must be cam2,x2,y2")
                    tw_args["pair"] = (
                        _parse_cam(parts[0], profile=prof),
                        (_finite(parts[1], "pair.x"), _finite(parts[2], "pair.y")),
                    )
                else:
                    raise ValueError(f"unknown to_world option {k!r}")
            return RobotCommand("to_world", tw_args, text)

        if verb == "to_pixel":
            pos, kw = _split_kv(rest)
            cam = _parse_cam(kw.pop("cam"), profile=prof) if "cam" in kw else prof.primary_cam
            if kw:
                raise ValueError(f"unknown to_pixel option {next(iter(kw))!r}")
            cam_tokens = set(prof.cameras) | set(prof.camera_aliases)
            if pos and pos[0].lower() in cam_tokens:
                cam = _parse_cam(pos.pop(0), profile=prof)
            elif len(pos) >= 2 and pos[-1].lower() in cam_tokens:
                cam = _parse_cam(pos.pop(-1), profile=prof)
            if len(pos) == 1:
                nums = _parse_nums(pos[0], "xyz")
                if len(nums) != 3:
                    raise ValueError("usage: to_pixel <x> <y> <z> [cam]")
                xyz = (nums[0], nums[1], nums[2])
            elif len(pos) == 3:
                xyz = (_finite(pos[0].strip("(),"), "x"), _finite(pos[1].strip("(),"), "y"), _finite(pos[2].strip("(),"), "z"))
            else:
                raise ValueError("usage: to_pixel <x> <y> <z> [cam]")
            return RobotCommand("to_pixel", {"xyz": xyz, "cam": cam}, text)

        if verb == "measure":
            if not rest:
                raise ValueError('usage: measure <@M1|@T1|"query">')
            target = " ".join(rest).strip()
            return RobotCommand("measure", {"target": target}, text)

        if verb == "scan":
            pos, kw = _split_kv(rest)
            raw_queries = [tok.strip().strip(",")[:64] for tok in pos if tok.strip().strip(",")]
            seen_q: set[str] = set()
            queries: list[str] = []
            for q in raw_queries:
                ql = q.lower()
                if ql not in seen_q:
                    seen_q.add(ql)
                    queries.append(q)
                    if len(queries) >= MAX_SCAN_QUERIES:
                        break
            probe = _bool(kw["subparts"], "subparts") if "subparts" in kw else True
            clipped = len(raw_queries) > MAX_SCAN_QUERIES
            raw_out = text
            if clipped:
                q_part = " ".join(f'"{q}"' for q in queries)
                sp_part = "" if probe else " subparts=false"
                raw_out = f"scan {q_part}{sp_part}"
            args_s: dict[str, Any] = {"queries": queries, "subparts": probe}
            if clipped:
                args_s["truncated_from"] = len(raw_queries)
            return RobotCommand("scan", args_s, raw_out)

        if verb == "drive":
            if not prof.has_mobile_base:
                raise ValueError(f"drive is not supported on {prof.name} (fixed base)")
            pos, kw = _split_kv(rest)
            dargs: dict[str, Any] = {}
            if pos:
                if len(pos) == 1:
                    dargs["forward"] = _finite(pos[0], "forward")
                elif len(pos) == 2:
                    dargs["forward"] = _finite(pos[0], "forward")
                    dargs["left"] = _finite(pos[1], "left")
                elif len(pos) == 3:
                    dargs["forward"] = _finite(pos[0], "forward")
                    dargs["left"] = _finite(pos[1], "left")
                    dargs["turn"] = _finite(pos[2], "turn")
                else:
                    raise ValueError("usage: drive [forward=<m>] [left=<m>] [turn=<deg>] [to=x,y|@T<id>] [heading=<deg>] [about=x,y|@T<id>]")
            for k, v in kw.items():
                if k in ("forward", "left", "turn", "heading"):
                    dargs[k] = _finite(v, k)
                elif k in ("to", "about"):
                    dargs[k] = _parse_xy_or_ref(v, k)
                elif k == "dry_run":
                    dargs[k] = _bool(v, k)
                else:
                    raise ValueError(f"unknown drive option {k!r}")
            if not any(k in dargs for k in ("forward", "left", "turn", "to", "heading", "about")):
                raise ValueError("drive requires forward/left/turn/to/heading/about")
            return RobotCommand("drive", dargs, text)

        if verb in ("arc", "push_arc"):
            if verb == "arc" and not prof.supports_arc:
                raise ValueError(f"arc is not supported on {prof.name}")
            if verb == "push_arc" and not prof.supports_push_arc:
                raise ValueError(f"push_arc is not supported on {prof.name}")
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            aargs: dict[str, Any] = {"arm": arm}
            if len(tgt) == 1 and tgt[0].startswith("@"):
                aargs["ref"] = tgt[0][1:].strip()
            elif len(tgt) == 1 and "," in tgt[0]:
                nums = _parse_nums(tgt[0], "center")
                if len(nums) != 3:
                    raise ValueError(f"{verb} center must be 3 numbers")
                aargs["center"] = (nums[0], nums[1], nums[2])
            elif len(tgt) == 3:
                aargs["center"] = (_finite(tgt[0], "cx"), _finite(tgt[1], "cy"), _finite(tgt[2], "cz"))
            elif len(tgt) == 4 and "angle" not in kw:
                aargs["center"] = (_finite(tgt[0], "cx"), _finite(tgt[1], "cy"), _finite(tgt[2], "cz"))
                aargs["angle"] = _finite(tgt[3], "angle")
            elif len(tgt) == 2 and tgt[0].startswith("@") and "angle" not in kw:
                aargs["ref"] = tgt[0][1:].strip()
                aargs["angle"] = _finite(tgt[1], "angle")
            else:
                raise ValueError(f"usage: {verb} [<arm>] <cx cy cz | @T<id>> angle=<deg> [axis=0,0,1] [opts]")
            for k, v in kw.items():
                if k == "angle":
                    aargs["angle"] = _finite(v, k)
                elif k in ("axis", "push"):
                    nums = _parse_nums(v, k)
                    if len(nums) != 3:
                        raise ValueError(f"{k} must be dx,dy,dz")
                    aargs[k] = (nums[0], nums[1], nums[2])
                elif k == "grip" and verb == "arc":
                    aargs["grip"] = _parse_grip(v, allow_light=prof.supports_light_grip)
                elif k == "speed" and verb == "arc":
                    aargs["speed"] = _finite(v, k)
                elif k in ("press", "tilt") and verb == "push_arc":
                    aargs[k] = _finite(v, k)
                elif k == "dry_run":
                    aargs["dry_run"] = _bool(v, k)
                else:
                    raise ValueError(f"unknown {verb} option {k!r}")
            if "angle" not in aargs:
                raise ValueError(f"{verb} requires angle=<deg>")
            return RobotCommand(verb, aargs, text)

        if verb == "rim_pick":
            if not prof.supports_rim_pick:
                raise ValueError(f"rim_pick is not supported on {prof.name}")
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            if not tgt:
                raise ValueError('usage: rim_pick [<arm>] <@T<id> | "query" | x y z> [pitch=45] [inset=0.012] [under=0.015] [lift=0.10] [outer=true]')
            rargs: dict[str, Any] = {"arm": arm}
            if tgt[0].startswith("@"):
                rargs["ref"] = tgt[0][1:].strip()
            elif len(tgt) == 3:
                try:
                    rargs["xyz"] = (_finite(tgt[0], "x"), _finite(tgt[1], "y"), _finite(tgt[2], "z"))
                except ValueError:
                    rargs["query"] = " ".join(tgt).strip()
            else:
                rargs["query"] = " ".join(tgt).strip()
            for k, v in kw.items():
                if k in ("pitch", "inset", "under", "lift"):
                    rargs[k] = _finite(v, k)
                elif k in ("outer", "dry_run"):
                    rargs[k] = _bool(v, k)
                else:
                    raise ValueError(f"unknown rim_pick option {k!r}")
            return RobotCommand("rim_pick", rargs, text)

        if verb in ("pick", "place", "press", "pour"):
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            if not tgt:
                raise ValueError(f"usage: {verb} [<arm>] <@T<id> | x y z> [opts]")
            sargs: dict[str, Any] = {"arm": arm}
            _pref, _pxyz = _parse_pipe_target(tgt)
            if _pxyz is not None:
                sargs["xyz"] = _pxyz
            elif _pref is not None:
                sargs["ref"] = _pref
            elif tgt[0].startswith("@"):
                ref = _clean_ref_token(tgt[0])
                if not ref:
                    raise ValueError("empty @ref")
                sargs["ref"] = ref
            elif len(tgt) == 3:
                try:
                    sargs["xyz"] = (_finite(tgt[0], "x"), _finite(tgt[1], "y"), _finite(tgt[2], "z"))
                except ValueError:
                    if verb == "pick":
                        sargs["query"] = " ".join(tgt).strip()
                    else:
                        raise
            elif verb == "pick":
                sargs["query"] = " ".join(tgt).strip()
            else:
                raise ValueError(f"{verb} target must be @T<id> or x y z")
            off = [0.0, 0.0, 0.0]
            has_off = False
            for k, v in kw.items():
                if k == "dx":
                    off[0] = _finite(v, k); has_off = True
                elif k == "dy":
                    off[1] = _finite(v, k); has_off = True
                elif k == "dz":
                    sargs["dz"] = _finite(v, k)
                elif k in ("pitch", "roll"):
                    sargs[k] = _finite(v, k)
                elif k == "yaw":
                    sargs[k] = "auto" if v.strip().lower() == "auto" else _finite(v, k)
                elif k in ("lift", "retract", "depth"):
                    sargs[k] = _finite(v, k)
                elif k in ("times", "wait"):
                    sargs[k] = int(_finite(v, k))
                elif k in ("top", "clear", "thin"):
                    sargs[k] = _bool(v, k)
                elif k == "refine":
                    sargs[k] = True if v.strip().lower() == "auto" else _bool(v, k)
                elif k == "side":
                    low = v.strip().lower()
                    if low not in ("auto", "left", "right"):
                        raise ValueError("side must be auto/left/right")
                    sargs[k] = low
                elif k == "dir" and verb == "press":
                    low = v.strip().lower()
                    if low not in ("down", "up", "forward", "back", "left", "right"):
                        raise ValueError("press dir must be down/up/forward/back/left/right")
                    sargs["dir"] = low
                elif k == "approach" and verb == "place":
                    low = v.strip().lower()
                    if low not in ("auto", "top", "front", "side"):
                        raise ValueError("place approach must be auto/top/front/side")
                    sargs["approach"] = low
                elif k == "overhang" and verb == "place":
                    sargs["overhang"] = _bool(v, k)
                else:
                    raise ValueError(f"unknown {verb} option {k!r}")
            if has_off:
                sargs["offset"] = tuple(off)
            return RobotCommand(verb, sargs, text)

        if verb == "handoff":
            if not prof.has_dual_arm:
                raise ValueError(f"handoff requires a dual-arm robot (not supported on {prof.name})")
            pos, kw = _split_kv(rest)
            if not pos:
                raise ValueError(f"usage: handoff <{'|'.join(prof.arms)}> [x y]")
            arm = pos[0].lower()
            if arm not in prof.arms:
                raise ValueError(f"arm must be {'/'.join(prof.arms)}, got {arm!r}")
            hargs: dict[str, Any] = {"arm": arm}
            if len(pos) >= 3:
                hargs["x"] = _finite(pos[1], "x")
                hargs["y"] = _finite(pos[2], "y")
            if "x" in kw:
                hargs["x"] = _finite(kw["x"], "x")
            if "y" in kw:
                hargs["y"] = _finite(kw["y"], "y")
            return RobotCommand("handoff", hargs, text)

        if verb == "push":
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            if len(tgt) < 3 or "to" not in [t.lower() for t in tgt]:
                raise ValueError("usage: push [<arm>] <@T<id> | x y z> to <x2> <y2> [z=...]")
            to_idx = [t.lower() for t in tgt].index("to")
            src_toks = tgt[:to_idx]
            dst_toks = tgt[to_idx + 1 :]
            if len(dst_toks) < 2:
                raise ValueError("push `to` requires x2 y2")
            pargs: dict[str, Any] = {"arm": arm, "to": (_finite(dst_toks[0], "x2"), _finite(dst_toks[1], "y2"))}
            if len(src_toks) == 1 and src_toks[0].startswith("@"):
                pargs["ref"] = src_toks[0][1:].strip()
            elif len(src_toks) == 3:
                pargs["xyz"] = (_finite(src_toks[0], "x"), _finite(src_toks[1], "y"), _finite(src_toks[2], "z"))
            else:
                raise ValueError("push start must be @T<id> or x y z")
            if "z" in kw:
                pargs["z"] = _finite(kw["z"], "z")
            return RobotCommand("push", pargs, text)

        if verb == "pull":
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            if not tgt:
                raise ValueError("usage: pull [<arm>] <@T<id> | x y z> [dist=0.18] [dir=back|forward|left|right|up|down] [by=dx,dy,dz]")
            pargs: dict[str, Any] = {"arm": arm}
            _pref, _pxyz = _parse_pipe_target(tgt)
            if _pxyz is not None:
                pargs["xyz"] = _pxyz
            elif _pref is not None:
                pargs["ref"] = _pref
            elif len(tgt) == 1 and tgt[0].startswith("@"):
                ref = _clean_ref_token(tgt[0])
                if not ref:
                    raise ValueError("empty @ref")
                pargs["ref"] = ref
            elif len(tgt) == 3:
                pargs["xyz"] = (_finite(tgt[0], "x"), _finite(tgt[1], "y"), _finite(tgt[2], "z"))
            else:
                raise ValueError("pull target must be @T<id> or x y z")
            for k, v in kw.items():
                if k == "dist":
                    pargs["dist"] = _finite(v, k)
                elif k == "dir":
                    low = v.strip().lower()
                    if low not in ("auto", "back", "forward", "left", "right", "up", "down"):
                        raise ValueError("pull dir must be auto/back/forward/left/right/up/down")
                    pargs["dir"] = low
                elif k == "by":
                    nums = _parse_nums(v, "by")
                    if len(nums) != 3:
                        raise ValueError("pull by requires dx,dy,dz")
                    pargs["by"] = (nums[0], nums[1], nums[2])
                elif k in ("pitch", "roll", "speed"):
                    pargs[k] = _finite(v, k)
                elif k == "yaw":
                    pargs["yaw"] = "auto" if v.strip().lower() == "auto" else _finite(v, k)
                elif k == "release":
                    pargs["release"] = _bool(v, k)
                elif k == "find_handle":
                    pargs["find_handle"] = _bool(v, k)
                elif k in ("dx", "dy", "dz"):
                    off = list(pargs.get("offset") or (0.0, 0.0, 0.0))
                    off[{"dx": 0, "dy": 1, "dz": 2}[k]] = _finite(v, k)
                    pargs["offset"] = tuple(off)
                else:
                    raise ValueError(f"unknown pull option {k!r}")
            return RobotCommand("pull", pargs, text)

        if verb == "swing":
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            if not tgt:
                raise ValueError("usage: swing [<arm>] <@T<id> | x y z> hinge=hx,hy,hz angle=<deg> [axis=0,0,1] [mode=push|pull]")
            sargs: dict[str, Any] = {"arm": arm}
            _pref, _pxyz = _parse_pipe_target(tgt)
            if _pxyz is not None:
                sargs["xyz"] = _pxyz
            elif _pref is not None:
                sargs["ref"] = _pref
            elif len(tgt) == 1 and tgt[0].startswith("@"):
                ref = _clean_ref_token(tgt[0])
                if not ref:
                    raise ValueError("empty @ref")
                sargs["ref"] = ref
            elif len(tgt) == 3:
                sargs["xyz"] = (_finite(tgt[0], "x"), _finite(tgt[1], "y"), _finite(tgt[2], "z"))
            else:
                raise ValueError("swing target must be @T<id> or x y z")
            for k, v in kw.items():
                if k == "hinge":
                    if v.strip().lower() == "auto":
                        sargs["hinge"] = "auto"
                    else:
                        nums = _parse_nums(v, "hinge")
                        if len(nums) != 3:
                            raise ValueError("swing hinge requires auto or hx,hy,hz")
                        sargs["hinge"] = (nums[0], nums[1], nums[2])
                elif k == "axis":
                    if v.strip().lower() == "auto":
                        sargs["axis"] = "auto"
                    else:
                        nums = _parse_nums(v, "axis")
                        if len(nums) != 3:
                            raise ValueError("swing axis requires auto or ax,ay,az")
                        sargs["axis"] = (nums[0], nums[1], nums[2])
                elif k in ("angle", "press", "tilt", "speed", "pitch"):
                    sargs[k] = _finite(v, k)
                elif k == "mode":
                    low = v.strip().lower()
                    if low not in ("push", "pull", "grasp"):
                        raise ValueError("swing mode must be push or pull")
                    sargs["mode"] = "pull" if low == "grasp" else low
                elif k in ("release", "find_handle"):
                    sargs[k] = _bool(v, k)
                else:
                    raise ValueError(f"unknown swing option {k!r}")
            if "hinge" not in sargs:
                if "ref" in sargs:
                    sargs["hinge"] = "auto"
                else:
                    raise ValueError("swing requires hinge=hx,hy,hz (or use swing @T<id> mode=pull|push for auto hinge)")
            if "angle" not in sargs and sargs.get("hinge") != "auto":
                raise ValueError("swing with explicit hinge requires angle=<deg>")
            return RobotCommand("swing", sargs, text)

        if verb in ("align", "insert"):
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            if not tgt:
                raise ValueError(
                    f"usage: {verb} [<arm>] <@T<id> | x y z> [query=\"...\"] [z=<plane_z>] [pitch=90] [yaw=auto]"
                )
            vargs: dict[str, Any] = {"arm": arm}
            _pref, _pxyz = _parse_pipe_target(tgt)
            if _pxyz is not None:
                vargs["xyz"] = _pxyz
            elif _pref is not None:
                vargs["ref"] = _pref
            elif len(tgt) == 1 and tgt[0].startswith("@"):
                ref = _clean_ref_token(tgt[0])
                if not ref:
                    raise ValueError("empty @ref")
                vargs["ref"] = ref
            elif len(tgt) == 3:
                vargs["xyz"] = (_finite(tgt[0], "x"), _finite(tgt[1], "y"), _finite(tgt[2], "z"))
            else:
                raise ValueError(f"{verb} target must be @T<id> or x y z")
            for k, v in kw.items():
                if k == "query":
                    vargs["query"] = v.strip().strip("\"'")
                elif k in ("z", "height", "pitch", "roll", "tol_mm", "depth", "twist", "search_r_mm", "speed"):
                    vargs[k] = _finite(v, k)
                elif k == "iters":
                    vargs["iters"] = max(1, min(6, int(_finite(v, k))))
                elif k == "yaw":
                    vargs["yaw"] = "auto" if v.strip().lower() == "auto" else _finite(v, k)
                elif k in ("release", "align", "yaw_search", "horizontal"):
                    vargs[k] = _bool(v, k)
                elif k == "mode":
                    low = v.strip().lower()
                    if low not in ("auto", "slot", "hole", "feature"):
                        raise ValueError(f"{verb} mode must be auto/slot/hole/feature")
                    vargs["mode"] = low
                elif k == "cam":
                    low = v.strip().lower()
                    vargs["cam"] = "auto" if low == "auto" else prof.resolve_cam(low)
                elif k in ("dx", "dy", "dz"):
                    off = list(vargs.get("offset") or (0.0, 0.0, 0.0))
                    off[{"dx": 0, "dy": 1, "dz": 2}[k]] = _finite(v, k)
                    vargs["offset"] = tuple(off)
                else:
                    raise ValueError(f"unknown {verb} option {k!r}")
            return RobotCommand(verb, vargs, text)

        if verb == "inspect_fixture":
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            if not tgt:
                raise ValueError("usage: inspect_fixture [<arm>] <@T<id> | x y z> [mode=pull|push]")
            iargs: dict[str, Any] = {"arm": arm}
            _pref, _pxyz = _parse_pipe_target(tgt)
            if _pxyz is not None:
                iargs["xyz"] = _pxyz
            elif _pref is not None:
                iargs["ref"] = _pref
            elif len(tgt) == 1 and tgt[0].startswith("@"):
                ref = _clean_ref_token(tgt[0])
                if not ref:
                    raise ValueError("empty @ref")
                iargs["ref"] = ref
            elif len(tgt) == 3:
                iargs["xyz"] = (_finite(tgt[0], "x"), _finite(tgt[1], "y"), _finite(tgt[2], "z"))
            else:
                raise ValueError("inspect_fixture target must be @T<id> or x y z")
            for k, v in kw.items():
                if k == "mode":
                    low = v.strip().lower()
                    if low not in ("pull", "push"):
                        raise ValueError("inspect_fixture mode must be pull or push")
                    iargs["mode"] = low
                elif k == "angle":
                    iargs["angle"] = _finite(v, k)
                else:
                    raise ValueError(f"unknown inspect_fixture option {k!r}")
            return RobotCommand("inspect_fixture", iargs, text)

        if verb == "turn_knob":
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            if not tgt:
                raise ValueError("usage: turn_knob [<arm>] <@T<id> | x y z> [angle=90] [pitch=90] [radius=0] [dir=cw|ccw]")
            kargs: dict[str, Any] = {"arm": arm}
            _pref, _pxyz = _parse_pipe_target(tgt)
            if _pxyz is not None:
                kargs["xyz"] = _pxyz
            elif _pref is not None:
                kargs["ref"] = _pref
            elif len(tgt) == 1 and tgt[0].startswith("@"):
                ref = _clean_ref_token(tgt[0])
                if not ref:
                    raise ValueError("empty @ref")
                kargs["ref"] = ref
            elif len(tgt) == 3:
                kargs["xyz"] = (_finite(tgt[0], "x"), _finite(tgt[1], "y"), _finite(tgt[2], "z"))
            else:
                raise ValueError("turn_knob target must be @T<id> or x y z")
            for k, v in kw.items():
                if k in ("angle", "pitch", "radius", "speed"):
                    kargs[k] = _finite(v, k)
                elif k == "yaw":
                    kargs["yaw"] = "auto" if v.strip().lower() == "auto" else _finite(v, k)
                elif k == "dir":
                    low = v.strip().lower()
                    if low not in ("cw", "ccw", "left", "right"):
                        raise ValueError("turn_knob dir must be cw/ccw/left/right")
                    kargs["dir"] = low
                elif k == "release":
                    kargs["release"] = _bool(v, k)
                elif k in ("dx", "dy", "dz"):
                    off = list(kargs.get("offset") or (0.0, 0.0, 0.0))
                    off[{"dx": 0, "dy": 1, "dz": 2}[k]] = _finite(v, k)
                    kargs["offset"] = tuple(off)
                else:
                    raise ValueError(f"unknown turn_knob option {k!r}")
            return RobotCommand("turn_knob", kargs, text)

        if verb == "refine":
            if not rest:
                raise ValueError('usage: refine <@T1|"query">')
            target = " ".join(rest).strip()
            return RobotCommand("refine", {"target": target}, text)

        if verb in ("goto", "move"):
            pos, kw = _split_kv(rest)
            arm, tgt = _extract_arm(pos, prof)
            if not tgt:
                raise ValueError("usage: goto [<arm>] <x y z | @ref | by dx dy dz> [opts]")
            args = {"arm": arm}
            if tgt[0].lower() == "by":
                if len(tgt) != 4:
                    raise ValueError("usage: goto [<arm>] by <dx> <dy> <dz> [opts]")
                args["by"] = (_finite(tgt[1], "dx"), _finite(tgt[2], "dy"), _finite(tgt[3], "dz"))
            elif tgt[0].startswith("@"):
                ref = tgt[0][1:].strip()
                if not ref:
                    raise ValueError("empty @ref")
                if len(tgt) > 1:
                    ref = " ".join([ref, *tgt[1:]])
                args["ref"] = ref
            elif len(tgt) == 3:
                args["xyz"] = (_finite(tgt[0], "x"), _finite(tgt[1], "y"), _finite(tgt[2], "z"))
            else:
                raise ValueError("goto target must be x y z, @ref, or by dx dy dz")

            offset = [0.0, 0.0, 0.0]
            has_offset = False
            for k, v in kw.items():
                if k == "dx":
                    offset[0] = _finite(v, k); has_offset = True
                elif k == "dy":
                    offset[1] = _finite(v, k); has_offset = True
                elif k == "dz":
                    offset[2] = _finite(v, k); has_offset = True
                elif k in ("pitch", "roll", "speed"):
                    args[k] = _finite(v, k)
                elif k == "yaw":
                    args[k] = "auto" if v.strip().lower() == "auto" else _finite(v, k)
                elif k == "grip":
                    args[k] = _parse_grip(v, allow_light=prof.supports_light_grip)
                elif k == "path":
                    low = v.strip().lower()
                    if low not in ("auto", "line", "swing"):
                        raise ValueError(f"path must be auto/line/swing, got {v!r}")
                    args[k] = low
                elif k in ("contact", "gentle", "top", "dry_run"):
                    args[k] = _bool(v, k)
                else:
                    raise ValueError(f"unknown goto option {k!r}")
            if has_offset:
                args["offset"] = tuple(offset)
            return RobotCommand("goto", args, text)
    except ValueError as exc:
        return Rejected(text, str(exc))

    return Rejected(text, f"unhandled verb {verb!r}")


@dataclass
class RobotLineParser:
    """Incrementally turn streamed text chunks into RobotCommand / Rejected items."""

    profile: EmbodimentProfile | None = None
    buffer: str = ""
    in_fence: bool = False
    prose: list[str] = field(default_factory=list)
    strict: bool = False
    enable_skills: bool = True

    def feed(self, chunk: str) -> list[Parsed]:
        self.buffer += _BR_SPLIT_RE.sub("\n", chunk)
        out: list[Parsed] = []
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            item = self._consume(line)
            if item is not None:
                out.append(item)
        return out

    def flush(self) -> list[Parsed]:
        tail, self.buffer = self.buffer, ""
        if not tail.strip():
            return []
        item = self._consume(tail)
        return [item] if item is not None else []

    def _consume(self, line: str) -> Parsed | None:
        stripped = line.strip()
        if stripped.startswith("```"):
            self.in_fence = not self.in_fence
            return None
        parsed = parse_line(stripped, profile=self.profile, enable_skills=self.enable_skills)
        if parsed is None:
            return None
        if not self.strict and isinstance(parsed, Rejected) and parsed.reason.startswith("unknown verb"):
            self.prose.append(stripped)
            return None
        return parsed
