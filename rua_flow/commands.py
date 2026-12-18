"""Streaming line-command grammar for embodied manipulation (adapted from Freefall commands.py).

Every complete line emitted by a Planner (or MCP/UI client) is parsed into a typed RobotCommand
immediately while the model keeps streaming.
"""

from __future__ import annotations

import math
import shlex
from dataclasses import dataclass, field
from typing import Any

ARMS = ("left", "right")
CAMS = ("head", "left_wrist", "right_wrist", "all", "left", "right")
MUTATING = frozenset({"goto", "grip", "home", "wait", "pick", "place", "handoff", "press", "push", "pour"})
TERMINAL = frozenset({"done", "ask"})
VERBS = frozenset({"look", "find", "measure", "scan", "refine", "to_world", "to_pixel", "goto", "move", "grip", "gripper", "home", "wait", "pick", "place", "handoff", "press", "push", "pour", "say", "note", "ask", "done"})


@dataclass(frozen=True)
class RobotCommand:
    verb: str
    args: dict[str, Any] = field(default_factory=dict)
    raw: str = ""

    @property
    def mutating(self) -> bool:
        if self.verb == "goto" and self.args.get("dry_run") is True:
            return False
        return self.verb in MUTATING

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


def _parse_cam(val: str, *, allow_all: bool = False) -> str:
    low = val.strip().lower()
    allowed = CAMS if allow_all else ("head", "left_wrist", "right_wrist", "left", "right")
    if low not in allowed:
        raise ValueError(f"unknown camera {val!r}")
    return "left_wrist" if low == "left" else "right_wrist" if low == "right" else low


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


def _parse_grip(val: str) -> str | float:
    low = val.strip().lower()
    if low in ("open", "close"):
        return low
    num = _finite(low, "grip")
    if not (0.0 <= num <= 1.0):
        raise ValueError(f"grip must be open, close, or 0..1, got {val!r}")
    return num


def parse_line(raw: str) -> Parsed | None:
    """Parse one line. Returns None for blank lines or comments, Rejected for invalid syntax."""
    text = raw.strip()
    if not text or text.startswith("#") or text.startswith("//") or text.startswith("```"):
        return None
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        return Rejected(text, f"unclosed quote: {exc}")
    if not tokens:
        return None

    verb = tokens[0].lower()
    if verb not in VERBS:
        return Rejected(text, f"unknown verb {tokens[0]!r}")

    rest = tokens[1:]
    try:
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
            arm = rest[0].lower() if rest else "both"
            if arm not in ("left", "right", "both"):
                raise ValueError(f"home arm must be left, right, or both, got {arm!r}")
            return RobotCommand("home", {"arm": arm}, text)

        if verb in ("grip", "gripper"):
            if len(rest) != 2:
                raise ValueError("usage: grip <left|right> <open|close|0..1>")
            arm = rest[0].lower()
            if arm not in ARMS:
                raise ValueError(f"arm must be left or right, got {arm!r}")
            return RobotCommand("grip", {"arm": arm, "opening": _parse_grip(rest[1])}, text)

        if verb == "look":
            pos, kw = _split_kv(rest)
            cams = "head"
            l_args: dict[str, Any] = {"grid": False, "marks": None, "masks": False, "tile": False}
            for tok in pos:
                low = tok.lower()
                if low in ("grid", "masks", "tile"):
                    l_args[low] = True
                elif low == "marks":
                    l_args["marks"] = None
                elif low in CAMS:
                    cams = _parse_cam(low, allow_all=True)
                else:
                    raise ValueError(f"unexpected look argument {tok!r}")
            for k, v in kw.items():
                if k in ("grid", "tile"):
                    l_args[k] = _bool(v, k)
                elif k == "masks":
                    low = v.strip().lower()
                    if low in ("1", "true", "yes", "on", "0", "false", "no", "off"):
                        l_args["masks"] = _bool(v, k)
                    else:
                        refs = [r.strip().strip("[]()") for r in v.split(",") if r.strip().strip("[]()")]
                        if not refs:
                            raise ValueError("masks requires true/false or @T/@M refs")
                        l_args["masks"] = refs
                elif k == "marks":
                    low = v.strip().lower()
                    if low in ("0", "false", "no", "off", "none", ""):
                        l_args["marks"] = None
                    elif low in ("1", "true", "yes", "on"):
                        l_args["marks"] = None
                    else:
                        l_args["marks"] = _parse_marks(v)
                elif k == "crop":
                    nums = _parse_nums(v, "crop")
                    if len(nums) != 4:
                        raise ValueError("crop must be x0,y0,x1,y1")
                    l_args["crop"] = tuple(nums)
                elif k == "zoom":
                    z_val = _finite(v, "zoom")
                    if z_val <= 0.0:
                        raise ValueError("zoom must be positive")
                    l_args["zoom"] = min(8.0, max(0.25, z_val))
                elif k in ("cam", "cams"):
                    cams = _parse_cam(v, allow_all=True)
                else:
                    raise ValueError(f"unknown look option {k!r}")
            return RobotCommand("look", {"cams": cams, **l_args}, text)

        if verb == "find":
            pos, kw = _split_kv(rest)
            if not pos and not kw:
                raise ValueError('usage: find <cam> "<query>" | find <cam> at=x,y | box=x0,y0,x1,y1 | points=x1,y1,...')
            cam = "head"
            query = ""
            if pos:
                cam_raw = pos[0].lower()
                if cam_raw in ("head", "left_wrist", "right_wrist", "left", "right"):
                    cam = _parse_cam(cam_raw)
                    query = " ".join(pos[1:]).strip()
                else:
                    query = " ".join(pos).strip()
            if "cam" in kw:
                cam = _parse_cam(kw.pop("cam"))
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
            cam = _parse_cam(pos[0])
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
                    tw_args["pair"] = (_parse_cam(parts[0]), (_finite(parts[1], "pair.x"), _finite(parts[2], "pair.y")))
                else:
                    raise ValueError(f"unknown to_world option {k!r}")
            return RobotCommand("to_world", tw_args, text)

        if verb == "to_pixel":
            pos, kw = _split_kv(rest)
            cam = _parse_cam(kw.pop("cam")) if "cam" in kw else "head"
            if kw:
                raise ValueError(f"unknown to_pixel option {next(iter(kw))!r}")
            if pos and pos[0].lower() in ("head", "left_wrist", "right_wrist", "left", "right"):
                cam = _parse_cam(pos.pop(0))
            elif len(pos) >= 2 and pos[-1].lower() in ("head", "left_wrist", "right_wrist", "left", "right"):
                cam = _parse_cam(pos.pop(-1))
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
                raise ValueError("usage: measure <@M1|@T1|\"query\">")
            target = " ".join(rest).strip()
            return RobotCommand("measure", {"target": target}, text)

        if verb == "scan":
            pos, kw = _split_kv(rest)
            queries = [tok.strip().strip(",") for tok in pos if tok.strip().strip(",")]
            probe = _bool(kw["subparts"], "subparts") if "subparts" in kw else True
            return RobotCommand("scan", {"queries": queries, "subparts": probe}, text)

        if verb in ("pick", "place", "press", "pour"):
            pos, kw = _split_kv(rest)
            if len(pos) < 2:
                raise ValueError(f"usage: {verb} <left|right> <@T<id> | x y z> [opts]")
            arm = pos[0].lower()
            if arm not in ARMS:
                raise ValueError(f"arm must be left or right, got {arm!r}")
            sargs: dict[str, Any] = {"arm": arm}
            if pos[1].startswith("@"):
                ref = pos[1][1:].strip()
                if not ref:
                    raise ValueError("empty @ref")
                sargs["ref"] = ref
            elif len(pos) == 4:
                try:
                    sargs["xyz"] = (_finite(pos[1], "x"), _finite(pos[2], "y"), _finite(pos[3], "z"))
                except ValueError:
                    if verb == "pick":
                        sargs["query"] = " ".join(pos[1:]).strip()
                    else:
                        raise
            elif verb == "pick":
                sargs["query"] = " ".join(pos[1:]).strip()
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
                elif k in ("top", "clear"):
                    sargs[k] = _bool(v, k)
                elif k == "refine":
                    sargs[k] = True if v.strip().lower() == "auto" else _bool(v, k)
                elif k == "side":
                    low = v.strip().lower()
                    if low not in ("auto", "left", "right"):
                        raise ValueError("side must be auto/left/right")
                    sargs[k] = low
                else:
                    raise ValueError(f"unknown {verb} option {k!r}")
            if has_off:
                sargs["offset"] = tuple(off)
            return RobotCommand(verb, sargs, text)

        if verb == "handoff":
            pos, kw = _split_kv(rest)
            if not pos:
                raise ValueError("usage: handoff <left|right> [x y]")
            arm = pos[0].lower()
            if arm not in ARMS:
                raise ValueError(f"arm must be left or right, got {arm!r}")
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
            if len(pos) < 4 or "to" not in [t.lower() for t in pos]:
                raise ValueError("usage: push <left|right> <@T<id> | x y z> to <x2> <y2> [z=0.785]")
            arm = pos[0].lower()
            if arm not in ARMS:
                raise ValueError(f"arm must be left or right, got {arm!r}")
            to_idx = [t.lower() for t in pos].index("to")
            src_toks = pos[1:to_idx]
            dst_toks = pos[to_idx + 1 :]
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

        if verb == "refine":
            if not rest:
                raise ValueError("usage: refine <@T1|\"query\">")
            target = " ".join(rest).strip()
            return RobotCommand("refine", {"target": target}, text)

        if verb in ("goto", "move"):
            pos, kw = _split_kv(rest)
            if len(pos) < 2:
                raise ValueError("usage: goto <arm> <x y z | @ref | by dx dy dz> [opts]")
            arm = pos[0].lower()
            if arm not in ARMS:
                raise ValueError(f"arm must be left or right, got {arm!r}")
            args = {"arm": arm}
            if pos[1].lower() == "by":
                if len(pos) != 5:
                    raise ValueError("usage: goto <arm> by <dx> <dy> <dz> [opts]")
                args["by"] = (_finite(pos[2], "dx"), _finite(pos[3], "dy"), _finite(pos[4], "dz"))
            elif pos[1].startswith("@"):
                ref = pos[1][1:].strip()
                if not ref:
                    raise ValueError("empty @ref")
                if len(pos) > 2:
                    ref = " ".join([ref, *pos[2:]])
                args["ref"] = ref
            elif len(pos) == 4:
                args["xyz"] = (_finite(pos[1], "x"), _finite(pos[2], "y"), _finite(pos[3], "z"))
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
                elif k in ("pitch", "roll"):
                    args[k] = _finite(v, k)
                elif k == "yaw":
                    args[k] = "auto" if v.strip().lower() == "auto" else _finite(v, k)
                elif k == "grip":
                    args[k] = _parse_grip(v)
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

    buffer: str = ""
    in_fence: bool = False
    prose: list[str] = field(default_factory=list)

    def feed(self, chunk: str) -> list[Parsed]:
        self.buffer += chunk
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
        parsed = parse_line(stripped)
        if parsed is None:
            return None
        if isinstance(parsed, Rejected) and parsed.reason.startswith("unknown verb"):
            self.prose.append(stripped)
            return None
        return parsed
