"""Dedicated tabletop Perception Service for RUA-Flow.

Runs independently of the high-level Planner (before Turn 1, via `scan`, or via `refine`) so
routine `find` / `measure` / sub-part probing / Set-of-Mark rendering happen locally in a single
batch without spending slow Planner LLM round-trips.
"""

from __future__ import annotations

import colorsys
import re
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# General ARX X5 physical threshold: max gripper opening is ~8.9 cm.
# Objects whose shorter horizontal footprint exceeds this are flagged `wide` and probed for
# graspable sub-parts on the already-cached head image.
GRIPPER_MAX_SPAN_M = 0.085

CONTAINER_WORDS = frozenset(
    {
        "dustbin",
        "trash",
        "bin",
        "wastebasket",
        "garbage",
        "basket",
        "tray",
        "box",
        "crate",
        "container",
        "bucket",
        "plate",
        "bowl",
        "dish",
        "drawer",
        "shelf",
        "rack",
        "holder",
        "mat",
        "pad",
        "coaster",
        "stand",
        "sink",
        "pot",
        "pan",
    }
)

GRASP_SUBPART_QUERIES = ("handle", "strap", "rim", "neck", "knob", "stem")

QUERY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "dustbin": ("trash bin", "bin", "trash can"),
    "trash can": ("trash bin", "bin", "dustbin"),
    "trash": ("trash bin", "bin"),
    "bin": ("trash bin", "dustbin", "basket"),
    "mug": ("cup",),
    "cup": ("mug",),
    "block": ("cube",),
    "cube": ("block",),
}

_STOP_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "fully", "completely", "securely", "precisely", "gently", "slowly",
        "carefully", "firmly", "tightly", "all", "both", "each", "out", "back", "off", "down", "up",
        "that",
        "these",
        "those",
        "all",
        "both",
        "each",
        "every",
        "some",
        "any",
        "other",
        "another",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "first",
        "second",
        "third",
        "last",
        "next",
        "same",
        "different",
        "various",
        "several",
        "many",
        "few",
        "it",
        "them",
        "they",
        "its",
        "their",
        "yourself",
        "itself",
        "table",
        "tabletop",
        "surface",
        "desk",
        "workspace",
        "top",
        "bottom",
        "side",
        "center",
        "middle",
        "left",
        "right",
        "front",
        "back",
        "up",
        "down",
        "in",
        "on",
        "at",
        "to",
        "of",
        "for",
        "from",
        "with",
        "by",
        "into",
        "onto",
        "over",
        "under",
        "above",
        "below",
        "near",
        "beside",
        "next",
        "between",
        "inside",
        "outside",
        "away",
        "together",
        "apart",
        "straight",
        "neatly",
        "carefully",
        "gently",
        "cleanly",
        "upright",
        "flat",
        "row",
        "line",
        "order",
        "pile",
        "tower",
        "stack",
        "hand",
        "hands",
        "arm",
        "arms",
        "gripper",
        "robot",
        "handover",
        "needed",
        "necessary",
        "possible",
        "when",
        "if",
        "then",
        "and",
        "or",
        "using",
        "use",
        "via",
        "without",
        "while",
        "after",
        "before",
        "until",
        "so",
        "as",
        "cm",
        "mm",
        "m",
        "meter",
        "meters",
        "inch",
        "inches",
        "height",
        "distance",
        "texture",
        "textures",
        "color",
        "colors",
        "colour",
        "colours",
        "size",
        "sizes",
        "shape",
        "shapes",
        "position",
        "positions",
        "place",
        "spot",
        "zone",
        "area",
        "object",
        "objects",
        "item",
        "items",
        "thing",
        "things",
        "piece",
        "pieces",
        "please",
        "try",
        "make",
        "sure",
        "keep",
        "home",
        "reset",
        "precisely",
        "accurately",
        "properly",
        "exact",
        "exactly",
        "category",
        "categories",
        "corresponding",
        "orientation",
        "opponent",
        "liquid",
        "correct",
        "correctly",
        "matching",
        "placement",
        "sequence",
        "largest",
        "smallest",
        "number",
        "value",
        "form",
        "goal",
        "target",
        "demonstrated",
        "shown",
        "given",
        "already",
        "still",
        "again",
        "back",
        "only",
        "just",
        "pressing",
        "pressed",
        "according",
        "required",
        "times",
        "confirm",
        "confirming",
        "remaining",
    }
)

_LEADING_VERBS = frozenset(
    {
        "pick",
        "pickup",
        "grab",
        "grasp",
        "lift",
        "raise",
        "hold",
        "take",
        "get",
        "put",
        "place",
        "set",
        "drop",
        "throw",
        "toss",
        "dump",
        "discard",
        "insert",
        "push",
        "pull",
        "slide",
        "move",
        "carry",
        "transfer",
        "pass",
        "hand",
        "stack",
        "align",
        "arrange",
        "sort",
        "organize",
        "group",
        "collect",
        "clean",
        "clear",
        "open",
        "close",
        "turn",
        "flip",
        "rotate",
        "pour",
        "press",
        "click",
        "tap",
        "sweep",
        "wipe",
        "hang",
        "cover",
        "uncover",
        "stand",
        "lay",
        "fold",
        "unfold",
        "find",
        "locate",
        "measure",
        "look",
        "return",
        "give",
        "bring",
        "observe",
        "observing",
        "remember",
        "watch",
        "wait",
        "waiting",
        "swap",
        "exchange",
        "declare",
        "announce",
        "match",
        "imitate",
        "repeat",
        "copy",
        "fasten",
        "tighten",
        "unscrew",
        "plug",
        "unplug",
        "deposit",
        "classify",
        "play",
        "strike",
        "hit",
        "build",
        "make",
        "fill",
        "empty",
        "create",
        "form",
        "win",
        "navigate",
        "go",
        "walk",
        "drive",
        "approach",
        "placing",
        "setting",
        "picking",
    }
)

_PLURAL_KEEP = frozenset({"headphones", "scissors", "glasses", "sunglasses", "tongs", "pliers", "tweezers", "chopsticks", "pants", "shorts", "jeans", "clothes", "shoes", "gloves", "socks", "keys"})

_HOVER_RE = re.compile(
    r"robot\.goto\(\s*['\"](left|right|arm)['\"]\s*,\s*\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)"
    r"(?:[^)]*pitch\s*=\s*([-+]?\d*\.?\d+))?(?:[^)]*yaw\s*=\s*([-+]?\d*\.?\d+))?",
    re.I,
)

# High-contrast, colorblind-friendly RGB palette for Set-of-Mark overlays
SOM_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 89, 94),   # coral red
    (25, 130, 196),  # vivid blue
    (138, 201, 38),  # lime green
    (255, 190, 11),  # amber yellow
    (155, 93, 229),  # violet
    (0, 187, 249),   # cyan
    (251, 86, 7),    # orange
    (241, 91, 181),  # magenta
)


_IRREGULAR_SINGULARS = {"shelves": "shelf", "knives": "knife", "leaves": "leaf", "halves": "half", "loaves": "loaf"}

def _singularize(word: str) -> str:
    w = word.lower().strip()
    if w in _IRREGULAR_SINGULARS:
        return _IRREGULAR_SINGULARS[w]
    if len(w) <= 3 or w in _PLURAL_KEEP:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "zes", "ses")) and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def extract_target_queries(instruction: str, *, max_queries: int = 5) -> list[str]:
    """Extract concise, general SAM3-friendly noun phrases from a task instruction."""
    text = (instruction or "").strip().lower()
    if not text:
        return []
    # Drop trailing parentheticals, simulator metadata suffixes (e.g. "view 0 0 100 ... initstate 0 noise 39"), and numeric units
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\b(?:view|initstate|noise|seed|camera_shift|distractor)(?:\s*=|\s+)[-+]?\d+.*$", " ", text)
    text = re.sub(r"\bby\s+\d+(?:\.\d+)?\s*(?:cm|mm|m|meters?|in|inches?)\b", " ", text)
    # Split on clause/preposition boundaries
    chunks = re.split(
        r"[,.;:!?]+|\b(?:and|or|then|into|onto|in|on|at|to|from|with|without|using|via|when|if|while|by|over|under|above|below|near|beside|between|inside|outside|of|for|after|before)\b",
        text,
    )
    out: list[str] = []
    seen: set[str] = set()
    for raw in chunks:
        toks = re.findall(r"[a-z]+(?:-[a-z]+)?", raw)
        # Strip leading verbs and stopwords
        while toks and (toks[0] in _LEADING_VERBS or toks[0] in _STOP_WORDS):
            toks.pop(0)
        # Strip trailing stopwords/verbs
        while toks and (toks[-1] in _STOP_WORDS or toks[-1] in _LEADING_VERBS):
            toks.pop()
        # Keep only non-stop interior tokens (keep color/material adjectives before head noun)
        cleaned: list[str] = []
        for tok in toks:
            if tok in _STOP_WORDS or tok in _LEADING_VERBS:
                if cleaned:
                    break
                continue
            cleaned.append(tok)
        if not cleaned:
            continue
        # Cap phrase length to 3 words (keep rightmost: adjective(s) + head noun)
        cleaned = cleaned[-3:]
        cleaned[-1] = _singularize(cleaned[-1])
        phrase = " ".join(cleaned)
        if len(phrase) < 2 or phrase in _STOP_WORDS:
            continue
        if phrase not in seen:
            seen.add(phrase)
            out.append(phrase)
            if len(out) >= max_queries:
                break
    return out


def fallback_queries(query: str) -> list[str]:
    """Return simpler/synonym queries to try only if `query` yields zero SAM3 masks."""
    q = query.strip().lower()
    alts: list[str] = []
    parts = q.split()
    sing_q = _singularize(q) if len(parts) == 1 else q
    if sing_q != q and sing_q not in _STOP_WORDS:
        alts.append(sing_q)
    if len(parts) > 1:
        head = _singularize(parts[-1])
        if head != q and head not in _STOP_WORDS:
            alts.append(head)
    for key in (q, sing_q):
        for syn in QUERY_SYNONYMS.get(key, ()):
            if syn not in alts:
                alts.append(syn)
    if len(parts) > 1:
        for syn in QUERY_SYNONYMS.get(_singularize(parts[-1]), ()):
            if syn not in alts:
                alts.append(syn)
    return alts


FLAT_SURFACE_WORDS = frozenset({"mat", "pad", "coaster", "placemat", "mousepad"})


def is_container_label(label: str) -> bool:
    toks = re.findall(r"[a-z]+", (label or "").lower())
    return any(_singularize(t) in CONTAINER_WORDS for t in toks)


def is_flat_surface_label(label: str) -> bool:
    toks = re.findall(r"[a-z]+", (label or "").lower())
    return any(_singularize(t) in FLAT_SURFACE_WORDS for t in toks)


def parse_hover_hint(text: str | None) -> dict[str, Any] | None:
    """Parse HexaShell's `robot.goto('arm', (x, y, z), pitch=P, yaw=Y)` refinement hint."""
    if not text:
        return None
    m = _HOVER_RE.search(text)
    if not m:
        return None
    return {
        "arm": m.group(1).lower(),
        "xyz": [round(float(m.group(2)), 3), round(float(m.group(3)), 3), round(float(m.group(4)), 3)],
        "pitch": float(m.group(5)) if m.group(5) is not None else 60.0,
        "yaw": float(m.group(6)) if m.group(6) is not None else 0.0,
    }


def classify_mask_flags(
    warning: str | None,
    views: Sequence[str] | None,
    err_mm: float | None,
    size: Sequence[float] | None,
    label: str,
    *,
    max_span_m: float = GRIPPER_MAX_SPAN_M,
) -> list[str]:
    flags: list[str] = []
    w = (warning or "").lower()
    if "height unknown" in w or "height guessed" in w:
        flags.append("h?")
    if "agree only roughly" in w:
        flags.append("rough")
    if "partly hidden" in w:
        flags.append("occ")
    if size and len(size) >= 2:
        min_xy = min(float(size[0]), float(size[1]))
        if min_xy > float(max_span_m) and not is_container_label(label):
            flags.append(f"wide>{min_xy * 100:.1f}cm")
    if is_container_label(label):
        flags.append("container")
    return flags


def needs_refine(meta: dict[str, Any], views: Sequence[str] | None, err_mm: float | None) -> bool:
    """True when a measured thing has large/unknown depth uncertainty and a wrist hover hint."""
    if not meta.get("hover"):
        return False
    flags = set(meta.get("flags") or ())
    if "container" in flags:
        return False
    nv = len(views or ())
    if "rough" in flags:
        return True
    if nv <= 1:
        if err_mm is None:
            return True
        if float(err_mm) >= 12.0:
            return True
    return False


def estimate_mask_color(rgb: np.ndarray, pixels: np.ndarray) -> str | None:
    """Fast dominant color label (<1 ms) from masked RGB pixels."""
    try:
        ys, xs = np.nonzero(pixels)
        if ys.size == 0:
            return None
        step = max(1, ys.size // 1024)
        sample = rgb[ys[::step], xs[::step]].astype(np.float32)
        med = np.median(sample, axis=0) / 255.0
        r, g, b = float(med[0]), float(med[1]), float(med[2])
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        deg = h * 360.0
        if v < 0.22:
            return "black"
        if s < 0.14:
            if v > 0.78:
                return "white"
            if v > 0.45:
                return "gray"
            return "dark"
        if deg < 15 or deg >= 345:
            return "pink" if (v > 0.72 and s < 0.45) else "red"
        if deg < 42:
            if v < 0.52 or (s < 0.50 and v < 0.68):
                return "brown"
            return "cream" if (v > 0.80 and s < 0.30) else "orange"
        if deg < 68:
            return "cream" if (v > 0.84 and s < 0.28) else "yellow"
        if deg < 160:
            return "green"
        if deg < 200:
            return "cyan"
        if deg < 255:
            return "blue"
        if deg < 305:
            return "purple"
        return "pink"
    except Exception:
        return None


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return inter / max(1, union)


def render_som_overlay(
    rgb: np.ndarray,
    items: Sequence[dict[str, Any]],
    *,
    title: str | None = None,
) -> np.ndarray:
    """Render a crisp combined Set-of-Mark overlay with faint mask tints and `@T<id>` tags."""
    canvas = np.asarray(rgb, dtype=np.uint8).copy()
    h, w = canvas.shape[:2]
    for item in items:
        pix = item.get("pixels")
        if pix is not None and isinstance(pix, np.ndarray) and pix.shape[:2] == (h, w):
            tid = int(item["id"])
            col = np.array(SOM_PALETTE[(tid - 1) % len(SOM_PALETTE)], dtype=np.float32)
            canvas[pix] = np.clip(canvas[pix].astype(np.float32) * 0.80 + col * 0.20, 0, 255).astype(np.uint8)

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    except Exception:
        font = ImageFont.load_default()

    # Keep track of placed tag boxes so labels don't overlap when objects are close
    placed: list[tuple[int, int, int, int]] = []
    for item in items:
        tid = int(item["id"])
        box = item.get("box")
        col = SOM_PALETTE[(tid - 1) % len(SOM_PALETTE)]
        if not box:
            continue
        x0, y0, x1, y1 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
        tag = f"@T{tid}"
        if item.get("color"):
            tag += f" {item['color'][:3]}"
        elif item.get("subpart"):
            tag += "*"
        bbox = draw.textbbox((0, 0), tag, font=font)
        tw = (bbox[2] - bbox[0]) + 6
        th = (bbox[3] - bbox[1]) + 4
        tx = max(2, min(w - tw - 2, x0))
        ty = y0 - th - 1 if y0 - th - 1 >= 18 else min(h - th - 2, y1 + 1)
        for px0, py0, px1, py1 in placed:
            if not (tx + tw < px0 or tx > px1 or ty + th < py0 or ty > py1):
                ty = min(h - th - 2, py1 + 2)
        placed.append((tx, ty, tx + tw, ty + th))
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=col)
        lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
        fg = (12, 16, 22) if lum > 155 else (255, 255, 255)
        draw.text((tx + 3, ty + 2), tag, fill=fg, font=font)

    if title:
        draw.rectangle([0, 0, w, 17], fill=(12, 16, 22))
        draw.text((6, 2), title[:95], fill=(220, 232, 248), font=font)

    return np.asarray(img, dtype=np.uint8)


def format_thing_compact(
    t: dict[str, Any],
    *,
    profile: Any | None = None,
    base_pose: Sequence[float] | None = None,
) -> str:
    """One compact, token-efficient line per measured Thing for the Planner's Scene memory."""
    tid = t["id"]
    label = str(t.get("label") or "obj").strip()
    color = t.get("color")
    if color and color.lower() not in label.lower():
        name = f"{label}({color})"
    else:
        name = label
    c = t.get("center")
    c_s = f"({c[0]:.3f},{c[1]:.3f},{c[2]:.3f})" if c else "?"
    top = t.get("top")
    top_s = f" top={top:.3f}" if top is not None else ""
    sz = t.get("size")
    sz_s = f" sz={sz[0]*100:.1f}x{sz[1]*100:.1f}x{sz[2]*100:.1f}cm" if sz else ""
    bbox_s = ""
    if c is not None and sz is not None and len(sz) >= 3 and max(float(sz[0]), float(sz[1]), float(sz[2])) >= 0.18:
        _yaw = t.get("grip_yaw")
        if _yaw is not None:
            import math as _m
            _conv = getattr(profile, "pour_axis_convention", "arm_y_forward") if profile is not None else "arm_y_forward"
            _long_deg = float(_yaw) if _conv == "arm_x_forward" else (float(_yaw) - 90.0)
            _lr = _m.radians(_long_deg)
            _hx = 0.5 * (abs(_m.cos(_lr)) * float(sz[0]) + abs(_m.sin(_lr)) * float(sz[1]))
            _hy = 0.5 * (abs(_m.sin(_lr)) * float(sz[0]) + abs(_m.cos(_lr)) * float(sz[1]))
            if _hx >= _hy or _hx >= 0.08:
                bbox_s = f" x=[{float(c[0])-_hx:.2f},{float(c[0])+_hx:.2f}]"
            else:
                bbox_s = f" y=[{float(c[1])-_hy:.2f},{float(c[1])+_hy:.2f}]"
        else:
            xmin = float(c[0]) - 0.5 * float(sz[0])
            xmax = float(c[0]) + 0.5 * float(sz[0])
            bbox_s = f" x=[{xmin:.2f},{xmax:.2f}]"
    yaw = t.get("grip_yaw")
    yaw_s = f" yaw={yaw:.0f}" if yaw is not None else " yaw=any"
    views = t.get("views") or []
    err = t.get("err_mm")
    v_s = f" v={len(views)}" + (f"±{err:.0f}mm" if err is not None else "")
    dual_arm = True if profile is None else bool(getattr(profile, "has_dual_arm", True))
    arm_s = ""
    if c is not None and dual_arm:
        arm_s = " arm=L" if float(c[0]) < -0.02 else " arm=R"
    on = t.get("on")
    on_s = f" on={on}" if on and on != "table" else ""
    flags = list(t.get("flags") or ())
    if "rough" in flags and not needs_refine({"hover": t.get("hover"), "flags": flags}, views, err):
        flags = [("rough(check-masks)" if f == "rough" else f) for f in flags]
    max_w = float(getattr(profile, "skill_max_width_m", GRIPPER_MAX_SPAN_M)) if profile is not None else GRIPPER_MAX_SPAN_M
    if sz is not None and len(sz) >= 2 and min(float(sz[0]), float(sz[1])) > max_w:
        if not any(f.startswith("wide") for f in flags):
            flags.append("wide->rim")
    if profile is not None and getattr(profile, "has_mobile_base", False) and c is not None and base_pose is not None and len(base_pose) >= 2:
        dist_xy = float(((float(c[0]) - float(base_pose[0])) ** 2 + (float(c[1]) - float(base_pose[1])) ** 2) ** 0.5)
        if dist_xy > 0.72:
            flags.append(f"far={dist_xy:.2f}m->drive")
    if t.get("parent_id"):
        flags.append(f"part:@T{t['parent_id']}")
    flag_s = f" [{' '.join(flags)}]" if flags else ""
    return f"@T{tid} {name} c={c_s}{top_s}{sz_s}{bbox_s}{yaw_s}{v_s}{arm_s}{on_s}{flag_s}"


_PREP_CUT_RE = re.compile(
    r"\b(?:with|without|lying|sitting|standing|resting|on|in|at|near|next|beside|inside|from|of|by|that|which)\b",
    re.I,
)
_GENERIC_PART_SUFFIXES = frozenset({"opening", "rim", "top", "mouth", "edge", "center", "side"})


def query_root(label: str) -> str:
    """Return the normalized singular head noun of a query or object label (for stale matching)."""
    raw = (label or "").lower().strip()
    head = _PREP_CUT_RE.split(raw, maxsplit=1)[0]
    toks = re.findall(r"[a-z]+", head) or re.findall(r"[a-z]+", raw)
    if not toks:
        return ""
    if len(toks) >= 2 and toks[-1] in _GENERIC_PART_SUFFIXES and _singularize(toks[-2]) in CONTAINER_WORDS:
        return _singularize(toks[-2])
    return _singularize(toks[-1])


def format_scene_compact(
    things: Sequence[dict[str, Any]],
    *,
    profile: Any | None = None,
    base_pose: Sequence[float] | None = None,
) -> str:
    found = [t for t in things if t.get("found", True) and t.get("center") is not None]
    if not found:
        return "(none)"
    fresh = [t for t in found if "stale" not in (t.get("flags") or ())]
    stale = [t for t in found if "stale" in (t.get("flags") or ())]
    lines = [format_thing_compact(t, profile=profile, base_pose=base_pose) for t in fresh]
    if stale:
        lines.append("Stale (re-scanned, likely moved; do not reuse old coords): " + ", ".join(f"@T{t['id']}({t.get('label','obj')})" for t in stale))
    return "\n".join(lines) if lines else "(none)"
