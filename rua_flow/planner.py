"""Streaming Planner loop for RUA-Flow.

Reuses Freefall's Provider contract (`freefall.providers.get_provider`) and `Config` so any
cloud/local model works seamlessly, while providing:
  - A zero-cost `demo` scripted provider for offline verification.
  - Compact, append-only, KV-cache-friendly multi-turn framing (fixed static prefix,
    text-before-images, per-turn state/result deltas, `prompt_cache_key`).
  - Sparse optimistic multi-action macro prompting backed by fast local abort guards.
  - Planner-only isolated `RUA_FLOW_PROXY` pooled HTTP client and full usage telemetry
    (`prompt_tokens`, `cached_tokens`, `completion_tokens`, `reasoning_tokens`).
  - Empty-content retry without modifying `rua_flow/_vendor/freefall`.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Sequence

import httpx

from . import __version__
from ._vendor.freefall.config import Config, _is_loopback, load_config, split_spec
from ._vendor.freefall.providers import Provider, StreamTiming, get_provider
from ._vendor.freefall.providers._http import client as ff_http_client
from ._vendor.freefall.providers.base import ProviderError
from ._vendor.freefall.types import Frame, Message, ToolSpec
from .commands import Rejected, RobotCommand, RobotLineParser, is_motion_verb
from .env import env_bool, env_opt, env_str
from .perception import format_scene_compact
from .profiles import EmbodimentProfile, ROBODOJO_PROFILE, get_profile
from .redact import redact_text as redact
from .trace import get_trace_dir, save_frames, write_json

_TERM_MODEL = (
    'Call `done "<short>"` ONLY when the full task (including lifting/placing/resetting arms if required) is achieved. '
    "The simulator will NOT auto-stop when the task succeeds — YOU must decide when to stop by emitting `done`."
)
_TERM_ENV = (
    "The simulator automatically stops many tasks as soon as they succeed, while some tasks evaluate only when you finish. "
    'Do NOT call `done` prematurely — inspect the latest image first. Once every requirement is unquestionably satisfied '
    '(do NOT keep editing or adding extra button presses on an already-solved scene), call `done "<short>"`.'
)


def _command_catalog(
    profile: EmbodimentProfile, *, allow_ask: bool, enable_skills: bool,
) -> tuple[dict[str, list[str]], set[str]]:
    """One ordered verb/usage list for the system prompt and every per-turn reminder."""
    from .skills import DEFAULT_SKILL_REGISTRY

    arm_tok = "" if profile.is_single_arm else "<arm> "
    cams_spec = "|".join([*profile.cameras, "all"])
    grip_spec = "open|close|light|0..1" if profile.supports_light_grip else "open|close|0..1"
    goto_opts = [
        f"[grip={grip_spec}]",
        "[gentle=true]",
    ]
    if profile.supports_contact_flag:
        goto_opts.append("[contact=true]")
    goto_opts.extend(["[pitch=90]", "[yaw=auto]", "[roll=0]"])
    if profile.supports_path_mode:
        goto_opts.append("[path=auto|line|swing]")
    else:
        goto_opts.append(f"[speed={profile.min_speed_mps:g}..0.25]")
    goto_opts.append("[dry_run=true]")
    opts_str = " ".join(goto_opts)

    specs = DEFAULT_SKILL_REGISTRY.supported_specs(profile) if enable_skills else ()
    commands = {spec.verb: [spec.format_usage(profile)] for spec in specs}
    skills = set(commands)
    primitives: list[str] = []
    if profile.has_mobile_base:
        primitives.append("drive [forward=<m>] [left=<m>] [turn=<deg>] | drive to=x,y|@T<id> [heading=<deg>] | drive about=x,y|@T<id> turn=<deg> [dry_run=true]")
    if profile.supports_arc:
        primitives.append(f"arc {arm_tok}<hinge_x hinge_y hinge_z> angle=<deg> [axis=0,0,1] [grip={grip_spec}] [speed=0.10] [dry_run=true]")
    if profile.supports_push_arc:
        primitives.append(f"push_arc {arm_tok}<hinge_x hinge_y hinge_z> angle=<deg> [axis=0,0,1] [push=dx,dy,dz] [press=0.03] [tilt=25] [dry_run=true]")
    if profile.supports_rim_pick:
        primitives.append(f'rim_pick {arm_tok}<@T<id>|"<obj>"|x y z> [pitch=45] [inset=0.012] [under=0.015] [lift=0.10] [outer=true] [dry_run=true]')

    primitives.extend([
        f"goto {arm_tok}@T<id> [top=true|false] [dx=0] [dy=0] [dz=0] {opts_str}",
        f"goto {arm_tok}<x> <y> <z> {opts_str}",
        f"goto {arm_tok}by <dx> <dy> <dz> {opts_str}",
        f"grip {arm_tok}{grip_spec}",
        "home" if profile.is_single_arm else f"home [{'|'.join(profile.arms)}|both]",
        "refine @T<id>               # hover wrist cam + re-measure @T<id> to ~2mm (skip if already accurate or tagged rough(check-masks))",
        'scan "<q1>" ["<q2>" ...]    # batch find+measure matching objects + update SoM overlay',
        'find <cam> "<obj>"|at=x,y|box=x0,y0,x1,y1|points=x1,y1,... [labels=1,0]',
        'measure "<obj>"|@M1|@last|@T1',
        f'look <{cams_spec}> [grid] [masks|masks=@T1,@T2] [tile] [crop=x0,y0,x1,y1] [zoom=3] [marks="x,y:lbl;wx,wy,wz:lbl"]',
        "to_world <cam> <x,y> [z=...] [pair=cam2,x2,y2]",
        "to_pixel <x> <y> <z> [cam]",
        "wait <steps> [sample=1..6]",
        'note "<concise fact>"',
    ])
    if allow_ask:
        primitives.append('ask "<question>"')
    primitives.append('done "<short summary>"')

    for usage in primitives:
        commands.setdefault(usage.split()[0], []).append(usage)
    return commands, skills


def _build_profile_sparse_prompt(
    profile: EmbodimentProfile,
    *,
    allow_ask: bool,
    model_terminated: bool,
    enable_skills: bool,
) -> str:
    commands, skills = _command_catalog(profile, allow_ask=allow_ask, enable_skills=enable_skills)
    cmd_lines = ["Commands:"]
    if skills:
        cmd_lines.extend((
            "Prefer a closed-loop skill when it fits the task. Use raw commands for custom maneuvers.",
            "Pass either `@T<id>` or `x y z` as the target. Never combine them with `|`.",
        ))
    cmd_lines.extend(f"  {usage}" for forms in commands.values() for usage in forms)
    overviews = ", ".join(f"`{c}`" for c in profile.overview_cams)
    wrists = ", ".join(f"`{c}`" for c in profile.all_wrist_cams()) or "none"
    term_line = _TERM_MODEL if model_terminated else _TERM_ENV
    hints = list(profile.physics_hints)
    hints.extend(hint for name, hint in profile.skill_hints.items() if name in skills)
    if "press" in skills:
        hints.append("Use `press` with dir=forward or dir=down for buttons and switches.")
    if "pull" in skills and "pull" not in profile.skill_hints:
        hints.append("Use `pull` for sliding drawers and trays.")
    if "pour" in skills:
        hints.append("For pouring, grasp the container upright from the side (pitch=20), then call `pour`.")
    hints_block = "".join(f"- {hint}\n" for hint in hints)

    arm = "" if profile.is_single_arm else f"{profile.default_arm} "
    example = ["Example output (start directly on line 1 with a verb):"]
    if {"pick", "place"} <= skills:
        if profile.has_mobile_base:
            example.append("drive forward=0.35")
        example.extend([f"pick {arm}@T2", f"place {arm}@T1"])
    else:
        example.extend([
            f"goto {arm}@T2 top=true dz=0.07 grip=open pitch=90",
            f"goto {arm}@T2 top=false dz=0 gentle=true pitch=90",
            f"grip {arm}close",
            f"goto {arm}by 0 0 {profile.pick_lift_m:.2f} gentle=true",
        ])
    ex_block = "\n".join(example) + "\n"
    table = f"table_z={profile.table_z:.3f}m" if profile.table_z is not None else "measure surface heights per object"
    reach = "`goto`/`pick`" if "pick" in skills else "`goto`"
    macro = "1-4 skill/primitive lines or 6-14 raw commands" if skills else "6-14 raw commands"

    return (
        f"You are RUA-Flow, a sparse high-level robot manipulation planner ({profile.world_frame_hint or profile.display_name}, {table}).\n"
        "Emit ONE raw command per line. NO markdown, NO prose, NO comments, NO redundant `say`.\n\n"
        + "\n".join(cmd_lines)
        + "\n\nSparse Macro Execution (CRITICAL):\n"
        f"- Lines execute sequentially as you stream. Do NOT stop after `grip {arm}close` or `goto` just to check the result!\n"
        f"- The local runtime aborts remaining queued lines of your turn and re-invokes you with fresh images if ANY mutating command fails/is blocked/drops an object, if `grip {arm}close` closes empty (`holding=false`), or if safety denies a command. (`dry_run=true` is read-only and never aborts.)\n"
        f"- Minimize planner turns: emit 1 complete sub-goal per turn (typically {macro}; cap 24 cmds/turn). Do NOT spend >2 consecutive turns on `look`/`crop`/`to_world` without moving.\n"
        f"- You can put `refine @T<id>` right before {reach} on `@T<id>` in the SAME turn: targets resolve dynamically AFTER `refine` updates the 3D pose.\n\n"
        "Perception, Cameras & Memory:\n"
        "- MEMORY (CRITICAL): only the latest turn's images are kept in context. Record any crucial visual facts you will need later using `note \"<fact>\"`.\n"
        f"- Every turn ALREADY includes overview camera(s) ({overviews}, with SoM `@T<id>` tags on `{profile.primary_cam}` after `scan`) plus active/holding wrist camera ({wrists}). Do NOT waste turns calling bare `look` when you can already see the scene.\n"
        f"- To inspect a tiny label/digit/slot/button, use `look {profile.primary_cam} crop=x0,y0,x1,y1 zoom=3` once, then pass the pixel to `to_world` or `find <cam> at=x,y` + `measure @last`.\n"
        "- `Scene` format: `@T1 name(color) c=(x,y,z) top=z sz=LxWxHcm yaw=deg v=N±Emm [flags]`. Do NOT re-run `find`/`measure` on already-measured `@T<id>` unless it moved, dropped, or is marked stale.\n"
        "- Call `refine @T<id>` before grasping when tagged `[h?]`/`[rough]` (or `v=1` with error >=12mm). If tagged `[rough(check-masks)]`, use `look all masks=@T<id> tile=true` instead of repeating `refine`.\n"
        f"- Max gripper opening is {profile.max_grip_width_m * 100:.1f}cm. If an object is tagged `[wide>...]`"
        + (", use `rim_pick @T<id>` for bowls/plates/pans or grasp a narrower handle/part." if profile.supports_rim_pick else ", grasp a narrower handle/rim/part or call `scan \"<part>\"`.")
        + "\n\nEmbodiment & Manipulation:\n"
        + hints_block
        + ("- Mobile base navigation: if `drive` is blocked by a counter, back up (`drive forward=-0.35`) before turning or strafing. For navigation-only tasks (`Navigate to ...`), scan/look to spot the target fixture, drive until facing it within ~0.8m, visually verify, then `done`.\n" if profile.has_mobile_base else "")
        + "- Carrying & release: NEVER pass `grip=open` on a `goto` while holding; move first, then open gripper. Release ~1cm above target surface, then lift clear" + (" (>=28cm away or `home` before `done`).\n" if profile.has_mobile_base else " straight up.\n")
        + f"- {term_line}\n\n"
        + ex_block
    )


def build_sparse_system_prompt(
    *,
    allow_ask: bool = False,
    model_terminated: bool = True,
    enable_skills: bool = True,
    profile: EmbodimentProfile | None = None,
) -> str:
    return _build_profile_sparse_prompt(
        profile or ROBODOJO_PROFILE,
        allow_ask=allow_ask,
        model_terminated=model_terminated,
        enable_skills=enable_skills,
    )


SPARSE_SYSTEM_PROMPT = build_sparse_system_prompt()
SYSTEM_PROMPT = SPARSE_SYSTEM_PROMPT  # Backward-compatible default for external imports.


def default_max_turns() -> int:
    """Match HexaShell's RoboDojo deploy.yml / runtime.episode.Settings default (100)."""
    raw = env_str("MAX_TURNS", "100", fallback=("HEXASHELL_MAX_TURNS",))
    return int(raw)


def default_max_seconds() -> float:
    """Match HexaShell's RoboDojo deploy.yml / runtime.episode.Settings budget_s default (5400s)."""
    raw = env_str("MAX_SECONDS", "5400", fallback=("HEXASHELL_BUDGET_S",))
    return float(raw)


def default_reasoning_effort() -> str:
    return env_str("REASONING_EFFORT").strip()


def default_compact_kv() -> bool:
    return env_bool("COMPACT_KV", True)


def default_planner_proxy() -> str:
    return env_str("PROXY").strip()


def default_image_detail() -> str:
    return env_str("IMAGE_DETAIL").strip()


def default_max_reasoning_chars() -> int:
    """Soft cap on streamed reasoning characters before first content token (0 = unlimited)."""
    raw = env_str("MAX_REASONING_CHARS", "5400").strip()
    return max(0, int(raw))


def default_max_reasoning_seconds() -> float:
    """Safety wall-time cap (seconds) while streaming reasoning after first reasoning token (0 = unlimited)."""
    raw = env_str("MAX_REASONING_SECONDS", "60.0").strip()
    return max(0.0, float(raw))


def default_max_cmds_per_turn() -> int:
    raw = env_str("MAX_CMDS_PER_TURN", "24").strip()
    return max(0, int(raw))


class _ReasoningCapHit(Exception):
    """Internal signal raised when streamed reasoning exceeds budget before emitting any content."""

    def __init__(self, partial_text: str, chars: int, elapsed_s: float) -> None:
        super().__init__(f"reasoning cap hit ({chars} chars, {elapsed_s:.1f}s)")
        self.partial_text = partial_text
        self.chars = chars
        self.elapsed_s = elapsed_s


@dataclass
class PlannerConfig:
    max_turns: int = field(default_factory=default_max_turns)
    max_seconds: float = field(default_factory=default_max_seconds)
    max_tokens: int = field(default_factory=lambda: int(env_str("MAX_TOKENS", "4096")))
    compact_kv: bool = field(default_factory=default_compact_kv)
    max_empty_retries: int = 3
    max_total_empty_retries: int = 12
    max_stream_retries: int = 2
    max_cmds_per_turn: int = field(default_factory=default_max_cmds_per_turn)
    max_reasoning_chars: int = field(default_factory=default_max_reasoning_chars)
    max_reasoning_seconds: float = field(default_factory=default_max_reasoning_seconds)
    length_retry_none: bool = field(default_factory=lambda: env_bool("LENGTH_RETRY_NONE", True))
    allow_ask: bool = field(default_factory=lambda: env_bool("ALLOW_ASK", False))
    model_terminated: bool = field(default_factory=lambda: env_bool("MODEL_TERMINATED", True))
    enable_skills: bool = field(default_factory=lambda: env_bool("ENABLE_SKILLS", True))
    kv_max_turns: int = field(default_factory=lambda: int(env_str("KV_MAX_TURNS", "32")))


_proxy_clients: dict[tuple[str, str], tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = {}
_PLANNER_TIMEOUT = httpx.Timeout(connect=15.0, read=150.0, write=30.0, pool=15.0)


def _get_planner_http_client(base_url: str, proxy_url: str) -> httpx.AsyncClient:
    """Return a per-loop pooled httpx client.

    When `proxy_url` is set, only remote (non-loopback) planner traffic uses it (`trust_env=False`),
    so RoboDojo, SAM3, and local Valen never touch the external proxy.
    """
    host = httpx.URL(base_url).host or ""
    if not proxy_url or _is_loopback(host):
        return ff_http_client(base_url)
    loop = asyncio.get_running_loop()
    key = (base_url, proxy_url)
    entry = _proxy_clients.get(key)
    if entry is None or entry[0] is not loop or entry[1].is_closed:
        c = httpx.AsyncClient(
            proxy=proxy_url,
            timeout=_PLANNER_TIMEOUT,
            headers={"user-agent": f"rua-flow/{__version__}"},
            trust_env=False,
        )
        _proxy_clients[key] = (loop, c)
        return c
    return entry[1]


def build_freefall_config(
    *,
    provider: str | None = None,
    decider: str | None = None,
    base_url: str | None = None,
    config_path: str | None = None,
) -> Config:
    key_file = env_opt("API_KEY_FILE")
    if key_file:
        from pathlib import Path

        p = Path(key_file).expanduser()
        if p.is_file():
            key_val = p.read_text(encoding="utf-8").strip()
            if key_val:
                os.environ["OPENAI_API_KEY"] = key_val
                os.environ["OPENAI_COMPATIBLE_API_KEY"] = key_val
    cfg = load_config(path=config_path)
    if base_url:
        for vendor in ("openai", "openai-compatible", "openrouter", "vllm"):
            cfg.base_urls[vendor] = base_url.rstrip("/")
    env_base = env_opt("BASE_URL", fallback=("OPENAI_BASE_URL",))
    if env_base and not base_url:
        cfg.base_urls["openai"] = env_base.rstrip("/")
        cfg.base_urls["openai-compatible"] = env_base.rstrip("/")
    if os.environ.get("OPENAI_API_KEY") and "OPENAI_API_KEY" not in cfg.key_envs.get("openai-compatible", []):
        cfg.key_envs.setdefault("openai-compatible", []).append("OPENAI_API_KEY")
    if provider:
        cfg.provider = provider
    if decider:
        cfg.decider = decider
    return cfg


def _extract_target(prompt: str, task_instruction: str) -> str:
    combined = f"{prompt} {task_instruction}".lower()
    for phrase in (
        "red block",
        "blue block",
        "green cup",
        "red cube",
        "blue cube",
        "tray",
        "bottle",
        "mug",
        "cup",
        "block",
        "cube",
        "egg",
        "pen",
        "coin",
        "key",
        "box",
        "toast",
        "cloth",
    ):
        if phrase in combined:
            return phrase
    m = re.search(r'"([^"]{2,30})"', prompt)
    if m:
        return m.group(1)
    return "block"


class DemoRobotProvider:
    """Zero-API-key scripted streaming provider to verify the full RUA pipeline end-to-end."""

    name = "demo"
    supports_images = True
    supports_audio_in = False

    def __init__(self, spec: str = "demo") -> None:
        self.spec = spec
        self.timing = StreamTiming()
        self.last_usage: dict[str, Any] = {}

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
        profile: EmbodimentProfile = ROBODOJO_PROFILE,
        state: dict[str, Any] | None = None,
        history: Sequence[str] = (),
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        self.last_usage = {}
        self.timing.mark_headers()
        user_text = messages[-1].content if messages else ""
        turn_m = re.search(r"Turn:\s*(\d+)", user_text)
        turn = int(turn_m.group(1)) if turn_m else 1
        req_m = re.search(r"Request:\s*(.+)", user_text)
        req = req_m.group(1).strip() if req_m else ""
        inst_m = re.search(r"Task instruction:\s*(.+)", user_text)
        inst = inst_m.group(1).strip() if inst_m else ""
        target = _extract_target(req, inst)
        low_req = req.lower()

        cam = profile.primary_cam
        arm = "" if profile.is_single_arm else f" {profile.default_arm}"
        home = "home" if profile.is_single_arm else "home both"
        wants_tray = "tray" in low_req and target != "tray"
        # Use the measured scene, not an arbitrary @T in a request or an old result.
        things = (state or {}).get("things") or []

        def measured(label: str) -> dict[str, Any] | None:
            for thing in things:
                if thing.get("center") is None or thing.get("stale"):
                    continue
                if label.lower() in str(thing.get("label", "")).lower():
                    return thing
            return None

        if any(re.match(r"home(?: \S+)? -> \[ok\]", result) for result in history):
            # A request to recheck completion must not repeat the grasp or the release.
            lines = ['done "Demo sequence finished."']
        elif "home" in low_req and "pick" not in low_req and "grab" not in low_req:
            lines = ['say "Returning home."', home, 'done "Returned home."']
        elif "deny" in low_req or "below table" in low_req or "crash" in low_req:
            lines = [
                'say "Testing physical safety floor (expect DENY)."',
                f"goto{arm} 0.0 0.0 {profile.min_z - 0.05:.3f}",
                'done "Safety floor check completed."',
            ]
        elif "look" in low_req and "pick" not in low_req and "grab" not in low_req and "find" not in low_req:
            lines = ['say "Inspecting workspace."', "look all grid", 'done "Captured fresh views."']
        elif turn == 1:
            lines = [
                f'say "Looking for {target}..."',
                f"look {cam} grid",
                f'find {cam} "{target}"',
                f'measure "{target}"',
            ]
            if wants_tray:
                lines.append('measure "tray"')
        elif turn >= 3 and "DENIED" in user_text:
            lines = ['say "Previous step was blocked by safety; stopping safely."', 'done "Stopped after safety feedback."']
        else:
            obj = measured(target)
            tray = measured("tray") if wants_tray else None
            if obj is not None and (not wants_tray or tray is not None):
                tid = f"@T{obj['id']}"
                if profile.has_dual_arm:
                    x = float(obj["center"][0])
                    arm = " " + min(profile.arms, key=lambda a: abs(profile.clear_x.get(a, 0.0) - x))
                lines = [
                    f'say "Approaching {tid} ({target})..."',
                    f"goto{arm} {tid} top=true dz=0.12 pitch=90 yaw=auto grip=open",
                    f"goto{arm} {tid} dz=0.01 pitch=90 yaw=auto gentle=true",
                    f"grip{arm} close",
                    f"goto{arm} by 0 0 {profile.pick_lift_m:.2f} pitch=90 gentle=true",
                ]
                if tray is not None:
                    lines.append(f"goto{arm} @T{tray['id']} top=true dz=0.06 gentle=true")
                lines.extend([f"grip{arm} open", f"home{arm}", f'done "Completed demo pick sequence for {target}."'])
            else:
                raise ProviderError("Demo target or destination could not be measured")

        for line in lines:
            self.timing.mark_token()
            yield line + "\n"
            await asyncio.sleep(0.05)
        self.timing.mark_done()


def _wrap_provider(
    provider: Provider,
    *,
    reasoning_effort: str | None = None,
    prompt_cache_key: str | None = None,
    text_before_images: bool = True,
    image_detail: str = "",
    proxy_url: str = "",
) -> Provider:
    """Wrap an OpenAICompatibleProvider without modifying `rua_flow/_vendor/freefall`.

    Adds `reasoning_effort`, `prompt_cache_key`, text-before-images ordering (for KV cache reuse
    when old images are dropped), optional `image_detail`, isolated `proxy_url`, and full `usage`
    + `finish_reason` capture on `provider.last_usage`.
    """
    effort = (reasoning_effort or "").strip()
    pck = (prompt_cache_key or "").strip()
    detail = (image_detail or "").strip()
    orig_payload = getattr(provider, "payload", None)

    if not hasattr(provider, "last_usage") or getattr(provider, "last_usage") is None:
        setattr(provider, "last_usage", {})
    setattr(provider, "reasoning_effort", effort)
    setattr(provider, "prompt_cache_key", pck)
    setattr(provider, "proxy_url", proxy_url)
    setattr(provider, "text_before_images", bool(text_before_images))
    setattr(provider, "image_detail", detail)
    if getattr(provider, "_rua_wrapped", False):
        return provider
    setattr(provider, "_rua_wrapped", True)

    if callable(orig_payload):

        def _payload(*args: Any, **kwargs: Any) -> dict[str, Any]:
            p = dict(orig_payload(*args, **kwargs))
            cur_effort = (getattr(provider, "reasoning_effort", "") or "").strip()
            cur_pck = (getattr(provider, "prompt_cache_key", "") or "").strip()
            cur_detail = (getattr(provider, "image_detail", "") or "").strip()
            cur_tbi = bool(getattr(provider, "text_before_images", False))
            if cur_effort:
                if cur_effort.isdigit() and 1 <= int(cur_effort) <= 100:
                    ctk = dict(p.get("chat_template_kwargs") or {}) if isinstance(p.get("chat_template_kwargs"), dict) else {}
                    ctk["reasoning_effort"] = int(cur_effort)
                    p["chat_template_kwargs"] = ctk
                else:
                    p["reasoning_effort"] = cur_effort
            if cur_pck:
                p["prompt_cache_key"] = cur_pck
            msgs = p.get("messages")
            if isinstance(msgs, list) and msgs and isinstance(msgs[-1], dict):
                content = msgs[-1].get("content")
                if isinstance(content, list):
                    text_parts = [part for part in content if isinstance(part, dict) and part.get("type") == "text"]
                    other_parts = [part for part in content if not (isinstance(part, dict) and part.get("type") == "text")]
                    if cur_detail:
                        updated_other = []
                        for part in other_parts:
                            if isinstance(part, dict) and part.get("type") == "image_url" and isinstance(part.get("image_url"), dict):
                                part = {**part, "image_url": {**part["image_url"], "detail": cur_detail}}
                            updated_other.append(part)
                        other_parts = updated_other
                    if cur_tbi and text_parts and other_parts:
                        msgs = [*msgs[:-1], {**msgs[-1], "content": [*text_parts, *other_parts]}]
                    elif cur_detail:
                        msgs = [*msgs[:-1], {**msgs[-1], "content": [*other_parts, *text_parts]}]
                    p["messages"] = msgs
            return p

        provider.payload = _payload  # type: ignore[method-assign]

    base_url = getattr(provider, "base_url", None)
    headers_fn = getattr(provider, "headers", None)
    vendor = getattr(provider, "vendor", "")
    if base_url and callable(headers_fn) and callable(getattr(provider, "payload", None)) and vendor in (
        "openai-compatible",
        "openrouter",
        "vllm",
        "ollama",
        "lmstudio",
        "deepseek",
        "openai",
    ):

        async def _stream(
            messages: list[Message],
            *,
            images: Sequence[Frame] = (),
            tools: Sequence[ToolSpec] = (),
            max_tokens: int = 800,
        ) -> AsyncIterator[str]:
            provider.timing = StreamTiming()  # type: ignore[attr-defined]
            usage_out: dict[str, Any] = {}
            reasoning_parts: list[str] = []
            setattr(provider, "last_usage", usage_out)
            setattr(provider, "last_reasoning", "")
            setattr(provider, "last_reasoning_text", "")
            setattr(provider, "last_reasoning_chars", 0)
            url = f"{str(base_url).rstrip('/')}/chat/completions"
            body = provider.payload(messages, images, max_tokens)  # type: ignore[attr-defined]
            c = _get_planner_http_client(str(base_url), proxy_url)
            max_r_chars = int(getattr(provider, "max_reasoning_chars", 0) or 0)
            max_r_secs = float(getattr(provider, "max_reasoning_seconds", 0.0) or 0.0)
            r_chars = 0
            r_t0: float | None = None
            saw_content = False
            saw_done = False
            try:
                async with c.stream("POST", url, headers=headers_fn(), json=body, timeout=_PLANNER_TIMEOUT) as resp:
                    provider.timing.mark_headers()  # type: ignore[attr-defined]
                    if resp.status_code >= 400:
                        raw_err = await resp.aread()
                        msg = redact(raw_err.decode("utf-8", "replace"))[:240]
                        raise ProviderError(f"HTTP {resp.status_code} from {httpx.URL(url).host}: {msg}")
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_s = line[5:].strip()
                        if not data_s or data_s == "[DONE]":
                            if data_s == "[DONE]":
                                saw_done = True
                                break
                            continue
                        try:
                            ev = json.loads(data_s)
                        except json.JSONDecodeError as exc:
                            raise ProviderError("transport error: malformed planner stream event") from exc
                        if "error" in ev:
                            err = ev["error"]
                            msg = err.get("message", "") if isinstance(err, dict) else str(err)
                            raise ProviderError(f"{vendor} error: {redact(msg)[:200]}")
                        for choice in ev.get("choices") or []:
                            fr = choice.get("finish_reason")
                            if fr:
                                usage_out["finish_reason"] = fr
                            delta = choice.get("delta") or {}
                            rc = delta.get("reasoning_content") or delta.get("reasoning")
                            if rc and isinstance(rc, str):
                                reasoning_parts.append(rc)
                                r_chars += len(rc)
                                if not saw_content:
                                    if r_t0 is None:
                                        r_t0 = time.monotonic()
                                    elapsed_r = time.monotonic() - r_t0
                                    if (max_r_chars > 0 and r_chars >= max_r_chars) or (max_r_secs > 0.0 and elapsed_r >= max_r_secs):
                                        partial = "".join(reasoning_parts)
                                        setattr(provider, "last_reasoning", partial)
                                        setattr(provider, "last_reasoning_text", partial)
                                        setattr(provider, "last_reasoning_chars", r_chars)
                                        usage_out["reasoning_chars"] = r_chars
                                        raise _ReasoningCapHit(partial, r_chars, elapsed_r)
                            text = delta.get("content")
                            if text:
                                saw_content = True
                                provider.timing.mark_token()  # type: ignore[attr-defined]
                                yield text
                        usage = ev.get("usage")
                        if isinstance(usage, dict):
                            pt = usage.get("prompt_tokens")
                            ct = usage.get("completion_tokens")
                            ptd = usage.get("prompt_tokens_details") or {}
                            ctd = usage.get("completion_tokens_details") or {}
                            cached = ptd.get("cached_tokens") if isinstance(ptd, dict) else None
                            rtok = ctd.get("reasoning_tokens") if isinstance(ctd, dict) else None
                            if pt is not None:
                                provider.timing.input_tokens = int(pt)  # type: ignore[attr-defined]
                                usage_out["prompt_tokens"] = int(pt)
                            if ct is not None:
                                provider.timing.output_tokens = int(ct)  # type: ignore[attr-defined]
                                usage_out["completion_tokens"] = int(ct)
                            if cached is not None:
                                usage_out["cached_tokens"] = int(cached)
                            if rtok is not None:
                                usage_out["reasoning_tokens"] = int(rtok)
                    if saw_done:
                        usage_out.setdefault("finish_reason", "stop")
                    elif not usage_out.get("finish_reason"):
                        raise ProviderError("transport error: planner stream ended without a finish marker")
            except (_ReasoningCapHit, ProviderError):
                raise
            except httpx.HTTPError as exc:
                raise ProviderError(
                    f"{vendor} transport error: {redact(str(exc), extra=(proxy_url,))[:200]}"
                ) from exc
            finally:
                joined_r = "".join(reasoning_parts)
                setattr(provider, "last_reasoning", joined_r)
                if r_chars > 0 and not getattr(provider, "last_reasoning_chars", 0):
                    setattr(provider, "last_reasoning_text", joined_r)
                    setattr(provider, "last_reasoning_chars", r_chars)
                    usage_out["reasoning_chars"] = r_chars
            provider.timing.mark_done()  # type: ignore[attr-defined]

        provider.stream = _stream  # type: ignore[method-assign]

    return provider



def make_provider(
    spec: str | None,
    config: Config,
    *,
    reasoning_effort: str | None = None,
    prompt_cache_key: str | None = None,
    compact_kv: bool | None = None,
    proxy_url: str | None = None,
    image_detail: str | None = None,
) -> Provider:
    clean = (spec or "demo").strip()
    vendor, _ = split_spec(clean)
    if clean.lower() in ("", "demo", "mock") or vendor in ("demo", "mock"):
        return DemoRobotProvider(clean)
    effort = default_reasoning_effort() if reasoning_effort is None else reasoning_effort
    use_kv = default_compact_kv() if compact_kv is None else bool(compact_kv)
    pck = prompt_cache_key
    if pck is None and use_kv:
        env_pck = env_str("PROMPT_CACHE_KEY").strip()
        if env_pck.lower() == "off":
            pck = ""
        elif env_pck:
            pck = env_pck
    proxy = default_planner_proxy() if proxy_url is None else proxy_url.strip()
    detail = default_image_detail() if image_detail is None else image_detail.strip()
    return _wrap_provider(
        get_provider(clean, config),
        reasoning_effort=effort,
        prompt_cache_key=pck,
        text_before_images=use_kv,
        image_detail=detail,
        proxy_url=proxy,
    )


def build_context(
    *,
    request: str,
    turn: int,
    mode: str,
    state: dict[str, Any],
    history: list[str],
    notes: list[str],
    profile: EmbodimentProfile | None = None,
    enable_skills: bool = True,
    allow_ask: bool = False,
    model_terminated: bool = True,
    diagnostic_hint: str = "",
) -> list[Message]:
    """Full two-message context with the same capabilities as the compact planner."""
    profile = profile or get_profile(state.get("profile"))
    arms = state.get("arms") or {}
    arm_lines = []
    for arm, st in arms.items():
        at = st.get("at") or [0, 0, 0]
        ang = st.get("angles") or [0, 0, 0]
        arm_lines.append(
            f"  {arm}: at=({at[0]:.3f}, {at[1]:.3f}, {at[2]:.3f}) angles=(p={ang[0]:.0f},y={ang[1]:.0f},r={ang[2]:.0f}) "
            f"gripper={st.get('gripper')} holding={st.get('holding')}"
        )
    thing_lines = []
    for t in state.get("things") or []:
        c = t.get("center")
        c_str = f"({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})" if c else "None"
        sz = t.get("size")
        sz_str = f" size=({sz[0]:.3f},{sz[1]:.3f},{sz[2]:.3f})" if sz else ""
        thing_lines.append(
            f"  @T{t['id']} {t['label']} center={c_str} top={t.get('top')}{sz_str} "
            f"grip_yaw={t.get('grip_yaw')} views={t.get('views')} on={t.get('on')}"
        )
    task = state.get("task") or {}
    body = [
        f"Turn: {turn}",
        f"Mode: {mode}",
        f"Backend: {state.get('backend')} (connected={state.get('connected')}, step={state.get('step')}/{state.get('step_limit')})",
        f"Task instruction: {task.get('instruction') or '(none)'}",
    ]
    if state.get("base") is not None:
        body.append(f"Base: {state['base']} heading={state.get('heading')}")
    if diagnostic_hint:
        body.append(f"Alert: {diagnostic_hint}")
    if task.get("detailed_instruction"):
        body.append(f"Official task details:\n{str(task['detailed_instruction'])[:2000]}")
    body.extend([
        f"Request: {request}",
        "Arms:",
        *(arm_lines or ["  (none)"]),
        "Measured things:",
        *(thing_lines or ["  (none)"]),
    ])
    if notes:
        body.append("Notes:")
        body.extend(f"  - {n}" for n in notes[-6:])
    if history:
        body.append("Recent command results:")
        body.extend(f"  {h}" for h in history[-24:])
    return [
        Message(role="system", content=build_sparse_system_prompt(
            profile=profile, enable_skills=enable_skills, allow_ask=allow_ask, model_terminated=model_terminated,
        )),
        Message(role="user", content="\n".join(body)),
    ]


def build_static_task_message(*, request: str, mode: str, state: dict[str, Any]) -> Message:
    """Immutable per-episode task header placed right after `SPARSE_SYSTEM_PROMPT` for KV caching."""
    task = state.get("task") or {}
    inst = str(task.get("instruction") or "").strip() or request.strip()
    lines = [f"Task: {inst}"]
    det = str(task.get("detailed_instruction") or "").strip()
    if det and det != inst:
        lines.append(f"Details: {det[:4000]}")
    if request.strip() and request.strip() != inst:
        lines.append(f"Request: {request.strip()}")
    lines.append(f"Mode: {mode} | StepLimit: {state.get('step_limit')}")
    return Message(role="user", content="\n".join(lines))


def compact_result_line(cmd_desc: str, res: dict[str, Any]) -> str:
    """Compress a command execution outcome without dropping coordinates, warnings, or alternatives."""
    status = str(res.get("status") or "ok")
    raw = str(res.get("summary") or "").strip()
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw_ln in raw.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        ln = re.sub(r"\s*\[\d+\s+steps\s+left\]", "", ln)
        ln = re.sub(r"\s*±0\s*mm\s*0°", "", ln)
        ln = re.sub(r"\s*±(\d+)\s*mm\s*(\d+)°", r" ±\1mm", ln)
        ln = re.sub(r"\s*\(line\)", "", ln)
        if ln and ln not in seen:
            seen.add(ln)
            cleaned.append(ln)
    if not cleaned:
        return f"{cmd_desc} -> {status}"
    max_lines = 12 if (cmd_desc.startswith(("scan", "find")) or status != "ok") else 8
    kept = [ln[:360] + ("..." if len(ln) > 360 else "") for ln in cleaned[:max_lines]]
    if len(cleaned) > max_lines:
        kept.append(f"(+{len(cleaned) - max_lines} more line(s))")
    if len(kept) == 1:
        short = kept[0]
    elif len(kept) == 2 and len(kept[0]) + len(kept[1]) <= 240:
        short = f"{kept[0]} | {kept[1]}"
    else:
        short = kept[0] + "\n    " + "\n    ".join(kept[1:])
    gp = res.get("grasp_prob")
    if gp is not None:
        short = f"{short} [grasp={gp:.2f}]"
    if len(short) > 1200:
        short = short[:1197] + "..."
    return f"{cmd_desc} -> {status}: {short}"


def _format_arm_compact(arm: str, st: dict[str, Any]) -> str:
    at = st.get("at") or [0.0, 0.0, 0.0]
    ang = st.get("angles") or [0.0, 0.0, 0.0]
    g = st.get("gripper")
    g_s = f"{float(g):.2f}" if g is not None else "?"
    h_s = ",H" if st.get("holding") is True else ""
    tag = "L" if arm == "left" else ("R" if arm == "right" else arm)
    return f"{tag}=({at[0]:.3f},{at[1]:.3f},{at[2]:.3f},p{ang[0]:.0f},y{ang[1]:.0f},g{g_s}{h_s})"


def build_compact_delta(
    *,
    turn: int,
    state: dict[str, Any],
    prev_results: Sequence[str],
    dropped_cmds: int,
    scene_text: str,
    include_scene: bool,
    new_notes: Sequence[str],
    image_labels: Sequence[str],
    profile: EmbodimentProfile | None = None,
    diagnostic_hint: str = "",
    enable_skills: bool = True,
    allow_ask: bool = False,
) -> str:
    """Compact per-turn user delta text placed BEFORE images so dropping images preserves KV cache."""
    arms = state.get("arms") or {}
    arm_str = " ".join(_format_arm_compact(a, arms[a]) for a in sorted(arms))
    base_str = ""
    if state.get("base") is not None:
        bx, by = state["base"][:2]
        hdg = state.get("heading")
        hdg_s = f" hdg={float(hdg):.0f}°" if hdg is not None else ""
        base_str = f" base=({float(bx):.3f},{float(by):.3f}){hdg_s}"
    lines = [f"T{turn} s={state.get('step')}/{state.get('step_limit')} {arm_str}{base_str}".strip()]
    if prev_results:
        lines.append("Prev:")
        for r in prev_results:
            lines.append(f"  {r}")
    if dropped_cmds > 0:
        lines.append(f"  ({dropped_cmds} remaining queued cmd(s) skipped after abort)")
    if include_scene:
        lines.append("Scene:")
        lines.append(scene_text)
    if new_notes:
        lines.append("Notes: " + " | ".join(new_notes))
    if diagnostic_hint:
        lines.append("Alert: " + diagnostic_hint)
    if image_labels:
        lines.append("Imgs: " + ", ".join(image_labels))
    profile = profile or get_profile(state.get("profile"))
    commands, _ = _command_catalog(profile, allow_ask=allow_ask, enable_skills=enable_skills)
    verb_list = "/".join(commands)
    lines.append(f"Output ONLY raw command lines starting with a verb ({verb_list}). NO prose, NO markdown.")
    return "\n".join(lines)


@dataclass
class RunResult:
    status: str  # done | asked | stopped | max_turns | error
    summary: str
    turns: int
    executed: list[str] = field(default_factory=list)


async def run_planner_loop(
    *,
    request: str,
    mode: str,
    provider: Provider,
    cfg: PlannerConfig,
    get_state: Callable[[], dict[str, Any]],
    get_images: Callable[[], Sequence[Frame]],
    get_notes: Callable[[], list[str]],
    is_stopped: Callable[[], bool],
    dispatch_command: Callable[[RobotCommand], Awaitable[dict[str, Any]]],
    on_event: Callable[[str, dict[str, Any]], None],
    profile: EmbodimentProfile | None = None,
    diagnostic_fn: Callable[[dict[str, Any], int], str] | None = None,
) -> RunResult:
    """Freefall-style streaming planner: parse complete lines while streaming and execute in order."""
    history: list[str] = []
    executed: list[str] = []
    done_rejects = 0
    loop = asyncio.get_running_loop()
    deadline = loop.time() + cfg.max_seconds

    use_kv = bool(cfg.compact_kv) and not isinstance(provider, DemoRobotProvider)
    if use_kv and not getattr(provider, "prompt_cache_key", ""):
        env_pck = env_str("PROMPT_CACHE_KEY").strip()
        if env_pck.lower() != "off":
            pck = env_pck or f"ff-rua-{uuid.uuid4().hex[:12]}"
            _wrap_provider(
                provider,
                reasoning_effort=getattr(provider, "reasoning_effort", ""),
                prompt_cache_key=pck,
                text_before_images=True,
                image_detail=default_image_detail(),
                proxy_url=getattr(provider, "proxy_url", ""),
            )

    init_state = get_state()
    profile = profile or get_profile(init_state.get("profile"))
    static_prefix: list[Message] = []
    if use_kv:
        sys_prompt = build_sparse_system_prompt(
            allow_ask=bool(cfg.allow_ask),
            model_terminated=bool(cfg.model_terminated),
            enable_skills=bool(cfg.enable_skills),
            profile=profile,
        )
        task_msg = build_static_task_message(request=request, mode=mode, state=init_state)
        static_prefix = [
            Message(role="system", content=f"{sys_prompt}\n\n{task_msg.content}"),
        ]
    # Append-only completed turn pairs: list of (user_delta_text, assistant_cmds_text)
    kv_turns: list[tuple[str, str]] = []
    prev_compact_results: list[str] = []
    prev_dropped_cmds = 0
    last_scene_text = ""
    last_scene_turn = -99
    seen_notes_count = 0
    empty_retries_total = 0
    consecutive_empty = 0
    consecutive_stream_err = 0
    consecutive_ro_turns = 0
    if getattr(provider, "_rua_wrapped", False):
        setattr(provider, "max_reasoning_chars", int(cfg.max_reasoning_chars))
        setattr(provider, "max_reasoning_seconds", float(cfg.max_reasoning_seconds))

    for turn in range(1, cfg.max_turns + 1):
        if is_stopped():
            return RunResult("stopped", "Stopped by kill switch", turn - 1, executed)
        if loop.time() >= deadline:
            return RunResult("error", "Planner time budget exceeded", turn - 1, executed)
        if getattr(provider, "_rua_wrapped", False):
            rem_s = max(4.0, deadline - loop.time() - 5.0)
            eff_cap_s = min(float(cfg.max_reasoning_seconds), rem_s) if cfg.max_reasoning_seconds > 0 else rem_s
            setattr(provider, "max_reasoning_seconds", eff_cap_s)

        state = get_state()
        images = list(get_images())
        notes = list(get_notes())
        delta_text = ""
        diag_hint = diagnostic_fn(state, turn) if diagnostic_fn is not None else ""
        if use_kv:
            # Batch-evict oldest slice only if history exceeds kv_max_turns so KV prefix stays warm.
            max_kv = max(24, int(cfg.kv_max_turns))
            if len(kv_turns) > max_kv:
                kv_turns = kv_turns[max(8, max_kv // 4):]
            scene_text = format_scene_compact(
                state.get("things") or [],
                profile=profile,
                base_pose=state.get("base"),
            )
            include_scene = (turn == 1) or (scene_text != last_scene_text) or ((turn - last_scene_turn) >= 6)
            if include_scene:
                last_scene_text = scene_text
                last_scene_turn = turn
            new_notes = notes[seen_notes_count:] if len(notes) > seen_notes_count else []
            seen_notes_count = len(notes)
            img_labels = [f"{f.label or 'cam'}({f.width}x{f.height})" for f in images]
            delta_text = build_compact_delta(
                turn=turn,
                state=state,
                prev_results=prev_compact_results,
                dropped_cmds=prev_dropped_cmds,
                scene_text=scene_text,
                include_scene=include_scene,
                new_notes=new_notes,
                image_labels=img_labels,
                profile=profile,
                diagnostic_hint=diag_hint,
                enable_skills=cfg.enable_skills,
                allow_ask=cfg.allow_ask,
            )
            messages = list(static_prefix)
            for u_txt, a_txt in kv_turns:
                messages.append(Message(role="user", content=u_txt))
                messages.append(Message(role="assistant", content=a_txt))
            messages.append(Message(role="user", content=delta_text))
        else:
            messages = build_context(
                request=request,
                turn=turn,
                mode=mode,
                state=state,
                history=history,
                notes=notes,
                profile=profile,
                enable_skills=cfg.enable_skills,
                allow_ask=cfg.allow_ask,
                model_terminated=cfg.model_terminated,
                diagnostic_hint=diag_hint,
            )

        images_bytes = sum(len(f.jpeg) for f in images)
        on_event(
            "planner.turn_start",
            {
                "turn": turn,
                "provider": provider.name,
                "images": len(images),
                "images_bytes": images_bytes,
                "messages": len(messages),
                "compact_kv": use_kv,
            },
        )

        parser = RobotLineParser(profile=profile, strict=True, enable_skills=cfg.enable_skills)
        queue: asyncio.Queue[RobotCommand | None] = asyncio.Queue()
        abort_turn = asyncio.Event()
        terminal_result: dict[str, str] = {}
        turn_had_action = False
        turn_t0 = loop.time()
        ttft_ms: float | None = None
        first_cmd_ms: float | None = None
        first_exec_ms: float | None = None
        stream_ms: float | None = None
        cmd_count = 0
        syntax_errors = 0
        dropped_cmds = 0
        turn_executed_lines: list[str] = []
        turn_compact_results: list[str] = []
        raw_chunks: list[str] = []
        dropped_lines: list[str] = []
        rejected_items: list[dict[str, str]] = []
        trace_dir = get_trace_dir()
        trace_rec: dict[str, Any] | None = None
        if trace_dir is not None:
            saved_imgs = save_frames(trace_dir, f"t{turn:03d}", images)
            trace_rec = {
                "turn": turn,
                "t_start": round(time.time(), 3),
                "status": "streaming",
                "provider": provider.name,
                "compact_kv": use_kv,
                "max_tokens": cfg.max_tokens,
                "reasoning_effort": getattr(provider, "reasoning_effort", ""),
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "images": saved_imgs,
            }
            write_json(trace_dir, f"turn_{turn:03d}.json", trace_rec)

        async def consumer() -> None:
            nonlocal turn_had_action, done_rejects, first_exec_ms, dropped_cmds, syntax_errors
            while True:
                cmd = await queue.get()
                if cmd is None:
                    return
                if abort_turn.is_set() or is_stopped():
                    dropped_cmds += 1
                    dropped_lines.append(cmd.describe())
                    continue
                if first_exec_ms is None:
                    first_exec_ms = (loop.time() - turn_t0) * 1000.0
                if cmd.verb == "done":
                    turn_had_action = True
                    res = await dispatch_command(cmd)
                    desc = cmd.describe()
                    executed.append(f"{desc} -> {res['summary']}")
                    turn_executed_lines.append(desc)
                    is_recheck = res.get("status") == "recheck"
                    max_rej = 3 if is_recheck else 1
                    if res.get("verified", True) or done_rejects >= max_rej:
                        terminal_result["status"] = "done"
                        suffix = "" if res.get("verified", True) else " (unverified by decider)"
                        terminal_result["summary"] = (cmd.args.get("text") or "Done.") + suffix
                        abort_turn.set()
                    elif is_recheck:
                        done_rejects += 1
                        claim = cmd.args.get("text") or "Done."
                        msg = str(res.get("recheck_msg") or "").strip() or (
                            f'VISUAL CHECK: inspect the latest image before finishing. If the full task is visibly complete, reply ONLY with `done "{claim}"`; otherwise emit commands to finish or fix it.'
                        )
                        history.append(msg)
                        turn_compact_results.append(msg)
                    else:
                        done_rejects += 1
                        history.append(f"DONE REJECTED: {res['summary']}")
                        turn_compact_results.append(f"done -> REJECTED: {res['summary'][:160]}")
                    continue
                if cmd.verb == "ask":
                    if cfg.allow_ask:
                        await dispatch_command(cmd)
                        terminal_result["status"] = "asked"
                        terminal_result["summary"] = cmd.args.get("text") or "Waiting for user input."
                        abort_turn.set()
                        continue
                    abort_turn.set()
                    syntax_errors += 1
                    msg = (
                        "ask is disabled in headless autonomous mode (no user can reply). "
                        "Inspect the cameras with `look`/`crop`/`zoom` or `scan` and continue acting."
                    )
                    rejected_items.append({"raw": cmd.describe(), "reason": "ask_disabled"})
                    on_event("planner.rejected", {"raw": cmd.describe(), "reason": "ask_disabled"})
                    history.append(f"ERROR: {msg}")
                    turn_compact_results.append(f"ask -> REJECTED: {msg}")
                    continue

                turn_had_action = True
                res = await dispatch_command(cmd)
                desc = cmd.describe()
                kv_desc = desc if len(desc) <= 320 else f"{desc[:320]}... ({len(desc)} chars)"
                entry = f"{kv_desc} -> [{res['status']}] {res['summary']}"
                history.append(entry)
                executed.append(entry)
                turn_executed_lines.append(kv_desc)
                turn_compact_results.append(compact_result_line(kv_desc, res))
                if res.get("interrupted") or is_stopped():
                    terminal_result["status"] = "stopped"
                    terminal_result["summary"] = res["summary"]
                    abort_turn.set()
                elif res.get("episode_over"):
                    terminal_result["status"] = "done"
                    terminal_result["summary"] = res["summary"]
                    abort_turn.set()
                elif res.get("abort_turn"):
                    abort_turn.set()

        _override_effort = getattr(provider, "_next_turn_effort_override", "")
        if _override_effort:
            setattr(provider, "_next_turn_effort_override", "")
        hit_cmd_cap = False
        reasoning_capped = False
        cap_chars = 0

        async def _drain_stream(
            req_msgs: list[Message],
            *,
            effort_override: str | None = None,
            disable_cap: bool = False,
        ) -> None:
            nonlocal ttft_ms, first_cmd_ms, cmd_count, syntax_errors, dropped_cmds, hit_cmd_cap
            prev_eff = getattr(provider, "reasoning_effort", "")
            prev_rc = int(getattr(provider, "max_reasoning_chars", 0) or 0)
            prev_rs = float(getattr(provider, "max_reasoning_seconds", 0.0) or 0.0)
            if effort_override is not None:
                setattr(provider, "reasoning_effort", effort_override)
            if disable_cap and getattr(provider, "_rua_wrapped", False):
                setattr(provider, "max_reasoning_chars", 0)
                setattr(provider, "max_reasoning_seconds", 0.0)
            def _record_rejected(item: Rejected) -> None:
                nonlocal syntax_errors
                # The remaining commands may depend on the rejected action.
                abort_turn.set()
                syntax_errors += 1
                raw_clip = item.raw if len(item.raw) <= 240 else f"{item.raw[:240]}... ({len(item.raw)} chars)"
                rejected_items.append({"raw": raw_clip, "reason": item.reason})
                on_event("planner.rejected", {"raw": raw_clip, "reason": item.reason})
                msg = f"SYNTAX ERROR: {raw_clip!r} ({item.reason})"
                history.append(msg)
                turn_compact_results.append(msg)

            try:
                demo_args = {}
                if isinstance(provider, DemoRobotProvider):
                    demo_args = {"profile": profile, "state": state, "history": history}
                async for chunk in provider.stream(req_msgs, images=images, max_tokens=cfg.max_tokens, **demo_args):
                    if ttft_ms is None and chunk:
                        ttft_ms = (loop.time() - turn_t0) * 1000.0
                    if chunk and trace_rec is not None:
                        raw_chunks.append(chunk)
                    if is_stopped() or abort_turn.is_set() or hit_cmd_cap:
                        break
                    on_event("planner.delta", {"turn": turn, "text": chunk})
                    for item in parser.feed(chunk):
                        if isinstance(item, Rejected):
                            _record_rejected(item)
                        elif not abort_turn.is_set():
                            if cfg.max_cmds_per_turn > 0 and cmd_count >= cfg.max_cmds_per_turn:
                                hit_cmd_cap = True
                                dropped_cmds += 1
                                dropped_lines.append(item.describe())
                                continue
                            cmd_count += 1
                            if first_cmd_ms is None:
                                first_cmd_ms = (loop.time() - turn_t0) * 1000.0
                            await queue.put(item)
                        else:
                            dropped_cmds += 1
                            dropped_lines.append(item.describe())
                    if hit_cmd_cap or abort_turn.is_set():
                        break
                if not hit_cmd_cap and not abort_turn.is_set() and not is_stopped():
                    finish = (getattr(provider, "last_usage", None) or {}).get("finish_reason")
                    # Providers without a finish marker must delimit commands with newlines.
                    if finish not in ("stop", "end_turn", "stop_sequence", "completed") and (finish or parser.buffer.strip()):
                        # An incomplete number can still parse as a valid (different) target.
                        # Preserve the existing inline retry for an empty length-limited reply.
                        if cmd_count or finish != "length":
                            abort_turn.set()
                        if parser.buffer.strip():
                            dropped_cmds += 1
                            dropped_lines.append(parser.buffer.strip()[:240])
                        return
                    for item in parser.flush():
                        if isinstance(item, Rejected):
                            _record_rejected(item)
                        elif not abort_turn.is_set():
                            if cfg.max_cmds_per_turn > 0 and cmd_count >= cfg.max_cmds_per_turn:
                                hit_cmd_cap = True
                                dropped_cmds += 1
                                dropped_lines.append(item.describe())
                                continue
                            cmd_count += 1
                            if first_cmd_ms is None:
                                first_cmd_ms = (loop.time() - turn_t0) * 1000.0
                            await queue.put(item)
                        else:
                            dropped_cmds += 1
                            dropped_lines.append(item.describe())
            finally:
                if effort_override is not None:
                    setattr(provider, "reasoning_effort", prev_eff)
                if disable_cap and getattr(provider, "_rua_wrapped", False):
                    setattr(provider, "max_reasoning_chars", prev_rc)
                    setattr(provider, "max_reasoning_seconds", prev_rs)

        def _with_tail_nudge(nudge_txt: str) -> list[Message]:
            if messages and messages[-1].role == "user":
                return [*messages[:-1], Message(role="user", content=f"{messages[-1].content}\n\n{nudge_txt}")]
            return [*messages, Message(role="user", content=nudge_txt)]

        async def produce() -> None:
            nonlocal parser, reasoning_capped, cap_chars, syntax_errors
            try:
                await _drain_stream(messages, effort_override=(_override_effort or None))
            except _ReasoningCapHit as cap_exc:
                reasoning_capped = True
                cap_chars = cap_exc.chars
                on_event("planner.reasoning_capped", {"turn": turn, "chars": cap_chars, "elapsed_s": round(cap_exc.elapsed_s, 2)})
                if not is_stopped() and not abort_turn.is_set():
                    tail = cap_exc.partial_text[-1800:].strip()
                    nudge = (
                        f"[Reasoning budget reached (~{max(1, cap_chars // 4)} tokens). Draft tail:\n{tail}\n]\n"
                        "Stop thinking and emit ONLY the concrete raw command lines now."
                    )
                    parser = RobotLineParser(profile=profile, strict=True, enable_skills=cfg.enable_skills)
                    raw_chunks.clear()
                    await _drain_stream(_with_tail_nudge(nudge), effort_override="none", disable_cap=True)
            pre_usage = dict(getattr(provider, "last_usage", None) or {})
            if (
                cfg.length_retry_none
                and not reasoning_capped
                and cmd_count == 0
                and not parser.prose
                and not is_stopped()
                and not abort_turn.is_set()
                and pre_usage.get("finish_reason") == "length"
                and getattr(provider, "_rua_wrapped", False)
            ):
                reasoning_capped = True
                tail = str(getattr(provider, "last_reasoning_text", "") or getattr(provider, "last_reasoning", "") or "")[-1800:].strip()
                nudge = (
                    (f"[Previous attempt hit max_tokens while thinking. Draft tail:\n{tail}\n]\n" if tail else "[Previous attempt hit max_tokens.]\n")
                    + "Output ONLY the concrete raw command lines now."
                )
                on_event("planner.retry", {"turn": turn, "reason": "length_none_inline", "attempt": 1})
                parser = RobotLineParser(profile=profile, strict=True, enable_skills=cfg.enable_skills)
                raw_chunks.clear()
                syntax_errors = 0
                await _drain_stream(_with_tail_nudge(nudge), effort_override="none", disable_cap=True)

        # The turn owns its consumer, including while the model is still streaming.
        # A stream failure invalidates queued work before the consumer can run again.
        stream_error: Exception | None = None
        consumer_task = asyncio.create_task(consumer())
        try:
            try:
                await produce()
                stream_ms = (loop.time() - turn_t0) * 1000.0
            except Exception as exc:
                abort_turn.set()
                stream_error = exc
            queue.put_nowait(None)
            await consumer_task
        finally:
            if not consumer_task.done():
                abort_turn.set()
                consumer_task.cancel()
                await asyncio.gather(consumer_task, return_exceptions=True)

        if stream_error is not None:
            exc = stream_error
            err_safe = redact(str(exc), extra=(getattr(provider, "proxy_url", ""),))
            if trace_dir is not None and trace_rec is not None:
                trace_rec.update({
                    "status": "error",
                    "t_end": round(time.time(), 3),
                    "error": err_safe,
                    "raw_output": "".join(raw_chunks),
                    "reasoning_content": str(getattr(provider, "last_reasoning", "") or ""),
                    "executed_lines": turn_executed_lines,
                    "dropped_lines": dropped_lines,
                    "rejected": rejected_items,
                })
                write_json(trace_dir, f"turn_{turn:03d}.json", trace_rec)
            on_event("planner.error", {"turn": turn, "error": err_safe})
            err_low = err_safe.lower()
            is_transient = isinstance(exc, (ProviderError, httpx.HTTPError, asyncio.TimeoutError, ConnectionError)) and (
                not isinstance(exc, ProviderError)
                or any(
                    tok in err_low
                    for tok in (
                        "transport error",
                        "timeout",
                        "timed out",
                        "http 429",
                        "http 500",
                        "http 502",
                        "http 503",
                        "http 504",
                        "connection",
                        "remoteprotocol",
                        "readerror",
                        "server disconnected",
                    )
                )
            )
            if terminal_result:
                return RunResult(terminal_result["status"], terminal_result["summary"], turn, executed)
            if is_transient and consecutive_stream_err < max(0, cfg.max_stream_retries) and not is_stopped() and loop.time() < deadline - 10.0:
                consecutive_stream_err += 1
                on_event("planner.retry", {"turn": turn, "reason": "stream_error", "attempt": consecutive_stream_err, "error": err_safe[:160]})
                await asyncio.sleep(min(4.0, 1.5 * consecutive_stream_err))
                if use_kv:
                    if turn_executed_lines:
                        kv_turns.append((delta_text, "\n".join(turn_executed_lines)))
                        prev_compact_results = [*turn_compact_results, f"(stream interrupted after {len(turn_executed_lines)} cmd(s): {err_safe[:120]})"]
                    else:
                        prev_compact_results = [*prev_compact_results[-3:], f"(previous API stream failed: {err_safe[:120]}; retrying)"]
                    prev_dropped_cmds = dropped_cmds
                continue
            return RunResult("error", err_safe, turn, executed)

        consecutive_stream_err = 0
        if hit_cmd_cap and not terminal_result and not abort_turn.is_set():
            cap_msg = f"(macro capped at {cfg.max_cmds_per_turn} commands this turn; inspect the updated image and continue)"
            history.append(cap_msg)
            turn_compact_results.append(cap_msg)
        turn_ms = (loop.time() - turn_t0) * 1000.0
        overlap_ms = max(0.0, (stream_ms - first_exec_ms)) if (stream_ms is not None and first_exec_ms is not None) else 0.0
        usage = dict(getattr(provider, "last_usage", None) or {})
        pt = usage.get("prompt_tokens")
        cached = usage.get("cached_tokens")
        td_ev: dict[str, Any] = {
            "turn": turn,
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
            "first_cmd_ms": round(first_cmd_ms, 1) if first_cmd_ms is not None else None,
            "first_exec_ms": round(first_exec_ms, 1) if first_exec_ms is not None else None,
            "stream_ms": round(stream_ms, 1) if stream_ms is not None else None,
            "turn_ms": round(turn_ms, 1),
            "overlap_ms": round(overlap_ms, 1),
            "cmd_count": cmd_count,
            "dropped_cmds": dropped_cmds,
            "syntax_errors": syntax_errors,
            "images": len(images),
            "images_bytes": images_bytes,
        }
        if hit_cmd_cap:
            td_ev["capped"] = True
        if reasoning_capped:
            td_ev["reasoning_capped"] = True
            if cap_chars > 0:
                td_ev["reasoning_chars_capped"] = cap_chars
        if pt is not None:
            td_ev["prompt_tokens"] = pt
        if cached is not None:
            td_ev["cached_tokens"] = cached
            if pt:
                td_ev["cache_hit_pct"] = round(100.0 * cached / pt, 1)
        if usage.get("completion_tokens") is not None:
            td_ev["completion_tokens"] = usage["completion_tokens"]
        if usage.get("reasoning_tokens") is not None:
            td_ev["reasoning_tokens"] = usage["reasoning_tokens"]
        if reasoning_capped and cap_chars > 0 and (td_ev.get("reasoning_tokens") or 0) == 0:
            td_ev["reasoning_tokens"] = max(1, cap_chars // 4)
        if usage.get("finish_reason"):
            td_ev["finish_reason"] = usage["finish_reason"]
        if trace_dir is not None and trace_rec is not None:
            trace_rec.update({
                "status": "done",
                "t_end": round(time.time(), 3),
                "raw_output": "".join(raw_chunks),
                "reasoning_content": str(getattr(provider, "last_reasoning", "") or ""),
                "executed_lines": turn_executed_lines,
                "compact_results": turn_compact_results,
                "dropped_lines": dropped_lines,
                "rejected": rejected_items,
                "prose": list(parser.prose),
                "timing": td_ev,
                "usage": usage,
            })
            write_json(trace_dir, f"turn_{turn:03d}.json", trace_rec)
        on_event("planner.turn_done", td_ev)

        if terminal_result:
            return RunResult(terminal_result["status"], terminal_result["summary"], turn, executed)
        if is_stopped():
            return RunResult("stopped", "Stopped by kill switch", turn, executed)
        if turn_had_action:
            consecutive_empty = 0
        elif not parser.prose:
            reason = usage.get("finish_reason") or ("syntax_error" if syntax_errors > 0 else "empty")
            if consecutive_empty < max(1, cfg.max_empty_retries) and empty_retries_total < max(1, cfg.max_total_empty_retries):
                consecutive_empty += 1
                empty_retries_total += 1
                on_event(
                    "planner.retry",
                    {
                        "turn": turn,
                        "reason": reason,
                        "attempt": empty_retries_total,
                        "consecutive": consecutive_empty,
                        "syntax_errors": syntax_errors,
                    },
                )
                if reason == "length" and cfg.length_retry_none:
                    setattr(provider, "_next_turn_effort_override", "none")
                if reason == "length":
                    note_msg = f"(previous turn hit {reason} token limit before finishing a valid command; skip long deliberation and emit concise raw command lines immediately)"
                elif syntax_errors > 0:
                    note_msg = "(previous turn had only rejected/invalid commands; fix syntax using the exact command grammar and emit raw command lines immediately)"
                else:
                    note_msg = f"(previous turn hit {reason} with no output; skip deliberation and emit raw command lines immediately)"
                if use_kv:
                    prev_compact_results = [*turn_compact_results[-4:], note_msg]
                    prev_dropped_cmds = 0
                else:
                    history.append(f"NOTE: {note_msg}")
                continue
            return RunResult("error", "Planner produced no valid commands", turn, executed)

        if use_kv:
            assistant_text = "\n".join(turn_executed_lines)
            if not assistant_text and parser.prose:
                assistant_text = "\n".join(parser.prose)[:200]
            if not assistant_text:
                assistant_text = "(no valid commands)"
            kv_turns.append((delta_text, assistant_text))
            prev_compact_results = turn_compact_results
            turn_had_motion = any(
                is_motion_verb(ln.split(None, 1)[0])
                for ln in turn_executed_lines
                if ln.strip()
            )
            if turn_had_motion:
                consecutive_ro_turns = 0
            elif turn_executed_lines:
                consecutive_ro_turns += 1
                if consecutive_ro_turns >= 4:
                    prev_compact_results.append(
                        f"[HARD PACE: {consecutive_ro_turns} consecutive turns with NO robot motion — stop repeating look/crop/to_world and issue a motion using the available commands.]"
                    )
                elif consecutive_ro_turns >= 2:
                    prev_compact_results.append(
                        f"[PACE: {consecutive_ro_turns} consecutive turns with NO robot motion; latest images are already attached — use the available commands to move the robot now.]"
                    )
            if not turn_had_action and parser.prose:
                prev_compact_results.append("ERROR: prose ignored; emit ONLY raw command lines.")
            prev_dropped_cmds = dropped_cmds

    return RunResult("max_turns", f"Reached max_turns ({cfg.max_turns})", cfg.max_turns, executed)
