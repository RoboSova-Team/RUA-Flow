"""Headless RUA-Flow session coordinating backend, safety, decider, and streaming planner."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Iterator, MutableMapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import re
import threading
import time
import uuid
from typing import Any

from ._vendor.freefall.decide.base import Question
from .backend import BaseRobotBackend, ExecOutcome
from .commands import Rejected, RobotCommand, parse_line
from .decider import (
    RISKY_OBJECT_WORDS,
    RobotLocalDecider,
    grasp_secure,
    make_decider,
    needs_replan,
    step_done,
)
from .env import env_bool, env_str
from .perception import GRASP_SUBPART_QUERIES, extract_target_queries, needs_refine
from .planner import (
    DemoRobotProvider,
    PlannerConfig,
    RunResult,
    build_freefall_config,
    default_compact_kv,
    default_max_seconds,
    default_max_turns,
    default_reasoning_effort,
    make_provider,
    run_planner_loop,
)
from .redact import redact_text as redact
from .safety import RobotKillSwitch, RobotSafetyGate, SafetyPolicy
from .skills import DEFAULT_SKILL_REGISTRY, execute_skill
from .trace import maybe_wrap_decider

MODES = ("dry-run", "live")
_REACH_Z_RE = re.compile(r"reachable instead:[^\n;]*?\bz\s+([-+]?\d*\.?\d+)", re.I)
_CLEAR_Z_RE = re.compile(r"\bz\s+([-+]?\d*\.?\d+)\s*\(the lowest the fingertips clear", re.I)
_REACH_PITCH_RE = re.compile(r"\bpitch\s+([-+]?\d+(?:\.\d+)?)\s+at the same point(?!:\s*move)", re.I)
_SWING_DEV_RE = re.compile(r"up to\s+([-+]?\d*\.?\d+)\s*cm\s+off", re.I)
_SWING_BELOW_RE = re.compile(r"([-+]?\d*\.?\d+)\s*cm\s+below", re.I)
_RETURN_HOME_RE = re.compile(
    r"(?:return\s+(?:both\s+)?arms|starting\s+positions?|initial\s+poses?|arms?\s+(?:back\s+)?(?:to\s+)?(?:their\s+)?(?:home|origin|start))",
    re.I,
)
_RETURN_NOT_REQ_RE = re.compile(r"(?:returning|return)\s+(?:is\s+)?not\s+required", re.I)
_RELEASE_TASK_RE = re.compile(
    r"\b(?:place|put|insert|stack|hang|store|pack|pour|deposit|throw|drop|arrange|sort|swap|cover|fill|sweep|plug)\b",
    re.I,
)
_KEEP_HOLD_RE = re.compile(r"\b(?:and\s+hold|pick\s+up\b[^.]{0,40}\bby\s+\d+\s*cm)\b", re.I)
_FIST_TASK_RE = re.compile(r"\b(?:press|pressing|push|pushing|tap|tapping|poke|button|switch|lever|sweep|slide|strike|close\s+the\s+lid)\b", re.I)
_HOME_DIST_MM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*mm\b[^\n]*\bfrom home\b", re.I)


@dataclass
class HeldObjectState:
    """Consolidated per-arm metadata for a currently held object."""

    hang_m: float | None = None
    above_m: float | None = None
    pitch_deg: float | None = None
    grasp_offset_xy: tuple[float, float] | None = None
    width_m: float | None = None
    grasp_yaw: float | None = None

    def is_empty(self) -> bool:
        return (
            self.hang_m is None
            and self.above_m is None
            and self.pitch_deg is None
            and self.grasp_offset_xy is None
            and self.width_m is None
            and self.grasp_yaw is None
        )


class _HeldFieldView(MutableMapping[str, Any]):
    """Dict-like field proxy over `dict[str, HeldObjectState]` keeping legacy per-field attributes in sync."""

    def __init__(self, store: dict[str, HeldObjectState], attr: str) -> None:
        self._store = store
        self._attr = attr

    def __getitem__(self, key: str) -> Any:
        st = self._store.get(key)
        val = None if st is None else getattr(st, self._attr)
        if val is None:
            raise KeyError(key)
        return val

    def __setitem__(self, key: str, value: Any) -> None:
        st = self._store.get(key)
        if st is None:
            st = HeldObjectState()
            self._store[key] = st
        setattr(st, self._attr, value)

    def __delitem__(self, key: str) -> None:
        st = self._store.get(key)
        if st is None or getattr(st, self._attr) is None:
            raise KeyError(key)
        setattr(st, self._attr, None)
        if st.is_empty():
            self._store.pop(key, None)

    def __iter__(self) -> Iterator[str]:
        return (k for k, st in self._store.items() if getattr(st, self._attr) is not None)

    def __len__(self) -> int:
        return sum(1 for st in self._store.values() if getattr(st, self._attr) is not None)


class RUASession:
    """Thread-safe headless controller owning a dedicated asyncio event loop."""

    def __init__(
        self,
        backend: BaseRobotBackend,
        kill_switch: RobotKillSwitch,
        *,
        provider_spec: str = "demo",
        decider_spec: str = "robot-local",
        mode: str = "dry-run",
        base_url: str | None = None,
        reasoning_effort: str | None = None,
        max_turns: int | None = None,
        max_seconds: float | None = None,
        config_path: str | None = None,
        policy: SafetyPolicy | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.backend = backend
        self.profile = backend.profile
        self.kill_switch = kill_switch
        self.mode = mode
        self.provider_spec = provider_spec
        self.decider_spec = decider_spec
        self.base_url = base_url
        self.reasoning_effort = default_reasoning_effort() if reasoning_effort is None else reasoning_effort.strip()
        self.max_turns = default_max_turns() if max_turns is None else int(max_turns)
        self.max_seconds = default_max_seconds() if max_seconds is None else float(max_seconds)
        self.config_path = config_path
        self.gate = RobotSafetyGate(policy or SafetyPolicy.from_profile(self.profile))
        self.ff_config = build_freefall_config(
            provider=provider_spec, decider=decider_spec, base_url=base_url, config_path=config_path
        )
        self.decider = maybe_wrap_decider(make_decider(decider_spec, self.ff_config))
        self._fallback_decider = RobotLocalDecider()

        # Throughput / latency optimization knobs (all env-configurable for A/B testing)
        self.auto_perception: bool = env_bool("AUTO_PERCEPTION", True)
        self.auto_refine: bool = env_bool("AUTO_REFINE", True)
        self.fast_decider_mode: str = env_str("FAST_DECIDER_MODE", "off").strip().lower()
        self.score_risk: bool = env_bool("SCORE_RISK", True)
        self.spec_done_thresh: float = float(env_str("SPEC_DONE_THRESH", "0.65"))
        self.spec_done_recheck: bool = env_bool("SPEC_DONE_RECHECK", True)
        self.done_verifier_spec: str = env_str("DONE_VERIFIER").strip()
        self.done_verifier = (
            maybe_wrap_decider(make_decider(self.done_verifier_spec, self.ff_config))
            if self.done_verifier_spec
            else None
        )
        self.done_verify_nonspec: bool = env_bool("DONE_VERIFY_NONSPEC", False)
        _dv_def = "0.70" if self.done_verifier_spec.lower().startswith("jev") else "0.65"
        self.done_verifier_thresh: float = float(env_str("DONE_VERIFIER_THRESH", _dv_def))
        self.auto_ik_fallback: bool = env_bool("AUTO_IK_FALLBACK", True)
        self.pre_pitch_guard: bool = env_bool("PRE_PITCH_GUARD", True)
        self.done_proprio_check: bool = env_bool("DONE_PROPRIO_CHECK", True)
        self.same_pose_close_guard: bool = env_bool("SAME_POSE_CLOSE_GUARD", True)
        self.enable_skills: bool = env_bool("ENABLE_SKILLS", True)
        self.compact_kv: bool = default_compact_kv()
        self.minimal_images: bool = env_bool("MINIMAL_IMAGES", self.compact_kv)
        self.head_edge: int = int(env_str("HEAD_EDGE", "640"))
        self.wrist_edge: int = int(env_str("WRIST_EDGE", "640"))
        self.model_terminated: bool = env_bool("MODEL_TERMINATED", not bool(self.profile.env_terminated))
        self._want_wrist_cams: set[str] = set()
        self._last_active_arm: str | None = None
        self._turn_mutating_count: int = 0
        self._turn_percep_count: int = 0
        self._turn_probe_count: int = 0
        self._last_measured_spot: str | None = None
        self._total_mutating_count: int = 0
        self._start_arm_poses: dict[str, tuple[float, float, float]] = {}
        self._last_failed_close: dict[str, tuple[tuple[float, float, float], float]] = {}
        self._last_goto_descent: dict[str, bool] = {}
        self._held: dict[str, HeldObjectState] = {}
        self._held_hang_m: MutableMapping[str, float] = _HeldFieldView(self._held, "hang_m")
        self._held_above_m: MutableMapping[str, float] = _HeldFieldView(self._held, "above_m")
        self._held_pitch_deg: MutableMapping[str, float] = _HeldFieldView(self._held, "pitch_deg")
        self._held_grasp_offset_xy: MutableMapping[str, tuple[float, float]] = _HeldFieldView(self._held, "grasp_offset_xy")
        self._held_width_m: MutableMapping[str, float] = _HeldFieldView(self._held, "width_m")
        self._held_grasp_yaw: MutableMapping[str, float] = _HeldFieldView(self._held, "grasp_yaw")
        self._last_aligned_xyz: dict[str, tuple[float, float, float]] = {}
        self._fixture_cache: dict[str, dict[str, Any]] = {}
        self._stack_top_z: dict[int, tuple[float, float, float]] = {}
        self._home_fail_streak: dict[str, tuple[int, tuple[float, float, float]]] = {}
        self._stall_points: list[tuple[float, float, float, str]] = []
        self._zero_step_turns: int = 0
        self._last_turn_step: int = -1
        self._turn_percep_streak: int = 0

        self._ev_lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._ev_seq = 0
        self._active_task: asyncio.Task[RunResult] | None = None
        self._runner_started = False
        self._dispatch_lock = asyncio.Lock()
        self._dispatch_owner: ContextVar[asyncio.Task[Any] | None] = ContextVar("dispatch_owner", default=None)
        self._dispatch_count = 0
        self._dispatch_idle = asyncio.Event()
        self._dispatch_idle.set()
        self._task_seq: int = 0
        self._active_task_id: int | None = None
        self._active_request: str = ""
        self._notes: list[str] = []
        self._recent_exec: list[str] = []
        self._start_head_frame: Any = None
        self._last_run: dict[str, Any] | None = None

        self._ready = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread = threading.Thread(target=self._run_loop, name="rua-flow-loop", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)
        self.emit(
            "session.ready",
            {
                "mode": self.mode,
                "provider": self.provider_spec,
                "decider": self.decider_spec,
                "backend": self.backend.kind,
            },
        )

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    def get_held(self, arm: str) -> HeldObjectState | None:
        return self._held.get(str(arm))

    def clear_held(self, arm: str) -> None:
        self._held.pop(str(arm), None)

    def clear_all_held(self) -> None:
        self._held.clear()

    async def _close_deciders(self) -> None:
        for dec in (self.decider, self.done_verifier):
            if dec is None:
                continue
            close_fn = getattr(dec, "aclose", None)
            if callable(close_fn):
                try:
                    await close_fn()
                except Exception:
                    pass

    def close(self) -> None:
        if self._loop is not None and self._loop.is_running():
            try:
                self.call_sync(self.stop("session closed"), timeout=2.0)
                self.call_sync(self.wait_stopped(), timeout=2.0)
            except Exception:
                pass
            try:
                self.call_sync(self._close_deciders(), timeout=2.0)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=2.0)

    def call_sync(self, coro: Any, timeout: float = 120.0) -> Any:
        assert self._loop is not None
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    # -- event ring ------------------------------------------------------------------------------
    def emit(self, kind: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._ev_lock:
            self._ev_seq += 1
            ev = {"seq": self._ev_seq, "t": round(time.time(), 3), "kind": kind, "data": data or {}}
            if kind == "planner.turn_start":
                self._turn_mutating_count = 0
                self._turn_percep_count = 0
                self._turn_probe_count = 0
            elif kind == "task.start":
                self._total_mutating_count = 0
            self._events.append(ev)
            if len(self._events) > 500:
                self._events = self._events[-500:]
        return ev

    def events_since(self, seq: int = 0) -> list[dict[str, Any]]:
        with self._ev_lock:
            return [e for e in self._events if e["seq"] > seq]

    # -- snapshots & config ----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "provider": self.provider_spec,
            "decider": self.decider_spec,
            "base_url": self.base_url or "",
            "reasoning_effort": self.reasoning_effort,
            "max_turns": self.max_turns,
            "max_seconds": self.max_seconds,
            "stopped": self.kill_switch.stopped,
            "stop_reason": self.kill_switch.reason,
            "stopping": self.stopping,
            "busy": self._task_running,
            "pending_requests": self._dispatch_count,
            "active_task_id": self._active_task_id,
            "last_run": self._last_run,
            "robot": self.backend.state_snapshot(),
            "event_seq": self._ev_seq,
        }

    def observe(self, *, cam: str | None = None, include_image: bool = True, include_all: bool = False) -> dict[str, Any]:
        payload = self.state_dict()
        primary = self.profile.primary_cam
        req_cam = cam or primary
        if include_all:
            imgs: dict[str, dict[str, Any]] = {}
            for name in (*self.profile.cameras, "overlay"):
                f = self.backend.latest_frame(name)
                if f is not None:
                    imgs[name] = {
                        "width": f.width,
                        "height": f.height,
                        "seq": f.seq,
                        "changed": f.changed,
                        "diff": f.diff,
                        "jpeg": base64.b64encode(f.jpeg).decode("ascii"),
                    }
            payload["images"] = imgs
        elif include_image:
            f = self.backend.latest_frame(req_cam) or self.backend.latest_frame(primary)
            if f is not None:
                payload["cam"] = req_cam
                payload["width"] = f.width
                payload["height"] = f.height
                payload["changed"] = f.changed
                payload["diff"] = f.diff
                payload["jpeg"] = base64.b64encode(f.jpeg).decode("ascii")
        return payload

    @property
    def _task_running(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    def _require_idle(self) -> None:
        if self._task_running:
            raise RuntimeError("a task is already running; call /api/stop first")
        if not self._dispatch_idle.is_set():
            raise RuntimeError("session has pending commands; wait for them to finish")

    async def set_mode(self, mode: str) -> dict[str, Any]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode != self.mode:
            self._require_idle()
        self.mode = mode
        self.emit("session.mode", {"mode": mode})
        return {"mode": self.mode}

    async def update_config(
        self,
        *,
        provider: str | None = None,
        decider: str | None = None,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
        max_turns: int | None = None,
        max_seconds: float | None = None,
    ) -> dict[str, Any]:
        self._require_idle()
        if provider is not None and provider.strip():
            self.provider_spec = provider.strip()
        if decider is not None and decider.strip():
            self.decider_spec = decider.strip()
        if base_url is not None:
            self.base_url = base_url.strip() or None
        if reasoning_effort is not None:
            self.reasoning_effort = reasoning_effort.strip()
        if max_turns is not None:
            self.max_turns = int(max_turns)
        if max_seconds is not None:
            self.max_seconds = float(max_seconds)
        old_decider = self.decider
        self.ff_config = build_freefall_config(
            provider=self.provider_spec, decider=self.decider_spec, base_url=self.base_url, config_path=self.config_path
        )
        self.decider = maybe_wrap_decider(make_decider(self.decider_spec, self.ff_config))
        close_fn = getattr(old_decider, "aclose", None)
        if callable(close_fn):
            async with self._command_scope():
                try:
                    await close_fn()
                except Exception:
                    pass
        self.emit(
            "session.config",
            {
                "provider": self.provider_spec,
                "decider": self.decider_spec,
                "reasoning_effort": self.reasoning_effort,
                "max_turns": self.max_turns,
                "max_seconds": self.max_seconds,
            },
        )
        return {
            "provider": self.provider_spec,
            "decider": self.decider_spec,
            "reasoning_effort": self.reasoning_effort,
            "max_turns": self.max_turns,
            "max_seconds": self.max_seconds,
        }

    # -- kill switch -----------------------------------------------------------------------------
    @property
    def stopping(self) -> bool:
        return self.kill_switch.stopped and (not self._dispatch_idle.is_set() or self._task_running)

    async def wait_stopped(self) -> None:
        """Wait for the planner and any direct commands to release the backend."""
        task = self._active_task
        if task is not None and not task.done():
            await asyncio.gather(asyncio.shield(task), return_exceptions=True)
        await self._dispatch_idle.wait()

    async def stop(self, reason: str = "stopped") -> dict[str, Any]:
        self.kill_switch.trigger(reason)
        task = self._active_task
        # A task cancelled before its first poll cannot report task.end.
        # In that case _runner sees the latched switch on entry.
        if self._runner_started and task is not None and not task.done() and not task.cancelling():
            task.cancel()
        self.emit("safety.stop", {"reason": reason})
        return {"stopped": True, "stopping": self.stopping, "reason": reason}

    async def resume(self) -> dict[str, Any]:
        if self.stopping:
            raise RuntimeError("stop in progress; wait for stopping=false before resuming")
        self.kill_switch.reset()
        self.emit("safety.resume", {})
        return {"stopped": False}

    async def _safe_decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: list[Any] = (),
        state: dict[str, Any] | None = None,
        timeout_s: float = 10.0,
    ) -> list[Any]:
        try:
            return await asyncio.wait_for(
                self.decider.decide(questions, text=text, images=images, state=state),
                timeout=timeout_s,
            )
        except Exception as exc:
            self.emit("decider.fallback", {"backend": self.decider.name, "error": redact(str(exc))[:180]})
            return await self._fallback_decider.decide(questions, text=text, images=images, state=state)

    # -- command execution & safety gate ---------------------------------------------------------
    @staticmethod
    async def backend_call(fn: Any, *args: Any, **kwargs: Any) -> Any:
        # Cancelling an asyncio waiter does not stop the worker thread. Keep the
        # switch latched until the old call has actually left the backend.
        job = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
        try:
            return await asyncio.shield(job)
        except asyncio.CancelledError:
            await asyncio.gather(job, return_exceptions=True)
            raise

    async def _execute_backend(
        self, cmd: RobotCommand, xyz: tuple[float, float, float] | None, yaw: float | None,
    ) -> ExecOutcome:
        def execute() -> ExecOutcome:
            if self.kill_switch.stopped:
                return ExecOutcome(False, self.kill_switch.reason or "stopped", interrupted=True)
            return self.backend.execute(cmd, xyz, yaw)

        return await self.backend_call(execute)

    @asynccontextmanager
    async def _command_scope(self, *, planner: bool = False) -> AsyncIterator[None]:
        """Serialize whole requests, including pose resolution, checks, execution and feedback."""
        task = asyncio.current_task()
        # Skills and refine await their own subcommands in the same task.
        # A different task must never inherit this permission.
        owner = self._dispatch_owner.get()
        if owner is not None:
            if task is not owner:
                # Waiting for our parent to unlock while it awaits us would deadlock.
                raise RuntimeError("await nested commands directly in the owning task")
            yield
            return
        if not planner and self._task_running:
            raise RuntimeError("planner owns this session; stop the task before manual control")
        # Count waiters before acquiring the lock. Resume must not release a
        # pre-stop waiter into a new episode, even if the owner just finished.
        self._dispatch_count += 1
        self._dispatch_idle.clear()
        try:
            async with self._dispatch_lock:
                token = self._dispatch_owner.set(task)
                try:
                    yield
                finally:
                    self._dispatch_owner.reset(token)
        finally:
            self._dispatch_count -= 1
            if not self._dispatch_count:
                self._dispatch_idle.set()

    async def dispatch_command(self, cmd: RobotCommand) -> dict[str, Any]:
        async with self._command_scope():
            return await self._dispatch_command(cmd)

    async def _planner_command(self, cmd: RobotCommand) -> dict[str, Any]:
        async with self._command_scope(planner=True):
            return await self.dispatch_command(cmd)

    async def _dispatch_command(self, cmd: RobotCommand) -> dict[str, Any]:
        if self.kill_switch.stopped:
            return {
                "status": "stopped",
                "summary": f"KillSwitch active: {self.kill_switch.reason}",
                "interrupted": True,
                "abort_turn": True,
            }

        if cmd.verb == "say":
            text = cmd.args["text"]
            self.emit("agent.say", {"text": text})
            return {"status": "ok", "summary": text}
        if cmd.verb == "note":
            text = cmd.args["text"]
            self._notes.append(text)
            self._notes = self._notes[-20:]
            self.emit("agent.note", {"text": text})
            return {"status": "ok", "summary": text}
        if cmd.verb == "ask":
            text = cmd.args["text"]
            self.emit("agent.ask", {"text": text})
            return {"status": "asked", "summary": text}

        if cmd.verb == "scan":
            snap = self.backend.state_snapshot()
            inst = str((snap.get("task") or {}).get("instruction") or "").strip() or self._active_request
            queries = list(cmd.args.get("queries") or ()) or extract_target_queries(inst)
            probe = bool(cmd.args.get("subparts", True))
            if probe and cmd.args.get("queries"):
                sub_set = set(GRASP_SUBPART_QUERIES)
                if any(tok in sub_set for q in queries for tok in re.findall(r"[a-z]+", q.lower())):
                    probe = False
            step_before = int(snap.get("step") or 0)
            self.emit("exec.start", {"command": cmd.describe(), "verb": "scan", "queries": queries})
            t_exec = time.perf_counter()
            res = await self.backend_call(self.backend.scan_scene, queries, probe_subparts=probe)
            exec_ms = round((time.perf_counter() - t_exec) * 1000.0, 2)
            self.emit(
                "exec.done",
                {
                    "command": cmd.describe(),
                    "verb": "scan",
                    "exec_ms": exec_ms,
                    "step_before": step_before,
                    "step_after": step_before,
                    "steps_delta": 0,
                    "safety_ms": 0.0,
                    "ok": bool(res.get("ok")),
                    "summary": str(res.get("summary") or ""),
                    "data": {k: res.get(k) for k in ("queries", "query_hits", "measured_ids", "refine_ids")},
                },
            )
            detail_lines = "\n".join(res.get("lines") or ())
            full_summary = str(res.get("summary") or "") + (f"\n{detail_lines}" if detail_lines else "")
            return {"status": "ok" if res.get("ok") else "failed", "summary": full_summary, "data": res}

        if DEFAULT_SKILL_REGISTRY.get(cmd.verb) is not None:
            if not self.enable_skills:
                return {"status": "error", "summary": f"skill {cmd.verb!r} is disabled (use raw goto/grip)", "abort_turn": True}
            return await execute_skill(self, cmd)

        if cmd.verb == "refine":
            target = str(cmd.args.get("target") or "").strip()
            thing, meta = self.backend.get_thing_meta(target)
            if thing is None:
                meas_cmd = RobotCommand("measure", {"target": target}, f'measure "{target}"')
                return await self.dispatch_command(meas_cmd)
            tid = int(thing["id"])
            hover = meta.get("hover") or thing.get("hover")
            views = thing.get("views") or []
            err_mm = thing.get("err_mm")
            if not needs_refine({"hover": hover, "flags": meta.get("flags") or thing.get("flags")}, views, err_mm) and thing.get("center") is not None:
                err_txt = f" ±{float(err_mm):.0f}mm" if err_mm is not None else ""
                raw_flags = set(meta.get("flags") or thing.get("flags") or ())
                self.emit("perception.refine", {"thing_id": f"T{tid}", "hovered": False, "noop": True, "ok": True})
                if "rough" in raw_flags and not hover:
                    return {
                        "status": "ok",
                        "summary": f"@T{tid} has no auto-refine hover hint ({len(views)} view(s){err_txt}); do not call refine again — run `look all masks=@T{tid} tile=true` if outlines look mismatched",
                    }
                return {"status": "ok", "summary": f"@T{tid} already accurate ({len(views)} view(s){err_txt}); do not call refine again"}
            hovered = False
            if hover and needs_refine({"hover": hover, "flags": meta.get("flags") or thing.get("flags")}, views, err_mm):
                arm = str(hover["arm"])
                arm_st = ((self.backend.state_snapshot().get("arms") or {}).get(arm) or {})
                if arm_st.get("holding") is True:
                    return {
                        "status": "failed",
                        "summary": f"Cannot refine @T{tid}: {arm} arm is holding an object",
                        "abort_turn": True,
                    }
                hx, hy, hz = (float(v) for v in hover["xyz"])
                hp = float(hover.get("pitch", 60.0))
                hyaw = float(hover.get("yaw", 0.0))
                h_cmd = RobotCommand(
                    "goto",
                    {"arm": arm, "xyz": (hx, hy, hz), "pitch": hp, "yaw": hyaw},
                    f"goto {arm} {hx:.3f} {hy:.3f} {hz:.3f} pitch={hp:.0f} yaw={hyaw:.0f}",
                )
                h_res = await self.dispatch_command(h_cmd)
                if h_res.get("interrupted") or h_res.get("episode_over"):
                    return h_res
                if h_res.get("status") in ("deny", "rejected", "error") or (
                    h_res.get("status") == "failed" and "NOT executed" in str(h_res.get("summary") or "")
                ):
                    return {
                        "status": "failed",
                        "summary": f"Refine hover failed for @T{tid}: {h_res.get('summary')}",
                        "abort_turn": True,
                    }
                hovered = True
            meas_cmd = RobotCommand("measure", {"target": f"@T{tid}"}, f"measure @T{tid}")
            m_res = await self.dispatch_command(meas_cmd)
            self.emit("perception.refine", {"thing_id": f"T{tid}", "hovered": hovered, "ok": m_res.get("status") == "ok"})
            return {
                "status": m_res.get("status") or "ok",
                "summary": f"Refined @T{tid}{' (hovered)' if hovered else ''}: {m_res.get('summary')}",
                "abort_turn": m_res.get("status") != "ok",
            }
        if cmd.verb == "done":
            text = cmd.args.get("text") or ""
            latest_head = self.backend.latest_frame(self.profile.primary_cam)
            done_images = [f for f in (self._start_head_frame, latest_head) if f is not None] or self._planner_images()
            hist = "\n".join(f"- {h}" for h in self._recent_exec[-10:]) or "(none)"
            done_ctx = (
                f"Requested task: {self._active_request or text}\n"
                f"Images attached: before-task head view (first) and current head view (second).\n"
                f"Verified executed actions and simulator results:\n{hist}\n"
                f"Planner claim: {text}"
            )
            snap = self.backend.state_snapshot()
            done_state = {"declared_done": True, "mode": self.mode, "step": snap.get("step"), "arms": snap.get("arms"), "things": snap.get("things")}
            speculative = self._turn_mutating_count >= 2
            unseen_percep = self._turn_percep_count > 0
            no_motion_yet = self._total_mutating_count == 0
            if self.done_verifier is not None:
                if self.mode != "dry-run" and (no_motion_yet or unseen_percep):
                    return {
                        "status": "recheck",
                        "summary": f"{text} (skipped verifier: percep={unseen_percep} no_motion={no_motion_yet})",
                        "verified": False,
                    }
                should_verify = (self.mode != "dry-run") and (speculative or self.done_verify_nonspec)
                if not should_verify:
                    return {"status": "done", "summary": f"{text} (non-speculative trusted)", "verified": True}
                t_dv = time.perf_counter()
                err_msg = ""
                prob: float | None = None
                backend_name = str(getattr(self.done_verifier, "name", "done_verifier"))
                try:
                    ans = await self.done_verifier.decide(
                        [step_done()],
                        text=f"Requested task: {self._active_request or text}",
                        images=done_images,
                        state={"task": self._active_request or text, "declared_done": True},
                    )
                    if ans:
                        prob = ans[0].probability
                        backend_name = str(ans[0].backend or backend_name)
                except Exception as exc:
                    err_msg = redact(str(exc))[:180]
                    backend_name = f"{backend_name}:err"
                latency_ms = round((time.perf_counter() - t_dv) * 1000.0, 2)
                thresh = self.done_verifier_thresh
                self.emit(
                    "decider.step_done",
                    {
                        "text": text,
                        "probability": prob,
                        "threshold": thresh,
                        "backend": backend_name,
                        "latency_ms": latency_ms,
                        "speculative": speculative,
                        **({"error": err_msg} if err_msg else {}),
                    },
                )
                verified = prob is not None and prob >= thresh
                return {
                    "status": "done" if verified else "recheck",
                    "summary": f"{text} (verify={prob} thresh={thresh} via {backend_name})",
                    "verified": verified,
                }
            if self.fast_decider_mode == "off":
                proprio_reason = ""
                if self.spec_done_recheck and self.done_proprio_check and self.mode != "dry-run":
                    arms_d = snap.get("arms") or {}
                    task_d = snap.get("task") or {}
                    inst_d = str(task_d.get("instruction") or self._active_request or "")
                    det_d = str(task_d.get("detailed_instruction") or "")
                    full_txt = f"{inst_d}\n{det_d}".strip()
                    held_arms = [a for a, st in arms_d.items() if (st or {}).get("holding") is True]
                    if held_arms and _RELEASE_TASK_RE.search(inst_d) and not _KEEP_HOLD_RE.search(inst_d):
                        proprio_reason = f"Still holding an object in {', '.join(held_arms)} arm; place or release it before calling done."
                    elif (
                        self._start_arm_poses
                        and _RETURN_HOME_RE.search(full_txt)
                        and not _RETURN_NOT_REQ_RE.search(full_txt)
                    ):
                        far = []
                        for a, s_xyz in self._start_arm_poses.items():
                            c_at = (arms_d.get(a) or {}).get("at")
                            if c_at is not None:
                                dist_h = math.sqrt(sum((float(c_at[i]) - s_xyz[i]) ** 2 for i in range(3)))
                                if dist_h > 0.08:
                                    far.append(f"{a} ({dist_h*100:.0f}cm away)")
                        if far:
                            home_cmd = "home" if self.profile.is_single_arm else "home both"
                            proprio_reason = f"Task requires returning arms to starting poses ({', '.join(far)}); run `{home_cmd}` first."
                env_running_nudge = (
                    self.spec_done_recheck
                    and self.mode != "dry-run"
                    and (not self.model_terminated)
                    and bool(snap.get("connected", True))
                )
                need_recheck = self.spec_done_recheck and (
                    speculative or unseen_percep or no_motion_yet or bool(proprio_reason) or env_running_nudge
                )
                verified = self.mode == "dry-run" or not need_recheck
                out_done: dict[str, Any] = {
                    "status": "done" if verified else "recheck",
                    "summary": proprio_reason or (
                        "Episode still running in auto-stop simulator; task not complete yet."
                        if env_running_nudge and not (speculative or unseen_percep or no_motion_yet)
                        else f"{text} (decider=off speculative={speculative} percep={unseen_percep} no_motion={no_motion_yet})"
                    ),
                    "verified": verified,
                }
                if proprio_reason:
                    out_done["recheck_msg"] = f"PROPRIO CHECK: {proprio_reason} Fix it before calling `done`."
                elif env_running_nudge:
                    out_done["recheck_msg"] = (
                        "ENV AUTO-STOP CHECK: The episode is still running, so the simulator has NOT marked the task complete yet "
                        "(it stops automatically the moment the task succeeds). Inspect the latest image carefully and continue "
                        "acting to complete or fix the task; only emit `done` again if truly stuck."
                    )
                return out_done
            ans = await self._safe_decide([step_done()], text=done_ctx, images=done_images, state=done_state)
            prob = ans[0].probability if ans else 1.0
            backend_name = ans[0].backend if ans else self.decider.name
            latency_ms = ans[0].latency_ms if ans else 0.0
            self.emit(
                "decider.step_done",
                {"text": text, "probability": prob, "threshold": self.spec_done_thresh if speculative else 0.0, "backend": backend_name, "latency_ms": latency_ms, "speculative": speculative},
            )
            # Trust non-speculative `done` (Planner already saw the fresh post-action frame) so
            # conservative Valen scores (<0.10) do not cause wasted re-check loops.
            thresh = self.spec_done_thresh if speculative else 0.0
            if speculative and self.spec_done_recheck:
                verified = self.mode == "dry-run"
            else:
                verified = self.mode == "dry-run" or (not speculative) or prob is None or prob >= thresh
            return {
                "status": "done" if verified else "unverified",
                "summary": f"{text} (verify={prob} speculative={speculative} via {backend_name})",
                "verified": verified,
            }

        if cmd.verb == "look":
            cams_req = str(cmd.args.get("cams") or self.profile.primary_cam)
            all_wrists = self.profile.all_wrist_cams()
            if cams_req in all_wrists:
                self._want_wrist_cams.add(cams_req)
            elif cams_req == "all":
                self._want_wrist_cams.update(all_wrists)
        elif cmd.verb in ("scan", "find", "measure", "refine", "to_world", "to_pixel"):
            self._turn_percep_count += 1
            if cmd.verb in ("to_world", "to_pixel"):
                self._turn_probe_count += 1
                if self._turn_probe_count > 4:
                    return {
                        "status": "ok",
                        "summary": "Capped >4 pixel probes in one turn — act on your already-measured coordinates.",
                        "abort_turn": False,
                    }
        elif cmd.args.get("dry_run") is True:
            self._turn_percep_count += 1
            self._turn_probe_count += 1
            if self._turn_probe_count > 4:
                return {
                    "status": "ok",
                    "summary": "Capped >4 dry_run/pixel probes in one turn — execute a concrete motion.",
                    "abort_turn": False,
                }
        elif cmd.mutating:
            self._turn_mutating_count += 1
            self._total_mutating_count += 1
            if cmd.verb in ("goto", "grip", "arc", "push_arc", "rim_pick") and cmd.args.get("arm") in self.profile.arms:
                self._last_active_arm = str(cmd.args["arm"])

        resolved_xyz = None
        auto_yaw = None
        exec_cmd = cmd
        if cmd.verb == "goto":
            resolved_xyz, auto_yaw, err = self.backend.resolve_goto_xyz(cmd)
            if err is not None:
                self.emit("safety.verdict", {"command": cmd.describe(), "kind": "deny", "reason": err, "rule": "resolve"})
                return {"status": "error", "summary": err, "abort_turn": True}
        elif cmd.verb == "drive":
            d_args = dict(cmd.args)
            for key in ("to", "about"):
                val = d_args.get(key)
                if isinstance(val, str) and val.startswith("@"):
                    pt, err = self.backend.resolve_point_ref(val)
                    if err is not None or pt is None:
                        self.emit("safety.verdict", {"command": cmd.describe(), "kind": "deny", "reason": str(err), "rule": "resolve"})
                        return {"status": "error", "summary": str(err), "abort_turn": True}
                    d_args[key] = (pt[0], pt[1])
            exec_cmd = RobotCommand("drive", d_args, cmd.raw)
        elif cmd.verb in ("arc", "push_arc"):
            if "center" in cmd.args:
                resolved_xyz = tuple(float(v) for v in cmd.args["center"])
            elif "ref" in cmd.args:
                resolved_xyz, err = self.backend.resolve_point_ref(str(cmd.args["ref"]))
                if err is not None or resolved_xyz is None:
                    self.emit("safety.verdict", {"command": cmd.describe(), "kind": "deny", "reason": str(err), "rule": "resolve"})
                    return {"status": "error", "summary": str(err), "abort_turn": True}
        elif cmd.verb == "rim_pick":
            if "xyz" in cmd.args:
                resolved_xyz = tuple(float(v) for v in cmd.args["xyz"])
            elif "ref" in cmd.args:
                resolved_xyz, err = self.backend.resolve_point_ref(str(cmd.args["ref"]))
                if err is not None or resolved_xyz is None:
                    self.emit("safety.verdict", {"command": cmd.describe(), "kind": "deny", "reason": str(err), "rule": "resolve"})
                    return {"status": "error", "summary": str(err), "abort_turn": True}

        gate_xyz = resolved_xyz
        if cmd.verb == "rim_pick" and cmd.mutating:
            try:
                gate_xyz = await self.backend_call(self.backend.preview_rim_pick, cmd, resolved_xyz)
            except Exception as exc:
                reason = redact(str(exc))[:240]
                self.emit("safety.verdict", {"command": cmd.describe(), "kind": "deny", "reason": reason, "rule": "rim_preview"})
                return {"status": "deny", "summary": reason, "abort_turn": True}

        robot_state = self.backend.state_snapshot()
        target_label = self.backend.resolve_ref_label(cmd) if cmd.verb == "goto" else None
        use_pre_decider = cmd.mutating and self.score_risk and self.fast_decider_mode != "off" and self._should_score_risk(cmd, robot_state, resolved_xyz, target_label)
        gate_images = self._decider_images(cmd.args.get("arm")) if use_pre_decider else []
        t_gate = time.perf_counter()
        verdict = await self.gate.check(
            exec_cmd,
            state=robot_state,
            resolved_xyz=gate_xyz,
            decider=self.decider if use_pre_decider else None,
            images=gate_images,
            mode=self.mode,
            target_label=target_label,
        )
        safety_ms = round((time.perf_counter() - t_gate) * 1000.0, 2)

        if cmd.mutating and self.mode == "dry-run":
            note = verdict.reason
            if cmd.verb == "goto" and resolved_xyz is not None and verdict.kind != "deny":
                ok_prev, prev_msg = await self.backend_call(self.backend.preview_goto, cmd, resolved_xyz, auto_yaw)
                note = f"{verdict.kind}: {verdict.reason} | {prev_msg}"
                if not ok_prev:
                    verdict.dry_run_note = prev_msg
            self.emit("safety.verdict", {"command": cmd.describe(), **verdict.to_dict(), "mode": "dry-run"})
            status = "deny" if verdict.kind == "deny" else "dry-run"
            return {
                "status": status,
                "summary": f"[DRY-RUN would {verdict.kind}] {note}",
                "abort_turn": verdict.kind == "deny",
            }

        self.emit("safety.verdict", {"command": cmd.describe(), **verdict.to_dict(), "mode": self.mode, "safety_ms": safety_ms, "target_label": target_label})
        if verdict.kind == "deny":
            return {"status": "deny", "summary": f"DENIED ({verdict.rule}): {verdict.reason}", "abort_turn": True}

        # Guard against repeating `grip close` at the exact same pose after a failed/NOT-closed grasp.
        is_close_req = cmd.verb == "grip" and (
            cmd.args.get("opening") in ("close", "light")
            or (isinstance(cmd.args.get("opening"), (int, float)) and float(cmd.args["opening"]) <= 0.25)
        )
        if is_close_req and self.same_pose_close_guard and self.mode != "dry-run":
            arm_c = str(cmd.args.get("arm") or "")
            prev_fc = self._last_failed_close.get(arm_c)
            ast_c = (robot_state.get("arms") or {}).get(arm_c) or {}
            if prev_fc is not None and ast_c.get("at") is not None:
                p_xyz, p_yaw = prev_fc
                c_at = ast_c["at"]
                c_yaw = float((ast_c.get("angles") or [0.0, 0.0, 0.0])[1])
                dp = math.sqrt(sum((float(c_at[i]) - p_xyz[i]) ** 2 for i in range(3)))
                dyaw = abs(((c_yaw - p_yaw + 180.0) % 360.0) - 180.0)
                if dp < 0.015 and dyaw < 10.0:
                    msg = f"Already failed grip close on {arm_c} at this pose (moved {dp*100:.1f}cm, dyaw {dyaw:.0f}°); lift and adjust xyz/yaw/pitch before closing again."
                    self.emit("safety.verdict", {"command": cmd.describe(), "kind": "deny", "reason": msg, "rule": "same_pose_close", "mode": self.mode})
                    return {"status": "deny", "summary": f"DENIED (same_pose_close): {msg}", "abort_turn": True}

        # Guard against repeating stuck `home <arm>` calls from the exact same pose.
        if cmd.verb == "home" and self.mode != "dry-run":
            h_req = str(cmd.args.get("arm") or "both")
            h_arms = self.profile.arms if h_req == "both" else (h_req,)
            for ha in h_arms:
                prev_hf = self._home_fail_streak.get(ha)
                ast_h = (robot_state.get("arms") or {}).get(ha) or {}
                if prev_hf is not None and prev_hf[0] >= 2 and ast_h.get("at") is not None:
                    h_at = ast_h["at"]
                    dp_h = math.sqrt(sum((float(h_at[i]) - prev_hf[1][i]) ** 2 for i in range(3)))
                    if dp_h < 0.025:
                        msg = f"home {ha} already failed {prev_hf[0]}x from this pose (arm stuck/cannot lift straight); move {ha} sideways/forward 8-12 cm or change pitch=60 first."
                        self.emit("safety.verdict", {"command": cmd.describe(), "kind": "deny", "reason": msg, "rule": "stuck_home", "mode": self.mode})
                        return {"status": "deny", "summary": f"DENIED (stuck_home): {msg}", "abort_turn": True}

        # Pre-condition unreachable `pitch=90` moves using ARX X5 reach limits (RoboDojo only; skip on dry_run).
        pre_pitch_note = ""
        if (
            self.pre_pitch_guard
            and self.profile.name == "robodojo"
            and cmd.verb == "goto"
            and not cmd.args.get("dry_run")
            and resolved_xyz is not None
            and self.mode != "dry-run"
        ):
            arm_g = str(cmd.args.get("arm") or "")
            ast_g = (robot_state.get("arms") or {}).get(arm_g) or {}
            req_p = cmd.args.get("pitch")
            if req_p is None:
                req_p = float((ast_g.get("angles") or [60.0, 0.0, 0.0])[0])
            rx, ry, rz = (float(v) for v in resolved_xyz)
            if ast_g.get("holding") is not True and not cmd.args.get("contact") and "roll" not in cmd.args:
                if float(req_p) >= 85.0 and (rz >= 0.965 or (rz >= 0.90 and ry > -0.04) or ry > 0.02):
                    new_p = 45.0 if (ry > 0.16 and rz <= 1.02) else 60.0
                    exec_cmd = RobotCommand("goto", {**cmd.args, "pitch": new_p}, cmd.raw)
                    pre_pitch_note = f" [pre-pitch 90->{int(new_p)}]"
            elif ast_g.get("holding") is True and float(req_p) >= 85.0 and not cmd.args.get("contact") and "roll" not in cmd.args:
                cur_at = ast_g.get("at")
                is_horiz = cur_at is not None and math.hypot(rx - float(cur_at[0]), ry - float(cur_at[1])) > 0.04
                if is_horiz and rz > 1.02:
                    new_z = 0.995
                    resolved_xyz = (rx, ry, new_z)
                    new_args = {k: v for k, v in cmd.args.items() if k not in ("ref", "by", "top", "offset")}
                    new_args["xyz"] = resolved_xyz
                    exec_cmd = RobotCommand("goto", new_args, cmd.raw)
                    pre_pitch_note = f" [pre-z {rz:.3f}->{new_z:.3f}]"
                elif is_horiz and ((rz >= 0.90 and ry > -0.035) or ry > 0.03):
                    exec_cmd = RobotCommand("goto", {**cmd.args, "pitch": 60.0}, cmd.raw)
                    pre_pitch_note = " [pre-pitch 90->60]"

        # The original request must pass even if a reach correction would
        # bring it inside the fence. Check the corrected pose as well.
        if pre_pitch_note:
            actual = await self.gate.check(
                exec_cmd, state=self.backend.state_snapshot(), resolved_xyz=resolved_xyz, mode=self.mode,
            )
            self.emit("safety.verdict", {
                "command": cmd.describe(), "resolved_xyz": resolved_xyz,
                "correction": pre_pitch_note.strip(), **actual.to_dict(), "mode": self.mode,
            })
            if actual.kind == "deny":
                return {"status": "deny", "summary": f"DENIED ({actual.rule}): {actual.reason}", "abort_turn": True}

        step_before = int(self.backend.state_snapshot().get("step") or 0)
        self.emit("exec.start", {"command": cmd.describe(), "verb": cmd.verb, "resolved_xyz": resolved_xyz})
        t_exec = time.perf_counter()
        outcome = await self._execute_backend(exec_cmd, resolved_xyz, auto_yaw)
        if pre_pitch_note and outcome.summary:
            outcome.summary = f"{outcome.summary}{pre_pitch_note}"
        if (
            self.auto_ik_fallback
            and cmd.verb == "goto"
            and not cmd.args.get("dry_run")
            and resolved_xyz is not None
            and outcome.not_executed
            and not outcome.interrupted
            and not outcome.episode_over
        ):
            outcome = await self._run_ik_fallback(exec_cmd, resolved_xyz, auto_yaw, target_label, outcome)
        exec_ms = round((time.perf_counter() - t_exec) * 1000.0, 2)
        step_after = int(self.backend.state_snapshot().get("step") or 0)
        steps_delta = max(0, step_after - step_before)
        self.emit(
            "exec.done",
            {
                "command": cmd.describe(),
                "verb": cmd.verb,
                "exec_ms": exec_ms,
                "step_before": step_before,
                "step_after": step_after,
                "steps_delta": steps_delta,
                "safety_ms": safety_ms,
                **outcome.to_dict(),
            },
        )
        if cmd.verb == "to_world" and outcome.ok and outcome.summary:
            self._last_measured_spot = outcome.summary.splitlines()[0][:72]
        self._recent_exec.append(f"{cmd.describe()} -> {'OK' if outcome.ok else 'FAIL'}: {outcome.summary[:160]}")
        self._recent_exec = self._recent_exec[-12:]

        replan_prob = 0.0
        grasp_prob: float | None = None
        post_decider_ms = 0.0
        is_close = cmd.verb == "grip" and (
            cmd.args.get("opening") in ("close", "light")
            or (isinstance(cmd.args.get("opening"), (int, float)) and float(cmd.args["opening"]) <= 0.25)
        )
        if cmd.mutating and not outcome.interrupted and not outcome.episode_over and self.fast_decider_mode != "off":
            smart = self.fast_decider_mode == "smart"
            anomaly = (
                (not outcome.ok)
                or outcome.blocked
                or outcome.dropped
                or outcome.not_executed
                or float(outcome.lag_mm or 0.0) >= 15.0
                or ("short of target" in (outcome.summary or ""))
            )
            qs: list[Question] = []
            if is_close:
                if outcome.holding is not False or not smart:
                    qs.append(grasp_secure())
                    if anomaly or not smart:
                        qs.append(needs_replan())
            else:
                if anomaly or not smart:
                    qs.append(needs_replan())

            if qs:
                if is_close:
                    wcam_c = self.profile.wrist_cam_for(str(cmd.args.get("arm") or ""))
                    wrist = self.backend.get_frame_resized(wcam_c, self.wrist_edge, quality=68) if wcam_c else None
                    head = self.backend.get_frame_resized(self.profile.primary_cam, self.wrist_edge, quality=68)
                    post_images = [f for f in (wrist, head) if f is not None] or self._decider_images(cmd.args.get("arm"))
                else:
                    post_images = self._decider_images(cmd.args.get("arm"))
                t_post = time.perf_counter()
                r_ans = await self._safe_decide(
                    qs,
                    text=f"Task: {self._active_request}\nExecuted: {cmd.describe()}\nOutcome: {outcome.summary}",
                    images=post_images,
                    state=outcome.to_dict(),
                )
                post_decider_ms = round((time.perf_counter() - t_post) * 1000.0, 2)
                by_name = {a.name: a for a in r_ans}
                ra = by_name.get("needs_replan")
                if ra and ra.probability is not None:
                    replan_prob = float(ra.probability)
                    self.emit("decider.post", {"command": cmd.describe(), "needs_replan": replan_prob, "backend": ra.backend, "latency_ms": ra.latency_ms, "post_ms": post_decider_ms})
                    if replan_prob >= 0.80:
                        self.emit("decider.needs_replan", {"command": cmd.describe(), "probability": replan_prob, "backend": ra.backend, "latency_ms": ra.latency_ms})
                ga = by_name.get("grasp_secure")
                if ga and ga.probability is not None:
                    grasp_prob = float(ga.probability)
                    self.emit("decider.grasp_secure", {"command": cmd.describe(), "probability": grasp_prob, "holding": outcome.holding, "backend": ga.backend, "latency_ms": ga.latency_ms})

        # Immediate empty-grasp abort prevents executing speculative lift/place commands on thin air.
        # Exception: on press/push/tap/sweep tasks, closing high in open air (far from objects & not after descent) makes a fist.
        arm_post = cmd.args.get("arm")
        snap_post = self.backend.state_snapshot()
        open_air_fist = False
        if is_close and outcome.holding is False and not outcome.blocked and not outcome.not_executed and arm_post in self.profile.arms:
            inst_p = str(((snap_post.get("task") or {}).get("instruction")) or self._active_request or "")
            st_p = (snap_post.get("arms") or {}).get(str(arm_post)) or {}
            at_p = st_p.get("at")
            if at_p is not None and _FIST_TASK_RE.search(inst_p) and not self._last_goto_descent.get(str(arm_post), False):
                if float(at_p[2]) - self.gate.policy.table_z > 0.12:
                    near_obj = any(
                        th.get("center")
                        and "stale" not in (th.get("flags") or ())
                        and math.sqrt(sum((float(th["center"][i]) - float(at_p[i])) ** 2 for i in range(3))) <= 0.10
                        for th in (snap_post.get("things") or ())
                    )
                    if not near_obj:
                        open_air_fist = True
        low_sum = (outcome.summary or "").lower()
        inst_thin = str(((snap_post.get("task") or {}).get("instruction")) or self._active_request or "")
        thin_bar_ok = (
            is_close
            and outcome.holding is False
            and not outcome.blocked
            and not outcome.not_executed
            and "unless it is something thin" in low_sum
            and bool(re.search(r"\b(drawer|cabinet|door|rack|dishwasher|fridge|oven|faucet|stove|knob|lever|handle|lid|mixer|slide|pull|open|close)\b", inst_thin, re.I))
        )
        grip_not_closed = ("did not close" in low_sum) or ("not closed" in low_sum) or ("closed fully (empty" in low_sum)
        grasp_missed = is_close and not open_air_fist and not thin_bar_ok and (
            outcome.holding is False
            or outcome.not_executed
            or outcome.blocked
            or (outcome.holding is None and (grip_not_closed or (grasp_prob is not None and grasp_prob < 0.3)))
        )

        # Update per-arm failure/descent/held-overhang tracking
        if cmd.verb == "goto" and not cmd.args.get("dry_run") and arm_post in self.profile.arms and resolved_xyz is not None:
            pre_at = ((robot_state.get("arms") or {}).get(str(arm_post)) or {}).get("at")
            self._last_goto_descent[str(arm_post)] = bool(pre_at is not None and float(resolved_xyz[2]) - float(pre_at[2]) < -0.02)
            st_post = (snap_post.get("arms") or {}).get(str(arm_post)) or {}
            if outcome.dropped or st_post.get("holding") is not True:
                self.clear_held(str(arm_post))
            if st_post.get("at") is not None:
                ca = st_post["at"]
                cy = float((st_post.get("angles") or [0.0, 0.0, 0.0])[1])
                if str(arm_post) in self._last_failed_close:
                    p_xyz, p_yaw = self._last_failed_close[str(arm_post)]
                    dp = math.sqrt(sum((float(ca[i]) - p_xyz[i]) ** 2 for i in range(3)))
                    dyaw = abs(((cy - p_yaw + 180.0) % 360.0) - 180.0)
                    if dp >= 0.015 or dyaw >= 10.0:
                        self._last_failed_close.pop(str(arm_post), None)
                if str(arm_post) in self._home_fail_streak:
                    _, h_xyz = self._home_fail_streak[str(arm_post)]
                    if math.sqrt(sum((float(ca[i]) - h_xyz[i]) ** 2 for i in range(3))) >= 0.03:
                        self._home_fail_streak.pop(str(arm_post), None)
        elif cmd.verb == "grip" and arm_post in self.profile.arms:
            self._last_goto_descent[str(arm_post)] = False
            if is_close:
                st_post = (snap_post.get("arms") or {}).get(str(arm_post)) or {}
                if grasp_missed and st_post.get("at") is not None:
                    ca = st_post["at"]
                    cy = float((st_post.get("angles") or [0.0, 0.0, 0.0])[1])
                    self._last_failed_close[str(arm_post)] = ((float(ca[0]), float(ca[1]), float(ca[2])), cy)
                elif outcome.holding is True:
                    self._last_failed_close.pop(str(arm_post), None)
                    ca = st_post.get("at")
                    if ca is not None:
                        ax, ay, az = float(ca[0]), float(ca[1]), float(ca[2])
                        best_t: dict[str, Any] | None = None
                        best_d = 0.09
                        for th in (robot_state.get("things") or snap_post.get("things") or ()):
                            if "stale" in (th.get("flags") or ()):
                                continue
                            tc = th.get("center")
                            if tc is None:
                                continue
                            tsz = th.get("size")
                            if "container" in (th.get("flags") or ()) and tsz and len(tsz) >= 2 and max(float(tsz[0]), float(tsz[1])) > 0.15:
                                continue
                            d_xy = math.hypot(float(tc[0]) - ax, float(tc[1]) - ay)
                            top_t = float(th["top"]) if th.get("top") is not None else float(tc[2])
                            if d_xy <= best_d and az <= top_t + 0.04:
                                best_d = d_xy
                                best_t = th
                        if best_t is not None:
                            on_z = float(best_t["on_z"]) if best_t.get("on_z") is not None else float(self.gate.policy.table_z)
                            top_z = float(best_t["top"]) if best_t.get("top") is not None else float(best_t["center"][2])
                            self._held_hang_m[str(arm_post)] = max(0.012, min(0.18, az - on_z))
                            self._held_above_m[str(arm_post)] = max(0.025, min(0.16, top_z - az))
                    angs = st_post.get("angles")
                    if angs is not None:
                        self._held_pitch_deg[str(arm_post)] = float(angs[0])
            else:
                self.clear_held(str(arm_post))
        elif cmd.verb == "rim_pick" and arm_post in self.profile.arms:
            if outcome.holding is True:
                self._last_failed_close.pop(str(arm_post), None)
                od = outcome.data or {}
                self._held_hang_m[str(arm_post)] = float(od.get("hang_m") or 0.04)
                if od.get("width_m") is not None:
                    self._held_width_m[str(arm_post)] = float(od["width_m"])
                self._held_above_m[str(arm_post)] = 0.03
                st_post = (snap_post.get("arms") or {}).get(str(arm_post)) or {}
                angs = st_post.get("angles")
                if angs is not None:
                    self._held_pitch_deg[str(arm_post)] = float(angs[0])
                    if len(angs) >= 2:
                        self._held_grasp_yaw[str(arm_post)] = float(angs[1])
                c_rp = od.get("center")
                p_rp = od.get("pinch")
                if c_rp and p_rp and len(c_rp) >= 2 and len(p_rp) >= 2:
                    self._held_grasp_offset_xy[str(arm_post)] = (
                        float(p_rp[0]) - float(c_rp[0]),
                        float(p_rp[1]) - float(c_rp[1]),
                    )
        if cmd.verb in ("scan", "measure", "refine") and outcome.ok:
            self._stack_top_z.clear()
        elif cmd.verb == "home":
            h_arm = str(cmd.args.get("arm") or "both")
            h_targets = self.profile.arms if h_arm == "both" else (h_arm,)
            hm_m = _HOME_DIST_MM_RE.search(outcome.summary or "")
            home_far = hm_m is not None and float(hm_m.group(1)) > 100.0
            home_stuck = (not outcome.ok and not outcome.episode_over) and (home_far or "could not lift" in low_sum)
            for ha in h_targets:
                self._last_goto_descent[ha] = False
                self._last_failed_close.pop(ha, None)
                if home_stuck:
                    ca = ((snap_post.get("arms") or {}).get(ha) or {}).get("at")
                    if ca is not None:
                        prev_n = self._home_fail_streak.get(ha, (0, (0.0, 0.0, 0.0)))[0]
                        self._home_fail_streak[ha] = (prev_n + 1, (float(ca[0]), float(ca[1]), float(ca[2])))
                elif outcome.ok:
                    self._home_fail_streak.pop(ha, None)

        expected_contact = (
            cmd.verb == "goto"
            and bool(cmd.args.get("contact"))
            and outcome.blocked
            and not outcome.not_executed
            and not outcome.dropped
        )
        tiny_short = False
        if (
            cmd.verb == "goto"
            and not outcome.ok
            and not outcome.blocked
            and not outcome.not_executed
            and not outcome.dropped
            and "short of target" in low_sum
            and resolved_xyz is not None
            and arm_post in self.profile.arms
        ):
            at_now = ((snap_post.get("arms") or {}).get(str(arm_post)) or {}).get("at")
            if at_now is not None:
                d_short = math.sqrt(sum((float(at_now[i]) - float(resolved_xyz[i])) ** 2 for i in range(3)))
                if d_short <= 0.014:
                    tiny_short = True
        should_abort = (
            ((not outcome.ok) and not expected_contact and not tiny_short and cmd.mutating)
            or outcome.dropped
            or replan_prob >= 0.80
            or grasp_missed
        )
        if should_abort:
            ab_arm = str(cmd.args.get("arm")) if cmd.args.get("arm") in self.profile.arms else self.profile.default_arm
            wcam_ab = self.profile.wrist_cam_for(ab_arm)
            if wcam_ab:
                self._want_wrist_cams.add(wcam_ab)
            if (outcome.blocked or outcome.not_executed) and cmd.mutating:
                st_ab = (snap_post.get("arms") or {}).get(ab_arm) or {}
                at_ab = st_ab.get("at")
                if at_ab is not None and len(at_ab) >= 3:
                    self._stall_points.append((
                        float(at_ab[0]),
                        float(at_ab[1]),
                        float(at_ab[2]),
                        "BLOCKED" if outcome.blocked else "UNREACHABLE",
                    ))
                    if len(self._stall_points) > 10:
                        self._stall_points = self._stall_points[-10:]
        elif cmd.mutating and outcome.ok and not outcome.blocked:
            # Clear stale stall streak once robot makes clean forward progress
            if self._stall_points:
                self._stall_points.clear()
        if expected_contact and outcome.summary and "[contact]" not in outcome.summary:
            outcome.summary = f"{outcome.summary} [contact: stopped at surface as intended]"
        if outcome.dropped and arm_post in self.profile.arms:
            self.clear_held(str(arm_post))
        return {
            "status": "ok" if (outcome.ok or expected_contact) else ("interrupted" if outcome.interrupted else "failed"),
            "summary": outcome.summary,
            "blocked": bool(outcome.blocked),
            "dropped": bool(outcome.dropped),
            "interrupted": outcome.interrupted,
            "episode_over": outcome.episode_over,
            "abort_turn": should_abort,
            "replan_prob": replan_prob,
            "grasp_prob": grasp_prob,
            "data": outcome.data,
        }

    def build_diagnostic_hint(self, state: dict[str, Any], turn: int) -> str:
        """Return a compact, high-signal stagnation or step-budget diagnostic for the planner."""
        hints: list[str] = []
        cur_step = int(state.get("step") or 0)
        step_limit = int(state.get("step_limit") or 0)

        # 1. Zero-progress / dry-run / perceptual spin-loop detection
        if turn > 1:
            if cur_step == self._last_turn_step:
                self._zero_step_turns += 1
                self._turn_percep_streak += self._turn_percep_count
            else:
                self._zero_step_turns = 0
                self._turn_percep_streak = 0
        self._last_turn_step = cur_step
        if self._zero_step_turns >= 2:
            spot_txt = f" Last measured: {self._last_measured_spot}." if self._last_measured_spot else ""
            hints.append(
                f"STAGNATION: {self._zero_step_turns} turns with 0 sim steps ({self._turn_percep_streak} probes/dry-runs).{spot_txt} "
                "Stop probing or retrying unreachable targets; change approach or pitch and issue a concrete motion."
            )

        # 2. Repeated spatial stall detection (blocked/unreachable at the same 3D spot >= 2 times)
        if len(self._stall_points) >= 2:
            lx, ly, lz, lkind = self._stall_points[-1]
            near_cnt = sum(
                1
                for sx, sy, sz, _ in self._stall_points
                if math.sqrt((sx - lx) ** 2 + (sy - ly) ** 2 + (sz - lz) ** 2) <= 0.055
            )
            if near_cnt >= 2:
                rec = (
                    "retract clear (+z or back), change approach pitch/angle, or drive base closer"
                    if self.profile.has_mobile_base
                    else "retract clear (+z or back), change approach pitch/angle, or use a different grasp or direction of motion"
                )
                hints.append(
                    f"REPEATED {lkind} ({near_cnt}x) near ({lx:.3f},{ly:.3f},{lz:.3f}) — do NOT retry the same straight move; {rec}."
                )

        # 3. Step-budget urgency when < 25% remains (and <= 150 steps left)
        if step_limit > 0:
            left = max(0, step_limit - cur_step)
            if left <= min(150, int(0.25 * step_limit)) and cur_step > 0:
                hints.append(f"BUDGET LOW: only {left}/{step_limit} sim steps left — prioritize direct goal completion.")

        return " | ".join(hints)

    async def act(self, lines: list[str]) -> list[dict[str, Any]]:
        # A multi-line manual request is one uninterrupted sequence.
        async with self._command_scope():
            results: list[dict[str, Any]] = []
            for raw in lines:
                parsed = parse_line(raw, profile=self.profile, enable_skills=self.enable_skills)
                if parsed is None:
                    continue
                if isinstance(parsed, Rejected):
                    results.append({"line": raw, "status": "syntax_error", "summary": parsed.reason})
                    break
                res = await self.dispatch_command(parsed)
                results.append({"line": raw, **res})
                if res.get("abort_turn") or res.get("interrupted"):
                    break
            return results

    async def decide(self, questions: list[dict[str, Any]], *, text: str = "", cam: str | None = None) -> list[dict[str, Any]]:
        qs = [
            Question(
                name=str(q["name"]),
                kind=q["kind"],
                instructions=str(q.get("instructions") or ""),
                options=q.get("options"),
                levels=q.get("levels"),
            )
            for q in questions
        ]
        primary = self.profile.primary_cam
        f = self.backend.latest_frame(cam or primary) or self.backend.latest_frame(primary)
        images = [f] if f is not None else []
        answers = await self.decider.decide(qs, text=text, images=images, state=self.backend.state_snapshot())
        out = [
            {
                "name": a.name,
                "kind": a.kind,
                "probability": a.probability,
                "choice": a.choice,
                "score": a.score,
                "probabilities": a.probabilities,
                "confidence": a.confidence,
                "latency_ms": round(a.latency_ms, 2),
                "backend": a.backend,
            }
            for a in answers
        ]
        self.emit("decider.query", {"text": text, "answers": out})
        return out

    def _should_score_risk(
        self,
        cmd: RobotCommand,
        state: dict[str, Any],
        resolved_xyz: tuple[float, float, float] | None,
        target_label: str | None,
    ) -> bool:
        """Deterministic DENY/CONFIRM rules always run; this decides when to call soft Valen `action_risk`."""
        if self.fast_decider_mode != "smart":
            return True
        if cmd.verb in ("wait", "home"):
            return False
        arm = cmd.args.get("arm")
        arm_st = ((state.get("arms") or {}).get(arm) or {}) if arm else {}
        if arm_st.get("holding") is True or cmd.args.get("contact"):
            return True
        grip = cmd.args.get("grip") if cmd.verb == "goto" else cmd.args.get("opening")
        if grip in ("open",) and arm_st.get("holding") is True:
            return True
        if target_label and RISKY_OBJECT_WORDS.search(target_label):
            return True
        if resolved_xyz is not None:
            if float(resolved_xyz[2]) - self.gate.policy.table_z < 0.055:
                return True
            cur = arm_st.get("at")
            if cur is not None:
                dist = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(cur, resolved_xyz)))
                if dist > 0.18:
                    return True
        return False

    def _build_ik_fallback(
        self,
        cmd: RobotCommand,
        resolved_xyz: tuple[float, float, float],
        summary: str,
        *,
        holding: bool = False,
    ) -> tuple[RobotCommand, tuple[float, float, float], str] | None:
        """Build a single safe fallback `goto` when HexaShell refuses a pose for reachability."""
        low = (summary or "").lower()
        is_fingertip_table = ("fingertips into the table" in low) or ("clear the table" in low)
        is_ik_refusal = (
            "out of" in low
            or "reachable instead" in low
            or "gets within" in low
            or "stretched" in low
            or "no pose of the arm" in low
            or is_fingertip_table
        )
        if not is_ik_refusal:
            return None
        rx, ry, rz = (float(v) for v in resolved_xyz)
        arm = str(cmd.args["arm"])
        off = cmd.args.get("offset") or (0.0, 0.0, 0.0)
        by = cmd.args.get("by") or (0.0, 0.0, 0.0)
        tz = float(self.gate.policy.table_z)
        is_hover_or_high = (float(off[2]) >= 0.04) or (float(by[2]) >= 0.03) or (rz >= tz + 0.135)
        base_args = {k: v for k, v in cmd.args.items() if k in ("arm", "pitch", "yaw", "roll", "grip", "gentle", "path", "contact", "speed")}

        if is_fingertip_table:
            mz = _CLEAR_Z_RE.search(summary) or _REACH_Z_RE.search(summary)
            if mz:
                z_clear = float(mz.group(1))
                if 0.0005 <= (z_clear - rz) <= 0.025:
                    z_ok = round(z_clear + 0.001, 3)
                    fb_xyz = (round(rx, 4), round(ry, 4), z_ok)
                    fb_args = {**base_args, "xyz": fb_xyz}
                    fb_raw = self._format_goto_raw(arm, fb_xyz, fb_args)
                    return RobotCommand("goto", fb_args, fb_raw), fb_xyz, f"fingertip-clear z {rz:.3f}->{z_ok:.3f} (kept pitch)"

        if is_hover_or_high:
            mz = _REACH_Z_RE.search(summary)
            if mz:
                z_ok = round(float(mz.group(1)), 3)
                # For upward lifts, avoid accepting a clamped z that barely moves (<4 cm);
                # for `top=true` hovers, stay at least 2.5 cm above object_top.
                lift_dz = float(by[2]) if len(by) >= 3 else 0.0
                min_floor = tz + 0.055
                min_z_ok = min_floor if lift_dz <= 0.03 else max(min_floor, (rz - lift_dz) + 0.04)
                if cmd.args.get("top"):
                    base_top = rz - float(off[2])
                    min_z_ok = max(min_z_ok, base_top + 0.025)
                if z_ok >= min_z_ok and 0.005 <= abs(z_ok - rz) <= 0.14:
                    fb_xyz = (round(rx, 4), round(ry, 4), z_ok)
                    fb_args = {**base_args, "xyz": fb_xyz}
                    fb_raw = self._format_goto_raw(arm, fb_xyz, fb_args)
                    actual_lift = z_ok - (rz - lift_dz)
                    if lift_dz > 0.03 and actual_lift < lift_dz - 0.02:
                        z_note = f"z {rz:.3f}->{z_ok:.3f} (ONLY lifted +{actual_lift:.3f}m of +{lift_dz:.2f}m requested)"
                    else:
                        z_note = f"z {rz:.3f}->{z_ok:.3f}"
                    return RobotCommand("goto", fb_args, fb_raw), fb_xyz, z_note

        cur_pitch = cmd.args.get("pitch")
        cur_p_val = 90.0 if cur_pitch is None else float(cur_pitch)
        pitch_is_steep = cur_pitch is None or abs(cur_p_val - 90.0) <= 5.0
        # Avoid tilting wrist during an upward lift while holding (drops wide grasps).
        lifting_while_holding = holding and (float(by[2]) > 0.03)
        mp = _REACH_PITCH_RE.search(summary)
        if mp and not lifting_while_holding:
            p_alt = float(mp.group(1))
            if 0.0 <= p_alt <= 90.0 and abs(p_alt - cur_p_val) >= 5.0 and (not holding or abs(p_alt - cur_p_val) <= 35.0):
                fb_xyz = (round(rx, 4), round(ry, 4), round(rz, 4))
                fb_args = {**base_args, "xyz": fb_xyz, "pitch": p_alt}
                return RobotCommand("goto", fb_args, self._format_goto_raw(arm, fb_xyz, fb_args)), fb_xyz, f"pitch {cur_p_val:.0f}->{p_alt:.0f}"

        # When holding a vertical object (tube/key/plug) at pitch=90, try yaw rotations at pitch=90
        # BEFORE tilting to pitch=60 so vertical insertions never tilt 30 deg sideways!
        if pitch_is_steep and holding and not is_fingertip_table and hasattr(self.backend, "preview_goto"):
            base_y = cmd.args.get("yaw")
            cur_y_val = float(base_y) if isinstance(base_y, (int, float)) else 0.0
            fb_xyz = (round(rx, 4), round(ry, 4), round(rz, 4))
            for dy in (90.0, -90.0, 45.0, -45.0):
                y_cand = ((cur_y_val + dy + 180.0) % 360.0) - 180.0
                cand_args = {**base_args, "xyz": fb_xyz, "pitch": 90.0, "yaw": round(y_cand, 1)}
                cand_cmd = RobotCommand("goto", cand_args, self._format_goto_raw(arm, fb_xyz, cand_args))
                try:
                    ok_prev, _ = self.backend.preview_goto(cand_cmd, fb_xyz, None)
                except Exception:
                    ok_prev = False
                if ok_prev:
                    return cand_cmd, fb_xyz, f"yaw {cur_y_val:.0f}->{y_cand:.0f} (kept pitch=90)"

        # HexaShell prints `pitch 60 at the same point: Move ... NOT executed` when pitch 60 also fails.
        p60_already_failed = "pitch 60 at the same point: move" in low
        if pitch_is_steep and not p60_already_failed and not lifting_while_holding and not is_fingertip_table:
            fb_xyz = (round(rx, 4), round(ry, 4), round(rz, 4))
            fb_args = {**base_args, "xyz": fb_xyz, "pitch": 60.0}
            return RobotCommand("goto", fb_args, self._format_goto_raw(arm, fb_xyz, fb_args)), fb_xyz, "pitch 90->60"
        return None

    @staticmethod
    def _is_path_refusal(cmd: RobotCommand, summary: str) -> bool:
        if str(cmd.args.get("path") or "auto").lower() == "swing":
            return False
        low = (summary or "").lower()
        return (
            "leaves the arm's reach" in low
            or "go via a waypoint" in low
            or "pass path='swing'" in low
            or "wrist singularity" in low
        )

    @staticmethod
    def _format_goto_raw(arm: str, xyz: tuple[float, float, float], args: dict[str, Any]) -> str:
        raw = f"goto {arm} {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f}"
        if "pitch" in args and args["pitch"] is not None:
            raw += f" pitch={float(args['pitch']):.0f}"
        if "yaw" in args and args["yaw"] is not None:
            raw += f" yaw={args['yaw']}" if args["yaw"] == "auto" else f" yaw={float(args['yaw']):.0f}"
        if "roll" in args and args["roll"] is not None:
            raw += f" roll={float(args['roll']):.0f}"
        if args.get("gentle"):
            raw += " gentle=true"
        if "grip" in args and args["grip"] is not None:
            raw += f" grip={args['grip']}"
        if "path" in args and args["path"] is not None:
            raw += f" path={args['path']}"
        return raw

    def _build_waypoint_candidates(
        self,
        cmd: RobotCommand,
        resolved_xyz: tuple[float, float, float],
        state: dict[str, Any],
    ) -> list[tuple[RobotCommand, tuple[float, float, float], str]]:
        """Build up to 3 safe mid-span waypoint `goto` candidates preserving current wrist yaw."""
        arm = str(cmd.args["arm"])
        arms = state.get("arms") or {}
        ast = arms.get(arm)
        if not ast or not ast.get("at"):
            return []
        cx, cy, cz = (float(v) for v in ast["at"][:3])
        ang = ast.get("angles") or [60.0, 0.0, 0.0]
        cur_pitch, cur_yaw = float(ang[0]), float(ang[1])
        holding = ast.get("holding") is True
        rx, ry, rz = (float(v) for v in resolved_xyz)
        if math.hypot(rx - cx, ry - cy) < 0.14:
            return []
        other_name = ("right" if arm == "left" else "left") if self.profile.has_dual_arm else None
        other_at = (arms.get(other_name) or {}).get("at") if other_name else None
        pol = self.gate.policy
        tz = float(pol.table_z)
        wz = max(tz + 0.115, min(pol.z_max - 0.05, max(cz, rz, tz + 0.175)))
        if self.profile.name == "robodojo":
            wz = min(1.02, wz)
        wp_pitch = 90.0 if (cur_pitch >= 75.0 and wz <= tz + 0.20) else 60.0
        base_args: dict[str, Any] = {
            "arm": arm,
            "pitch": wp_pitch,
            "yaw": round(cur_yaw, 1),
            "gentle": True if (holding or cmd.args.get("gentle")) else False,
        }
        if not holding and "grip" in cmd.args:
            base_args["grip"] = cmd.args["grip"]
        cands: list[tuple[RobotCommand, tuple[float, float, float], str]] = []
        for frac in (0.38, 0.55, 0.68):
            raw_wx = cx + (rx - cx) * frac
            raw_wy = cy + (ry - cy) * frac
            if pol.x_bounds is not None:
                raw_wx = max(pol.x_bounds[0] + 0.03, min(pol.x_bounds[1] - 0.03, raw_wx))
            if pol.y_bounds is not None:
                raw_wy = max(pol.y_bounds[0] + 0.03, min(pol.y_bounds[1] - 0.03, raw_wy))
            wx = round(raw_wx, 3)
            wy = round(raw_wy, 3)
            if other_at is not None:
                od = math.sqrt((wx - float(other_at[0])) ** 2 + (wy - float(other_at[1])) ** 2 + (wz - float(other_at[2])) ** 2)
                if od < 0.15:
                    continue
            wp_xyz = (wx, wy, round(wz, 3))
            wp_args = {**base_args, "xyz": wp_xyz}
            cands.append((RobotCommand("goto", wp_args, self._format_goto_raw(arm, wp_xyz, wp_args)), wp_xyz, f"wp({frac:.2f})"))
        return cands

    def _build_swing_fallback(
        self,
        cmd: RobotCommand,
        resolved_xyz: tuple[float, float, float],
        summary: str,
        state: dict[str, Any],
    ) -> tuple[RobotCommand, tuple[float, float, float], str] | None:
        """Build a guarded `path=swing` fallback when deviation and tabletop clearance are bounded."""
        if not self.profile.supports_path_mode:
            return None
        arm = str(cmd.args["arm"])
        ast = (state.get("arms") or {}).get(arm) or {}
        at = ast.get("at")
        cz = float(at[2]) if at and len(at) >= 3 else float(resolved_xyz[2])
        holding = ast.get("holding") is True
        rx, ry, rz = (float(v) for v in resolved_xyz)
        low_z = min(cz, rz)
        md = _SWING_DEV_RE.search(summary or "")
        mb = _SWING_BELOW_RE.search(summary or "")
        dev_cm = float(md.group(1)) if md else None
        below_cm = float(mb.group(1)) if mb else 0.0
        tz = float(self.gate.policy.table_z)
        if holding:
            min_low = tz + float(self.profile.swing_fallback_holding_min_z_above_table)
            min_dip = tz + float(self.profile.swing_fallback_min_z_above_table)
            if low_z < min_low or (dev_cm is not None and dev_cm > 15.0) or below_cm > 2.0 or (low_z - below_cm / 100.0) < min_dip:
                return None
        else:
            min_low = tz + float(self.profile.swing_fallback_min_z_above_table)
            min_dip = tz + max(0.025, float(self.profile.swing_fallback_min_z_above_table) - 0.04)
            if low_z < min_low or (dev_cm is not None and dev_cm > 22.0) or below_cm > 3.0 or (low_z - below_cm / 100.0) < min_dip:
                return None
        base_args = {k: v for k, v in cmd.args.items() if k in ("arm", "pitch", "yaw", "roll", "grip", "gentle")}
        if holding:
            base_args["gentle"] = True
            base_args.pop("grip", None)
        sw_xyz = (round(rx, 4), round(ry, 4), round(rz, 4))
        sw_args = {**base_args, "xyz": sw_xyz, "path": "swing"}
        note = f"path=swing(dev={dev_cm:.0f}cm)" if dev_cm is not None else "path=swing"
        return RobotCommand("goto", sw_args, self._format_goto_raw(arm, sw_xyz, sw_args)), sw_xyz, note

    async def _gate_fallback_cmd(
        self,
        fb_cmd: RobotCommand,
        fb_xyz: tuple[float, float, float],
        fb_note: str,
        target_label: str | None,
    ) -> bool:
        fb_state = self.backend.state_snapshot()
        fb_verdict = await self.gate.check(
            fb_cmd,
            state=fb_state,
            resolved_xyz=fb_xyz,
            decider=None,
            images=(),
            mode=self.mode,
            target_label=target_label,
        )
        return fb_verdict.kind == "allow"

    async def _run_ik_fallback(
        self,
        cmd: RobotCommand,
        resolved_xyz: tuple[float, float, float],
        auto_yaw: float | None,
        target_label: str | None,
        outcome: Any,
    ) -> Any:
        state = self.backend.state_snapshot()
        if self._is_path_refusal(cmd, outcome.summary):
            for wp_cmd, wp_xyz, wp_note in self._build_waypoint_candidates(cmd, resolved_xyz, state):
                ok_prev, _ = await self.backend_call(self.backend.preview_goto, wp_cmd, wp_xyz, None)
                if not ok_prev:
                    continue
                if not await self._gate_fallback_cmd(wp_cmd, wp_xyz, wp_note, target_label):
                    break
                self.emit("exec.ik_fallback", {"original": cmd.describe(), "fallback": wp_cmd.describe(), "note": wp_note})
                leg1 = await self._execute_backend(wp_cmd, wp_xyz, None)
                if leg1.interrupted or leg1.episode_over or not leg1.ok:
                    leg1.summary = f"{leg1.summary} [IK fallback: {wp_note} stopped]"
                    return leg1
                if not await self._gate_fallback_cmd(cmd, resolved_xyz, f"{wp_note}->dst", target_label):
                    leg1.summary = f"{leg1.summary} [IK fallback: {wp_note} reached; leg2 denied]"
                    return leg1
                leg2 = await self._execute_backend(cmd, resolved_xyz, auto_yaw)
                if leg2.ok or leg2.interrupted or leg2.episode_over:
                    leg2.summary = f"{leg2.summary} [IK fallback: {wp_note}->dst]"
                    return leg2
                if leg2.not_executed and self._is_path_refusal(cmd, leg2.summary):
                    sw2 = self._build_swing_fallback(cmd, resolved_xyz, leg2.summary, self.backend.state_snapshot())
                    if sw2 is not None and await self._gate_fallback_cmd(sw2[0], sw2[1], f"{wp_note}->{sw2[2]}", target_label):
                        self.emit("exec.ik_fallback", {"original": cmd.describe(), "fallback": sw2[0].describe(), "note": f"{wp_note}->{sw2[2]}"})
                        leg2_sw = await self._execute_backend(sw2[0], sw2[1], auto_yaw)
                        leg2_sw.summary = f"{leg2_sw.summary} [IK fallback: {wp_note}->{sw2[2]}]"
                        return leg2_sw
                leg2.summary = f"{leg2.summary} [IK fallback: {wp_note} reached; leg2 failed]"
                return leg2

            sw = self._build_swing_fallback(cmd, resolved_xyz, outcome.summary, state)
            if sw is not None and await self._gate_fallback_cmd(sw[0], sw[1], sw[2], target_label):
                self.emit("exec.ik_fallback", {"original": cmd.describe(), "fallback": sw[0].describe(), "note": sw[2]})
                fb_out = await self._execute_backend(sw[0], sw[1], auto_yaw)
                fb_out.summary = f"{fb_out.summary} [IK fallback: {sw[2]}]"
                return fb_out
            return outcome

        arm_holding = ((state.get("arms") or {}).get(str(cmd.args["arm"])) or {}).get("holding") is True
        fb = self._build_ik_fallback(cmd, resolved_xyz, outcome.summary, holding=arm_holding)
        if fb is not None:
            fb_cmd, fb_xyz, fb_note = fb
            if await self._gate_fallback_cmd(fb_cmd, fb_xyz, fb_note, target_label):
                self.emit("exec.ik_fallback", {"original": cmd.describe(), "fallback": fb_cmd.describe(), "note": fb_note})
                fb_outcome = await self._execute_backend(fb_cmd, fb_xyz, auto_yaw)
                fb_outcome.summary = f"{fb_outcome.summary} [IK fallback: {fb_note}]"
                return fb_outcome
        return outcome

    def _decider_images(self, arm: str | None = None) -> list[Any]:
        """Compact single-frame image for fast local Valen scoring (avoids 3x640 latency spikes)."""
        f = self.backend.get_frame_resized(self.profile.primary_cam, self.wrist_edge, quality=68)
        if f is None:
            wcam = self.profile.wrist_cam_for(arm)
            if wcam:
                f = self.backend.get_frame_resized(wcam, self.wrist_edge, quality=68)
        return [f] if f is not None else []

    def _planner_images(self) -> list[Any]:
        if not self.minimal_images:
            frames = []
            for name in ("overlay", *self.profile.cameras):
                f = self.backend.latest_frame(name)
                if f is not None:
                    frames.append(f)
            return frames[:4]

        snap = self.backend.state_snapshot()
        cur_step = snap.get("step")
        ov_step = snap.get("overlay_step")
        ov_is_som = bool(snap.get("overlay_is_som"))
        frames: list[Any] = []
        included_cams: set[str] = set()
        primary = self.profile.primary_cam
        # Replace primary overview cam with fresh Set-of-Mark overlay from the current step when available.
        if ov_is_som and ov_step is not None and ov_step == cur_step:
            ov = self.backend.get_frame_resized("overlay", self.head_edge, quality=85)
            if ov is not None:
                frames.append(ov)
                included_cams.add(primary)
        for ocam in self.profile.overview_cams:
            if ocam in included_cams:
                continue
            hf = self.backend.get_frame_resized(ocam, self.head_edge, quality=85)
            if hf is not None:
                frames.append(hf)
                included_cams.add(ocam)

        wrists: list[str] = []
        all_wrists = self.profile.all_wrist_cams()
        for cam in all_wrists:
            if cam in self._want_wrist_cams:
                wrists.append(cam)
        self._want_wrist_cams.clear()
        if not wrists and all_wrists:
            arms = snap.get("arms") or {}
            held_arms = [a for a in self.profile.arms if (arms.get(a) or {}).get("holding") is True]
            if held_arms:
                w = self.profile.wrist_cam_for(held_arms[0])
                if w:
                    wrists.append(w)
            elif self._last_active_arm in self.profile.arms and (cur_step or 0) > 0:
                w = self.profile.wrist_cam_for(self._last_active_arm)
                if w:
                    wrists.append(w)
            elif self.profile.is_single_arm and (cur_step or 0) > 0:
                w = self.profile.wrist_cam_for(self.profile.default_arm)
                if w:
                    wrists.append(w)
        for wcam in wrists[:2]:
            if wcam in included_cams:
                continue
            wf = self.backend.get_frame_resized(wcam, self.wrist_edge, quality=85)
            if wf is not None:
                frames.append(wf)
                included_cams.add(wcam)

        # Append all explicit per-turn attachments (crops, grids, masks, wait strips) without overwrite or re-encode.
        for _kind, af in self.backend.drain_attachments(cur_step):
            lbl = (af.label or "").strip().lower()
            if any(lbl == f"look: {c}" for c in included_cams):
                continue
            frames.append(af)
        self.backend.mark_cameras_shown(sorted(included_cams))
        return frames[:5]

    async def start_task(
        self,
        text: str,
        *,
        mode: str | None = None,
        provider: str | None = None,
        decider: str | None = None,
        max_turns: int | None = None,
        max_seconds: float | None = None,
    ) -> dict[str, Any]:
        clean = text.strip()
        if not clean:
            raise ValueError("task text is empty")
        self._require_idle()
        if self.kill_switch.stopped:
            await self.resume()
        if mode is not None:
            await self.set_mode(mode)
        if provider is not None or decider is not None:
            await self.update_config(provider=provider, decider=decider)
            # Closing the previous decider can yield to manual requests or stop.
            self._require_idle()
            if self.kill_switch.stopped:
                raise RuntimeError("task start interrupted by stop")

        self._task_seq += 1
        task_id = self._task_seq
        self._active_task_id = task_id
        self._active_request = clean
        self._notes = []
        self._recent_exec = []
        self._want_wrist_cams.clear()
        self.backend.clear_attachments()
        self._last_active_arm = None
        self._last_failed_close.clear()
        self._last_goto_descent.clear()
        self.clear_all_held()
        self._last_aligned_xyz.clear()
        self._fixture_cache.clear()
        self._stack_top_z.clear()
        self._home_fail_streak.clear()
        self._stall_points.clear()
        self._zero_step_turns = 0
        self._last_turn_step = -1
        self._turn_percep_streak = 0
        self._start_arm_poses = {}
        try:
            for _a, _st in (self.backend.state_snapshot().get("arms") or {}).items():
                _at = (_st or {}).get("at")
                if _at is not None and len(_at) >= 3:
                    self._start_arm_poses[str(_a)] = (float(_at[0]), float(_at[1]), float(_at[2]))
        except Exception:
            pass
        self._start_head_frame = self.backend.latest_frame(self.profile.primary_cam)
        turns_limit = self.max_turns if max_turns is None else int(max_turns)
        secs_limit = self.max_seconds if max_seconds is None else float(max_seconds)
        env_pck = env_str("PROMPT_CACHE_KEY").strip()
        pck = "" if (not self.compact_kv or env_pck.lower() == "off") else (env_pck or f"ff-rua-{task_id}-{uuid.uuid4().hex[:8]}")
        prov = make_provider(
            self.provider_spec,
            self.ff_config,
            reasoning_effort=self.reasoning_effort,
            prompt_cache_key=pck,
            compact_kv=self.compact_kv,
        )
        self.emit(
            "task.start",
            {
                "id": task_id,
                "text": clean,
                "mode": self.mode,
                "provider": prov.name,
                "reasoning_effort": self.reasoning_effort or None,
                "decider": self.decider.name,
                "max_turns": turns_limit,
                "max_seconds": secs_limit,
                "compact_kv": self.compact_kv,
                "auto_perception": self.auto_perception,
                "fast_decider_mode": self.fast_decider_mode,
                "auto_ik_fallback": self.auto_ik_fallback,
                "minimal_images": self.minimal_images,
            },
        )

        async def _runner() -> RunResult:
            self._runner_started = True
            try:
                if self.kill_switch.stopped:
                    raise asyncio.CancelledError
                if (
                    self.auto_perception
                    and not isinstance(prov, DemoRobotProvider)
                    and bool(getattr(self.backend, "perception_ok", False))
                    and not self.kill_switch.stopped
                ):
                    snap0 = self.backend.state_snapshot()
                    inst0 = str((snap0.get("task") or {}).get("instruction") or "").strip() or clean
                    queries = extract_target_queries(inst0)
                    if not queries:
                        det0 = str((snap0.get("task") or {}).get("detailed_instruction") or "").strip()
                        if det0:
                            queries = extract_target_queries(det0.split("\n")[0])
                    if queries:
                        boot_res = await self.backend_call(self.backend.scan_scene, queries, probe_subparts=True)
                        self.emit(
                            "perception.bootstrap",
                            {
                                "queries": boot_res.get("queries") or queries,
                                "query_hits": boot_res.get("query_hits") or {},
                                "measured_ids": boot_res.get("measured_ids") or [],
                                "refine_ids": boot_res.get("refine_ids") or [],
                                "elapsed_ms": boot_res.get("elapsed_ms") or 0.0,
                                "step": int(snap0.get("step") or 0),
                                "summary": boot_res.get("summary") or "",
                            },
                        )
                        if self.auto_refine and boot_res.get("refine_ids"):
                            refined_any = False
                            for tid in list(boot_res["refine_ids"])[:2]:
                                if self.kill_switch.stopped or not self.backend.connected:
                                    break
                                r_out = await self._planner_command(RobotCommand("refine", {"target": f"T{tid}"}, f"refine @T{tid}"))
                                if r_out.get("interrupted") or r_out.get("episode_over"):
                                    return RunResult(
                                        "stopped" if r_out.get("interrupted") else "done",
                                        str(r_out.get("summary") or ""),
                                        0,
                                    )
                                refined_any = True
                            if refined_any and not self.kill_switch.stopped:
                                await self.backend_call(self.backend.render_current_som)
                                self.emit("perception.som_refreshed", {"step": int(self.backend.state_snapshot().get("step") or 0)})
                            self.backend.clear_attachments()

                res = await run_planner_loop(
                    request=clean,
                    mode=self.mode,
                    provider=prov,
                    cfg=PlannerConfig(
                        max_turns=turns_limit,
                        max_seconds=secs_limit,
                        compact_kv=self.compact_kv,
                        enable_skills=self.enable_skills,
                        model_terminated=self.model_terminated,
                    ),
                    get_state=self.backend.state_snapshot,
                    get_images=self._planner_images,
                    get_notes=lambda: list(self._notes),
                    is_stopped=lambda: self.kill_switch.stopped,
                    dispatch_command=self._planner_command,
                    on_event=self.emit,
                    profile=self.profile,
                    diagnostic_fn=self.build_diagnostic_hint,
                )
            except asyncio.CancelledError:
                res = RunResult("stopped", self.kill_switch.reason or "cancelled", 0)
            except Exception as exc:
                res = RunResult("error", redact(str(exc)), 0)
            self._last_run = {
                "id": task_id,
                "text": clean,
                "status": res.status,
                "summary": res.summary,
                "turns": res.turns,
                "executed": res.executed,
            }
            self.emit("task.end", self._last_run)
            return res

        self._runner_started = False
        self._active_task = asyncio.create_task(_runner())
        return {
            "task_id": task_id,
            "status": "running",
            "mode": self.mode,
            "provider": prov.name,
            "decider": self.decider.name,
        }

    async def wait_task(self, timeout: float = 120.0) -> dict[str, Any] | None:
        if self._active_task is None:
            return self._last_run
        await asyncio.wait_for(asyncio.shield(self._active_task), timeout=timeout)
        return self._last_run

    async def finish_episode(self) -> dict[str, Any]:
        await self.stop("episode finished by user")
        await self.wait_stopped()
        async with self._command_scope():
            await self.backend_call(self.backend.finish)
        self.emit("episode.finish_requested", {})
        return {"ok": True}
