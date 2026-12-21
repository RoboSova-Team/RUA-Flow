"""Headless single-episode benchmark runner for HexaShell multi-bench backends."""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from ..commands import is_motion_verb
from ..env import env_opt, env_str
from ..redact import redact_log_urls, redact_text, redact_url
from ..safety import RobotKillSwitch
from ..session import RUASession
from .hexashell_bench import HexaShellBenchBackend

PERCEP_VERBS = frozenset({"look", "find", "measure", "scan", "refine", "inspect_fixture"})


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 1)


def summarize_bench_run(
    *,
    bench: str,
    profile: str,
    task: str,
    seed: int,
    label: str,
    instruction: str,
    provider: str,
    base_url: str,
    reasoning_effort: str,
    decider: str,
    boot_s: float,
    wall_s: float,
    task_end: dict[str, Any] | None,
    verdict: dict[str, Any] | None,
    events: list[dict[str, Any]],
    final_robot: dict[str, Any],
) -> dict[str, Any]:
    turns = 0
    ttfts: list[float] = []
    plan_ms = 0.0
    ov_ms = 0.0
    syn_err = 0
    dropped_q = 0
    prompt_tok = 0
    cached_tok = 0
    comp_tok = 0
    reason_tok = 0
    has_cached = False
    finish_reasons: dict[str, int] = {}

    cmds = 0
    motion_cmds = 0
    percep_cmds = 0
    motion_ms = 0.0
    motion_moved_ms = 0.0
    ik_fb = 0
    not_exec = 0
    blocked = 0
    boot_perc_ms = 0.0
    empty_retries = 0
    planner_errors: list[str] = []

    for ev in events:
        k = ev.get("kind")
        d = ev.get("data") or {}
        if k == "perception.bootstrap":
            boot_perc_ms += float(d.get("elapsed_ms") or 0.0)
        elif k == "planner.turn_done":
            turns += 1
            if d.get("ttft_ms") is not None:
                ttfts.append(float(d["ttft_ms"]))
            if d.get("stream_ms") is not None:
                plan_ms += float(d["stream_ms"])
            if d.get("overlap_ms") is not None:
                ov_ms += float(d["overlap_ms"])
            syn_err += int(d.get("syntax_errors") or 0)
            dropped_q += int(d.get("dropped_cmds") or 0)
            prompt_tok += int(d.get("prompt_tokens") or 0)
            if d.get("cached_tokens") is not None:
                has_cached = True
                cached_tok += int(d["cached_tokens"])
            comp_tok += int(d.get("completion_tokens") or 0)
            reason_tok += int(d.get("reasoning_tokens") or 0)
            fr = d.get("finish_reason")
            if fr:
                finish_reasons[str(fr)] = finish_reasons.get(str(fr), 0) + 1
        elif k == "planner.retry":
            empty_retries += 1
        elif k == "planner.error":
            planner_errors.append(redact_text(str(d.get("error") or ""))[:200])
        elif k == "exec.ik_fallback":
            ik_fb += 1
        elif k == "exec.done":
            cmds += 1
            verb = str(d.get("verb") or "")
            em = float(d.get("exec_ms") or 0.0)
            sd = int(d.get("steps_delta") or 0)
            ne = bool(d.get("not_executed")) or ("NOT executed" in str(d.get("summary") or ""))
            blk = bool(d.get("blocked"))
            if ne:
                not_exec += 1
            if blk:
                blocked += 1
            if verb in PERCEP_VERBS:
                percep_cmds += 1
            elif is_motion_verb(verb):
                motion_cmds += 1
                motion_ms += em
                if not ne or sd > 0:
                    motion_moved_ms += em

    v = verdict or final_robot.get("verdict") or {}
    steps = int(v.get("step") if v.get("step") is not None else (final_robot.get("step") or 0))
    step_limit = v.get("step_limit") if v.get("step_limit") is not None else final_robot.get("step_limit")
    wall_s = round(wall_s, 2)
    plan_s = round(plan_ms / 1000.0, 2)
    motion_s = round(motion_ms / 1000.0, 2)
    moved_s = round(motion_moved_ms / 1000.0, 2)

    summary = {
        "label": label,
        "bench": bench,
        "profile": profile,
        "task": task,
        "seed": seed,
        "instruction": instruction,
        "provider": provider,
        "base_url": redact_url(base_url),
        "reasoning_effort": reasoning_effort,
        "decider": decider,
        "boot_s": round(boot_s, 1),
        "wall_s": wall_s,
        "status": (task_end or {}).get("status", "unknown"),
        "summary": (task_end or {}).get("summary", ""),
        "success": v.get("success"),
        "steps": steps,
        "step_limit": step_limit,
        "turns": turns,
        "cmds": cmds,
        "motion_cmds": motion_cmds,
        "percep_cmds": percep_cmds,
        "syn_err": syn_err,
        "dropped_q": dropped_q,
        "ik_fb": ik_fb,
        "not_exec": not_exec,
        "blocked": blocked,
        "empty_retries": empty_retries,
        "plan_s": plan_s,
        "motion_s": motion_s,
        "boot_perc_s": round(boot_perc_ms / 1000.0, 2),
        "ov_s": round(ov_ms / 1000.0, 2),
        "ttft_ms": {
            "p50": _pct(ttfts, 50),
            "avg": round(statistics.mean(ttfts), 1) if ttfts else None,
            "max": round(max(ttfts), 1) if ttfts else None,
        },
        "rates_hz": {
            "e2e": round(steps / wall_s, 2) if wall_s > 0 else 0.0,
            "motion": round(steps / motion_s, 2) if motion_s > 0 else 0.0,
            "moved": round(steps / moved_s, 2) if moved_s > 0 else 0.0,
            "turn": round(turns / wall_s, 3) if wall_s > 0 else 0.0,
        },
        "tokens": {
            "prompt": prompt_tok,
            "cached": cached_tok if has_cached else None,
            "cache_hit_pct": round(100.0 * cached_tok / prompt_tok, 1) if (has_cached and prompt_tok) else None,
            "completion": comp_tok,
            "reasoning": reason_tok,
            "finish_reasons": finish_reasons,
        },
        "planner_errors": planner_errors,
        "verdict": v,
    }
    return redact_log_urls(summary)


def run_bench_episode(
    *,
    bench: str,
    task: str,
    seed: int = 0,
    sim_python: str = "",
    env_file: str | None = None,
    egl_device: str | None = None,
    split: str | None = None,
    sim_socket: str | None = None,
    max_root: str | Path | None = None,
    max_manifest: str | Path | None = None,
    max_arm: str = "control",
    depth: bool = True,
    motion: str = "v2",
    sam3_url: str = "http://127.0.0.1:18400",
    provider: str = "demo",
    decider: str = "robot-local",
    base_url: str | None = None,
    reasoning_effort: str | None = None,
    mode: str = "live",
    max_turns: int = 40,
    max_seconds: float = 600.0,
    out_dir: str | Path | None = None,
    tag: str | None = None,
    label: str | None = None,
    session_override: Any | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run one complete headless RUA-Flow episode on a HexaShell benchmark and return summary metrics."""
    bench_key = bench.strip().lower()
    upper_key = bench_key.upper()
    if not sim_python and session_override is None:
        sim_python = (
            os.environ.get(f"RUA_FLOW_{upper_key}_PYTHON")
            or os.environ.get(f"HEXASHELL_{upper_key}_PYTHON")
            or ""
        )
    if env_file is None:
        env_file = os.environ.get(f"RUA_FLOW_{upper_key}_ENV") or os.environ.get(f"HEXASHELL_{upper_key}_ENV") or None
    if egl_device is None:
        egl_device = os.environ.get("RUA_FLOW_EGL_DEVICE") or os.environ.get("HEXASHELL_EGL_DEVICE") or None
    if split is None and bench_key == "robocasa":
        split = os.environ.get("RUA_FLOW_ROBOCASA_SPLIT") or os.environ.get("HEXASHELL_ROBOCASA_SPLIT") or None
    if max_root is None and bench_key == "liberomax":
        max_root = os.environ.get("RUA_FLOW_LIBEROMAX_ROOT") or os.environ.get("HEXASHELL_LIBEROMAX_ROOT") or None

    run_tag = tag or f"{bench_key}_{task}_s{seed}"
    run_label = label or f"{bench_key}:{task}"
    out_path = Path(out_dir) if out_dir is not None else None
    work_dir: Path | None = None
    prev_trace_dir = os.environ.get("RUA_FLOW_TRACE_DIR")
    trace_dir_set_by_runner = False
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        work_dir = out_path / f"{run_tag}.sim"
        trace_dir = out_path / f"{run_tag}.trace"
        if not prev_trace_dir:
            os.environ["RUA_FLOW_TRACE_DIR"] = str(trace_dir)
            trace_dir_set_by_runner = True

    ks = RobotKillSwitch()
    all_events: list[dict[str, Any]] = []
    session_ref: list[RUASession | None] = [None]

    def _on_sim_event(ev: dict[str, Any]) -> None:
        sess = session_ref[0]
        if sess is not None:
            sess.emit("hexashell", ev)
        else:
            all_events.append({"seq": 0, "t": round(time.time(), 3), "kind": "hexashell", "data": redact_log_urls(ev)})

    backend = HexaShellBenchBackend(
        ks,
        bench=bench_key,
        task=task,
        seed=seed,
        sim_python=sim_python,
        env_file=env_file,
        egl_device=egl_device,
        sam3_url=sam3_url,
        split=split,
        sim_socket=sim_socket,
        max_root=max_root,
        max_manifest=max_manifest,
        max_arm=max_arm,
        depth=depth,
        motion=motion,
        work_dir=work_dir,
        session=session_override,
        on_event=_on_sim_event,
    )

    if verbose:
        print(
            f"[bench] START {run_tag} bench={bench_key} task={task} seed={seed} egl={egl_device} "
            f"provider={redact_text(provider)} sam3={redact_url(sam3_url)}",
            flush=True,
        )

    t_boot0 = time.monotonic()
    session: RUASession | None = None
    task_end: dict[str, Any] | None = None
    verdict: dict[str, Any] | None = None
    final_robot: dict[str, Any] = {}
    instruction = ""
    boot_s = 0.0
    wall_s = 0.0

    try:
        snap0 = backend.open()
        boot_s = time.monotonic() - t_boot0
        instruction = str((snap0.get("task") or {}).get("instruction") or "").strip() or task
        if verbose:
            print(
                f"[bench] OPENED {run_tag} in {boot_s:.1f}s | profile={backend.profile.name} "
                f"table_z={backend.profile.table_z} cams={backend.profile.cameras} inst={redact_text(instruction)!r}",
                flush=True,
            )

        session = RUASession(
            backend,
            ks,
            provider_spec=provider,
            decider_spec=decider,
            mode=mode,
            base_url=base_url,
            reasoning_effort=reasoning_effort,
            max_turns=max_turns,
            max_seconds=max_seconds,
        )
        session_ref[0] = session

        # Stream full event log without dropping events past the 500-event ring buffer
        orig_emit = session.emit

        def _capture_emit(kind: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
            ev = orig_emit(kind, data)
            if kind != "planner.delta":
                log_event = redact_log_urls(ev)
                all_events.append(log_event)
                if verbose:
                    d = log_event.get("data") or {}
                    if kind == "perception.bootstrap":
                        print(f"[bench]   boot_perc: {d.get('elapsed_ms')}ms {d.get('summary')}", flush=True)
                    elif kind == "planner.turn_done":
                        print(
                            f"[bench]   T{d.get('turn')} ttft={d.get('ttft_ms')}ms stream={d.get('stream_ms')}ms "
                            f"ov={d.get('overlap_ms')}ms cmds={d.get('cmd_count')} drop={d.get('dropped_cmds')} "
                            f"tok={d.get('prompt_tokens')}(hit={d.get('cached_tokens')})/{d.get('completion_tokens')}(r={d.get('reasoning_tokens')}) "
                            f"fr={d.get('finish_reason')}",
                            flush=True,
                        )
                    elif kind == "exec.done":
                        print(
                            f"[bench]     exec {'OK' if d.get('ok') else 'FAIL'} {d.get('command')} "
                            f"({d.get('exec_ms')}ms, +{d.get('steps_delta')}s) -> {str(d.get('summary') or '')[:100]}",
                            flush=True,
                        )
                    elif kind == "skill.done":
                        print(
                            f"[bench]     skill {'OK' if d.get('ok') else 'FAIL'} {d.get('command')} "
                            f"({d.get('exec_ms')}ms, +{d.get('steps_delta')}s) -> {str(d.get('summary') or '')[:100]}",
                            flush=True,
                        )
                    elif kind == "planner.error":
                        print(f"[bench]     PLANNER_ERROR: {d.get('error')}", flush=True)
            return ev

        session.emit = _capture_emit  # type: ignore[method-assign]

        t_run0 = time.monotonic()
        session.call_sync(
            session.start_task(instruction, mode=mode, max_turns=max_turns, max_seconds=max_seconds),
            timeout=30.0,
        )
        task_end = session.call_sync(session.wait_task(timeout=max_seconds + 90.0), timeout=max_seconds + 100.0)
        wall_s = time.monotonic() - t_run0

        verdict = backend.finish()
        final_robot = backend.state_snapshot()
    finally:
        if session is not None:
            session.close()
        backend.close()
        if trace_dir_set_by_runner:
            if prev_trace_dir is None:
                os.environ.pop("RUA_FLOW_TRACE_DIR", None)
            else:
                os.environ["RUA_FLOW_TRACE_DIR"] = prev_trace_dir

    summary = summarize_bench_run(
        bench=bench_key,
        profile=backend.profile.name,
        task=task,
        seed=seed,
        label=run_label,
        instruction=instruction,
        provider=provider,
        base_url=base_url or env_opt("BASE_URL") or "",
        reasoning_effort=reasoning_effort if reasoning_effort is not None else env_str("REASONING_EFFORT"),
        decider=decider,
        boot_s=boot_s,
        wall_s=wall_s,
        task_end=task_end,
        verdict=verdict,
        events=all_events,
        final_robot=final_robot,
    )

    if out_path is not None:
        ev_path = out_path / f"{run_tag}.events.jsonl"
        sum_path = out_path / f"{run_tag}.summary.json"
        with ev_path.open("w", encoding="utf-8") as ef:
            for ev in all_events:
                ef.write(json.dumps(ev, ensure_ascii=False, default=_json_default) + "\n")
        sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")

    if verbose:
        print(f"[bench] METRICS {json.dumps(summary, ensure_ascii=False, default=_json_default)}", flush=True)
    return summary
