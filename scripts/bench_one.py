#!/usr/bin/env python3
"""Headless single-episode benchmark runner for RUA-Flow (stdlib only)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

MOTION_VERBS = frozenset({"goto", "grip", "home", "wait"})
PERCEP_VERBS = frozenset({"look", "find", "measure", "scan", "refine"})


def http_json(url: str, *, method: str = "GET", body: dict[str, Any] | None = None, timeout: float = 10.0) -> Any:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def kill_pg(proc: subprocess.Popen[Any], grace_s: float = 8.0) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.25)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def kill_eval_client_from_log(log_path: Path) -> None:
    """Ensure orphaned Isaac Sim eval_client spawned in a separate session is cleaned up."""
    import re
    try:
        txt = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    m = re.search(r"policy_server_port=(\d+)", txt)
    if not m:
        return
    ws_port = m.group(1)
    pat = f"src/eval_client/main.py.*--policy_name RUAFlow.*--port {ws_port}"
    subprocess.run(["pkill", "-TERM", "-f", pat], check=False)
    time.sleep(1.5)
    subprocess.run(["pkill", "-KILL", "-f", pat], check=False)


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 1)


def summarize(
    *,
    args: argparse.Namespace,
    instruction: str,
    boot_s: float,
    wall_s: float,
    task_end: dict[str, Any] | None,
    verdict: dict[str, Any] | None,
    events: list[dict[str, Any]],
    dropped_events: int,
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

    valen_ms: list[float] = []
    step_done_probs: list[float] = []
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
            planner_errors.append(str(d.get("error") or "")[:200])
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
            if verb in MOTION_VERBS:
                motion_cmds += 1
                motion_ms += em
                if not ne or sd > 0:
                    motion_moved_ms += em
            elif verb in PERCEP_VERBS:
                percep_cmds += 1
        elif k == "decider.step_done":
            if d.get("probability") is not None:
                step_done_probs.append(round(float(d["probability"]), 4))
            if d.get("latency_ms") and str(d.get("backend") or "").startswith(("valen", "jev")):
                valen_ms.append(float(d["latency_ms"]))
        elif k in ("decider.post", "decider.grasp_secure"):
            if d.get("latency_ms") and str(d.get("backend") or "").startswith(("valen", "jev")):
                valen_ms.append(float(d["latency_ms"]))
        elif k == "safety.verdict":
            if d.get("risk_score") is not None and d.get("safety_ms") and float(d["safety_ms"]) > 5.0:
                valen_ms.append(float(d["safety_ms"]))

    v = verdict or final_robot.get("verdict") or {}
    steps = int(v.get("step") if v.get("step") is not None else (final_robot.get("step") or 0))
    step_limit = v.get("step_limit") if v.get("step_limit") is not None else final_robot.get("step_limit")
    wall_s = round(wall_s, 2)
    plan_s = round(plan_ms / 1000.0, 2)
    motion_s = round(motion_ms / 1000.0, 2)
    moved_s = round(motion_moved_ms / 1000.0, 2)

    return {
        "label": args.label,
        "task": args.task,
        "seed": args.seed,
        "gpu": args.gpu,
        "instruction": instruction,
        "provider": os.environ.get("RUA_FLOW_PROVIDER", ""),
        "base_url": os.environ.get("RUA_FLOW_BASE_URL", ""),
        "reasoning_effort": os.environ.get("RUA_FLOW_REASONING_EFFORT", ""),
        "max_tokens": os.environ.get("RUA_FLOW_MAX_TOKENS", ""),
        "decider": os.environ.get("RUA_FLOW_DECIDER", ""),
        "compact_kv": os.environ.get("RUA_FLOW_COMPACT_KV", "1"),
        "boot_s": round(boot_s, 1),
        "wall_s": wall_s,
        "status": (task_end or {}).get("status", "unknown"),
        "summary": (task_end or {}).get("summary", ""),
        "success": v.get("success"),
        "progress": v.get("progress"),
        "terminated_by": v.get("terminated_by"),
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
        "dropped_events": dropped_events,
        "step_done": step_done_probs,
        "plan_s": plan_s,
        "motion_s": motion_s,
        "boot_perc_s": round(boot_perc_ms / 1000.0, 2),
        "ov_s": round(ov_ms / 1000.0, 2),
        "ttft_ms": {
            "p50": pct(ttfts, 50),
            "avg": round(statistics.mean(ttfts), 1) if ttfts else None,
            "max": round(max(ttfts), 1) if ttfts else None,
        },
        "rates_hz": {
            "e2e": round(steps / wall_s, 2) if wall_s > 0 else 0.0,
            "motion": round(steps / motion_s, 2) if motion_s > 0 else 0.0,
            "moved": round(steps / moved_s, 2) if moved_s > 0 else 0.0,
            "turn": round(turns / wall_s, 3) if wall_s > 0 else 0.0,
        },
        "valen": {
            "calls": len(valen_ms),
            "avg_ms": round(statistics.mean(valen_ms), 1) if valen_ms else None,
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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--label", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-turns", type=int, default=35, help="Max planner turns (short smoke default; full eval uses 100 in deploy.yml)")
    p.add_argument("--max-seconds", type=float, default=300.0, help="Max planner seconds (short smoke default; full eval uses 5400 in deploy.yml)")
    p.add_argument("--boot-timeout", type=float, default=300.0)
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    proc_log = out_dir / f"{args.tag}.proc.log"
    ev_path = out_dir / f"{args.tag}.events.jsonl"
    sum_path = out_dir / f"{args.tag}.summary.json"

    env = dict(os.environ)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(k, None)
    robo_bin = os.environ.get("ROBODOJO_BIN", "")
    if robo_bin:
        env["PATH"] = f"{robo_bin}:{env.get('PATH', '')}"
    env["RUA_FLOW_PORT"] = str(args.port)
    env["RUA_FLOW_MODE"] = "live"
    env["RUA_FLOW_AUTO_START"] = "0"
    env["RUA_FLOW_AUTO_FINISH"] = "0"
    trace_dir = out_dir / f"{args.tag}.trace"
    if trace_dir.exists():
        shutil.rmtree(trace_dir, ignore_errors=True)
    env.setdefault("RUA_FLOW_TRACE_DIR", str(trace_dir))
    env["TMPDIR"] = f"/tmp/rua-flow-{args.tag}"
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    base = f"http://127.0.0.1:{args.port}"
    print(f"[bench] START {args.tag} ({args.label}) task={args.task} seed={args.seed} gpu={args.gpu} port={args.port}", flush=True)
    t_boot0 = time.monotonic()
    log_f = proc_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        ["bash", str(root / "scripts" / "run_robodojo.sh"), args.task, str(args.seed), str(args.gpu)],
        cwd=str(root),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    events: list[dict[str, Any]] = []
    dropped_events = 0
    last_seq = 0
    task_end: dict[str, Any] | None = None
    verdict: dict[str, Any] | None = None
    final_robot: dict[str, Any] = {}
    instruction = ""
    boot_s = 0.0
    wall_s = 0.0

    def drain_events() -> None:
        nonlocal last_seq, dropped_events, task_end, verdict
        try:
            evs = http_json(f"{base}/api/events?since={last_seq}", timeout=5.0).get("events") or []
        except Exception:
            return
        for ev in evs:
            seq = int(ev.get("seq") or 0)
            if last_seq > 0 and seq > last_seq + 1:
                dropped_events += seq - last_seq - 1
            if seq > last_seq:
                last_seq = seq
            kind = ev.get("kind")
            if kind == "planner.delta":
                continue
            events.append(ev)
            d = ev.get("data") or {}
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
                    f"({d.get('exec_ms')}ms, +{d.get('steps_delta')}s) -> {str(d.get('summary') or '')[:90]}",
                    flush=True,
                )
            elif kind == "decider.step_done":
                print(f"[bench]     step_done={d.get('probability')} via {d.get('backend')} ({d.get('latency_ms')}ms)", flush=True)
            elif kind == "planner.error":
                print(f"[bench]     PLANNER_ERROR: {d.get('error')}", flush=True)
            elif kind == "task.end":
                task_end = d
            elif kind == "hexashell" and d.get("kind") == "episode_ended":
                verdict = d.get("verdict")

    try:
        # 1. Wait for RoboDojo episode connected
        boot_deadline = t_boot0 + args.boot_timeout
        connected = False
        while time.monotonic() < boot_deadline:
            if proc.poll() is not None:
                print(f"[bench] ERROR: process exited during boot (rc={proc.returncode}); see {proc_log}", flush=True)
                return 2
            try:
                st = http_json(f"{base}/api/state", timeout=2.0)
                rob = st.get("robot") or {}
                if rob.get("connected"):
                    instruction = str((rob.get("task") or {}).get("instruction") or "").strip() or args.task
                    connected = True
                    break
            except Exception:
                pass
            time.sleep(1.0)
        boot_s = time.monotonic() - t_boot0
        if not connected:
            print(f"[bench] ERROR: boot timeout after {boot_s:.1f}s; see {proc_log}", flush=True)
            return 3
        print(f"[bench] CONNECTED {args.tag} in {boot_s:.1f}s | inst={instruction!r}", flush=True)

        # 2. Start task
        drain_events()
        t_run0 = time.monotonic()
        http_json(
            f"{base}/api/run_task",
            method="POST",
            body={"text": instruction, "mode": "live", "max_turns": args.max_turns, "max_seconds": args.max_seconds},
            timeout=15.0,
        )

        # 3. Poll events until task.end or timeout
        hard_deadline = t_run0 + args.max_seconds + 45.0
        while time.monotonic() < hard_deadline:
            drain_events()
            if task_end is not None or proc.poll() is not None:
                break
            time.sleep(0.12)
        wall_s = time.monotonic() - t_run0

        # 4. Request finish and wait for official verdict
        try:
            http_json(f"{base}/api/finish", method="POST", body={}, timeout=10.0)
        except Exception:
            pass
        fin_deadline = time.monotonic() + 25.0
        while time.monotonic() < fin_deadline and verdict is None and proc.poll() is None:
            drain_events()
            try:
                st = http_json(f"{base}/api/state", timeout=2.0)
                final_robot = st.get("robot") or {}
                if final_robot.get("verdict"):
                    verdict = final_robot["verdict"]
                    break
            except Exception:
                pass
            time.sleep(0.4)
        drain_events()
        if not final_robot:
            try:
                final_robot = http_json(f"{base}/api/state", timeout=2.0).get("robot") or {}
            except Exception:
                pass
    finally:
        if proc.poll() is None:
            try:
                proc.wait(timeout=18.0)
            except subprocess.TimeoutExpired:
                pass
        kill_pg(proc)
        log_f.close()
        kill_eval_client_from_log(proc_log)

    with ev_path.open("w", encoding="utf-8") as ef:
        for ev in events:
            ef.write(json.dumps(ev, ensure_ascii=False) + "\n")
    summary = summarize(
        args=args,
        instruction=instruction,
        boot_s=boot_s,
        wall_s=wall_s,
        task_end=task_end,
        verdict=verdict,
        events=events,
        dropped_events=dropped_events,
        final_robot=final_robot,
    )
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[bench] METRICS {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
