#!/usr/bin/env python3
"""Zero-dependency standalone Replay & Compare server for RUA-Flow.

Uses only the Python 3.10+ standard library (optional `ffmpeg` only when
remuxing unfinalized `.tmp.mp4` recordings). Read-only (GET / HEAD only).

Supports both RUA-Flow log layouts (flat directory or `batch/` subdirs):
  - bench_one:  <tag>.summary.json + <tag>.events.jsonl + optional <tag>.trace/
  - legacy:     <tag>.summary.json + <tag>.summary.events.jsonl + optional <tag>.overlays/
  - in-progress episodes that only have an events jsonl file yet.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_LOGS_DIR = Path(os.environ.get("RUA_FLOW_LOGS_DIR") or (ROOT / "logs"))
SAFE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
TRIAL_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:_\d+)?)$")
OV_NAME_RE = re.compile(r"ev_(\d+)_t(\d+)\.(?:jpe?g|png)$", re.I)
CAMS = ("head", "left_wrist", "right_wrist")
MOTION_VERBS = frozenset({"goto", "grip", "home", "wait"})
PERCEP_VERBS = frozenset({"look", "find", "measure", "scan", "refine"})
STATIC_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".json": "application/json; charset=utf-8",
}

# Optional reference baseline rows shown in Compare view (populate locally if desired).
BASELINES: list[dict[str, Any]] = []

_transcode_lock = threading.Lock()


def _safe(s: str) -> bool:
    return bool(s) and s not in (".", "..") and bool(SAFE_RE.match(s))


def _within(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _f(v: Any, default: float | None = None) -> float | None:
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v: Any, default: int = 0) -> int:
    if v is None or v == "":
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _default_eval_dirs() -> list[Path]:
    out: list[Path] = []
    env_eval = (os.environ.get("RUA_FLOW_EVAL_DIR") or "").strip()
    if env_eval:
        for part in env_eval.split(os.pathsep):
            if part.strip():
                out.append(Path(part.strip()))
    env_rd = (os.environ.get("ROBODOJO_ROOT") or "").strip()
    if env_rd:
        out.append(Path(env_rd) / "eval_result" / "RoboDojo")
    return out


def _probe_codec(path: Path) -> str:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "default=nw=1:nk=1", str(path)],
            timeout=5.0,
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8", "replace").strip().lower()
    except Exception:
        return ""


def _ensure_h264(src: Path, cache_dir: Path, run_id: str, cam: str) -> Path:
    if src.suffix == ".mp4" and ".tmp." not in src.name:
        return src
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return src
    dst = cache_dir / f"{run_id}_{cam}.mp4"
    if dst.is_file() and dst.stat().st_size > 1000 and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    with _transcode_lock:
        if dst.is_file() and dst.stat().st_size > 1000 and dst.stat().st_mtime >= src.stat().st_mtime:
            return dst
        codec = _probe_codec(src)
        tmp = dst.with_suffix(".part.mp4")
        try:
            if codec == "h264":
                cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c", "copy", "-movflags", "+faststart", str(tmp)]
            else:
                cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
            subprocess.run(cmd, check=True, timeout=60.0)
            tmp.replace(dst)
            return dst
        except Exception:
            tmp.unlink(missing_ok=True)
            return src


def _find_events_path(batch_dir: Path, tag: str) -> Path | None:
    for name in (f"{tag}.events.jsonl", f"{tag}.summary.events.jsonl"):
        p = batch_dir / name
        if p.is_file():
            return p
    return None


def _read_events(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict):
                    out.append(ev)
    except OSError:
        return []
    return out


def _find_trial_dir(eval_dirs: list[Path], task: str, seed: int | None, trial_id: str) -> Path | None:
    if not task or not _safe(task) or not trial_id:
        return None
    m = TRIAL_TS_RE.search(trial_id)
    if not m:
        return None
    ts = m.group(1)
    if not _safe(ts):
        return None
    pattern = f"{seed}_*" if seed is not None else "*"
    for ed in eval_dirs:
        base = ed / task / "RUAFlow" / "arx_x5"
        if not base.is_dir():
            continue
        for sd in sorted(base.glob(pattern)):
            cand = sd / ts
            if cand.is_dir():
                return cand
    return None


def _find_videos(eval_dirs: list[Path], batch_dir: Path, tag: str, task: str, seed: int | None, trial_id: str) -> dict[str, Path]:
    found: dict[str, Path] = {}
    td = _find_trial_dir(eval_dirs, task, seed, trial_id)
    if td is not None:
        for cam in CAMS:
            matches = sorted(td.glob(f"*cam_{cam}*.mp4"))
            if matches:
                found[cam] = matches[0]
                continue
            tmp = td / "_stream" / f"env0_cam_{cam}.tmp.mp4"
            if tmp.is_file() and tmp.stat().st_size > 1000:
                found[cam] = tmp
    # Also allow colocated videos inside batch_dir (offline export layout)
    for cam in CAMS:
        if cam in found:
            continue
        for cand in (batch_dir / f"{tag}.videos" / f"cam_{cam}.mp4", batch_dir / f"{tag}_cam_{cam}.mp4"):
            if cand.is_file() and cand.stat().st_size > 1000:
                found[cam] = cand
                break
    return found


def _short_model(provider: str) -> str:
    s = (provider or "").strip()
    if ":" in s:
        s = s.split(":", 1)[1]
    low = s.lower()
    if "deepseek" in low and len(s) > 18:
        return s[:18] + "…"
    if len(s) > 22:
        return s[:20] + "…"
    return s or "unknown"


def _load_traces(trace_dir: Path) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    turn_traces: dict[int, dict[str, Any]] = {}
    valen_traces: list[dict[str, Any]] = []
    if not trace_dir.is_dir():
        return turn_traces, valen_traces
    for p in sorted(trace_dir.glob("turn_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            tn = int(d.get("turn") or p.stem.split("_")[-1])
            turn_traces[tn] = d
        except Exception:
            continue
    for p in sorted(trace_dir.glob("valen_*.json")):
        try:
            valen_traces.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return turn_traces, valen_traces


def _match_valen_trace(kind: str, abs_t: float, valen_traces: list[dict[str, Any]]) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_dt = 2.0
    for tr in valen_traces:
        qnames = {str(q.get("name") or "") for q in (tr.get("questions") or ())}
        if kind not in qnames:
            continue
        te = float(tr.get("t_end") or tr.get("t_start") or 0.0)
        dt = abs(te - abs_t)
        if dt <= best_dt:
            best_dt = dt
            best = tr
    return best


def _extract_t0(events: list[dict[str, Any]]) -> float:
    for ev in events:
        if ev.get("kind") == "task.start" and ev.get("t") is not None:
            return float(ev["t"])
    for ev in events:
        if ev.get("t") is not None:
            return float(ev["t"])
    return 0.0


def _stats_from_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute fallback timing / Valen / token stats when summary omits them."""
    if not events:
        return {}
    t0 = _extract_t0(events)
    ttfts: list[float] = []
    plan_ms = 0.0
    ov_ms = 0.0
    motion_ms = 0.0
    percep_ms = 0.0
    valen_ms = 0.0
    valen_calls = 0
    step_done: list[float] = []
    max_step = 0
    turns = 0
    cmds = 0
    not_exec = 0
    blocked = 0
    dropped_q = 0
    pt = ct = rt = 0
    cached: int | None = None
    has_tok = False
    last_t = t0
    task_text = ""

    for ev in events:
        t = _f(ev.get("t"))
        if t is not None and t > last_t:
            last_t = t
        k = ev.get("kind")
        d = ev.get("data") or {}
        if k == "task.start" and not task_text:
            task_text = str(d.get("text") or d.get("goal") or "")
        elif k == "perception.bootstrap":
            percep_ms += float(d.get("elapsed_ms") or 0.0)
        elif k == "planner.turn_done":
            turns += 1
            dropped_q += _i(d.get("dropped_cmds"))
            tt = _f(d.get("ttft_ms"))
            sm = _f(d.get("stream_ms"))
            if tt is not None:
                ttfts.append(tt)
            plan_ms += sm if sm is not None else (tt or 0.0)
            ov_ms += float(d.get("overlap_ms") or 0.0)
            if d.get("prompt_tokens") is not None:
                has_tok = True
                pt += _i(d.get("prompt_tokens"))
            if d.get("completion_tokens") is not None:
                ct += _i(d.get("completion_tokens"))
            if d.get("reasoning_tokens") is not None:
                rt += _i(d.get("reasoning_tokens"))
            if d.get("cached_tokens") is not None:
                cached = (cached or 0) + _i(d.get("cached_tokens"))
        elif k == "exec.done":
            cmds += 1
            dur = float(d.get("exec_ms") or 0.0)
            verb = str(d.get("verb") or "")
            if verb in MOTION_VERBS:
                motion_ms += dur
            else:
                percep_ms += dur
            sa = _i(d.get("step_after"))
            if sa > max_step:
                max_step = sa
            if d.get("not_executed"):
                not_exec += 1
            if d.get("blocked"):
                blocked += 1
        elif k == "decider.step_done":
            valen_calls += 1
            valen_ms += float(d.get("latency_ms") or 0.0)
            pr = _f(d.get("probability"))
            if pr is not None:
                step_done.append(round(pr, 4))
        elif k == "decider.grasp_secure":
            valen_calls += 1
            valen_ms += float(d.get("latency_ms") or 0.0)
        elif k == "decider.post":
            valen_calls += 1
            valen_ms += float(d.get("post_ms") or d.get("latency_ms") or 0.0)
        elif k == "safety.verdict" and d.get("risk_score") is not None and float(d.get("safety_ms") or 0.0) > 5.0:
            valen_calls += 1
            valen_ms += float(d.get("safety_ms") or 0.0)

    return {
        "wall_s": round(max(0.0, last_t - t0), 2),
        "plan_s": round(plan_ms / 1000.0, 2),
        "ov_s": round(ov_ms / 1000.0, 2),
        "motion_s": round(motion_ms / 1000.0, 2),
        "percep_s": round(percep_ms / 1000.0, 2),
        "valen_s": round(valen_ms / 1000.0, 2),
        "valen_calls": valen_calls,
        "valen_avg_ms": round(valen_ms / valen_calls, 1) if valen_calls else 0.0,
        "ttft_p50": round(statistics.median(ttfts), 1) if ttfts else None,
        "ttft_max": round(max(ttfts), 1) if ttfts else None,
        "step_done": step_done,
        "steps": max_step,
        "turns": turns,
        "cmds": cmds,
        "not_exec": not_exec,
        "blocked": blocked,
        "dropped_q": dropped_q,
        "tokens": {"prompt": pt, "cached": cached, "completion": ct, "reasoning": rt} if has_tok else None,
        "instruction": task_text,
    }


def _normalize_run(
    raw: dict[str, Any],
    *,
    run_id: str,
    batch: str,
    tag: str,
    batch_dir: Path,
    ev_path: Path | None,
    videos: dict[str, Path],
    mtime: float,
    running: bool,
) -> dict[str, Any]:
    verdict = raw.get("verdict") if isinstance(raw.get("verdict"), dict) else {}
    cfg = raw.get("config") if isinstance(raw.get("config"), dict) else {}
    rates = raw.get("rates_hz") if isinstance(raw.get("rates_hz"), dict) else {}
    lat = raw.get("latency_ms") if isinstance(raw.get("latency_ms"), dict) else {}
    ttft_obj = raw.get("ttft_ms") if isinstance(raw.get("ttft_ms"), dict) else {}
    valen_obj = raw.get("valen") if isinstance(raw.get("valen"), dict) else {}

    need_ev = running or raw.get("plan_s") is None or raw.get("motion_s") is None
    ev_stats = _stats_from_events(_read_events(ev_path)) if (need_ev and ev_path) else {}

    task = str(raw.get("task") or verdict.get("task_name") or "")
    seed_raw = raw.get("seed") if raw.get("seed") is not None else verdict.get("eval_seed")
    if seed_raw is None:
        ms = re.search(r"_s(\d+)(?:_|$)", tag)
        seed = int(ms.group(1)) if ms else None
    else:
        seed = _i(seed_raw)

    provider = str(raw.get("provider") or cfg.get("provider") or "")
    effort = str(raw.get("reasoning_effort") or cfg.get("reasoning_effort") or "")
    batch_label = str(raw.get("batch_label") or batch or "default")

    label = str(raw.get("label") or "").strip()
    if not label:
        parts = [_short_model(provider)]
        if effort:
            parts.append(effort)
        if raw.get("batch_label"):
            parts.append(str(raw["batch_label"]))
        label = " · ".join(p for p in parts if p)

    wall_s = _f(raw.get("wall_s"), _f(raw.get("wall_time_s"), ev_stats.get("wall_s") or 0.0)) or 0.0
    steps = _i(raw.get("steps") if raw.get("steps") is not None else raw.get("total_steps"), ev_stats.get("steps", 0))
    step_limit = _i(raw.get("step_limit") if raw.get("step_limit") is not None else verdict.get("step_limit"), 0)
    turns = _i(raw.get("turns"), ev_stats.get("turns", 0))
    cmds = _i(raw.get("cmds") if raw.get("cmds") is not None else raw.get("commands_executed"), ev_stats.get("cmds", 0))

    plan_s = _f(raw.get("plan_s"), ev_stats.get("plan_s"))
    motion_s = _f(raw.get("motion_s"), ev_stats.get("motion_s"))
    percep_s = _f(raw.get("boot_perc_s"), _f(raw.get("percep_s"), ev_stats.get("percep_s")))
    ov_s = _f(raw.get("ov_s"), ev_stats.get("ov_s"))

    valen_calls = _i(valen_obj.get("calls") if valen_obj else raw.get("valen_calls"), ev_stats.get("valen_calls", 0))
    valen_avg_ms = _f(valen_obj.get("avg_ms") if valen_obj else lat.get("valen_avg"), ev_stats.get("valen_avg_ms", 0.0)) or 0.0
    valen_s = ev_stats.get("valen_s") if ev_stats.get("valen_s") is not None else round((valen_calls * valen_avg_ms) / 1000.0, 2)

    ttft_p50 = _f(ttft_obj.get("p50"), _f(lat.get("planner_ttft_p50"), _f(lat.get("planner_ttft_avg"), ev_stats.get("ttft_p50"))))
    ttft_max = _f(ttft_obj.get("max"), _f(lat.get("planner_ttft_max"), ev_stats.get("ttft_max")))

    e2e_hz = _f(rates.get("e2e"), _f(rates.get("e2e_effective_step_hz"), round(steps / wall_s, 2) if wall_s > 0 else 0.0))
    motion_hz = _f(rates.get("motion"), _f(rates.get("motion_exec_step_hz")))

    if running:
        success: bool | None = None
        status = "running"
    else:
        sv = raw.get("success") if raw.get("success") is not None else verdict.get("success")
        success = bool(sv) if sv is not None else False
        status = str(raw.get("status") or raw.get("planner_status") or ("done" if success else "fail"))

    progress = _f(raw.get("progress"), _f(verdict.get("progress")))
    trace_dir = batch_dir / f"{tag}.trace"
    ov_dir = batch_dir / f"{tag}.overlays"
    has_trace = trace_dir.is_dir() and any(trace_dir.glob("turn_*.json"))
    has_overlays = bool(raw.get("overlays")) or (ov_dir.is_dir() and any(ov_dir.iterdir()))

    return {
        "id": run_id,
        "batch": batch,
        "batch_label": batch_label,
        "tag": tag,
        "task": task or tag,
        "seed": seed,
        "label": label,
        "provider": provider,
        "decider": str(raw.get("decider") or cfg.get("decider") or ""),
        "effort": effort,
        "instruction": str(raw.get("instruction") or ev_stats.get("instruction") or ""),
        "status": status,
        "success": success,
        "running": running,
        "progress": progress,
        "terminated_by": str(raw.get("terminated_by") or verdict.get("terminated_by") or ""),
        "summary_text": str(raw.get("summary") or raw.get("planner_summary") or ""),
        "steps": steps,
        "step_limit": step_limit,
        "step0": _i(raw.get("step0"), 0),
        "turns": turns,
        "cmds": cmds,
        "wall_s": round(wall_s, 2),
        "plan_s": round(plan_s, 2) if plan_s is not None else 0.0,
        "motion_s": round(motion_s, 2) if motion_s is not None else 0.0,
        "percep_s": round(percep_s, 2) if percep_s is not None else 0.0,
        "valen_s": round(float(valen_s or 0.0), 2),
        "ov_s": round(ov_s, 2) if ov_s is not None else 0.0,
        "ttft_p50": round(ttft_p50, 1) if ttft_p50 is not None else None,
        "ttft_max": round(ttft_max, 1) if ttft_max is not None else None,
        "e2e_hz": round(e2e_hz, 2) if e2e_hz is not None else None,
        "motion_hz": round(motion_hz, 2) if motion_hz is not None else None,
        "valen_calls": valen_calls,
        "valen_avg_ms": round(valen_avg_ms, 1),
        "tokens": raw.get("tokens") or ev_stats.get("tokens"),
        "step_done": raw.get("step_done") if raw.get("step_done") is not None else ev_stats.get("step_done", []),
        "not_exec": _i(raw.get("not_exec") if raw.get("not_exec") is not None else raw.get("not_executed"), ev_stats.get("not_exec", 0)),
        "blocked": _i(raw.get("blocked"), ev_stats.get("blocked", 0)),
        "dropped_q": _i(raw.get("dropped_q") if raw.get("dropped_q") is not None else raw.get("dropped_queued_cmds"), ev_stats.get("dropped_q", 0)),
        "videos": [c for c in CAMS if c in videos],
        "has_trace": has_trace,
        "has_overlays": has_overlays,
        "mtime": mtime,
    }


def _collect_overlays(
    run_id: str,
    raw_summary: dict[str, Any],
    batch_dir: Path,
    tag: str,
    turns: list[dict[str, Any]],
    seq_to_rel: dict[int, float],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    # 1. Colleague `.overlays/` snapshots
    raw_ovs = list(raw_summary.get("overlays") or [])
    ov_dir = batch_dir / f"{tag}.overlays"
    if not raw_ovs and ov_dir.is_dir():
        for jp in sorted(ov_dir.iterdir()):
            if not jp.is_file() or jp.suffix.lower() not in (".jpg", ".jpeg", ".png") or not _safe(jp.name):
                continue
            m = OV_NAME_RE.match(jp.name)
            raw_ovs.append({
                "ev_seq": int(m.group(1)) if m else 0,
                "turn": int(m.group(2)) if m else 0,
                "file": jp.name,
                "command": "",
                "caption": "",
            })
    for ov in raw_ovs:
        fname = Path(str(ov.get("file") or "")).name
        if not _safe(fname) or not (ov_dir / fname).is_file():
            continue
        seq = _i(ov.get("ev_seq"))
        items.append({
            "t": round(seq_to_rel.get(seq, 0.0), 3),
            "turn": _i(ov.get("turn")),
            "kind": "overlay",
            "label": "SAM3 OVERLAY",
            "caption": str(ov.get("caption") or ov.get("command") or fname),
            "url": f"./api/asset/{run_id}/overlay/{fname}",
        })
    # 2. Trace input SoM / head images (one primary image per turn)
    for tr in turns:
        tt = tr.get("trace")
        if not isinstance(tt, dict):
            continue
        imgs = tt.get("images") or []
        if not imgs:
            continue
        chosen = next((im for im in imgs if "som" in str(im.get("label") or "").lower()), imgs[0])
        fname = str(chosen.get("file") or "")
        if not _safe(fname):
            continue
        items.append({
            "t": round(float(tr.get("start") or 0.0), 3),
            "turn": _i(tr.get("turn")),
            "kind": "trace",
            "label": str(chosen.get("label") or "HEAD"),
            "caption": f"T{tr.get('turn')} 输入 · {chosen.get('label') or fname}",
            "url": f"./api/asset/{run_id}/trace/{fname}",
        })
    items.sort(key=lambda x: (x["t"], x["turn"]))
    return items


def _build_timeline(
    run_meta: dict[str, Any],
    raw_summary: dict[str, Any],
    events: list[dict[str, Any]],
    batch_dir: Path,
    tag: str,
) -> dict[str, Any]:
    trace_dir = batch_dir / f"{tag}.trace"
    turn_traces, valen_traces = _load_traces(trace_dir)
    t0 = _extract_t0(events)
    step0 = _i(run_meta.get("step0"), 0)

    def rel(ev: dict[str, Any]) -> float:
        return max(0.0, float(ev.get("t") or t0) - t0)

    wall_s = float(run_meta.get("wall_s") or 0.0)
    boot_percs: list[dict[str, Any]] = []
    perceps: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    execs: list[dict[str, Any]] = []
    valens: list[dict[str, Any]] = []
    step_segs: list[dict[str, Any]] = []
    seq_to_rel: dict[int, float] = {}

    turn_meta: dict[int, dict[str, Any]] = {}
    turn_recon: dict[int, list[dict[str, Any]]] = {}
    turn_rejected: dict[int, list[dict[str, Any]]] = {}
    last_resolved: dict[str, Any] = {}
    cur_turn = 0
    cur_step = step0
    done_rejects = 0
    task_start_data: dict[str, Any] = {}

    for ev in events:
        k = ev.get("kind")
        d = ev.get("data") or {}
        abs_t = float(ev.get("t") or t0)
        te = rel(ev)
        if ev.get("seq") is not None:
            seq_to_rel[_i(ev.get("seq"))] = te

        if k == "task.start":
            task_start_data = d
        elif k == "perception.bootstrap":
            dur = float(d.get("elapsed_ms") or 0.0) / 1000.0
            ts = max(0.0, te - dur)
            bp = {
                "kind": "boot_perc",
                "label": f"SAM3 ({','.join(d.get('queries') or [])})",
                "start": round(ts, 3),
                "end": round(te, 3),
                "dur_ms": round(dur * 1000.0, 1),
                "queries": d.get("queries") or [],
                "query_hits": d.get("query_hits") or {},
                "measured_ids": d.get("measured_ids") or [],
                "summary": str(d.get("summary") or ""),
            }
            perceps.append(bp)
            boot_percs.append(bp)
        elif k == "planner.turn_start":
            cur_turn = _i(d.get("turn"), cur_turn + 1)
            turn_meta[cur_turn] = {
                "start": te,
                "images": d.get("images"),
                "images_bytes": d.get("images_bytes"),
                "messages_count": d.get("messages"),
                "compact_kv": d.get("compact_kv"),
                "provider": d.get("provider"),
            }
        elif k == "planner.rejected":
            turn_rejected.setdefault(cur_turn, []).append({"raw": d.get("raw"), "reason": d.get("reason")})
            turn_recon.setdefault(cur_turn, []).append({
                "t": round(te, 3),
                "kind": "rejected",
                "command": str(d.get("raw") or ""),
                "ok": False,
                "summary": f"语法错误: {d.get('reason')}",
            })
        elif k == "perception.refine":
            tid = str(d.get("thing_id") or "")
            noop = bool(d.get("noop"))
            turn_recon.setdefault(cur_turn, []).append({
                "t": round(te, 3),
                "kind": "refine",
                "command": f"refine @{tid}",
                "ok": bool(d.get("ok", True)),
                "summary": "已足够精确（跳过）" if noop else ("悬停重测" if d.get("hovered") else "已重测"),
            })
        elif k in ("agent.say", "agent.note", "agent.ask"):
            verb = str(k).split(".", 1)[1]
            turn_recon.setdefault(cur_turn, []).append({
                "t": round(te, 3),
                "kind": verb,
                "command": f'{verb} "{d.get("text") or ""}"',
                "ok": True,
                "summary": str(d.get("text") or ""),
            })
        elif k == "exec.start":
            cmd_s = str(d.get("command") or "")
            if d.get("resolved_xyz") is not None:
                last_resolved[cmd_s] = d.get("resolved_xyz")
        elif k == "planner.turn_done":
            tn = _i(d.get("turn"), cur_turn)
            meta = turn_meta.get(tn) or {}
            ts = meta.get("start")
            turn_ms = float(d.get("turn_ms") or 0.0)
            stream_ms = float(d.get("stream_ms") or 0.0)
            ttft_ms = float(d["ttft_ms"]) if d.get("ttft_ms") is not None else stream_ms
            if ts is None:
                ts = max(0.0, te - max(turn_ms, stream_ms) / 1000.0)
            t_ttft = ts + ttft_ms / 1000.0
            t_stream = max(t_ttft, ts + stream_ms / 1000.0)
            turns.append({
                "turn": tn,
                "start": round(ts, 3),
                "ttft_end": round(t_ttft, 3),
                "stream_end": round(t_stream, 3),
                "end": round(max(te, t_stream), 3),
                "ttft_ms": round(ttft_ms, 1),
                "stream_ms": round(stream_ms, 1),
                "turn_ms": round(turn_ms, 1),
                "overlap_ms": round(float(d.get("overlap_ms") or 0.0), 1),
                "cmd_count": _i(d.get("cmd_count")),
                "dropped_cmds": _i(d.get("dropped_cmds")),
                "syntax_errors": _i(d.get("syntax_errors")),
                "prompt_tokens": d.get("prompt_tokens"),
                "cached_tokens": d.get("cached_tokens"),
                "completion_tokens": d.get("completion_tokens"),
                "reasoning_tokens": d.get("reasoning_tokens"),
                "finish_reason": d.get("finish_reason"),
                "images": d.get("images") if d.get("images") is not None else meta.get("images"),
                "images_bytes": d.get("images_bytes") if d.get("images_bytes") is not None else meta.get("images_bytes"),
                "messages_count": meta.get("messages_count"),
                "compact_kv": meta.get("compact_kv"),
                "reconstructed": turn_recon.get(tn) or [],
                "rejected": turn_rejected.get(tn) or [],
                "trace": turn_traces.get(tn),
            })
        elif k == "exec.done":
            dur = float(d.get("exec_ms") or 0.0) / 1000.0
            ts = max(0.0, te - dur)
            verb = str(d.get("verb") or "")
            if d.get("step_before") is not None:
                sb = _i(d.get("step_before"))
                sa = _i(d.get("step_after"), sb + _i(d.get("steps_delta")))
            else:
                sb = cur_step
                sa = cur_step + _i(d.get("steps_delta"))
            cur_step = max(cur_step, sa)
            sd = _i(d.get("steps_delta"), max(0, sa - sb))
            is_motion = verb in MOTION_VERBS
            cmd_s = str(d.get("command") or verb)
            item = {
                "idx": len(execs),
                "turn": cur_turn,
                "verb": verb,
                "command": cmd_s,
                "lane": "motion" if is_motion else "percep",
                "start": round(ts, 3),
                "end": round(te, 3),
                "dur_ms": round(dur * 1000.0, 1),
                "ok": bool(d.get("ok")),
                "blocked": bool(d.get("blocked")),
                "not_executed": bool(d.get("not_executed")),
                "holding": d.get("holding"),
                "resolved_xyz": last_resolved.get(cmd_s),
                "step_before": sb,
                "step_after": sa,
                "steps_delta": sd,
                "summary": str(d.get("summary") or "")[:500],
            }
            execs.append(item)
            turn_recon.setdefault(cur_turn, []).append({
                "t": item["start"],
                "kind": item["lane"],
                "command": cmd_s,
                "ok": item["ok"],
                "steps_delta": sd,
                "dur_ms": item["dur_ms"],
                "summary": item["summary"],
            })
            if not is_motion:
                perceps.append({
                    "kind": verb,
                    "label": cmd_s,
                    "start": item["start"],
                    "end": item["end"],
                    "dur_ms": item["dur_ms"],
                    "summary": item["summary"],
                })
            if sa > sb and dur > 0:
                step_segs.append({"start": round(ts, 3), "end": round(te, 3), "s0": sb - step0, "s1": sa - step0, "cmd": cmd_s})
        elif k == "decider.step_done":
            dur = float(d.get("latency_ms") or 0.0) / 1000.0
            prob = _f(d.get("probability"))
            spec = bool(d.get("speculative"))
            thresh = _f(d.get("threshold"), 0.65 if spec else 0.45) or 0.0
            claim = str(d.get("text") or "")
            if prob is None or prob >= thresh:
                outcome, tone = "通过 · 结束", "ok"
            elif done_rejects == 0:
                done_rejects += 1
                outcome, tone = "驳回 · 逼重查", "fail"
            else:
                outcome, tone = "低分硬放行", "warn"
            valens.append({
                "idx": len(valens),
                "turn": cur_turn,
                "kind": "step_done",
                "start": round(max(0.0, te - dur), 3),
                "end": round(te, 3),
                "dur_ms": round(dur * 1000.0, 1),
                "command": f'done "{claim}"',
                "value": prob,
                "threshold": thresh,
                "outcome": outcome,
                "tone": tone,
                "rule": "speculative_done" if spec else "post_check_done",
                "reason": f"阈值 {thresh:.2f}（{'同轮乐观' if spec else '看图复核'}）",
                "backend": d.get("backend") or run_meta.get("decider"),
                "raw": d,
                "trace": _match_valen_trace("step_done", abs_t, valen_traces),
            })
            turn_recon.setdefault(cur_turn, []).append({
                "t": round(te, 3),
                "kind": "done",
                "command": f'done "{claim}"',
                "ok": tone != "fail",
                "summary": f"Valen step_done={prob} → {outcome}",
            })
        elif k == "decider.grasp_secure":
            dur = float(d.get("latency_ms") or 0.0) / 1000.0
            prob = _f(d.get("probability"))
            holding = d.get("holding")
            if holding is False:
                outcome, tone = "遥测漏抓 · 打断", "fail"
            elif holding is True:
                outcome, tone = "仅拼反馈", "muted"
            elif prob is not None and prob < 0.30:
                outcome, tone = "视觉漏抓 · 打断", "fail"
            else:
                outcome, tone = "通过", "ok"
            valens.append({
                "idx": len(valens),
                "turn": cur_turn,
                "kind": "grasp_secure",
                "start": round(max(0.0, te - dur), 3),
                "end": round(te, 3),
                "dur_ms": round(dur * 1000.0, 1),
                "command": str(d.get("command") or "grip close"),
                "value": prob,
                "threshold": 0.30,
                "outcome": outcome,
                "tone": tone,
                "rule": f"holding={holding}",
                "reason": f"holding={holding}；仅 holding=None 且 p<0.30 打断",
                "backend": d.get("backend") or run_meta.get("decider"),
                "raw": d,
                "trace": _match_valen_trace("grasp_secure", abs_t, valen_traces),
            })
        elif k == "decider.post":
            dur = float(d.get("post_ms") or d.get("latency_ms") or 0.0) / 1000.0
            prob = _f(d.get("needs_replan"))
            hit = prob is not None and prob >= 0.80
            valens.append({
                "idx": len(valens),
                "turn": cur_turn,
                "kind": "needs_replan",
                "start": round(max(0.0, te - dur), 3),
                "end": round(te, 3),
                "dur_ms": round(dur * 1000.0, 1),
                "command": str(d.get("command") or ""),
                "value": prob,
                "threshold": 0.80,
                "outcome": "打断重规划" if hit else "继续",
                "tone": "fail" if hit else "ok",
                "rule": "post_exec_replan",
                "reason": "阈值 0.80",
                "backend": d.get("backend") or run_meta.get("decider"),
                "raw": d,
                "trace": _match_valen_trace("needs_replan", abs_t, valen_traces),
            })
        elif k == "safety.verdict" and d.get("risk_score") is not None and float(d.get("safety_ms") or 0.0) > 5.0:
            dur = float(d.get("safety_ms") or 0.0) / 1000.0
            rs = _f(d.get("risk_score"))
            high = rs is not None and rs >= 0.60
            valens.append({
                "idx": len(valens),
                "turn": cur_turn,
                "kind": "action_risk",
                "start": round(max(0.0, te - dur), 3),
                "end": round(te, 3),
                "dur_ms": round(dur * 1000.0, 1),
                "command": str(d.get("command") or ""),
                "value": rs,
                "threshold": 0.60,
                "outcome": "高分 · 不拦截" if high else "低分 · 记日志",
                "tone": "warn" if high else "muted",
                "rule": str(d.get("rule") or ""),
                "reason": str(d.get("reason") or "") + (f" · {d.get('target_label')}" if d.get("target_label") else ""),
                "backend": run_meta.get("decider") or "valen",
                "raw": d,
                "trace": _match_valen_trace("action_risk", abs_t, valen_traces),
            })
        elif k == "task.end":
            wall_s = max(wall_s, te)

    for grp in (perceps, turns, execs, valens):
        for it in grp:
            wall_s = max(wall_s, float(it.get("end") or 0.0))

    overlays = _collect_overlays(run_meta["id"], raw_summary, batch_dir, tag, turns, seq_to_rel)
    compact_events = [
        {"seq": e.get("seq"), "t": round(rel(e), 3), "kind": e.get("kind"), "data": e.get("data")}
        for e in events
    ]
    total_steps = max(_i(run_meta.get("steps")), (step_segs[-1]["s1"] if step_segs else 0))

    return {
        "wall_s": round(max(0.1, wall_s), 3),
        "total_steps": total_steps,
        "has_trace": bool(turn_traces or valen_traces),
        "task_start": task_start_data,
        "boot_percs": boot_percs,
        "perceps": perceps,
        "turns": turns,
        "execs": execs,
        "valens": valens,
        "step_segs": step_segs,
        "overlays": overlays,
        "events": compact_events,
    }


class RunStore:
    """Read-only index over one or more log roots and RoboDojo eval dirs."""

    def __init__(self, logs_dirs: list[Path], eval_dirs: list[Path]) -> None:
        self.logs_dirs = [p.expanduser() for p in logs_dirs]
        self.eval_dirs = [p.expanduser() for p in eval_dirs]

    def _iter_batch_dirs(self) -> list[tuple[str, Path]]:
        out: list[tuple[str, Path]] = []
        multi = len(self.logs_dirs) > 1
        for idx, root in enumerate(self.logs_dirs):
            if not root.is_dir():
                continue
            prefix = f"{root.parent.name}_" if (multi and idx > 0 and _safe(root.parent.name)) else ""
            # Flat layout: root itself contains *.summary.json or *events.jsonl
            has_flat = any(root.glob("*.summary.json")) or any(root.glob("*.events.jsonl"))
            if has_flat:
                out.append((f"{prefix}{root.name}", root))
            # Subdir layout: root/<batch>/
            for sub in sorted(root.iterdir()):
                if not sub.is_dir() or sub.name.startswith(".") or not _safe(sub.name):
                    continue
                if any(sub.glob("*.summary.json")) or any(sub.glob("*.events.jsonl")):
                    out.append((f"{prefix}{sub.name}", sub))
        return out

    def scan(self) -> dict[str, dict[str, Any]]:
        entries: dict[str, dict[str, Any]] = {}
        batches = self._iter_batch_dirs()
        single_batch = len(batches) == 1
        for batch, bdir in batches:
            seen: set[str] = set()
            for sp in sorted(bdir.glob("*.summary.json")):
                tag = sp.name[: -len(".summary.json")]
                if not _safe(tag):
                    continue
                seen.add(tag)
                try:
                    raw = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                ev_path = _find_events_path(bdir, tag)
                verdict = raw.get("verdict") if isinstance(raw.get("verdict"), dict) else {}
                task = str(raw.get("task") or verdict.get("task_name") or "")
                seed_raw = raw.get("seed") if raw.get("seed") is not None else verdict.get("eval_seed")
                if seed_raw is None:
                    ms = re.search(r"_s(\d+)(?:_|$)", tag)
                    seed = int(ms.group(1)) if ms else None
                else:
                    seed = _i(seed_raw)
                videos = _find_videos(self.eval_dirs, bdir, tag, task, seed, str(verdict.get("trial_id") or ""))
                run_id = tag if single_batch else f"{batch}__{tag}"
                meta = _normalize_run(
                    raw, run_id=run_id, batch=batch, tag=tag, batch_dir=bdir,
                    ev_path=ev_path, videos=videos, mtime=sp.stat().st_mtime, running=False,
                )
                entries[run_id] = {"meta": meta, "raw": raw, "batch_dir": bdir, "tag": tag, "ev_path": ev_path, "videos": videos}

            # Actively running episodes (events jsonl without summary yet)
            for ep in sorted(bdir.glob("*.events.jsonl")):
                name = ep.name
                tag = name[: -len(".summary.events.jsonl")] if name.endswith(".summary.events.jsonl") else name[: -len(".events.jsonl")]
                if tag in seen or not _safe(tag):
                    continue
                if ep.stat().st_size == 0:
                    continue
                seen.add(tag)
                run_id = tag if single_batch else f"{batch}__{tag}"
                meta = _normalize_run(
                    {}, run_id=run_id, batch=batch, tag=tag, batch_dir=bdir,
                    ev_path=ep, videos={}, mtime=ep.stat().st_mtime, running=True,
                )
                entries[run_id] = {"meta": meta, "raw": {}, "batch_dir": bdir, "tag": tag, "ev_path": ep, "videos": {}}
        return entries

    def list_runs(self) -> list[dict[str, Any]]:
        rows = [e["meta"] for e in self.scan().values()]
        rows.sort(key=lambda r: (
            0 if r["running"] else 1,
            str(r["batch"]),
            str(r["task"]),
            0 if r["success"] else 1,
            float(r["wall_s"] or 1e9),
        ))
        return rows


class ViewerServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], store: RunStore, web_dir: Path, cache_dir: Path, prefix: str) -> None:
        self.store = store
        self.web_dir = web_dir.resolve()
        self.cache_dir = cache_dir.resolve()
        self.prefix = prefix.rstrip("/")
        super().__init__(addr, ViewerHandler)


class ViewerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _strip_prefix(self, raw_path: str) -> str | None:
        srv: ViewerServer = self.server  # type: ignore[assignment]
        if not srv.prefix:
            return raw_path or "/"
        if raw_path == srv.prefix:
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", srv.prefix.rsplit("/", 1)[-1] + "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if raw_path.startswith(srv.prefix + "/"):
            return raw_path[len(srv.prefix):]
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        return None

    def _send_bytes(self, status: int, body: bytes, ctype: str, cache: str = "no-store", head_only: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _send_json(self, status: int, payload: Any, head_only: bool = False) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", head_only=head_only)

    def _send_file_range(self, path: Path, ctype: str, head_only: bool = False) -> None:
        size = path.stat().st_size
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        status = HTTPStatus.OK
        if rng and rng.startswith("bytes="):
            spec = rng[6:].split(",", 1)[0].strip()
            a, _, b = spec.partition("-")
            try:
                if a == "":
                    length = int(b)
                    start = max(0, size - length)
                else:
                    start = int(a)
                    end = int(b) if b else size - 1
                if start > end or start >= size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, size - 1)
                status = HTTPStatus.PARTIAL_CONTENT
            except ValueError:
                start, end = 0, size - 1
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "public, max-age=3600")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head_only:
            return
        try:
            with path.open("rb") as fh:
                fh.seek(start)
                rem = length
                while rem > 0:
                    chunk = fh.read(min(131072, rem))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_HEAD(self) -> None:
        self._handle(head_only=True)

    def do_GET(self) -> None:
        self._handle(head_only=False)

    def _handle(self, *, head_only: bool) -> None:
        srv: ViewerServer = self.server  # type: ignore[assignment]
        raw_path = unquote(urlsplit(self.path).path)
        path = self._strip_prefix(raw_path)
        if path is None:
            return
        try:
            if path in ("/", "/index.html"):
                fp = srv.web_dir / "index.html"
                if not fp.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html missing"}, head_only)
                    return
                self._send_bytes(HTTPStatus.OK, fp.read_bytes(), "text/html; charset=utf-8", cache="no-cache", head_only=head_only)
                return

            if path.count("/") == 1 and _safe(path[1:]):
                fp = srv.web_dir / path[1:]
                ctype = STATIC_MIME.get(fp.suffix.lower())
                if ctype and fp.is_file() and _within(fp, srv.web_dir):
                    self._send_bytes(HTTPStatus.OK, fp.read_bytes(), ctype, cache="no-cache", head_only=head_only)
                    return

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "ts": round(time.time(), 2)}, head_only)
                return

            if path == "/api/runs":
                self._send_json(HTTPStatus.OK, {"runs": srv.store.list_runs(), "baselines": BASELINES}, head_only)
                return

            if path.startswith("/api/run/"):
                run_id = path[len("/api/run/"):]
                if not _safe(run_id):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "invalid run id"}, head_only)
                    return
                entry = srv.store.scan().get(run_id)
                if entry is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"}, head_only)
                    return
                events = _read_events(entry["ev_path"])
                meta = dict(entry["meta"])
                tl = _build_timeline(meta, entry["raw"], events, entry["batch_dir"], entry["tag"])
                meta["has_trace"] = tl["has_trace"]
                self._send_json(HTTPStatus.OK, {"run": meta, "timeline": tl}, head_only)
                return

            if path.startswith("/api/asset/"):
                segs = path[len("/api/asset/"):].split("/")
                if len(segs) != 3:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "invalid asset path"}, head_only)
                    return
                run_id, kind, fname = segs
                low = fname.lower()
                if kind not in ("trace", "overlay") or not _safe(run_id) or not _safe(fname) or not low.endswith((".jpg", ".jpeg", ".png")):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "invalid asset"}, head_only)
                    return
                entry = srv.store.scan().get(run_id)
                if entry is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"}, head_only)
                    return
                sub = entry["batch_dir"] / (f"{entry['tag']}.trace" if kind == "trace" else f"{entry['tag']}.overlays")
                fp = sub / fname
                if not sub.is_dir() or not fp.is_file() or not _within(fp, sub):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "asset not found"}, head_only)
                    return
                ctype = "image/png" if low.endswith(".png") else "image/jpeg"
                self._send_bytes(HTTPStatus.OK, fp.read_bytes(), ctype, cache="public, max-age=3600", head_only=head_only)
                return

            if path.startswith("/api/video/"):
                segs = path[len("/api/video/"):].split("/")
                if len(segs) != 2:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "invalid video path"}, head_only)
                    return
                run_id, fname = segs
                if not _safe(run_id) or not _safe(fname) or not fname.endswith(".mp4"):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "invalid video"}, head_only)
                    return
                cam = fname[:-4]
                if cam.startswith("cam_"):
                    cam = cam[4:]
                if cam not in CAMS:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown camera"}, head_only)
                    return
                entry = srv.store.scan().get(run_id)
                if entry is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"}, head_only)
                    return
                src = entry["videos"].get(cam)
                if src is None or not src.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "video not found"}, head_only)
                    return
                allowed = any(_within(src, r) for r in (*srv.store.eval_dirs, *srv.store.logs_dirs))
                if not allowed:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "video outside allowed roots"}, head_only)
                    return
                served = _ensure_h264(src, srv.cache_dir, run_id, cam)
                self._send_file_range(served, "video/mp4", head_only=head_only)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route {path}"}, head_only)
        except Exception as exc:
            print(f"[viewer] internal error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal server error"}, head_only)


def _pick_cache_dir(logs_dirs: list[Path], explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    for ld in logs_dirs:
        if ld.is_dir() and os.access(ld, os.W_OK):
            return ld / ".video_cache"
    return Path(tempfile.gettempdir()) / "rua_flow_video_cache"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7873)
    p.add_argument("--prefix", default="", help="Optional URL mount prefix, e.g. /rua-flow")
    p.add_argument("--logs", action="append", default=None, help="Logs dir (repeatable; flat or batch subdirs)")
    p.add_argument("--eval-dir", action="append", default=None, help="RoboDojo eval_result/RoboDojo dir (repeatable)")
    p.add_argument("--web", default=str(DEFAULT_WEB_DIR), help="Static web assets directory")
    p.add_argument("--cache-dir", default=None, help="Cache directory for remuxed .tmp.mp4 videos")
    args = p.parse_args(argv)

    logs_dirs = [Path(x) for x in args.logs] if args.logs else [DEFAULT_LOGS_DIR]
    eval_dirs = [Path(x) for x in args.eval_dir] if args.eval_dir else _default_eval_dirs()
    cache_dir = _pick_cache_dir(logs_dirs, args.cache_dir)
    store = RunStore(logs_dirs, eval_dirs)
    srv = ViewerServer((args.host, args.port), store, Path(args.web), cache_dir, args.prefix)

    def _stop(*_a: object) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    pref = args.prefix.rstrip("/")
    print(f"[viewer] http://{args.host}:{args.port}{pref}/  logs={[str(d) for d in logs_dirs]}", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
