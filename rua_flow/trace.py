"""Opt-in I/O trace recorder (enabled only when RUA_FLOW_TRACE_DIR is set)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from .env import env_str
from typing import Any, Sequence

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_valen_lock = threading.Lock()
_valen_seq = 0


def get_trace_dir() -> Path | None:
    raw = env_str("TRACE_DIR").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return p


def safe_name(s: str, default: str = "img") -> str:
    cleaned = _SAFE_RE.sub("_", (s or "").strip()).strip("._")
    return cleaned[:40] or default


def save_frames(trace_dir: Path, prefix: str, images: Sequence[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, f in enumerate(images or ()):
        jpeg = getattr(f, "jpeg", None)
        if not jpeg:
            continue
        label = str(getattr(f, "label", "") or f"cam{i}")
        fname = f"{prefix}_img{i}_{safe_name(label)}.jpg"
        try:
            (trace_dir / fname).write_bytes(jpeg)
            out.append({
                "file": fname,
                "label": label,
                "width": int(getattr(f, "width", 0) or 0),
                "height": int(getattr(f, "height", 0) or 0),
                "bytes": len(jpeg),
            })
        except OSError:
            pass
    return out


def _json_safe(obj: Any, *, depth: int = 0) -> Any:
    if depth > 6:
        return str(obj)[:300]
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj if len(obj) <= 20000 else obj[:20000] + f"... [+{len(obj) - 20000} chars]"
    if isinstance(obj, bytes):
        return f"<bytes:{len(obj)}>"
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, depth=depth + 1) for k, v in obj.items() if str(k) not in ("jpeg", "pixels")}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, depth=depth + 1) for v in obj[:200]]
    return str(obj)[:300]


def write_json(trace_dir: Path, filename: str, payload: dict[str, Any]) -> None:
    try:
        dst = trace_dir / filename
        tmp = trace_dir / f".{filename}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(dst)
    except OSError:
        pass


class TracingDecider:
    """Transparent wrapper around a Decider that logs full inputs, images, and outputs."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    @property
    def name(self) -> str:
        return str(getattr(self.inner, "name", type(self.inner).__name__))

    async def decide(
        self,
        questions: list[Any],
        *,
        text: str = "",
        images: Sequence[Any] = (),
        state: dict[str, Any] | None = None,
    ) -> list[Any]:
        global _valen_seq
        t_dir = get_trace_dir()
        if t_dir is None:
            return await self.inner.decide(questions, text=text, images=images, state=state)
        with _valen_lock:
            _valen_seq += 1
            seq = _valen_seq
        t0 = time.time()
        saved_imgs = save_frames(t_dir, f"valen_{seq:04d}", images)
        q_rows = [
            {
                "name": getattr(q, "name", ""),
                "kind": getattr(q, "kind", ""),
                "instructions": getattr(q, "instructions", ""),
                "options": getattr(q, "options", None),
                "levels": getattr(q, "levels", None),
            }
            for q in (questions or ())
        ]
        clean_state = (
            {k: v for k, v in state.items() if str(k) not in ("images", "jpeg", "pixels")}
            if isinstance(state, dict)
            else state
        )
        record: dict[str, Any] = {
            "seq": seq,
            "t_start": round(t0, 3),
            "backend": self.name,
            "questions": q_rows,
            "text": text,
            "state": clean_state,
            "images": saved_imgs,
        }
        try:
            answers = await self.inner.decide(questions, text=text, images=images, state=state)
            record["t_end"] = round(time.time(), 3)
            record["elapsed_ms"] = round((record["t_end"] - t0) * 1000.0, 2)
            record["answers"] = [
                {
                    "name": getattr(a, "name", ""),
                    "kind": getattr(a, "kind", ""),
                    "probability": getattr(a, "probability", None),
                    "choice": getattr(a, "choice", None),
                    "score": getattr(a, "score", None),
                    "probabilities": getattr(a, "probabilities", None),
                    "confidence": getattr(a, "confidence", None),
                    "latency_ms": getattr(a, "latency_ms", None),
                    "backend": getattr(a, "backend", None),
                }
                for a in (answers or ())
            ]
            write_json(t_dir, f"valen_{seq:04d}.json", record)
            return answers
        except Exception as exc:
            record["t_end"] = round(time.time(), 3)
            record["elapsed_ms"] = round((record["t_end"] - t0) * 1000.0, 2)
            record["error"] = str(exc)[:400]
            write_json(t_dir, f"valen_{seq:04d}.json", record)
            raise


def maybe_wrap_decider(decider: Any) -> Any:
    if isinstance(decider, TracingDecider):
        return decider
    return TracingDecider(decider) if get_trace_dir() is not None else decider
