"""Local OpenAI-Decisions-compatible HTTP server wrapping Valen-Team/Valen-Decision-1.5-2B.

Uses Python stdlib ThreadingHTTPServer (zero web framework dependencies) and serves on GPU 0,
port 18310 by default. Note: `AutoModel.from_pretrained(..., trust_remote_code=True)` is required
by the upstream Valen-Decision model class — only load trusted local checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import torch
from transformers import AutoModel


MAX_BODY_BYTES = 25 * 1024 * 1024


class _ValenHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], state: dict[str, Any]) -> None:
        self.state = state
        super().__init__(addr, _Handler)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if urlsplit(self.path).path != "/health":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        st = self.server.state  # type: ignore[attr-defined]
        device = st["device"]
        mem_mb = None
        gpu_name = None
        if device.startswith("cuda") and torch.cuda.is_available():
            idx = torch.cuda.current_device()
            mem_mb = round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 1)
            gpu_name = torch.cuda.get_device_name(idx)
        reqs = st["requests"]
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": st["model"] is not None,
                "model": Path(st["model_path"]).name,
                "device": device,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "gpu_name": gpu_name,
                "torch_alloc_mb": mem_mb,
                "requests": reqs,
                "errors": st["errors"],
                "avg_latency_ms": round(st["total_ms"] / reqs, 1) if reqs else 0.0,
                "uptime_s": round(time.time() - st["started_at"], 1),
                "pid": os.getpid(),
            },
        )

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/v1/decisions":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        st = self.server.state  # type: ignore[attr-defined]
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
            return
        if length < 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"request body exceeds {MAX_BODY_BYTES} bytes"},
            )
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {exc}"})
            return
        if not isinstance(body, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "request body must be a JSON object"})
            return
        try:
            device = st["device"]
            with st["lock"]:
                t_start = time.perf_counter()
                res = st["model"].predict(body)
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                st["requests"] += 1
                st["total_ms"] += elapsed_ms
            if isinstance(res, dict):
                res = dict(res)
                res["latency_ms"] = round(elapsed_ms, 2)
            self._send_json(HTTPStatus.OK, res)
        except ValueError as exc:
            st["errors"] += 1
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            st["errors"] += 1
            print(f"[valen] internal error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"internal server error ({type(exc).__name__})"})


def main() -> None:
    p = argparse.ArgumentParser(description="Serve Valen-Decision-1.5-2B on /v1/decisions")
    p.add_argument(
        "--model",
        default=os.environ.get(
            "VALEN_MODEL_PATH",
            str(Path(__file__).resolve().parents[2] / "models" / "Valen-Decision-1.5-2B"),
        ),
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18310)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--pid-file", default="")
    args = p.parse_args()

    if args.pid_file:
        pf = Path(args.pid_file)
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(str(os.getpid()), encoding="utf-8")

    print(f"[valen] loading {args.model} on {args.device} (attn={args.attn})...", flush=True)
    t0 = time.perf_counter()
    model = (
        AutoModel.from_pretrained(
            args.model,
            trust_remote_code=True,
            dtype="auto",
            attn_implementation=args.attn,
        )
        .to(args.device)
        .eval()
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    _ = model.predict(
        {
            "input": "Warmup check.",
            "questions": [{"name": "ok", "type": "predicate", "instructions": "Is this a warmup message?"}],
        }
    )
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"[valen] ready in {time.perf_counter() - t0:.2f}s (device={args.device})", flush=True)

    state: dict[str, Any] = {
        "model": model,
        "model_path": args.model,
        "device": args.device,
        "started_at": time.time(),
        "requests": 0,
        "errors": 0,
        "total_ms": 0.0,
        "lock": threading.Lock(),
    }
    httpd = _ValenHTTPServer((args.host, args.port), state)
    print(f"[valen] listening on http://{args.host}:{args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
