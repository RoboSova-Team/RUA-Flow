"""Minimal headless HTTP control server for RUA-Flow (stdlib ThreadingHTTPServer)."""

from __future__ import annotations

import hmac
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ._vendor.freefall.config import _is_loopback, check_base_url
from .env import env_bool, env_opt
from .redact import redact_text as redact
from .session import RUASession


class _Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        addr: tuple[str, int],
        session: RUASession,
        *,
        auth_token: str | None = None,
        allow_base_url_override: bool = False,
    ) -> None:
        self.session = session
        self.auth_token = auth_token
        self.allow_base_url_override = allow_base_url_override
        super().__init__(addr, _Handler)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    @property
    def session(self) -> RUASession:
        return self.server.session  # type: ignore[attr-defined]

    def _send_bytes(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: Any, extra: dict[str, str] | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", extra=extra)

    def _require_auth(self) -> bool:
        token = getattr(self.server, "auth_token", None)
        if not token:
            return True
        auth = (self.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            presented = auth[7:].strip()
            if hmac.compare_digest(presented, token):
                return True
        self._send_json(
            HTTPStatus.UNAUTHORIZED,
            {"error": "unauthorized"},
            extra={"WWW-Authenticate": "Bearer"},
        )
        return False

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        if length > 25 * 1024 * 1024:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        parts = urlsplit(self.path)
        path = parts.path
        qs = parse_qs(parts.query)
        try:
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "backend": self.session.backend.kind})
                return
            if not self._require_auth():
                return
            if path == "/api/state":
                self._send_json(HTTPStatus.OK, self.session.state_dict())
                return
            if path == "/api/observe":
                cam = (qs.get("cam") or [self.session.profile.primary_cam])[0]
                include_image = (qs.get("image") or ["1"])[0] not in ("0", "false")
                include_all = (qs.get("all") or ["0"])[0] in ("1", "true")
                self._send_json(HTTPStatus.OK, self.session.observe(cam=cam, include_image=include_image, include_all=include_all))
                return
            if path == "/api/events":
                since = int((qs.get("since") or ["0"])[0])
                self._send_json(HTTPStatus.OK, {"events": self.session.events_since(since)})
                return
            if path.startswith("/api/frame/"):
                cam = path[len("/api/frame/") :].removesuffix(".jpg")
                frame = self.session.backend.latest_frame(cam)
                if frame is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"no frame for {cam!r}"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    frame.jpeg,
                    "image/jpeg",
                    {"X-Frame-Seq": str(frame.seq), "X-Frame-Changed": "1" if frame.changed else "0"},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route {path}"})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": redact(str(exc))})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if not self._require_auth():
            return
        try:
            body = self._read_json()
            if path == "/api/run_task":
                raw_mt = body.get("max_turns")
                raw_ms = body.get("max_seconds")
                res = self.session.call_sync(
                    self.session.start_task(
                        str(body.get("text") or ""),
                        mode=body.get("mode"),
                        provider=body.get("provider"),
                        decider=body.get("decider"),
                        max_turns=None if raw_mt in (None, "") else int(raw_mt),
                        max_seconds=None if raw_ms in (None, "") else float(raw_ms),
                    ),
                    timeout=15.0,
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if path == "/api/act":
                lines = body.get("lines")
                if isinstance(lines, str):
                    lines = lines.splitlines()
                if not isinstance(lines, list):
                    raise ValueError("lines must be a list of command strings")
                res = self.session.call_sync(self.session.act([str(x) for x in lines]), timeout=180.0)
                self._send_json(HTTPStatus.OK, {"results": res})
                return
            if path == "/api/decide":
                questions = body.get("questions")
                if not isinstance(questions, list):
                    raise ValueError("questions must be a list")
                res = self.session.call_sync(
                    self.session.decide(
                        questions,
                        text=str(body.get("text") or ""),
                        cam=str(body.get("cam") or self.session.profile.primary_cam),
                    ),
                    timeout=30.0,
                )
                self._send_json(HTTPStatus.OK, {"answers": res})
                return
            if path == "/api/mode":
                res = self.session.call_sync(self.session.set_mode(str(body.get("mode") or "")), timeout=5.0)
                self._send_json(HTTPStatus.OK, res)
                return
            if path == "/api/config":
                raw_mt = body.get("max_turns")
                raw_ms = body.get("max_seconds")
                req_base_url = body.get("base_url")
                if req_base_url is not None:
                    if not getattr(self.server, "allow_base_url_override", False):
                        raise ValueError("base_url override via HTTP is disabled; set RUA_FLOW_ALLOW_API_BASE_URL=1 to enable")
                    if str(req_base_url).strip():
                        check_base_url("api", str(req_base_url).strip())
                res = self.session.call_sync(
                    self.session.update_config(
                        provider=body.get("provider"),
                        decider=body.get("decider"),
                        base_url=req_base_url,
                        reasoning_effort=body.get("reasoning_effort"),
                        max_turns=None if raw_mt in (None, "") else int(raw_mt),
                        max_seconds=None if raw_ms in (None, "") else float(raw_ms),
                    ),
                    timeout=5.0,
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if path == "/api/stop":
                res = self.session.call_sync(
                    self.session.stop(str(body.get("reason") or "stopped via API")),
                    timeout=5.0,
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if path == "/api/resume":
                res = self.session.call_sync(self.session.resume(), timeout=5.0)
                self._send_json(HTTPStatus.OK, res)
                return
            if path == "/api/finish":
                res = self.session.call_sync(self.session.finish_episode(), timeout=15.0)
                self._send_json(HTTPStatus.OK, res)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route {path}"})
        except (ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": redact(str(exc))})
        except RuntimeError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": redact(str(exc))})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": redact(str(exc))})


class ControlServer:
    def __init__(
        self,
        session: RUASession,
        host: str = "127.0.0.1",
        port: int = 18765,
        *,
        auth_token: str | None = None,
        allow_base_url_override: bool | None = None,
    ) -> None:
        effective_token = env_opt("API_TOKEN") if auth_token is None else (auth_token.strip() or None)
        if not _is_loopback(host) and not effective_token and not env_bool("ALLOW_UNAUTHENTICATED_REMOTE", False):
            raise ValueError(
                f"Refusing to bind ControlServer to non-loopback host {host!r} without auth_token / RUA_FLOW_API_TOKEN "
                "(set RUA_FLOW_ALLOW_UNAUTHENTICATED_REMOTE=1 only on a trusted isolated network)"
            )
        effective_base_override = (
            env_bool("ALLOW_API_BASE_URL", False) if allow_base_url_override is None else bool(allow_base_url_override)
        )
        self.session = session
        self.host = host
        self.port = port
        self.auth_token = effective_token
        self.allow_base_url_override = effective_base_override
        self._httpd = _Server(
            (host, port),
            session,
            auth_token=effective_token,
            allow_base_url_override=effective_base_override,
        )
        self.port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start_background(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="rua-flow-http", daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
