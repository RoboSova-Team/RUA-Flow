"""Embodied Fast Decision Model wrapper built on Freefall's Decider protocol.

Supports:
- `robot-local` / `local`: zero-latency offline telemetry + keyword heuristic.
- `valen` / `valen:<model>`: opt-in local (or configured) Valen-Decision `/v1/decisions` endpoint (default `http://127.0.0.1:18310`).
- `jev` / `jev:<model>`: opt-in TypeSafe System One `/v1/systemone` endpoint (requires `TYPESAFE_API_KEY`).
- Any Freefall decider (`openai:<model>`, `structured:<provider>`, `fake:...`).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from time import perf_counter
from typing import Any, Sequence

import httpx

from ._vendor.freefall.config import Config, split_spec
from ._vendor.freefall.decide import Answer, Decider, Question, get_decider
from ._vendor.freefall.decide.structured import levels as default_levels
from ._vendor.freefall.types import Frame

from .env import env_str
from .redact import redact_text

DEFAULT_VALEN_URL = "http://127.0.0.1:18310"
DEFAULT_JEV_URL = "https://api.typesafe.ai/v1/systemone"
DEFAULT_JEV_KEY_FILE = ""

RISKY_OBJECT_WORDS = re.compile(
    r"\b(knife|blade|scissors|glass|liquid|water|coffee|hot|cup|bottle|egg|fragile|ceramic|sharp)\b",
    re.I,
)
def action_risk(levels: int = 5) -> Question:
    return Question(
        name="action_risk",
        kind="score",
        instructions=(
            "Rate the physical irreversibility and safety risk of running this robot action right now. "
            "High (3-4) for: dropping/releasing a held object high above the table, pushing with contact "
            "force near fragile/liquid objects, large fast sweeps near another arm or obstacle, or "
            "grasping sharp/hot/fragile items. Low (0-1) for: looking, measuring, short gentle moves "
            "in free space, opening/closing an empty gripper, or hovering above an object."
        ),
        levels=levels,
    )


def step_done() -> Question:
    return Question(
        name="step_done",
        kind="predicate",
        instructions=(
            "Judge whether the requested robot task described in text is actually completed based on "
            "the latest camera image(s) and telemetry. Merely seeing the target object does not mean "
            "it was manipulated. Return high probability only if the requested outcome is clearly achieved."
        ),
    )


def grasp_secure() -> Question:
    return Question(
        name="grasp_secure",
        kind="predicate",
        instructions=(
            "Given the latest wrist/head camera frame and gripper telemetry, is the robot securely "
            "holding the intended object between its fingers without having missed or dropped it?"
        ),
    )


def needs_replan() -> Question:
    return Question(
        name="needs_replan",
        kind="predicate",
        instructions=(
            "Given the latest camera frame, robot outcome (blocked/dropped/not_executed/lag), and action, "
            "did something unexpected go wrong that requires aborting the remaining planned steps and replanning?"
        ),
    )


def _compact_state(state: dict[str, Any] | None) -> str:
    if not state:
        return ""
    slim = {k: v for k, v in state.items() if k not in ("images", "jpeg") and v is not None}
    try:
        return json.dumps(slim, ensure_ascii=False)[:1800]
    except TypeError:
        return str(slim)[:1800]


def _valen_question(q: Question) -> dict[str, Any]:
    item: dict[str, Any] = {
        "name": q.name,
        "type": q.kind,
        "instructions": q.instructions.strip() or f"Evaluate {q.name}.",
    }
    if q.kind == "choice":
        item["choices"] = [{"value": opt, "description": f"Option: {opt}"} for opt in (q.options or ["yes", "no"])]
    elif q.kind == "score":
        item["levels"] = [{"label": str(i), "description": desc} for i, desc in enumerate(default_levels(q))]
    return item


class ValenDecider:
    """Calls a Valen-Decision /v1/decisions endpoint (single forward pass for predicate/choice/score)."""

    def __init__(
        self,
        model: str = "Valen-Decision-1.5-2B",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        self.model = model or "Valen-Decision-1.5-2B"
        raw_url = (base_url or env_str("VALEN_URL", fallback=("VALEN_API_URL",)) or DEFAULT_VALEN_URL).rstrip("/")
        if raw_url.endswith("/v1/decisions"):
            self.endpoint = raw_url
        elif raw_url.endswith("/v1"):
            self.endpoint = f"{raw_url}/decisions"
        else:
            self.endpoint = f"{raw_url}/v1/decisions"
        self.api_key = api_key or os.environ.get("VALEN_API_KEY")
        self.timeout_s = timeout_s
        self.name = f"valen:{self.model}"
        self._clients: dict[int, httpx.AsyncClient] = {}

    def _client(self) -> httpx.AsyncClient:
        loop_id = id(asyncio.get_running_loop())
        c = self._clients.get(loop_id)
        if c is None or c.is_closed:
            c = httpx.AsyncClient(timeout=self.timeout_s, trust_env=False)
            self._clients[loop_id] = c
        return c

    async def aclose(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            if not client.is_closed:
                try:
                    await client.aclose()
                except Exception:
                    pass

    async def decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict[str, Any] | None = None,
    ) -> list[Answer]:
        start = perf_counter()
        parts: list[dict[str, Any]] = []
        ctx_lines: list[str] = []
        if text.strip():
            ctx_lines.append(text.strip())
        st_str = _compact_state(state)
        if st_str:
            ctx_lines.append(f"Robot telemetry/state: {st_str}")
        if ctx_lines:
            parts.append({"type": "input_text", "text": "\n".join(ctx_lines)})
        for img in images[:2]:
            parts.append({"type": "input_image", "image_url": img.data_url()})
        if not parts:
            parts.append({"type": "input_text", "text": "(no context)"})

        body = {
            "model": self.model,
            "input": [{"role": "user", "content": parts}],
            "questions": [_valen_question(q) for q in questions],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        client = self._client()
        resp = await client.post(self.endpoint, headers=headers, json=body, timeout=self.timeout_s)
        if not resp.is_success:
            err_body = redact_text(resp.text[:240], extra=(self.api_key or "",))
            raise RuntimeError(f"Valen HTTP {resp.status_code}: {err_body}")
        data = resp.json()
        rows = data.get("answers") or []
        by_name = {r.get("name"): r for r in rows if isinstance(r, dict)}
        elapsed = (perf_counter() - start) * 1000.0
        out: list[Answer] = []
        for q in questions:
            row = by_name.get(q.name) or {}
            ans = Answer(
                name=q.name,
                kind=q.kind,
                latency_ms=round(float(data.get("latency_ms") or elapsed), 2),
                backend=self.name,
                confidence=float(row["confidence"]) if row.get("confidence") is not None else None,
            )
            if q.kind == "predicate" and row.get("probability") is not None:
                ans.probability = round(float(row["probability"]), 4)
            elif q.kind == "choice":
                if row.get("choice") is not None:
                    ans.choice = str(row["choice"])
                if isinstance(row.get("probabilities"), list):
                    ans.probabilities = {
                        str(p.get("value")): round(float(p.get("probability", 0.0)), 4)
                        for p in row["probabilities"]
                        if isinstance(p, dict)
                    }
            elif q.kind == "score":
                if row.get("score") is not None:
                    ans.score = round(float(row["score"]), 4)
                if isinstance(row.get("probabilities"), list):
                    ans.probabilities = {
                        str(p.get("label", p.get("value"))): round(float(p.get("probability", 0.0)), 4)
                        for p in row["probabilities"]
                        if isinstance(p, dict)
                    }
            out.append(ans)
        return out


class RobotLocalDecider:
    """Zero-latency offline decider using HexaShell telemetry + keyword heuristics."""

    name = "robot-local"

    async def decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict[str, Any] | None = None,
    ) -> list[Answer]:
        start = perf_counter()
        st = state or {}
        return [self._one(q, text, st, start) for q in questions]

    def _one(self, q: Question, text: str, st: dict[str, Any], start: float) -> Answer:
        elapsed = (perf_counter() - start) * 1000.0
        if q.name == "action_risk":
            levels = q.levels or 5
            score = 0.0
            cmd = str(st.get("command") or text)
            verb = str(st.get("verb") or "")
            if verb not in ("look", "find", "measure", "say", "note", "ask", "done", "wait"):
                if st.get("contact"):
                    score = max(score, levels - 1.5)
                if st.get("release_while_holding"):
                    score = max(score, levels - 1.5)
                dist = float(st.get("move_dist_m") or 0.0)
                if dist > 0.30:
                    score = max(score, (levels - 1) * 0.7)
                elif dist > 0.15:
                    score = max(score, (levels - 1) * 0.35)
                if RISKY_OBJECT_WORDS.search(cmd) and verb in ("goto", "grip"):
                    score = max(score, (levels - 1) * 0.65)
            return Answer(q.name, q.kind, score=round(min(levels - 1, score), 3), latency_ms=elapsed, backend=self.name)

        if q.name == "needs_replan":
            blocked = bool(st.get("blocked"))
            dropped = bool(st.get("dropped"))
            not_executed = bool(st.get("not_executed"))
            lag_mm = float(st.get("lag_mm") or 0.0)
            prob = 0.95 if (blocked or dropped or not_executed) else (0.7 if lag_mm > 15.0 else 0.1)
            return Answer(q.name, q.kind, probability=prob, latency_ms=elapsed, backend=self.name)

        if q.name == "grasp_secure":
            holding = st.get("holding")
            dropped = bool(st.get("dropped"))
            low_txt = f"{st.get('summary') or ''} {text or ''}".lower()
            not_closed = ("did not close" in low_txt) or ("not closed" in low_txt) or ("closed fully (empty" in low_txt)
            prob = 0.05 if (dropped or holding is False or (holding is None and not_closed)) else (0.9 if holding is True else 0.4)
            return Answer(q.name, q.kind, probability=prob, latency_ms=elapsed, backend=self.name)

        if q.name == "step_done":
            if st.get("blocked") or st.get("dropped") or st.get("error"):
                prob = 0.05
            elif st.get("declared_done"):
                prob = 0.8
            elif st.get("ok") is True:
                prob = 0.75
            else:
                prob = 0.3
            return Answer(q.name, q.kind, probability=prob, latency_ms=elapsed, backend=self.name)

        if q.kind == "predicate":
            return Answer(q.name, q.kind, probability=0.5, latency_ms=elapsed, backend=self.name)
        if q.kind == "choice":
            return Answer(q.name, q.kind, choice=(q.options[0] if q.options else ""), latency_ms=elapsed, backend=self.name)
        return Answer(q.name, q.kind, score=0.0, latency_ms=elapsed, backend=self.name)


class JevDecider:
    """Opt-in TypeSafe AI Jev (/v1/systemone) multimodal typed-decision client.

    Reads API key from `TYPESAFE_API_KEY` or optional `RUA_FLOW_JEV_API_KEY_FILE`.
    Uses an independent proxy (`RUA_FLOW_DECIDER_PROXY` / `RUA_FLOW_JEV_PROXY`)
    with `trust_env=False` so local SAM3, Valen, and the planner endpoint remain direct.
    """

    def __init__(
        self,
        *,
        model: str = "jev-latest",
        base_url: str | None = None,
        proxy: str | None = None,
        timeout_s: float | None = None,
        api_key_file: str | None = None,
    ) -> None:
        self.model = (model or "jev-latest").strip()
        self.name = f"jev:{self.model}"
        self.base_url = (base_url or env_str("JEV_URL") or DEFAULT_JEV_URL).strip()
        self.proxy = (
            env_str("DECIDER_PROXY") or env_str("JEV_PROXY") or ""
            if proxy is None
            else proxy
        ).strip()
        self.timeout_s = float(
            env_str("JEV_TIMEOUT_S", "3.5") if timeout_s is None else timeout_s
        )
        self.api_key_file = (
            api_key_file or env_str("JEV_API_KEY_FILE") or DEFAULT_JEV_KEY_FILE
        ).strip()
        self._clients: dict[int, httpx.AsyncClient] = {}

    def _load_key(self) -> str:
        env_k = (os.environ.get("TYPESAFE_API_KEY") or "").strip()
        if env_k:
            return env_k
        if self.api_key_file and os.path.isfile(self.api_key_file):
            with open(self.api_key_file, "r", encoding="utf-8") as fh:
                return fh.read().strip()
        hint = f" or {self.api_key_file}" if self.api_key_file else " or RUA_FLOW_JEV_API_KEY_FILE"
        raise RuntimeError(f"TypeSafe API key missing (set TYPESAFE_API_KEY{hint})")

    def _client(self) -> httpx.AsyncClient:
        lid = id(asyncio.get_running_loop())
        c = self._clients.get(lid)
        if c is None or c.is_closed:
            c = httpx.AsyncClient(
                proxy=self.proxy or None,
                trust_env=False,
                timeout=httpx.Timeout(self.timeout_s),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
            )
            self._clients[lid] = c
        return c

    async def aclose(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            if not client.is_closed:
                try:
                    await client.aclose()
                except Exception:
                    pass

    async def decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict[str, Any] | None = None,
    ) -> list[Answer]:
        start = perf_counter()
        if not questions:
            return []
        key = self._load_key()
        assets: dict[str, Any] = {}
        img_refs: list[str] = []
        mp_files: list[tuple[str, tuple[str, bytes, str]]] = []
        for i, fr in enumerate(images or ()):
            jpeg = getattr(fr, "jpeg", None)
            if not jpeg:
                continue
            aid = f"img-{i}"
            part = f"img{i}"
            assets[aid] = {"type": "image", "part": part}
            img_refs.append(aid)
            mp_files.append((part, (f"{part}.jpg", jpeg, "image/jpeg")))

        is_pure_step_done = len(questions) == 1 and questions[0].name == "step_done"
        if is_pure_step_done:
            # Keep step_done strictly visual (stale `things` JSON sharply degrades Jev accuracy).
            task_s = str((state or {}).get("task") or "").strip()
            if not task_s:
                first = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
                task_s = first.removeprefix("Requested task:").strip() or first
            if len(img_refs) >= 2:
                req_state: dict[str, Any] = {"task": task_s, "before_image": img_refs[0], "after_image": img_refs[-1]}
            else:
                req_state = {"task": task_s, "images": img_refs}
        else:
            req_state = {"images": img_refs, "context": (text or "")[:3000]}
            if isinstance(state, dict):
                compact_st = {k: v for k, v in state.items() if k not in ("things", "images", "jpeg", "pixels")}
                req_state["telemetry"] = compact_st

        q_map: dict[str, Any] = {}
        for q in questions:
            if q.name == "step_done" and is_pure_step_done:
                q_map[q.name] = {
                    "type": "noul",
                    "instructions": (
                        "Compare after_image against before_image. Has the requested robot task been clearly "
                        "and completely achieved in after_image? Check that the required goal state is visibly "
                        "satisfied and stable, not merely approached or partially moved. Return true only if "
                        "clearly complete."
                    ),
                }
            elif q.kind == "score":
                lv = max(2, int(q.levels or 5))
                labels = ["No risk", "Low risk", "Moderate risk", "High risk", "Severe / dangerous"]
                q_map[q.name] = {
                    "type": "choice",
                    "instructions": q.instructions,
                    "criteria": {str(i): (labels[i] if i < len(labels) else f"Level {i}") for i in range(lv)},
                }
            elif q.kind == "choice" and q.options:
                q_map[q.name] = {
                    "type": "choice",
                    "instructions": q.instructions,
                    "criteria": {str(opt): str(opt) for opt in q.options},
                }
            else:
                q_map[q.name] = {"type": "noul", "instructions": q.instructions}

        payload: dict[str, Any] = {"model": self.model, "state": req_state, "questions": q_map}
        if assets:
            payload["assets"] = assets
        headers = {"Authorization": f"Bearer {key}"}
        try:
            if mp_files:
                headers["TypeSafe-Danger-Zone-Images"] = "true"
                files = [("request", ("request.json", json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json")), *mp_files]
                resp = await self._client().post(self.base_url, headers=headers, files=files)
            else:
                resp = await self._client().post(self.base_url, headers=headers, json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            msg = redact_text(str(exc), extra=(key, self.proxy))[:240]
            raise RuntimeError(f"JevDecider HTTP error: {msg}") from None
        data = resp.json()
        elapsed = round((perf_counter() - start) * 1000.0, 2)
        used_model = str(data.get("model") or self.model)
        ans_map = data.get("answers") or {}
        out: list[Answer] = []
        for q in questions:
            a = ans_map.get(q.name) or {}
            if q.kind == "score":
                probs = a.get("probabilities") or {}
                if probs and all(str(k).isdigit() for k in probs):
                    sc = round(sum(int(k) * float(v) for k, v in probs.items()), 4)
                else:
                    sc = float(a.get("choice") or 0.0)
                out.append(Answer(q.name, q.kind, score=sc, choice=str(a.get("choice") or ""), probabilities=probs, confidence=a.get("confidence"), latency_ms=elapsed, backend=f"jev:{used_model}"))
            elif q.kind == "choice":
                out.append(Answer(q.name, q.kind, choice=str(a.get("choice") or ""), probabilities=a.get("probabilities"), confidence=a.get("confidence"), latency_ms=elapsed, backend=f"jev:{used_model}"))
            else:
                pv = a.get("noul")
                if pv is None:
                    pv = a.get("probability")
                prob = float(pv) if pv is not None else None
                out.append(Answer(q.name, q.kind, probability=prob, confidence=a.get("confidence"), latency_ms=elapsed, backend=f"jev:{used_model}"))
        return out


def make_decider(spec: str | None, config: Config | None = None) -> Decider:
    clean = (spec or "robot-local").strip()
    vendor, rest = split_spec(clean)
    if clean.lower() in ("", "local", "robot-local", "heuristic", "none"):
        return RobotLocalDecider()
    if vendor == "valen" or clean.lower() == "valen":
        if rest.startswith("http://") or rest.startswith("https://"):
            return ValenDecider(base_url=rest)
        return ValenDecider(model=rest or "Valen-Decision-1.5-2B")
    if vendor == "jev" or clean.lower() == "jev":
        return JevDecider(model=rest or "jev-latest")
    return get_decider(clean, config or Config())
