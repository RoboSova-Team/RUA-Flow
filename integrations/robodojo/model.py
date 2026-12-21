"""XPolicyLab entry point for RUAFlow (runs inside the hexashell policy server)."""

from __future__ import annotations

import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from XPolicyLab.model_template import ModelTemplate  # noqa: E402

from rua_flow.backend import HexaShellBackend  # noqa: E402
from rua_flow.env import env_bool, env_opt, env_raw, env_str  # noqa: E402
from rua_flow.redact import redact_text, redact_url  # noqa: E402
from rua_flow.safety import RobotKillSwitch  # noqa: E402
from rua_flow.server import ControlServer  # noqa: E402
from rua_flow.session import RUASession  # noqa: E402
from hexashell.state import STATUS_KEY  # noqa: E402
from hexashell.xpl.adapter import hold_still  # noqa: E402
from hexashell.xpl.bridge import Bridge  # noqa: E402


class Model(ModelTemplate):
    """Bridges RoboDojo's XPolicyLab WS loop to a headless RUA-Flow session."""

    def __init__(self, deploy_cfg: dict[str, Any]):
        super().__init__()
        self.cfg = dict(deploy_cfg or {})
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
        self.poll_s = float(self.cfg.get("poll_s") or 10.0)
        self.auto_start = env_bool("AUTO_START", bool(self.cfg.get("auto_start", False)))
        self.auto_finish = env_bool("AUTO_FINISH", False)
        self.last_obs: dict[str, Any] = {}
        self.bridge = Bridge(self.poll_s)
        self._attached = False
        self._attach_lock = threading.Lock()

        provider = env_str("PROVIDER") or str(self.cfg.get("provider") or "demo")
        env_effort = env_raw("REASONING_EFFORT")
        reasoning_effort = (env_effort if env_effort is not None else str(self.cfg.get("reasoning_effort") or "")).strip()
        decider = env_str("DECIDER") or str(self.cfg.get("decider") or "robot-local")
        mode = env_str("MODE") or str(self.cfg.get("mode") or "live")
        max_turns = int(
            env_str("MAX_TURNS", fallback=("HEXASHELL_MAX_TURNS",))
            or self.cfg.get("max_turns")
            or 100
        )
        max_seconds = float(
            env_str("MAX_SECONDS", fallback=("HEXASHELL_BUDGET_S",))
            or self.cfg.get("max_seconds")
            or 5400.0
        )
        sam3_url = env_str("SAM3_URL") or str(self.cfg.get("sam3_url") or "http://127.0.0.1:18400")
        motion = env_str("MOTION") or str(self.cfg.get("motion") or "v2")
        ctrl_host = env_str("HOST") or str(self.cfg.get("control_host") or "127.0.0.1")
        ctrl_port = int(env_str("PORT") or self.cfg.get("control_port") or 18765)
        base_url = env_opt("BASE_URL", fallback=("OPENAI_BASE_URL",))

        self.kill_switch = RobotKillSwitch()
        self.backend = HexaShellBackend(self.kill_switch, sam3_url=sam3_url, motion_speed=motion)
        self.session = RUASession(
            self.backend,
            self.kill_switch,
            provider_spec=provider,
            decider_spec=decider,
            mode=mode,
            base_url=base_url,
            reasoning_effort=reasoning_effort,
            max_turns=max_turns,
            max_seconds=max_seconds,
        )
        self.backend.on_event = lambda ev: self.session.emit("hexashell", ev)
        disable_server = env_bool("DISABLE_SERVER", False)
        self.server: ControlServer | None = None
        if not disable_server:
            self.server = ControlServer(self.session, host=ctrl_host, port=ctrl_port)
            self.server.start_background()
        self.model = self
        api_desc = self.server.url if self.server is not None else "disabled"
        print(
            f"[RUAFlow] Headless API: {api_desc} "
            f"(mode={mode}, provider={redact_text(provider)}, reasoning_effort={reasoning_effort or 'default'}, "
            f"decider={redact_text(decider)}, max_turns={max_turns}, max_seconds={int(max_seconds)}, sam3={redact_url(sam3_url)})",
            flush=True,
        )

    def reset(self) -> None:
        self.last_obs = {}
        if self.debug:
            return
        self.session.call_sync(self.session.stop("episode reset"), timeout=3.0)
        self.bridge.abandon()
        # Abandon first to release a blocked bridge call. A timeout must leave
        # the switch latched rather than hand the next episode to the old worker.
        self.session.call_sync(self.session.wait_stopped(), timeout=max(3.0, self.poll_s + 1.0))
        self.bridge = Bridge(self.poll_s)
        self.session.call_sync(self.session.resume(), timeout=3.0)
        with self._attach_lock:
            self._attached = False

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.last_obs = obs
        if self.debug:
            return
        self.bridge.offer_obs(obs)
        with self._attach_lock:
            if self._attached:
                return
            self._attached = True
        bridge = self.bridge
        info = dict(((obs.get("additional_info") or {}).get(STATUS_KEY)) or {})
        threading.Thread(target=self._attach_episode, args=(bridge, info), name="rua-flow-attach", daemon=True).start()

    def _attach_episode(self, bridge: Bridge, info: dict[str, Any]) -> None:
        try:
            self.backend.attach_bridge(bridge, info)
            snap = self.backend.state_snapshot()
            inst = (snap.get("task") or {}).get("instruction") or ""
            print(f"[RUAFlow] Episode attached: task={info.get('task_name')} perception={snap.get('perception')}", flush=True)
            if self.auto_start:
                prompt = env_str("PROMPT") or inst or "inspect workspace"
                self.session.call_sync(self.session.start_task(prompt), timeout=15.0)
                if self.auto_finish:
                    wait_s = max(300.0, float(self.session.max_seconds) + 30.0)
                    res = self.session.call_sync(self.session.wait_task(timeout=wait_s), timeout=wait_s + 10.0)
                    print(f"[RUAFlow] Auto-start finished: {res}", flush=True)
                    bridge.finish()
        except Exception:
            tb = redact_text(traceback.format_exc())
            print("[RUAFlow] failed to attach episode:\n" + tb, flush=True)
            self.session.emit("episode.error", {"error": tb})

    def get_action(self) -> list[Any]:
        if self.debug:
            return [hold_still(self.last_obs)]
        return self.bridge.next_actions()

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        if self.debug:
            return True
        self.bridge.conclude(dict(result or {}))
        self.backend.detach_verdict(result)
        return True

    def update_obs_batch(self, obs_list: list[Any]) -> None:
        raise NotImplementedError("RUAFlow drives one environment per policy server (eval_batch: false)")

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[Any]:
        raise NotImplementedError("RUAFlow drives one environment per policy server (eval_batch: false)")
