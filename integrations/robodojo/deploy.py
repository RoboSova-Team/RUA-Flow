"""RoboDojo-side episode loop for RUAFlow (runs in RoboDojo's Python; stdlib only).

Mirrors HexaShell's deploy.py protocol with one key addition controlled by
`RUA_FLOW_MODEL_TERMINATED` (default: 1):
  - When enabled, RoboDojo's oracle `reward > 0.999` early-stop is deferred until the
    model finishes and returns an empty action list (`bridge.finish()`), or the hard
    `step_limit` / physics instability is hit. RoboDojo's unmodified `is_episode_end()`
    and `reward_manager` are restored and executed in `finally:` for the official final
    verdict & video flush (no RoboDojo files are modified).
"""

from __future__ import annotations

import os
from typing import Any

STATUS_KEY = "hexashell"
_FRESH_PICTURES = None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _renders_current_state() -> bool:
    try:
        import importlib

        importlib.import_module("env.camera_manager.capture.render_sync")
        return True
    except Exception:
        return False


def _episode_status(env: Any) -> dict[str, Any]:
    global _FRESH_PICTURES
    if _FRESH_PICTURES is None:
        _FRESH_PICTURES = _renders_current_state()
    status: dict[str, Any] = {"pictures_behind": 0 if _FRESH_PICTURES else 1}
    counts = getattr(env, "take_action_cnt", None)
    if counts is not None:
        try:
            status["step"] = int(counts[0])
        except (TypeError, IndexError, ValueError):
            pass
    elif isinstance(getattr(env, "episode_step", None), int):
        status["step"] = env.episode_step
    for attr in ("step_lim", "episode_step_limit"):
        value = getattr(env, attr, None)
        if value is not None:
            try:
                status["step_limit"] = int(value)
                break
            except (TypeError, ValueError):
                continue
    for attr in ("task_name", "eval_seed"):
        value = getattr(env, attr, None)
        if value is not None:
            status[attr] = value
    seeds = getattr(env, "env_seeds", None)
    if seeds is not None:
        try:
            status["layout"] = int(seeds[0])
        except (TypeError, IndexError, ValueError):
            pass
    return status


def _is_wait(answer: Any) -> bool:
    return (
        isinstance(answer, (list, tuple))
        and len(answer) == 1
        and isinstance(answer[0], dict)
        and answer[0].get(STATUS_KEY) == "wait"
    )


def _step_limit_reached(env: Any) -> bool:
    st = _episode_status(env)
    step = st.get("step")
    lim = st.get("step_limit")
    return step is not None and lim is not None and int(step) >= int(lim)


def _close_out(env: Any) -> None:
    """Run RoboDojo's official final check (including `final_check=True`) when the loop exits.

    IMPORTANT: RoboDojo's `func_parser._check_env_success(env_idx)` reads `env.success[env_idx]`,
    so `env.success[idx]` must remain `True` while `is_episode_end()` / `get_reward(final_check=True)`
    runs (matching `eval_env.py:932-939` and HexaShell's `_close_out`).
    """
    if env.is_episode_end() or not hasattr(env, "success"):
        return
    running = list(env.get_running_env_idx_list()) if hasattr(env, "get_running_env_idx_list") else [0]
    rm = getattr(env, "reward_manager", None)
    if rm is not None and running:
        try:
            rewards = rm.get_reward(final_check=True, env_idx_list=running)
            for idx in running:
                env.success[idx] = bool(rewards[idx] > 1 - 1e-3)
                if hasattr(env, "end_flag"):
                    env.end_flag[idx] = True
            if hasattr(env, "get_obs_batch"):
                env.get_obs_batch(env_idx_list=running, last_frame=True)
            return
        except Exception:
            pass
    for idx in running:
        env.success[idx] = False
    env.is_episode_end()


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_terminated = _env_bool("RUA_FLOW_MODEL_TERMINATED", True)
    orig_is_episode_end = TASK_ENV.is_episode_end
    model_requested_finish = False
    hit_step_limit = False

    def _deferred_is_episode_end() -> bool:
        nonlocal hit_step_limit
        end_flag = getattr(TASK_ENV, "end_flag", None)
        if end_flag is not None and all(end_flag):
            return True
        if _step_limit_reached(TASK_ENV):
            hit_step_limit = True
            return bool(orig_is_episode_end())
        return False

    if model_terminated:
        TASK_ENV.is_episode_end = _deferred_is_episode_end

    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            extra = dict(obs.get("additional_info") or {})
            extra[STATUS_KEY] = _episode_status(TASK_ENV)
            obs["additional_info"] = extra
            model_client.call(func_name="update_obs", obs=obs)
            answer = model_client.call(func_name="get_action")
            while _is_wait(answer):
                answer = model_client.call(func_name="get_action")
            if not answer:
                model_requested_finish = True
                break
            for action in answer:
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end():
                    break
    finally:
        TASK_ENV.is_episode_end = orig_is_episode_end
        _close_out(TASK_ENV)
        verdict = _episode_status(TASK_ENV)
        verdict["model_terminated"] = model_terminated
        if model_requested_finish:
            verdict["terminated_by"] = "model"
        elif hit_step_limit or _step_limit_reached(TASK_ENV):
            verdict["terminated_by"] = "step_limit"
        else:
            verdict["terminated_by"] = "robodojo"
        try:
            verdict["success"] = bool(TASK_ENV.success[0])
        except (TypeError, IndexError, AttributeError):
            verdict["success"] = False
        try:
            scores = TASK_ENV.reward_manager.get_score() if hasattr(TASK_ENV, "get_score") else None
            if scores is not None:
                verdict["progress"] = 100.0 if verdict["success"] else float(scores[0])
        except Exception:
            pass
        try:
            model_client.call(func_name="trial_end", obs=verdict)
        except Exception as exc:
            print(f"[RUAFlow] verdict not delivered: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    n = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if n > 1:
        raise RuntimeError("RUAFlow runs one conversation per environment (eval_batch: false).")
    eval_one_episode(TASK_ENV, model_client)
