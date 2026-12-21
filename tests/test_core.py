"""End-to-end verification tests for RUA-Flow (commands, safety, decider, mock, HTTP API, kill switch)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rua_flow.backend import MockRobotBackend
from rua_flow.commands import Rejected, RobotCommand, RobotLineParser, parse_line
from rua_flow.decider import make_decider, needs_replan
from rua_flow.planner import PlannerConfig, build_freefall_config, make_provider
from rua_flow.safety import RobotKillSwitch, RobotSafetyGate, SafetyPolicy
from rua_flow.server import ControlServer
from rua_flow.session import RUASession


def test_planner_defaults_and_reasoning_effort() -> None:
    keys = (
        "RUA_FLOW_MAX_TURNS",
        "HEXASHELL_MAX_TURNS",
        "RUA_FLOW_MAX_SECONDS",
        "HEXASHELL_BUDGET_S",
        "RUA_FLOW_REASONING_EFFORT",
        "RUA_FLOW_KV_MAX_TURNS",
        "RUA_FLOW_MAX_REASONING_SECONDS",
    )
    saved = {k: os.environ.pop(k, None) for k in keys}
    try:
        pc = PlannerConfig()
        assert pc.max_turns == 100, pc.max_turns
        assert pc.max_seconds == 5400.0, pc.max_seconds
        assert pc.kv_max_turns == 32, pc.kv_max_turns
        assert pc.max_reasoning_seconds == 60.0, pc.max_reasoning_seconds

        os.environ["HEXASHELL_MAX_TURNS"] = "42"
        os.environ["HEXASHELL_BUDGET_S"] = "1800"
        pc_hs = PlannerConfig()
        assert pc_hs.max_turns == 42 and pc_hs.max_seconds == 1800.0, pc_hs

        # RUA_FLOW_* overrides HEXASHELL_*
        os.environ["RUA_FLOW_MAX_TURNS"] = "88"
        assert PlannerConfig().max_turns == 88

        cfg = build_freefall_config(base_url="https://api.example.com/v1")
        from rua_flow._vendor.freefall.types import Message

        msgs = [Message(role="user", content="ping")]
        p_low = make_provider("openai-compatible:example-model", cfg, reasoning_effort="low")
        pl_low = p_low.payload(msgs, (), 256)
        assert pl_low.get("reasoning_effort") == "low" and "think" not in pl_low, pl_low

        os.environ["RUA_FLOW_REASONING_EFFORT"] = "low"
        p_env = make_provider("openai-compatible:example-model", cfg)
        assert p_env.payload(msgs, (), 256).get("reasoning_effort") == "low"

        p_empty = make_provider("openai-compatible:example-model", cfg, reasoning_effort="")
        assert "reasoning_effort" not in p_empty.payload(msgs, (), 256)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_command_parser() -> None:
    p = RobotLineParser()
    items = p.feed('```text\n# comment\nSome explanation prose\nlook all grid\nfind head "red block"\n')
    items += p.feed("measure @M1\ngoto left @T1 top=true dz=0.12 grip=open\ngrip left close\n```\n")
    items += p.flush()
    verbs = [i.verb for i in items if isinstance(i, RobotCommand)]
    assert verbs == ["look", "find", "measure", "goto", "grip"], verbs
    assert p.prose == ["Some explanation prose"]

    bad = parse_line("goto left 0.1 0.2")
    assert isinstance(bad, Rejected)
    rel = parse_line("goto right by 0.01 -0.02 0.03 gentle=true")
    assert isinstance(rel, RobotCommand) and rel.args["by"] == (0.01, -0.02, 0.03) and rel.args["gentle"] is True


def test_safety_gate_rules() -> None:
    gate = RobotSafetyGate(SafetyPolicy())
    dec = make_decider("robot-local")
    state = {
        "arms": {
            "left": {"at": [-0.20, -0.20, 0.96], "holding": True, "gripper": 0.12},
            "right": {"at": [0.20, -0.20, 0.96], "holding": False, "gripper": 1.0},
        }
    }

    async def _run() -> None:
        v_floor = await gate.check(parse_line("goto left 0 0 0.50"), state=state, resolved_xyz=(0.0, 0.0, 0.50), decider=dec)
        assert v_floor.kind == "deny" and v_floor.rule == "table_floor", v_floor

        v_xy = await gate.check(parse_line("goto left 1.2 0 0.90"), state=state, resolved_xyz=(1.2, 0.0, 0.90), decider=dec)
        assert v_xy.kind == "deny" and v_xy.rule == "workspace_xy", v_xy

        v_drop = await gate.check(parse_line("grip left open"), state=state, decider=dec, mode="live")
        assert v_drop.kind == "allow" and v_drop.rule == "release_while_holding_flagged", v_drop

        v_contact = await gate.check(
            parse_line("goto right 0.20 -0.18 0.90 contact=true"),
            state=state,
            resolved_xyz=(0.20, -0.18, 0.90),
            decider=dec,
            mode="live",
        )
        assert v_contact.kind == "allow" and v_contact.rule == "contact_mode_flagged", v_contact

        v_ok = await gate.check(
            parse_line("goto right 0.20 -0.15 0.90"),
            state=state,
            resolved_xyz=(0.20, -0.15, 0.90),
            decider=dec,
            mode="live",
        )
        assert v_ok.kind == "allow", v_ok

        ans = await dec.decide([needs_replan()], state={"blocked": True, "lag_mm": 30.0})
        assert ans[0].probability >= 0.9

    asyncio.run(_run())


def test_mock_session_dry_run_live_and_http() -> None:
    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0.005)
    session = RUASession(backend, ks, mode="dry-run")
    server = ControlServer(session, host="127.0.0.1", port=0)
    server.start_background()
    base = server.url

    def req(method: str, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if body is not None else {}
        r = urllib.request.Request(base + path, data=data, headers=headers, method=method)
        with urllib.request.urlopen(r, timeout=15.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        # 1. Removed UX routes return 404; JPEG frame & health work
        for removed in ("/", "/api/stream", "/api/runs", "/api/tasks", "/api/voice"):
            try:
                urllib.request.urlopen(base + removed, timeout=5.0)
                raise AssertionError(f"expected 404 for {removed}")
            except urllib.error.HTTPError as exc:
                assert exc.code == 404, (removed, exc.code)
        assert req("GET", "/api/health")["ok"] is True
        with urllib.request.urlopen(base + "/api/frame/head.jpg", timeout=5.0) as resp:
            assert resp.read(2) == b"\xff\xd8"

        # 2. Dry-run demo task: measures red block, does NOT move arm
        start_step = req("GET", "/api/state")["robot"]["step"]
        req("POST", "/api/run_task", {"text": "pick up the red block"})
        res = session.call_sync(session.wait_task(timeout=15.0), timeout=20.0)
        assert res["status"] == "done", res
        st = req("GET", "/api/state")
        assert st["robot"]["step"] == start_step, "dry-run must not spend motion steps"
        assert any(t["label"] == "red block" for t in st["robot"]["things"])

        # 3. Direct DENY below table
        act_deny = req("POST", "/api/act", {"lines": ["goto left 0 0 0.40"]})["results"]
        assert act_deny[0]["status"] == "deny", act_deny

        # 4. Live mode executes without blocking on interactive approval; confirm mode is rejected
        try:
            req("POST", "/api/mode", {"mode": "confirm"})
            raise AssertionError("expected 400 for confirm mode")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400, exc.code
        req("POST", "/api/mode", {"mode": "live"})
        req("POST", "/api/run_task", {"text": "pick up the red block"})
        res_live = session.call_sync(session.wait_task(timeout=20.0), timeout=25.0)
        assert res_live["status"] == "done", res_live
        assert req("GET", "/api/state")["robot"]["step"] > start_step

        # 5. KillSwitch via /api/stop interrupts a slow wait mid-flight
        slow_res: dict = {}

        def run_wait() -> None:
            slow_res["out"] = req("POST", "/api/act", {"lines": ["wait 180"]})

        tw = threading.Thread(target=run_wait, daemon=True)
        tw.start()
        time.sleep(0.06)
        r_stop = req("POST", "/api/stop", {"reason": "test stop"})
        assert r_stop["stopped"] is True
        tw.join(timeout=5.0)
        assert slow_res["out"]["results"][0]["status"] in ("interrupted", "stopped"), slow_res
        req("POST", "/api/resume", {})
        assert req("GET", "/api/state")["stopped"] is False

        # 6. Default max_turns (100) + /api/config updates reasoning_effort and max_turns
        st0 = req("GET", "/api/state")
        pc_def = PlannerConfig()
        assert st0["max_turns"] == pc_def.max_turns and st0["max_seconds"] == pc_def.max_seconds, st0
        cfg_out = req("POST", "/api/config", {"reasoning_effort": "low", "max_turns": 75})
        assert cfg_out["reasoning_effort"] == "low" and cfg_out["max_turns"] == 75, cfg_out
        evs_before = req("GET", "/api/state")["event_seq"]
        req("POST", "/api/run_task", {"text": "return home"})
        session.call_sync(session.wait_task(timeout=10.0), timeout=15.0)
        evs = req("GET", f"/api/events?since={evs_before}")["events"]
        starts = [e["data"] for e in evs if e["kind"] == "task.start"]
        assert starts and starts[-1]["max_turns"] == 75 and starts[-1]["reasoning_effort"] == "low", starts

        # 7. Decider endpoint + observe endpoint
        dec_out = req("POST", "/api/decide", {"questions": [{"name": "step_done", "kind": "predicate", "instructions": "done?"}]})
        assert len(dec_out["answers"]) == 1 and dec_out["answers"][0]["backend"] == "robot-local"
        obs = req("GET", "/api/observe?cam=head")
        assert obs.get("jpeg")
    finally:
        server.stop()
        session.close()


def test_perception_kv_and_optimizations() -> None:
    import numpy as np
    from rua_flow._vendor.freefall.providers import StreamTiming
    from rua_flow._vendor.freefall.types import Frame, Message
    from rua_flow.perception import (
        classify_mask_flags,
        estimate_mask_color,
        extract_target_queries,
        fallback_queries,
        needs_refine,
        parse_hover_hint,
        render_som_overlay,
    )
    from rua_flow.planner import run_planner_loop

    # 1. General target noun extraction
    assert extract_target_queries("Stack the three blocks with different textures.") == ["block"]
    assert extract_target_queries("Pick up the brown headphones by 10 cm.") == ["brown headphones"]
    assert extract_target_queries("Pick up the bottles and throw them into the dustbin, using handover when needed.") == ["bottle", "dustbin"]
    assert extract_target_queries("Align the blocks.") == ["block"]
    assert extract_target_queries("Put the red mug on the wooden tray.") == ["red mug", "wooden tray"]
    assert "headphones" in fallback_queries("brown headphones")
    assert "bin" in fallback_queries("dustbin")

    # 2. Hover hint, flags, refine decision, color & SoM rendering
    hint = parse_hover_hint("look down: robot.goto('right', (0.135, -0.230, 0.983), pitch=60, yaw=0), then measure")
    assert hint == {"arm": "right", "xyz": [0.135, -0.23, 0.983], "pitch": 60.0, "yaw": 0.0}, hint
    assert "wide>15.8cm" in classify_mask_flags("", ["head", "right_wrist"], 2.0, (0.169, 0.158, 0.087), "brown headphones")
    assert "container" in classify_mask_flags("", ["head"], 10.0, (0.25, 0.25, 0.30), "dustbin")
    assert not any(f.startswith("wide>") for f in classify_mask_flags("", ["head"], 10.0, (0.25, 0.25, 0.30), "dustbin"))
    assert needs_refine({"hover": hint, "flags": ["h?"]}, ["head"], 9.0) is False
    assert needs_refine({"hover": hint, "flags": ["h?"]}, ["head"], 15.0) is True
    assert needs_refine({"hover": hint, "flags": ["rough"]}, ["head", "left_wrist"], 5.0) is True
    assert needs_refine({"hover": None, "flags": []}, ["head"], 40.0) is False

    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb[20:60, 30:70] = (230, 210, 40)
    mask = np.zeros((120, 160), dtype=bool)
    mask[20:60, 30:70] = True
    assert estimate_mask_color(rgb, mask) == "yellow"
    som = render_som_overlay(rgb, [{"id": 1, "box": [30, 20, 70, 60], "pixels": mask, "color": "yellow"}], title="test")
    assert som.shape == (120, 160, 3)

    # 3. scan / refine command parsing (including <=8 query cap & dedup)
    sc = parse_line('scan "bottle" "dustbin"')
    assert isinstance(sc, RobotCommand) and sc.verb == "scan" and sc.args["queries"] == ["bottle", "dustbin"]
    sc_empty = parse_line("scan")
    assert isinstance(sc_empty, RobotCommand) and sc_empty.verb == "scan" and sc_empty.args["queries"] == []
    sc_many = parse_line('scan "nut" "bolt" "nut" ' + " ".join(f'"c{i}"' for i in range(20)))
    assert isinstance(sc_many, RobotCommand) and sc_many.verb == "scan"
    assert len(sc_many.args["queries"]) == 8 and sc_many.args["queries"][:3] == ["nut", "bolt", "c0"], sc_many.args
    assert sc_many.args.get("truncated_from") == 23 and len(sc_many.describe()) < 160, sc_many
    rf = parse_line("refine @T4")
    assert isinstance(rf, RobotCommand) and rf.verb == "refine" and rf.args["target"] == "@T4"

    # 4. Payload wrapper: text-before-images, prompt_cache_key, proxy_url, no double-wrap
    cfg = build_freefall_config(base_url="https://api.example.com/v1")
    os.environ["OPENAI_API_KEY"] = "sk-test-dummy"
    prov = make_provider(
        "openai-compatible:example-model",
        cfg,
        reasoning_effort="low",
        prompt_cache_key="pck-1",
        compact_kv=True,
        proxy_url="http://127.0.0.1:9999",
    )
    fake_frame = Frame(jpeg=b"\xff\xd8\xff\xd9", width=16, height=12, t=0.0, label="head")
    pl = prov.payload([Message(role="system", content="sys"), Message(role="user", content="hello")], [fake_frame], 512)
    assert pl["prompt_cache_key"] == "pck-1" and pl["reasoning_effort"] == "low"
    parts = pl["messages"][-1]["content"]
    assert parts[0]["type"] == "text" and parts[1]["type"] == "image_url", parts
    assert getattr(prov, "proxy_url", "") == "http://127.0.0.1:9999"

    # 5. Append-only KV prefix + immediate empty-grasp abort
    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0.0)
    scan_out = backend.scan_scene(["block", "tray"])
    assert scan_out["ok"] and len(scan_out["measured_ids"]) >= 3, scan_out
    small = backend.get_frame_resized("head", 320, quality=68)
    assert small is not None and max(small.width, small.height) == 320

    session = RUASession(backend, ks, mode="live")
    try:
        # IK fallback helper (respects base_top + 2.5 cm guard on top=true hovers)
        fb_z_low = session._build_ik_fallback(
            parse_line("goto left @T1 top=true dz=0.10 pitch=90"),
            (-0.22, -0.06, 1.07),
            "Move left: NOT executed — out of reach\n  reachable instead: z 0.971; pitch 60 at the same point: Move left: NOT executed",
        )
        assert fb_z_low is None, fb_z_low
        fb_z = session._build_ik_fallback(
            parse_line("goto left @T1 top=true dz=0.10 pitch=90"),
            (-0.22, -0.06, 1.07),
            "Move left: NOT executed — out of reach\n  reachable instead: z 1.005; pitch 60 at the same point: Move left: NOT executed",
        )
        assert fb_z is not None and fb_z[1][2] == 1.005, fb_z
        fb_p = session._build_ik_fallback(
            parse_line("goto right @T1 top=false dz=0.0 pitch=90"),
            (0.14, 0.04, 0.81),
            "Move right: NOT executed — out of reach",
        )
        assert fb_p is not None and fb_p[0].args["pitch"] == 60.0, fb_p

        # Default opt-in fast decider is off; test smart risk filter explicitly
        assert session.fast_decider_mode == "off" and session.spec_done_recheck is True
        session.fast_decider_mode = "smart"
        st = backend.state_snapshot()
        assert session._should_score_risk(parse_line("goto left -0.20 -0.20 0.95"), st, (-0.20, -0.20, 0.95), "block") is False
        assert session._should_score_risk(parse_line("goto left -0.20 -0.20 0.95"), st, (-0.20, -0.20, 0.95), "bottle") is True
        assert session._should_score_risk(parse_line("goto left -0.20 -0.20 0.80"), st, (-0.20, -0.20, 0.80), "block") is True

        # Empty-grasp abort + immutable append-only KV prefix across 2 turns
        seen_msgs: list[list[tuple[str, str]]] = []
        turn_done_evs: list[dict] = []

        class _FakeKVProvider:
            name = "fake-kv"
            supports_images = True
            supports_audio_in = False
            timing = StreamTiming()
            last_usage = {"prompt_tokens": 2000, "cached_tokens": 1536, "completion_tokens": 20}

            async def stream(self, messages, *, images=(), tools=(), max_tokens=512):
                self.last_usage = {"prompt_tokens": 2000, "cached_tokens": 1536, "completion_tokens": 20}
                seen_msgs.append([(m.role, m.content) for m in messages])
                if len(seen_msgs) == 1:
                    for ln in ["grip left close", "goto left by 0 0 0.10", "goto left by 0.10 0 0"]:
                        yield ln + "\n"
                        await asyncio.sleep(0.02)
                else:
                    yield 'done "stopped after miss"\n'

        session.decider = make_decider("robot-local", session.ff_config)
        res = session.call_sync(
            run_planner_loop(
                request="Pick red block",
                mode="live",
                provider=_FakeKVProvider(),
                cfg=PlannerConfig(max_turns=5, compact_kv=True),
                get_state=backend.state_snapshot,
                get_images=session._planner_images,
                get_notes=lambda: [],
                is_stopped=lambda: ks.stopped,
                dispatch_command=session.dispatch_command,
                on_event=lambda k, d: turn_done_evs.append(d) if k == "planner.turn_done" else None,
            ),
            timeout=15.0,
        )
        assert res.status == "done" and len(seen_msgs) == 2, (res, len(seen_msgs))
        # Strict role alternation: Turn 1 is [system, user], Turn 2 is [system, user, assistant, user]
        assert [r for r, _ in seen_msgs[0]] == ["system", "user"], seen_msgs[0]
        assert [r for r, _ in seen_msgs[1]] == ["system", "user", "assistant", "user"], seen_msgs[1]
        # Turn 2 must preserve Turn 1's exact [system+task, T1_delta] prefix byte-for-byte
        assert seen_msgs[1][:2] == seen_msgs[0][:2], (seen_msgs[0], seen_msgs[1][:2])
        assert seen_msgs[1][2][0] == "assistant" and seen_msgs[1][2][1] == "grip left close", seen_msgs[1][2]
        assert turn_done_evs[0]["cached_tokens"] == 1536 and turn_done_evs[0]["cache_hit_pct"] == 76.8
    finally:
        session.close()


def test_ik_path_fallback_and_ghost_cleanup() -> None:
    import sys
    import types
    import numpy as np
    from rua_flow.backend import ExecOutcome, HexaShellBackend
    from rua_flow.perception import query_root

    # 1. query_root
    assert query_root("rectangular white bottle with green cap lying on its side") == "bottle"
    assert query_root("tall cylindrical white bottle") == "bottle"
    assert query_root("dustbin opening") == "dustbin"
    assert query_root("bottles") == "bottle"
    assert query_root("brown headphones earcup") == "earcup"

    # 2. Waypoint & guarded path=swing IK fallback (plus live multi-leg execution)
    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0.0)
    backend.arms["left"]["at"] = [-0.047, -0.200, 0.893]
    backend.arms["left"]["angles"] = [90.0, 180.0, 0.0]
    backend.arms["left"]["holding"] = True
    backend.arms["right"]["at"] = [0.40, -0.35, 0.95]
    backend._sync(force=True)
    session = RUASession(backend, ks, mode="live")
    session.decider = make_decider("robot-local", session.ff_config)
    try:
        cmd_long = parse_line("goto left -0.584 -0.161 0.964 gentle=true pitch=60 yaw=0")
        assert isinstance(cmd_long, RobotCommand)
        msg_11 = (
            "Move left: NOT executed — target (-0.584, -0.161, 0.964)\n"
            "  note: the straight line leaves the arm's reach 21% of the way, and a joint swing would carry "
            "the grasp point up to 11 cm off the straight line: go via a waypoint - or pass path='swing'"
        )
        msg_20 = (
            "Move left: NOT executed — target (-0.550, -0.160, 0.960)\n"
            "  note: the straight line leaves the arm's reach 38% of the way, and a joint swing would carry "
            "the grasp point up to 20 cm off the straight line and 2 cm below its lower end"
        )
        st = backend.state_snapshot()
        assert session._is_path_refusal(cmd_long, msg_11) is True
        wps = session._build_waypoint_candidates(cmd_long, (-0.584, -0.161, 0.964), st)
        assert len(wps) == 3 and wps[0][0].args["yaw"] == 180.0 and wps[0][1][2] >= 0.94, wps
        sw_ok = session._build_swing_fallback(cmd_long, (-0.584, -0.161, 0.964), msg_11, st)
        assert sw_ok is not None and sw_ok[0].args["path"] == "swing" and sw_ok[0].args["gentle"] is True, sw_ok
        sw_rej = session._build_swing_fallback(cmd_long, (-0.550, -0.160, 0.960), msg_20, st)
        assert sw_rej is None, sw_rej

        # Execute full dispatch where first direct call returns NOT executed; fallback runs wp -> dst (with SafetyGate approval)
        fb_events: list[dict] = []
        approvals_seen: list[str] = []
        orig_emit = session.emit

        def _test_emit(k, d):
            if k == "exec.ik_fallback":
                fb_events.append(d)
            elif k == "safety.approval_required":
                approvals_seen.append(d["id"])
                appr = session._approvals.get(d["id"])
                if appr is not None:
                    appr.approved = True
                    appr.event.set()
            return orig_emit(k, d)

        session.emit = _test_emit
        orig_exec = backend.execute
        calls: list[tuple[tuple[float, float, float] | None, str | None]] = []

        def _fake_exec(c, rxyz=None, ay=None):
            calls.append((rxyz, c.args.get("path")))
            if len(calls) == 1:
                return ExecOutcome(False, msg_11, not_executed=True, holding=True)
            return orig_exec(c, rxyz, ay)

        backend.execute = _fake_exec
        res = session.call_sync(session.dispatch_command(cmd_long), timeout=10.0)
        assert res["status"] == "ok" and "wp(" in res["summary"] and len(calls) == 3, (res, calls)
        assert len(fb_events) == 1, fb_events  # headless copy strips confirm approval UX

        # When all waypoint previews fail, falls back to guarded path=swing
        calls.clear()
        fb_events.clear()
        backend.arms["left"]["at"] = [-0.047, -0.200, 0.893]
        backend._sync(force=True)
        backend.preview_goto = lambda c, rxyz, ay: (False, "dry-run blocked")
        res2 = session.call_sync(session.dispatch_command(cmd_long), timeout=10.0)
        assert res2["status"] == "ok" and calls[1][1] == "swing" and len(fb_events) == 1, (res2, calls)
    finally:
        session.close()

    # 3. HexaShell CallFailed(kind, text) where super().__init__(text) sets exc.args == (text,)
    class _StubCallFailed(Exception):
        def __init__(self, kind: str, text: str):
            super().__init__(text)
            self.kind = kind
            self.text = text

    class _StubStop(Exception):
        pass

    saved_mods = {k: sys.modules.get(k) for k in ("hexashell", "hexashell.kernel", "hexashell.kernel.host")}
    try:
        pkg_hs = types.ModuleType("hexashell")
        pkg_k = types.ModuleType("hexashell.kernel")
        mod_h = types.ModuleType("hexashell.kernel.host")
        mod_h.CallFailed = _StubCallFailed
        mod_h.Stop = _StubStop
        sys.modules["hexashell"] = pkg_hs
        sys.modules["hexashell.kernel"] = pkg_k
        sys.modules["hexashell.kernel.host"] = mod_h

        hs_be = HexaShellBackend(RobotKillSwitch(), sam3_url="")
        rgb = np.zeros((100, 120, 3), dtype=np.uint8)
        rgb[10:40, 10:40] = (230, 210, 40)

        class _FakeArm:
            def __init__(self, at, holding=False):
                self.at = at
                self.angles = [90.0, 0.0, 0.0]
                self.gripper = 0.2 if holding else 1.0
                self.holding = holding

        class _FakeHost:
            def __init__(self):
                self.step = 10
                self.verdict = None
                self.rig = types.SimpleNamespace(arms=("left", "right"))
                self.holding_map = {"left": False, "right": False}
                self.arm_at = {"left": [0.0, -0.2, 0.80], "right": [0.3, -0.2, 0.90]}
                self.snap = types.SimpleNamespace(seq=1, step=10, images={"head": rgb}, instruction="pick bottle", info={})
                self.driver = types.SimpleNamespace(squeezing=lambda a: False, holding=lambda a: self.holding_map[a])
                self.scene = types.SimpleNamespace(carried={"left": {}, "right": {}})
                self.things_list = []
                self.next_exc = None
                self.find_map = {}

            def over(self):
                return False

            def _state(self):
                return types.SimpleNamespace(
                    step=self.step,
                    step_limit=200,
                    arms={a: _FakeArm(self.arm_at[a], self.holding_map[a]) for a in ("left", "right")},
                )

            def _things(self):
                return list(self.things_list)

            def dispatch(self, name, args, kw):
                if self.next_exc is not None:
                    ex = self.next_exc
                    self.next_exc = None
                    raise ex
                if name == "find":
                    return list(self.find_map.get(args[1], ()))
                raise AssertionError(f"unexpected dispatch {name}")

        fh = _FakeHost()
        hs_be.host = fh
        hs_be.perception_ok = True
        fh.holding_map["left"] = True
        fh.next_exc = _StubCallFailed("NotExecuted", "Move left: NOT executed — leaves reach")
        out_ne = hs_be.execute(parse_line("goto left -0.5 -0.2 0.95"), (-0.5, -0.2, 0.95), None)
        assert out_ne.not_executed is True and out_ne.blocked is False and out_ne.holding is True, out_ne
        assert out_ne.summary == "Move left: NOT executed — leaves reach", out_ne.summary

        # 4. Pick -> release ghost-box stale marking (plus child subpart, skip container)
        t_bottle = types.SimpleNamespace(id=1, label="bottle", found=True, center_xyz=(0.0, -0.2, 0.80), top=0.88, size=(0.05, 0.05, 0.16), grip_yaw=0.0, on="table", views=["head"], err_mm=4.0, warning=None, step=0)
        t_sub = types.SimpleNamespace(id=2, label="cap", found=True, center_xyz=(0.0, -0.2, 0.87), top=0.89, size=(0.02, 0.02, 0.02), grip_yaw=0.0, on="table", views=["head"], err_mm=4.0, warning=None, step=0)
        t_bin = types.SimpleNamespace(id=5, label="dustbin", found=True, center_xyz=(-0.55, -0.16, 0.85), top=0.95, size=(0.25, 0.25, 0.20), grip_yaw=0.0, on="table", views=["head"], err_mm=5.0, warning=None, step=0)
        fh.things_list = [t_bottle, t_sub, t_bin]
        with hs_be._cache_lock:
            hs_be._thing_meta[1] = {"flags": [], "box": [10, 10, 40, 40], "scan_gen": 1, "fg_gen": 1}
            hs_be._thing_meta[2] = {"flags": [], "box": [15, 10, 30, 20], "parent_id": 1, "subpart": True, "scan_gen": 1}
            hs_be._thing_meta[5] = {"flags": ["container"], "box": [0, 50, 30, 95], "scan_gen": 1, "fg_gen": 1}
        fh.holding_map["left"] = True
        hs_be._refresh_cache(force_frames=False, render_frames=False)
        hs_be._update_pick_release_stale({"left": set()}, {"left": False})
        assert 1 in hs_be._arm_picked_ids.get("left", set()), hs_be._arm_picked_ids
        fh.holding_map["left"] = False
        stale_now = hs_be._update_pick_release_stale({"left": set()}, {"left": True})
        assert stale_now == [1, 2], stale_now
        assert "stale" not in (hs_be._thing_meta[5].get("flags") or ())

        # 5. Empty-arm 0-hit scan_scene marks remaining non-container stale, preserves occluded & containers
        t_b2 = types.SimpleNamespace(id=3, label="bottle", found=True, center_xyz=(0.2, -0.2, 0.80), top=0.88, size=(0.05, 0.05, 0.16), grip_yaw=0.0, on="table", views=["head"], err_mm=4.0, warning=None, step=0)
        fh.things_list.append(t_b2)
        with hs_be._cache_lock:
            hs_be._thing_meta[3] = {"flags": [], "box": [60, 10, 90, 40], "scan_gen": 1, "fg_gen": 1}
        # First occluded mask -> should NOT stale @T3
        fh.find_map["bottle"] = [types.SimpleNamespace(id=9, label="bottle", score=0.9, robot_share=0.8, box=[60, 10, 90, 40], centroid=(75, 25), area=900, pixels=None)]
        fh.step = 20
        hs_be.scan_scene(["bottle", "dustbin"])
        assert "stale" not in (hs_be._thing_meta[3].get("flags") or ())
        # Now truly 0 masks with empty arms -> stale @T3, keep @T5 dustbin
        fh.find_map["bottle"] = []
        fh.step = 21
        hs_be.scan_scene(["bottle", "dustbin"])
        assert "stale" in (hs_be._thing_meta[3].get("flags") or ())
        assert "stale" not in (hs_be._thing_meta[5].get("flags") or ())

        # 6. Empty-grasp stale marking + resolve_goto_xyz rejects stale @T references
        t_b4 = types.SimpleNamespace(id=4, label="bottle", found=True, center_xyz=(0.0, -0.2, 0.80), top=0.88, size=(0.05, 0.05, 0.16), grip_yaw=0.0, on="table", views=["head"], err_mm=4.0, warning=None, step=0)
        fh.things_list.append(t_b4)
        with hs_be._cache_lock:
            hs_be._thing_meta[4] = {"flags": [], "box": [10, 10, 40, 40], "scan_gen": 2}
        fh.arm_at["left"] = [0.0, -0.2, 0.80]
        fh.holding_map["left"] = False
        hs_be._refresh_cache(force_frames=False, render_frames=False)
        empty_st = hs_be._update_pick_release_stale({"left": set()}, {"left": False}, empty_close_arm="left")
        assert empty_st == [4], empty_st
        _, _, err_stale = hs_be.resolve_goto_xyz(parse_line("goto left @T4 top=false"))
        assert err_stale is not None and "stale" in err_stale, err_stale
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v



def test_command_grammar_perception_and_planner_retries() -> None:
    import sys
    import types
    import numpy as np
    from rua_flow._vendor.freefall.providers import StreamTiming
    from rua_flow._vendor.freefall.providers.base import ProviderError
    from rua_flow.backend import HexaShellBackend
    from rua_flow.perception import extract_target_queries, format_thing_compact
    from rua_flow.planner import (
        build_sparse_system_prompt,
        build_static_task_message,
        compact_result_line,
        run_planner_loop,
    )

    # 1. New command grammar (look crop/zoom/marks/masks, find box/points, to_world, to_pixel, dry_run, wait sample)
    lk = parse_line('look head crop=100,120,260,280 zoom=3 marks="150,180:a;0.1,-0.2,0.8:dst" masks=@T1,@T2')
    assert isinstance(lk, RobotCommand) and lk.verb == "look", lk
    assert lk.args["crop"] == (100.0, 120.0, 260.0, 280.0) and lk.args["zoom"] == 3.0
    assert lk.args["marks"] == [(150.0, 180.0, "a"), ("world", (0.1, -0.2, 0.8), "dst")], lk.args["marks"]
    assert lk.args["masks"] == ["@T1", "@T2"], lk.args["masks"]
    lk_bare = parse_line("look head marks")
    assert isinstance(lk_bare, RobotCommand) and lk_bare.args["marks"] is None

    fn_b = parse_line("find left box=10,20,300,400")
    assert isinstance(fn_b, RobotCommand) and fn_b.args["cam"] == "left_wrist" and fn_b.args["box"] == (10.0, 20.0, 300.0, 400.0)
    fn_p = parse_line("find head points=100,200,120,210 labels=1,0")
    assert isinstance(fn_p, RobotCommand) and fn_p.args["points"] == [(100.0, 200.0), (120.0, 210.0)] and fn_p.args["labels"] == [1, 0]

    tw = parse_line("to_world head 320,240 pair=left,110,220")
    assert isinstance(tw, RobotCommand) and tw.args == {"cam": "head", "xy": (320.0, 240.0), "pair": ("left_wrist", (110.0, 220.0))}, tw
    assert not tw.mutating
    tw_sp = parse_line("to_world head 320 240 z=0.78")
    assert isinstance(tw_sp, RobotCommand) and tw_sp.args["z"] == 0.78
    tp = parse_line("to_pixel 0.1 -0.2 0.8 right")
    assert isinstance(tp, RobotCommand) and tp.args == {"xyz": (0.1, -0.2, 0.8), "cam": "right_wrist"}
    assert not tp.mutating

    gd = parse_line("goto left 0.0 -0.2 0.85 dry_run=true roll=90")
    assert isinstance(gd, RobotCommand) and gd.args["dry_run"] is True and gd.mutating is False and gd.args["roll"] == 90.0
    gl = parse_line("goto left 0.0 -0.2 0.85")
    assert isinstance(gl, RobotCommand) and gl.mutating is True

    ws = parse_line("wait 120 sample=5")
    assert isinstance(ws, RobotCommand) and ws.args == {"steps": 120, "sample": 5}
    assert isinstance(parse_line("wait 120 sample=9"), Rejected)

    # 2. compact_result_line preserves full measure/scan/reachable info (no 220-char chop)
    meas_summary = (
        "Thing#7 'digit tile' 1 view (head): height guessed — hover robot.goto('left', (-0.12, -0.22, 0.96), pitch=60, yaw=0)\n"
        "center (-0.124, -0.218, 0.774) top 0.782 size (0.045, 0.045, 0.016) grip_yaw 12.0\n"
        "on table [900 steps left]"
    )
    cl = compact_result_line('measure "digit tile"', {"status": "ok", "summary": meas_summary})
    assert "(-0.124, -0.218, 0.774)" in cl and "grip_yaw 12.0" in cl and "900 steps left" not in cl, cl

    scan_summary = "Scanned ['block'] in 40ms -> 2 measured\n@T1 block c=(0.1,-0.2,0.78)\n@T2 block c=(-0.1,-0.2,0.78)"
    cs = compact_result_line('scan "block"', {"status": "ok", "summary": scan_summary})
    assert "@T1 block" in cs and "@T2 block" in cs, cs

    # 3. detailed_instruction > 1200 chars preserved up to 4000; dynamic prompt for allow_ask & model_terminated
    long_det = "Rule: " + ("A" * 2400)
    m_task = build_static_task_message(request="do task", mode="live", state={"task": {"instruction": "do task", "detailed_instruction": long_det}, "step_limit": 500})
    assert len(m_task.content) > 2300, len(m_task.content)
    p_no_ask_env = build_sparse_system_prompt(allow_ask=False, model_terminated=False)
    assert '  ask "' not in p_no_ask_env and "automatically stops" in p_no_ask_env
    p_ask_mod = build_sparse_system_prompt(allow_ask=True, model_terminated=True)
    assert '  ask "' in p_ask_mod and "will NOT auto-stop" in p_ask_mod

    # 4. Fingertip table-clearance fallback raises z and keeps pitch=90 (plus roll preservation & pitch alt)
    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0.0)
    session = RUASession(backend, ks, mode="live")
    session.spec_done_recheck = False
    try:
        ft_msg = (
            "Move left: NOT executed — target (-0.100, -0.200, 0.771)\n"
            "  note: reaching this pose would put the fingertips into the table\n"
            "  reachable instead: z 0.780 (the lowest the fingertips clear the table at these angles); pitch 60 at the same point"
        )
        fb_ft = session._build_ik_fallback(parse_line("goto left -0.10 -0.20 0.771 pitch=90 roll=15 gentle=true"), (-0.10, -0.20, 0.771), ft_msg)
        assert fb_ft is not None and fb_ft[1][2] == 0.781 and fb_ft[0].args["pitch"] == 90.0 and fb_ft[0].args["roll"] == 15.0, fb_ft
        assert "roll=15" in fb_ft[0].raw, fb_ft[0].raw

        p45_msg = "Move right: NOT executed — out of reach\n  reachable instead: pitch 45 at the same point"
        fb_45 = session._build_ik_fallback(parse_line("goto right 0.25 0.10 0.85 pitch=90"), (0.25, 0.10, 0.85), p45_msg, holding=False)
        assert fb_45 is not None and fb_45[0].args["pitch"] == 45.0, fb_45

        # dry_run goto moves 0 steps and does not increment mutating counters
        st_before = backend.state_snapshot()["step"]
        dr_res = session.call_sync(session.dispatch_command(gd), timeout=5.0)
        assert dr_res["status"] == "ok" and "DRY-RUN REACHABLE" in dr_res["summary"], dr_res
        assert backend.state_snapshot()["step"] == st_before

        # 5. Non-SoM wrist overlay does NOT drop head frame; multiple attachments survive without overwrite
        session.call_sync(session.dispatch_command(parse_line("look left_wrist grid")), timeout=5.0)
        session.call_sync(session.dispatch_command(parse_line("look head crop=0,0,100,100 zoom=2")), timeout=5.0)
        imgs = session._planner_images()
        labels = [f.label for f in imgs]
        assert any(l == "head" or l.startswith("som:") for l in labels), labels
        assert any(l == "left_wrist" for l in labels), labels
        assert any(l == "look: left_wrist" for l in labels) or len(labels) >= 3, labels
        assert len(imgs) >= 4, labels
        # Drain cleared attachments on second call
        imgs2 = session._planner_images()
        assert len(imgs2) == 1 and imgs2[0].label == "head", [f.label for f in imgs2]

        # 6. allow_ask=False rejects ask without terminating; length+syntax retries without crashing; transient stream retry; kv_max_turns > 24
        class _FakeRobustProvider:
            name = "fake-robust"
            supports_images = True
            supports_audio_in = False
            timing = StreamTiming()
            last_usage: dict = {}
            reasoning_effort = "low"

            def __init__(self) -> None:
                self.calls = 0

            async def stream(self, messages, *, images=(), tools=(), max_tokens=512):
                self.calls += 1
                self.last_usage = {"prompt_tokens": 100, "completion_tokens": 10}
                if self.calls == 1:
                    yield 'ask "what digit is this?"\n' + 'scan "' + ("x" * 2000) + "\n"
                elif self.calls == 2:
                    last_u = str(messages[-1].content)
                    assert "SYNTAX ERROR:" in last_u and "... (2006 chars)" in last_u and len(last_u) < 1200, (len(last_u), last_u[:300])
                    self.last_usage["finish_reason"] = "length"
                    yield "goto left @"  # truncated syntax error
                elif self.calls == 3:
                    assert self.reasoning_effort == "none", f"expected none override after length, got {self.reasoning_effort}"
                    raise ProviderError("openai-compatible transport error: ReadTimeout")
                else:
                    yield 'note "recovered"\ndone "ok"\n'

        fp = _FakeRobustProvider()
        res_r = session.call_sync(
            run_planner_loop(
                request="test recovery",
                mode="live",
                provider=fp,
                cfg=PlannerConfig(max_turns=10, compact_kv=True, allow_ask=False, max_empty_retries=3, max_stream_retries=2),
                get_state=backend.state_snapshot,
                get_images=session._planner_images,
                get_notes=lambda: [],
                is_stopped=lambda: ks.stopped,
                dispatch_command=session.dispatch_command,
                on_event=lambda k, d: None,
            ),
            timeout=15.0,
        )
        assert res_r.status == "done" and fp.calls == 4, (res_r, fp.calls)

        # kv_max_turns=120 keeps >24 turns without evicting at turn 25
        max_msgs_seen = 0

        class _FakeLongKV:
            name = "fake-long-kv"
            supports_images = True
            supports_audio_in = False
            timing = StreamTiming()
            last_usage: dict = {}

            def __init__(self) -> None:
                self.c = 0

            async def stream(self, messages, *, images=(), tools=(), max_tokens=512):
                nonlocal max_msgs_seen
                self.c += 1
                max_msgs_seen = max(max_msgs_seen, len(messages))
                if self.c <= 28:
                    yield f'note "t{self.c}"\n'
                else:
                    yield 'done "long"\n'

        res_kv = session.call_sync(
            run_planner_loop(
                request="long kv",
                mode="live",
                provider=_FakeLongKV(),
                cfg=PlannerConfig(max_turns=35, compact_kv=True, kv_max_turns=120),
                get_state=backend.state_snapshot,
                get_images=session._planner_images,
                get_notes=lambda: [],
                is_stopped=lambda: ks.stopped,
                dispatch_command=session.dispatch_command,
                on_event=lambda k, d: None,
            ),
            timeout=20.0,
        )
        assert res_kv.status == "done" and max_msgs_seen == 1 + 28 * 2 + 1, (res_kv, max_msgs_seen)

        # model_terminated=False with spec_done_recheck=True nudges when auto-stop simulator is still running
        session.model_terminated = False
        session.spec_done_recheck = True
        session._turn_mutating_count = 0
        session._turn_percep_count = 0
        session._total_mutating_count = 3
        d_nudge = session.call_sync(session.dispatch_command(parse_line('done "finished"')), timeout=5.0)
        assert d_nudge["status"] == "recheck" and d_nudge["verified"] is False and "AUTO-STOP CHECK" in d_nudge.get("recheck_msg", ""), d_nudge

        # model_terminated=False with spec_done_recheck=False accepts done immediately
        session.spec_done_recheck = False
        d_env = session.call_sync(session.dispatch_command(parse_line('done "finished"')), timeout=5.0)
        assert d_env["status"] == "done" and d_env["verified"] is True, d_env
        session.model_terminated = True
    finally:
        session.close()

    # 7. Perception stopwords & rough(check-masks) formatting
    qs = extract_target_queries("Observe and remember the opponent, then precisely swap the corresponding liquid bottles in the correct orientation.")
    for junk in ("observe", "remember", "opponent", "precisely", "swap", "corresponding", "liquid", "correct", "orientation"):
        assert junk not in qs, (junk, qs)
    assert "bottle" in qs, qs
    line_r = format_thing_compact({"id": 28, "label": "screw", "center": [0.1, -0.2, 0.78], "views": ["head", "left_wrist"], "err_mm": 2.0, "flags": ["rough"], "hover": None})
    assert "rough(check-masks)" in line_r, line_r

    # 8. HexaShellBackend wait auto-sampling creates horizontal strip attachment
    saved_mods = {k: sys.modules.get(k) for k in ("hexashell", "hexashell.kernel", "hexashell.kernel.host")}
    try:
        pkg_hs = types.ModuleType("hexashell")
        pkg_k = types.ModuleType("hexashell.kernel")
        mod_h = types.ModuleType("hexashell.kernel.host")
        mod_h.CallFailed = type("CallFailed", (Exception,), {})
        mod_h.Stop = type("Stop", (Exception,), {})
        sys.modules["hexashell"] = pkg_hs
        sys.modules["hexashell.kernel"] = pkg_k
        sys.modules["hexashell.kernel.host"] = mod_h

        hs_be = HexaShellBackend(RobotKillSwitch(), sam3_url="")
        rgb = np.zeros((120, 160, 3), dtype=np.uint8)
        rgb[:, :] = (40, 80, 120)

        class _WaitHost:
            def __init__(self) -> None:
                self.step = 0
                self.verdict = None
                self.shown: dict = {}
                self.driver = types.SimpleNamespace(new_turn=lambda: None)
                self.snap = types.SimpleNamespace(seq=0, step=0, images={"head": rgb}, instruction="watch", info={})
                self.chunks: list[int] = []

            def over(self) -> bool:
                return False

            def _state(self):
                return types.SimpleNamespace(step=self.step, step_limit=500, arms={})

            def _things(self):
                return []

            def dispatch(self, name, args, kw):
                if name == "wait":
                    n = int(args[0])
                    self.chunks.append(n)
                    self.step += n
                    self.snap.step = self.step
                    return f"Waited {n} steps"
                if name == "to_world":
                    return "Spot (0.100, -0.200, 0.765)"
                if name == "to_pixel":
                    return (123.4, 234.5)
                if name == "goto" and kw.get("dry_run"):
                    return types.SimpleNamespace(reached=True, __str__=lambda s: "Move dry-run ok")
                raise AssertionError(name)

        wh = _WaitHost()
        hs_be.host = wh
        out_w = hs_be.execute(parse_line("wait 60"))
        assert out_w.ok and wh.chunks == [20, 20, 20] and wh.step == 60, (out_w, wh.chunks)
        atts = hs_be.drain_attachments(60)
        assert len(atts) == 1 and atts[0][0] == "wait" and atts[0][1].width > 900, atts
        assert hs_be.execute(parse_line("to_world head 100,200")).ok
        assert "123.4" in hs_be.execute(parse_line("to_pixel 0.1 -0.2 0.8")).summary
        hs_be.mark_cameras_shown(["head"])
        assert "head" in wh.shown
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_skills_guards_and_reasoning_cap() -> None:
    from rua_flow._vendor.freefall.providers import StreamTiming
    from rua_flow.backend import ExecOutcome
    from rua_flow.planner import _ReasoningCapHit, build_sparse_system_prompt, run_planner_loop

    # 1. Skill command parsers + prompt toggle
    pk = parse_line("pick right @T2 yaw=auto pitch=20 lift=0.14 refine=false")
    assert isinstance(pk, RobotCommand) and pk.verb == "pick" and pk.mutating and pk.args["pitch"] == 20.0 and pk.args["refine"] is False
    pl = parse_line("place left 0.1 -0.2 0.80 dx=0.01 clear=true retract=0.08")
    assert isinstance(pl, RobotCommand) and pl.verb == "place" and pl.args["clear"] is True and pl.args["offset"] == (0.01, 0.0, 0.0)
    ho = parse_line("handoff left -0.02 -0.18")
    assert isinstance(ho, RobotCommand) and ho.verb == "handoff" and ho.args["x"] == -0.02
    pr = parse_line("press right @T3 depth=0.015 times=3")
    assert isinstance(pr, RobotCommand) and pr.verb == "press" and pr.args["times"] == 3
    ps = parse_line("push left @T1 to 0.05 -0.15 z=0.785")
    assert isinstance(ps, RobotCommand) and ps.verb == "push" and ps.args["to"] == (0.05, -0.15)
    po = parse_line("pour left @T4 wait=60 side=right")
    assert isinstance(po, RobotCommand) and po.verb == "pour" and po.args["wait"] == 60 and po.args["side"] == "right"
    assert "pick <arm>" in build_sparse_system_prompt(enable_skills=True)
    assert "pick <arm>" not in build_sparse_system_prompt(enable_skills=False)

    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0.0)
    backend.scan_scene(["block", "tray"])
    session = RUASession(backend, ks, mode="live")
    session.decider = make_decider("robot-local", session.ff_config)
    session.fast_decider_mode = "off"
    session.spec_done_recheck = True
    try:
        # 2. Pick + flat-surface place (1-view mat clamps release_z near tabletop, not 1-view high top)
        with backend._cache_lock:
            backend._cached_things.append(
                {
                    "id": 99,
                    "label": "cream mat",
                    "found": True,
                    "center": [-0.02, -0.20, 0.79],
                    "top": 0.82,
                    "on_z": 0.765,
                    "size": [0.10, 0.10, 0.004],
                    "views": ["head"],
                    "flags": ["container"],
                }
            )
            backend._measured[99] = backend._cached_things[-1]
        r_pk = session.call_sync(session.dispatch_command(parse_line("pick left @T1")), timeout=10.0)
        assert r_pk["status"] == "ok" and "Picked" in r_pk["summary"], r_pk
        assert backend.arms["left"]["holding"] is True

        # 3. done_proprio_check blocks done while still holding on a place task
        session._active_request = "Place the block on the mat."
        backend._cached_task["instruction"] = session._active_request
        session._turn_mutating_count = 0
        session._turn_percep_count = 0
        session._total_mutating_count = 5
        d_hold = session.call_sync(session.dispatch_command(parse_line('done "finished"')), timeout=5.0)
        assert d_hold["status"] == "recheck" and "Still holding" in d_hold["summary"], d_hold

        # 4. pour rejects top-down held pitch >= 65
        backend.arms["left"]["angles"] = [90.0, 0.0, 0.0]
        backend._sync(force=False)
        r_pour_bad = session.call_sync(session.dispatch_command(parse_line("pour left 0.1 -0.2 0.82")), timeout=5.0)
        assert r_pour_bad["status"] == "failed" and "pitch=20" in r_pour_bad["summary"], r_pour_bad

        # Place on 1-view cream mat: surf_z clamped to 0.765+0.012=0.777, NOT 0.82!
        r_pl = session.call_sync(session.dispatch_command(parse_line("place left @T99")), timeout=10.0)
        assert r_pl["status"] == "ok" and "retracted clear" in r_pl["summary"], r_pl
        import re as _re
        mz = _re.search(r"at \([^,]+,[^,]+,([0-9.]+)\)", r_pl["summary"])
        assert mz and float(mz.group(1)) <= 0.816, r_pl["summary"]

        # 5. press, push, handoff smoke
        r_pr = session.call_sync(session.dispatch_command(parse_line("press right 0.2 -0.2 0.79 times=2")), timeout=10.0)
        assert r_pr["status"] == "ok" and "2x" in r_pr["summary"], r_pr
        r_ps = session.call_sync(session.dispatch_command(parse_line("push right 0.2 -0.2 0.78 to 0.25 -0.18")), timeout=10.0)
        assert r_ps["status"] == "ok", r_ps

        # 6. same_pose_close_guard blocks duplicate empty close at same pose; open_air_fist allows fist on press task
        backend.arms["left"]["at"] = [-0.25, -0.35, 0.80]
        backend.arms["left"]["holding"] = False
        backend._sync(force=False)
        session._active_request = "Pick the block."
        backend._cached_task["instruction"] = session._active_request
        session._last_failed_close.clear()
        c1 = session.call_sync(session.dispatch_command(parse_line("grip left close")), timeout=5.0)
        assert c1["abort_turn"] is True
        c2 = session.call_sync(session.dispatch_command(parse_line("grip left close")), timeout=5.0)
        assert c2["status"] == "deny" and "same_pose_close" in c2["summary"], c2

        backend.arms["right"]["at"] = [0.35, -0.45, 0.96]
        backend.arms["right"]["holding"] = False
        backend._sync(force=False)
        session._active_request = "Press the red button."
        backend._cached_task["instruction"] = session._active_request
        session._last_goto_descent["right"] = False
        session._last_failed_close.pop("right", None)
        cf = session.call_sync(session.dispatch_command(parse_line("grip right close")), timeout=5.0)
        assert cf["abort_turn"] is False, cf

        # 7. pre_pitch_guard skips dry_run; expected_contact and tiny_short do not abort
        orig_exec = backend.execute
        seen_cmds: list[RobotCommand] = []

        def _hook(c, rxyz=None, ay=None):
            seen_cmds.append(c)
            if c.verb == "goto" and c.args.get("contact"):
                return ExecOutcome(False, "Move right: BLOCKED at surface", blocked=True)
            if c.verb == "goto" and c.args.get("dz_test_short"):
                return orig_exec(c, rxyz, ay)
            if c.verb == "goto" and rxyz == (0.20, -0.20, 0.88):
                backend.arms["right"]["at"] = [0.20, -0.20, 0.875]
                backend._sync(force=False)
                return ExecOutcome(False, "Move right: short of target — 5 mm")
            if c.verb == "home":
                return ExecOutcome(False, "Home: left 718 mm from home\n  note: could not lift straight up")
            return orig_exec(c, rxyz, ay)

        backend.execute = _hook
        backend.arms["right"]["at"] = [0.20, -0.20, 0.85]
        backend._sync(force=False)
        session.call_sync(session.dispatch_command(parse_line("goto right 0.20 0.10 0.98 pitch=90 dry_run=true")), timeout=5.0)
        assert seen_cmds[-1].args["pitch"] == 90.0, seen_cmds[-1]
        session.call_sync(session.dispatch_command(parse_line("goto right 0.20 0.10 0.98 pitch=90")), timeout=5.0)
        assert seen_cmds[-1].args["pitch"] == 60.0, seen_cmds[-1]

        rc_ct = session.call_sync(session.dispatch_command(parse_line("goto right 0.20 -0.20 0.84 contact=true")), timeout=5.0)
        assert rc_ct["status"] == "ok" and rc_ct["abort_turn"] is False, rc_ct
        rc_ts = session.call_sync(session.dispatch_command(parse_line("goto right 0.20 -0.20 0.88")), timeout=5.0)
        assert rc_ts["abort_turn"] is False, rc_ts

        # stuck_home guard blocks 3rd consecutive stuck home at same pose
        session._home_fail_streak.clear()
        session.call_sync(session.dispatch_command(parse_line("home left")), timeout=5.0)
        session.call_sync(session.dispatch_command(parse_line("home left")), timeout=5.0)
        rh3 = session.call_sync(session.dispatch_command(parse_line("home left")), timeout=5.0)
        assert rh3["status"] == "deny" and "stuck_home" in rh3["summary"], rh3
        backend.execute = orig_exec

        # 8. stale @ref includes former spot; _ReasoningCapHit triggers effort=none draft-tail continuation; max_cmds_per_turn & [PACE]
        backend._cached_things[0]["flags"] = ["stale"]
        backend._cached_things[0]["on_z"] = 0.765
        _, _, err_st = backend.resolve_goto_xyz(parse_line(f"goto left @T{backend._cached_things[0]['id']}"))
        assert err_st and "former spot:" in err_st, err_st

        seen_user_tails: list[str] = []

        class _FakeCapProvider:
            name = "fake-cap"
            supports_images = True
            supports_audio_in = False
            timing = StreamTiming()
            last_usage: dict = {}
            reasoning_effort = "low"
            _rua_wrapped = True
            max_reasoning_chars = 9000
            max_reasoning_seconds = 28.0

            def __init__(self) -> None:
                self.n = 0

            async def stream(self, messages, *, images=(), tools=(), max_tokens=512):
                self.n += 1
                self.last_usage = {"prompt_tokens": 500, "completion_tokens": 10}
                if self.n == 1:
                    raise _ReasoningCapHit("I think I should run look head", 9500, 12.0)
                if self.n == 2:
                    assert self.reasoning_effort == "none", self.reasoning_effort
                    assert "Draft tail:" in messages[-1].content and self.max_reasoning_chars == 0
                    yield 'note "a"\nnote "b"\nnote "c"\n'  # capped at 2
                elif self.n == 3:
                    assert self.reasoning_effort == "low"
                    yield 'note "d"\n'
                else:
                    seen_user_tails.append(messages[-1].content)
                    yield 'done "ok"\n'

        session.spec_done_recheck = False
        evs_rc: list[tuple[str, dict]] = []
        res_cap = session.call_sync(
            run_planner_loop(
                request="cap test",
                mode="live",
                provider=_FakeCapProvider(),
                cfg=PlannerConfig(max_turns=8, compact_kv=True, max_cmds_per_turn=2),
                get_state=backend.state_snapshot,
                get_images=session._planner_images,
                get_notes=lambda: list(session._notes),
                is_stopped=lambda: ks.stopped,
                dispatch_command=session.dispatch_command,
                on_event=lambda k, d: evs_rc.append((k, d)),
            ),
            timeout=15.0,
        )
        assert res_cap.status == "done", res_cap
        assert any(k == "planner.reasoning_capped" for k, _ in evs_rc), evs_rc
        assert any(d.get("capped") for k, d in evs_rc if k == "planner.turn_done"), evs_rc
        assert seen_user_tails and "[PACE:" in seen_user_tails[-1], seen_user_tails
    finally:
        session.close()


def test_press_probe_container_place_and_zoom_clamp() -> None:
    import sys
    import types
    import numpy as np
    from rua_flow._vendor.freefall.providers import StreamTiming
    from rua_flow.backend import ExecOutcome, HexaShellBackend
    from rua_flow.perception import extract_target_queries
    from rua_flow.planner import run_planner_loop

    # 1. zoom clamped to [0.25, 8.0] (<=0 rejected)
    lk_hi = parse_line("look head zoom=10")
    assert isinstance(lk_hi, RobotCommand) and lk_hi.args["zoom"] == 8.0, lk_hi
    lk_lo = parse_line("look head zoom=0.05")
    assert isinstance(lk_lo, RobotCommand) and lk_lo.args["zoom"] == 0.25, lk_lo
    assert isinstance(parse_line("look head zoom=0"), Rejected)
    assert isinstance(parse_line("look head zoom=-2"), Rejected)

    # 2. perception.py new stopwords
    qs = extract_target_queries("Pressing the pressed red button according to the required times, then confirm remaining card.")
    for junk in ("pressing", "pressed", "according", "required", "times", "confirm", "confirming", "remaining"):
        assert junk not in qs, (junk, qs)
    assert "red button" in qs or "button" in qs, qs

    # 3. HexaShellBackend: @last mask alias, chunked wait total steps, scan_scene skips robot-dominated mask for synonym
    saved_mods = {k: sys.modules.get(k) for k in ("hexashell", "hexashell.kernel", "hexashell.kernel.host")}
    try:
        pkg_hs = types.ModuleType("hexashell")
        pkg_k = types.ModuleType("hexashell.kernel")
        mod_h = types.ModuleType("hexashell.kernel.host")
        mod_h.CallFailed = type("CallFailed", (Exception,), {})
        mod_h.Stop = type("Stop", (Exception,), {})
        sys.modules["hexashell"] = pkg_hs
        sys.modules["hexashell.kernel"] = pkg_k
        sys.modules["hexashell.kernel.host"] = mod_h

        hs_be = HexaShellBackend(RobotKillSwitch(), sam3_url="")
        hs_be.perception_ok = True
        rgb = np.zeros((120, 160, 3), dtype=np.uint8)

        m_coin = types.SimpleNamespace(id=21, label="coin", score=0.92, robot_share=0.05, box=[10, 10, 30, 30], centroid=(20, 20), area=400, pixels=None)
        m_arm = types.SimpleNamespace(id=30, label="cup", score=0.90, robot_share=0.80, box=[0, 0, 50, 50], centroid=(25, 25), area=2500, pixels=None)
        m_mug = types.SimpleNamespace(id=31, label="mug", score=0.88, robot_share=0.02, box=[80, 40, 110, 80], centroid=(95, 60), area=1200, pixels=None)
        measured_targets: list[object] = []

        class _MockPressHost:
            def __init__(self) -> None:
                self.step = 0
                self.verdict = None
                self.shown: dict = {}
                self.driver = types.SimpleNamespace(new_turn=lambda: None, holding=lambda a: False, squeezing=lambda a: False)
                self.scene = types.SimpleNamespace(carried={"left": {}, "right": {}})
                self.snap = types.SimpleNamespace(seq=0, step=0, images={"head": rgb}, instruction="test", info={})
                self.things_list: list[object] = []

            def over(self) -> bool:
                return False

            def _state(self):
                return types.SimpleNamespace(step=self.step, step_limit=500, arms={})

            def _things(self):
                return list(self.things_list)

            def dispatch(self, name, args, kw):
                if name == "find":
                    q = args[1]
                    if kw.get("at"):
                        return [m_coin]
                    if q == "cup":
                        return [m_arm]
                    if q == "mug":
                        return [m_mug]
                    return []
                if name == "measure":
                    tgt = args[0]
                    measured_targets.append(tgt)
                    tid = 21 if getattr(tgt, "id", None) == 21 else 31
                    th = types.SimpleNamespace(
                        id=tid, label=getattr(tgt, "label", "obj"), found=True,
                        center_xyz=(0.1, -0.2, 0.80), top=0.84, size=(0.04, 0.04, 0.04),
                        grip_yaw=0.0, on="table", views=["head"], err_mm=2.0, warning=None, step=self.step,
                        __str__=lambda s: f"Thing#{tid}",
                    )
                    self.things_list.append(th)
                    return th
                if name == "look":
                    return "ok"
                if name == "wait":
                    n = int(args[0])
                    self.step += n
                    self.snap.step = self.step
                    return f"Waited {n} steps"
                raise AssertionError(name)

        hs_be.host = _MockPressHost()
        out_m_none = hs_be.execute(parse_line("measure @last"))
        assert not out_m_none.ok and "No prior" in out_m_none.summary, out_m_none
        assert hs_be.execute(parse_line("find head at=20,20")).ok
        assert hs_be._last_mask_id == "M21"
        out_m = hs_be.execute(parse_line("measure @last"))
        assert out_m.ok and measured_targets[-1] is m_coin, (out_m, measured_targets)

        out_w = hs_be.execute(parse_line("wait 55"))
        assert out_w.ok and "Waited 55 steps" in out_w.summary and "3 head frames" in out_w.summary, out_w.summary

        hs_be.host.things_list.clear()
        res_sc = hs_be.scan_scene(["cup"], probe_subparts=False)
        assert isinstance(res_sc, dict) and 31 in (res_sc.get("measured_ids") or []), (res_sc, measured_targets)
        assert any(getattr(t, "id", None) == 31 for t in measured_targets), measured_targets
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    # 4. Skills & session: press mid-air probe, container place hang_m & short-of-target open, _stack_top_z, Rodrigues pour, raw grip close
    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0.0)
    session = RUASession(backend, ks, mode="live")
    session.decider = make_decider("robot-local", session.ff_config)
    session.fast_decider_mode = "off"
    session.spec_done_recheck = False
    try:
        orig_exec = backend.execute
        press_zs: list[float] = []

        def _press_hook(c, rxyz=None, ay=None):
            if c.verb == "goto" and c.args.get("contact") and rxyz is not None:
                z = float(rxyz[2])
                press_zs.append(z)
                backend.arms["right"]["at"] = [float(rxyz[0]), float(rxyz[1]), z]
                backend._sync(force=False)
                if z > 0.795:
                    return ExecOutcome(True, f"Move right: at ({rxyz[0]:.3f}, {rxyz[1]:.3f}, {z:.3f})", blocked=False)
                return ExecOutcome(False, "Move right: BLOCKED at button", blocked=True)
            return orig_exec(c, rxyz, ay)

        backend.execute = _press_hook
        # top_z=0.827 -> initial press_z=0.813 (no contact) -> probes deeper to 0.795 (contact!) -> repeat at 0.791 (4mm past)
        r_pr = session.call_sync(session.dispatch_command(parse_line("press right 0.20 -0.20 0.827 times=2")), timeout=10.0)
        assert r_pr["status"] == "ok" and "contact=2/2" in r_pr["summary"], (r_pr, press_zs)
        assert len(press_zs) == 3 and press_zs[0] > 0.81 and press_zs[1] <= 0.796 and abs(press_zs[2] - 0.781) < 0.002, press_zs

        # Container place: hang_m=0.173 -> release_z = 0.85 + 0.45*0.173 = 0.928, opens on short-of-target / blocked near bottom inside rim
        with backend._cache_lock:
            t_bin = {
                "id": 70, "label": "dustbin", "found": True,
                "center": [-0.30, -0.20, 0.78], "top": 0.85, "on_z": 0.765,
                "size": [0.22, 0.22, 0.17], "views": ["head", "left_wrist"], "flags": ["container"],
            }
            t_blk = {
                "id": 71, "label": "red block", "found": True,
                "center": [-0.20, -0.20, 0.785], "top": 0.805, "on_z": 0.765,
                "size": [0.04, 0.04, 0.04], "views": ["head", "left_wrist"], "flags": [],
            }
            backend._cached_things = [t_bin, t_blk]
            backend._measured[70] = t_bin
            backend._measured[71] = t_blk

        opened_arms: list[str] = []
        descent_targets: list[float] = []

        def _place_hook(c, rxyz=None, ay=None):
            if c.verb == "grip" and c.args.get("opening") == "open":
                opened_arms.append(str(c.args["arm"]))
                backend.arms[c.args["arm"]]["holding"] = False
                backend._sync(force=False)
                return ExecOutcome(True, "Opened", holding=False)
            if c.verb == "goto" and rxyz is not None and abs(float(rxyz[0]) - (-0.30)) < 0.02 and float(rxyz[2]) < 0.95:
                descent_targets.append(float(rxyz[2]))
                # Stop slightly short in z (0.935 vs 0.928) -> bottom 0.935-0.173=0.762 <= 0.85+0.015 -> must open!
                backend.arms["left"]["at"] = [-0.295, -0.20, 0.935]
                backend._sync(force=False)
                return ExecOutcome(False, "Move left: short of target — 16 mm", blocked=False)
            return orig_exec(c, rxyz, ay)

        backend.execute = _place_hook
        backend.arms["left"]["at"] = [-0.20, -0.20, 0.98]
        backend.arms["left"]["holding"] = True
        backend._sync(force=False)
        session._held_hang_m["left"] = 0.173
        session._held_above_m["left"] = 0.03
        r_pl_bin = session.call_sync(session.dispatch_command(parse_line("place left @T70")), timeout=10.0)
        assert r_pl_bin["status"] == "ok" and "left" in opened_arms, (r_pl_bin, opened_arms)
        assert descent_targets and abs(descent_targets[0] - (0.85 + 0.45 * 0.173)) < 0.002, descent_targets

        # _stack_top_z increments across two consecutive placements onto same base @T71 before next scan
        backend.execute = orig_exec
        backend.arms["left"]["at"] = [-0.25, -0.20, 0.96]
        backend.arms["left"]["holding"] = True
        backend._sync(force=False)
        session._held_hang_m["left"] = 0.02
        session._held_above_m["left"] = 0.02
        r_s1 = session.call_sync(session.dispatch_command(parse_line("place left @T71")), timeout=10.0)
        assert r_s1["status"] == "ok" and 71 in session._stack_top_z, (r_s1, session._stack_top_z)
        z_after_1 = session._stack_top_z[71][2]
        backend.arms["left"]["holding"] = True
        backend._sync(force=False)
        session._held_hang_m["left"] = 0.02
        session._held_above_m["left"] = 0.02
        r_s2 = session.call_sync(session.dispatch_command(parse_line("place left @T71")), timeout=10.0)
        assert r_s2["status"] == "ok" and session._stack_top_z[71][2] > z_after_1 + 0.03, (r_s2, session._stack_top_z)

        # Raw grip close populates _held_hang_m and _held_pitch_deg from nearest non-stale thing
        session._held_hang_m.clear()
        session._held_pitch_deg.clear()
        backend.arms["right"]["at"] = [-0.20, -0.20, 0.79]
        backend.arms["right"]["angles"] = [22.0, 0.0, 0.0]
        backend.arms["right"]["holding"] = False
        backend._sync(force=False)

        def _grip_hook(c, rxyz=None, ay=None):
            if c.verb == "grip":
                backend.arms["right"]["holding"] = True
                backend._sync(force=False)
                return ExecOutcome(True, "Closed (holding)", holding=True, data={"width_m": 0.04})
            return orig_exec(c, rxyz, ay)

        backend.execute = _grip_hook
        session.call_sync(session.dispatch_command(parse_line("grip right close")), timeout=5.0)
        assert "right" in session._held_hang_m and abs(session._held_pitch_deg["right"] - 22.0) < 0.1, (session._held_hang_m, session._held_pitch_deg)

        # Rodrigues pour shifts hand y > ty at tilt=138 when p_g=20, pitch=20 to anchor spout
        pour_cmds: list[RobotCommand] = []

        def _pour_hook(c, rxyz=None, ay=None):
            pour_cmds.append(c)
            if c.verb == "goto" and rxyz is not None:
                backend.arms["left"]["at"] = list(rxyz)
                angs = list(backend.arms["left"].get("angles") or [20.0, 0.0, 0.0])
                if c.args.get("pitch") is not None:
                    angs[0] = float(c.args["pitch"])
                if c.args.get("roll") is not None:
                    angs[2] = float(c.args["roll"])
                backend.arms["left"]["angles"] = angs
                backend._sync(force=False)
                return ExecOutcome(True, f"Move left ok roll={angs[2]:.0f}", holding=True)
            return orig_exec(c, rxyz, ay)

        backend.execute = _pour_hook
        backend.arms["left"]["at"] = [-0.25, -0.20, 0.92]
        backend.arms["left"]["angles"] = [20.0, 0.0, 0.0]
        backend.arms["left"]["holding"] = True
        backend._sync(force=False)
        session._held_pitch_deg["left"] = 20.0
        session._held_above_m["left"] = 0.09
        session._held_hang_m["left"] = 0.08
        r_po = session.call_sync(session.dispatch_command(parse_line("pour left -0.05 -0.20 0.85 wait=40")), timeout=10.0)
        assert r_po["status"] == "ok", r_po
        tilts = [c for c in pour_cmds if c.verb == "goto" and c.args.get("roll") in (55.0, 100.0, 138.0)]
        assert len(tilts) == 3, tilts
        assert tilts[-1].args["xyz"][1] > -0.20 + 0.03, f"expected +y spout compensation, got {tilts[-1].args['xyz']}"
        backend.execute = orig_exec

        # 5. [HARD PACE] triggers at 4 consecutive read-only turns
        tails_hp: list[str] = []

        class _FakeRoProvider:
            name = "fake-ro"
            supports_images = True
            supports_audio_in = False
            timing = StreamTiming()
            last_usage: dict = {}

            def __init__(self) -> None:
                self.n = 0

            async def stream(self, messages, *, images=(), tools=(), max_tokens=512):
                self.n += 1
                self.last_usage = {"prompt_tokens": 200, "completion_tokens": 5}
                tails_hp.append(messages[-1].content)
                if self.n <= 4:
                    yield f'note "ro{self.n}"\n'
                else:
                    yield 'done "ok"\n'

        res_hp = session.call_sync(
            run_planner_loop(
                request="hard pace test",
                mode="live",
                provider=_FakeRoProvider(),
                cfg=PlannerConfig(max_turns=8, compact_kv=True),
                get_state=backend.state_snapshot,
                get_images=session._planner_images,
                get_notes=lambda: list(session._notes),
                is_stopped=lambda: ks.stopped,
                dispatch_command=session.dispatch_command,
                on_event=lambda k, d: None,
            ),
            timeout=15.0,
        )
        assert res_hp.status == "done" and any("[HARD PACE:" in t for t in tails_hp), (res_hp, tails_hp[-1])
    finally:
        session.close()


def test_press_fist_open_drift_side_pick_pour_clearance() -> None:
    from rua_flow.backend import ExecOutcome
    from rua_flow.planner import build_sparse_system_prompt

    # Prompt accurately mentions some tasks evaluate only on finish & raw place z is support surface height
    p_env = build_sparse_system_prompt(allow_ask=False, model_terminated=False, enable_skills=True)
    assert "only when you finish" in p_env and "SUPPORT SURFACE" in p_env

    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0.0)
    session = RUASession(backend, ks, mode="live")
    session.decider = make_decider("robot-local", session.ff_config)
    session.fast_decider_mode = "off"
    session.spec_done_recheck = False
    try:
        orig_exec = backend.execute

        # 1. Press calibrates 4mm past measured bottom-out (0.800 -> 0.796, NOT 0.786) and opens fist on final retract
        seen: list[RobotCommand] = []

        def _cal_hook(c, rxyz=None, ay=None):
            seen.append(c)
            if c.verb == "goto" and c.args.get("contact") and rxyz is not None:
                z = float(rxyz[2])
                if z > 0.800:
                    backend.arms["right"]["at"] = [float(rxyz[0]), float(rxyz[1]), 0.804]
                    backend._sync(force=False)
                    return ExecOutcome(True, "Move right ok", blocked=False)
                # Rigid button stops arm at 0.800 even when probe commands 0.786
                backend.arms["right"]["at"] = [float(rxyz[0]), float(rxyz[1]), 0.800]
                backend._sync(force=False)
                return ExecOutcome(False, "Move right: BLOCKED at stop", blocked=True)
            return orig_exec(c, rxyz, ay)

        backend.execute = _cal_hook
        r_cal = session.call_sync(session.dispatch_command(parse_line("press right 0.20 -0.20 0.818 times=2")), timeout=10.0)
        assert r_cal["status"] == "ok" and "contact=2/2" in r_cal["summary"], r_cal
        contact_zs = [c.args["xyz"][2] for c in seen if c.verb == "goto" and c.args.get("contact")]
        assert len(contact_zs) == 3 and abs(contact_zs[2] - 0.782) < 0.002, contact_zs
        assert seen[-1].verb == "goto" and seen[-1].args.get("grip") == "open", seen[-1]

        # 2. Press aborts on catastrophic drift (below table) and opens fist
        seen.clear()

        def _drift_hook(c, rxyz=None, ay=None):
            seen.append(c)
            if c.verb == "goto" and c.args.get("contact") and rxyz is not None:
                backend.arms["right"]["at"] = [0.21, -0.45, 0.623]
                backend._sync(force=False)
                return ExecOutcome(False, "Move right: BLOCKED jammed", blocked=True)
            return orig_exec(c, rxyz, ay)

        backend.execute = _drift_hook
        r_dr = session.call_sync(session.dispatch_command(parse_line("press right 0.00 -0.17 0.814 times=5")), timeout=10.0)
        assert r_dr["status"] == "failed" and "press aborted" in r_dr["summary"], r_dr
        assert seen[-1].verb == "grip" and seen[-1].args.get("opening") == "open", seen[-1]

        # 3. Side-grasp pick (pitch=20) with auto_yaw=170 chooses yaw in [-35, 35] and retries at -25 (not +90!)
        with backend._cache_lock:
            t_bot = {
                "id": 88, "label": "bottle", "found": True,
                "center": [-0.20, -0.10, 0.86], "top": 0.96, "on_z": 0.765,
                "size": [0.07, 0.07, 0.19], "grip_yaw": 170.0, "views": ["head", "left_wrist"], "flags": [],
            }
            backend._cached_things = [t_bot]
            backend._measured[88] = t_bot
        pick_yaws: list[float] = []

        def _side_hook(c, rxyz=None, ay=None):
            if c.verb == "goto" and c.args.get("grip") == "open" and c.args.get("yaw") is not None:
                pick_yaws.append(float(c.args["yaw"]))
            if c.verb == "grip" and c.args.get("opening") == "close":
                return ExecOutcome(True, "closed empty", holding=False)
            return orig_exec(c, rxyz, ay)

        backend.execute = _side_hook
        session.call_sync(session.dispatch_command(parse_line("pick left @T88 pitch=20 yaw=auto")), timeout=10.0)
        assert len(pick_yaws) >= 2 and abs(pick_yaws[0] - (-10.0)) < 0.1 and abs(pick_yaws[1] - (-25.0)) < 0.1, pick_yaws

        # 4. Pour tilt(55) keeps hand above body-radius-aware clearance (does not dive to 0.885)
        pour_z: list[tuple[float, float]] = []

        def _pour_hook(c, rxyz=None, ay=None):
            if c.verb == "goto" and rxyz is not None:
                if c.args.get("roll") is not None:
                    pour_z.append((float(c.args["roll"]), float(rxyz[2])))
                backend.arms["left"]["at"] = list(rxyz)
                angs = list(backend.arms["left"].get("angles") or [20.0, 0.0, 0.0])
                if c.args.get("roll") is not None:
                    angs[2] = float(c.args["roll"])
                backend.arms["left"]["angles"] = angs
                backend._sync(force=False)
                return ExecOutcome(True, "ok", holding=True)
            return orig_exec(c, rxyz, ay)

        backend.execute = _pour_hook
        backend.arms["left"]["at"] = [-0.20, -0.10, 0.98]
        backend.arms["left"]["angles"] = [20.0, 0.0, 0.0]
        backend.arms["left"]["holding"] = True
        backend._sync(force=False)
        session._held_pitch_deg["left"] = 20.0
        session._held_hang_m["left"] = 0.129
        session._held_above_m["left"] = 0.079
        r_po = session.call_sync(session.dispatch_command(parse_line("pour left -0.02 0.00 0.85 wait=30")), timeout=10.0)
        assert r_po["status"] == "ok", r_po
        z55 = [z for r, z in pour_z if r == 55.0][0]
        assert z55 >= 0.93, f"expected tilt(55) z >= 0.93, got {z55}"
        backend.execute = orig_exec
    finally:
        session.close()


def test_release_polish_and_thin_pick() -> None:
    import argparse
    import contextlib
    import io
    import rua_flow
    from rua_flow.backend import ExecOutcome
    from rua_flow.cli import cmd_doctor
    from rua_flow.planner import build_sparse_system_prompt

    assert rua_flow.__version__ == "0.1.0", rua_flow.__version__
    assert not hasattr(__import__("rua_flow.planner", fromlist=["_"]), "_apply_reasoning_effort")

    # Proxy URL userinfo and RUA_FLOW_PROXY passwords are always redacted
    from rua_flow.redact import redact_text

    red1 = redact_text("ConnectError via http://alice:pw@proxy.example.invalid:8080")
    assert "alice" not in red1 and ":pw@" not in red1 and "[redacted]@" in red1, red1
    prev_rp = os.environ.get("RUA_FLOW_PROXY")
    try:
        os.environ["RUA_FLOW_PROXY"] = "http://bob:LongProxyPass999@proxy.example.invalid:8080"
        red2 = redact_text("auth failed for LongProxyPass999 at upstream")
        assert "LongProxyPass999" not in red2 and "[redacted]" in red2, red2
    finally:
        if prev_rp is None:
            os.environ.pop("RUA_FLOW_PROXY", None)
        else:
            os.environ["RUA_FLOW_PROXY"] = prev_rp

    p_model = build_sparse_system_prompt(allow_ask=False, model_terminated=True, enable_skills=True)
    assert "fast Decider" not in p_model, p_model

    # cmd_doctor masks proxy URLs/credentials and checks DEEPSEEK_API_KEY / TYPESAFE_API_KEY
    sentinel_proxy = "http://user:dummy-pw@proxy.example.invalid:8888"
    sentinel_key = "dummy-deepseek-secret"
    touched = {
        "HTTP_PROXY": sentinel_proxy,
        "HTTPS_PROXY": sentinel_proxy,
        "ALL_PROXY": sentinel_proxy,
        "http_proxy": None,
        "https_proxy": None,
        "all_proxy": None,
        "DEEPSEEK_API_KEY": sentinel_key,
        "TYPESAFE_API_KEY": None,
    }
    prev = {k: os.environ.get(k) for k in touched}
    orig_urlopen = urllib.request.urlopen

    def _offline_urlopen(*_a, **_kw):
        raise OSError("offline")

    buf = io.StringIO()
    try:
        for k, v in touched.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        urllib.request.urlopen = _offline_urlopen
        with contextlib.redirect_stdout(buf):
            rc = cmd_doctor(argparse.Namespace(sam3_url="http://127.0.0.1:18400", valen_url="http://127.0.0.1:18310"))
        assert rc == 0, rc
    finally:
        urllib.request.urlopen = orig_urlopen
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    out = buf.getvalue()
    assert "RUA-Flow Doctor" in out, out
    from rua_flow.paths import FREEFALL_SRC, PROJECT_ROOT
    from rua_flow.viewer import server as viewer_server

    assert FREEFALL_SRC.is_dir(), FREEFALL_SRC
    assert viewer_server.ROOT == PROJECT_ROOT, (viewer_server.ROOT, PROJECT_ROOT)
    assert (viewer_server.DEFAULT_WEB_DIR / "index.html").is_file(), viewer_server.DEFAULT_WEB_DIR
    assert "dummy-pw" not in out and "proxy.example.invalid" not in out and sentinel_key not in out, out
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "DEEPSEEK_API_KEY", "TYPESAFE_API_KEY"):
        assert k in out, f"missing {k} in doctor output:\n{out}"

    # Raw-xyz pick detects thin objects (top_z - table_z < 0.012m) while rejecting thicker empty closes
    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0.0)
    session = RUASession(backend, ks, mode="live")
    session.decider = make_decider("robot-local", session.ff_config)
    session.fast_decider_mode = "off"
    session.spec_done_recheck = False
    try:
        orig_exec = backend.execute

        def _empty_close_hook(c, rxyz=None, ay=None):
            if c.verb == "grip" and c.args.get("opening") == "close":
                return ExecOutcome(True, "closed empty", holding=False)
            return orig_exec(c, rxyz, ay)

        backend.execute = _empty_close_hook
        r_thin = session.call_sync(session.dispatch_command(parse_line("pick left -0.15 -0.05 0.775")), timeout=10.0)
        assert r_thin["status"] == "ok" and "thin item" in r_thin.get("summary", ""), r_thin

        r_thick = session.call_sync(session.dispatch_command(parse_line("pick left -0.15 -0.05 0.805")), timeout=10.0)
        assert r_thick["status"] != "ok", r_thick
        backend.execute = orig_exec
    finally:
        session.close()


def test_multi_embodiment_profiles_skills_and_bench_backend() -> None:
    import types
    import numpy as np
    from rua_flow.backends.hexashell_bench import HexaShellBenchBackend
    from rua_flow.backends.runner import run_bench_episode
    from rua_flow.planner import build_compact_delta, build_sparse_system_prompt
    from rua_flow.profiles import get_profile, list_profiles
    from rua_flow.skills import DEFAULT_SKILL_REGISTRY

    # 1. Profile registry & capability contracts
    profs = list_profiles()
    for name in ("robodojo", "robotwin", "libero", "liberopro2", "liberomax", "robocasa"):
        assert name in profs, profs
    p_rd = get_profile("robodojo")
    p_lib = get_profile("libero")
    p_casa = get_profile("robocasa")
    p_twin = get_profile("robotwin")

    assert p_rd.has_dual_arm and not p_rd.has_mobile_base and not p_rd.env_terminated
    assert p_lib.is_single_arm and p_lib.table_z == 0.0 and p_lib.supports_arc and not p_lib.supports_light_grip
    assert p_casa.is_single_arm and p_casa.has_mobile_base and p_casa.supports_rim_pick and p_casa.supports_push_arc and p_casa.supports_light_grip
    assert p_twin.has_dual_arm and p_twin.env_terminated

    # Camera alias non-collision: RoboDojo `left` -> `left_wrist`, RoboCasa `left` -> `left`!
    assert p_rd.resolve_cam("left") == "left_wrist"
    assert p_casa.resolve_cam("left") == "left"
    assert p_casa.resolve_cam("right") == "right"
    assert p_lib.resolve_cam("head") == "agentview"

    # 2. Profile-aware command parsing & capability rejection
    c_lib_pick = parse_line("pick @T1", profile=p_lib)
    assert isinstance(c_lib_pick, RobotCommand) and c_lib_pick.args["arm"] == "arm" and c_lib_pick.args["ref"] == "T1", c_lib_pick
    c_lib_goto = parse_line("goto 0.42 0.05 0.08 pitch=90 speed=0.12", profile=p_lib)
    assert isinstance(c_lib_goto, RobotCommand) and c_lib_goto.args["arm"] == "arm" and c_lib_goto.args["speed"] == 0.12
    c_lib_arc = parse_line("arc 0.40 0.10 0.15 angle=45 axis=0,0,1", profile=p_lib)
    assert isinstance(c_lib_arc, RobotCommand) and c_lib_arc.verb == "arc" and c_lib_arc.args["angle"] == 45.0
    assert isinstance(parse_line("handoff arm", profile=p_lib), Rejected)
    assert isinstance(parse_line("drive forward=0.3", profile=p_lib), Rejected)
    assert isinstance(parse_line("grip light", profile=p_lib), Rejected)
    assert isinstance(parse_line("rim_pick @T1", profile=p_rd), Rejected)

    c_casa_drive = parse_line("drive forward=0.4 left=-0.1 turn=30", profile=p_casa)
    assert isinstance(c_casa_drive, RobotCommand) and c_casa_drive.args["forward"] == 0.4 and c_casa_drive.args["turn"] == 30.0
    c_casa_to = parse_line("drive to=@T1 heading=90", profile=p_casa)
    assert isinstance(c_casa_to, RobotCommand) and c_casa_to.args["to"] == "@T1" and c_casa_to.args["heading"] == 90.0
    c_casa_light = parse_line("grip light", profile=p_casa)
    assert isinstance(c_casa_light, RobotCommand) and c_casa_light.args["opening"] == "light"
    c_casa_push_arc = parse_line("push_arc 0.5 0.2 1.1 angle=-60 press=0.03 tilt=20", profile=p_casa)
    assert isinstance(c_casa_push_arc, RobotCommand) and c_casa_push_arc.verb == "push_arc"
    c_casa_rim = parse_line("rim_pick @T5 pitch=45 inset=0.012 lift=0.10", profile=p_casa)
    assert isinstance(c_casa_rim, RobotCommand) and c_casa_rim.verb == "rim_pick" and c_casa_rim.args["ref"] == "T5"
    c_casa_look = parse_line("look left", profile=p_casa)
    assert isinstance(c_casa_look, RobotCommand) and c_casa_look.args["cams"] == "left"

    # 3. Profile-aware prompts & SkillRegistry capability gating
    assert DEFAULT_SKILL_REGISTRY.is_supported("handoff", p_rd) is True
    assert DEFAULT_SKILL_REGISTRY.is_supported("handoff", p_lib) is False
    assert DEFAULT_SKILL_REGISTRY.is_supported("pick", p_lib) is True

    pr_lib = build_sparse_system_prompt(profile=p_lib, model_terminated=False)
    assert "agentview" in pr_lib and "arc " in pr_lib and "handoff" not in pr_lib and "drive " not in pr_lib, pr_lib[:400]
    pr_casa = build_sparse_system_prompt(profile=p_casa, model_terminated=False)
    assert "drive " in pr_casa and "rim_pick " in pr_casa and "push_arc " in pr_casa and "grip light" in pr_casa, pr_casa[:600]

    delta_casa = build_compact_delta(
        turn=1,
        state={"step": 0, "step_limit": 500, "arms": {"arm": {"at": [0.3, 0.0, 1.1], "angles": [90, 0, 0], "gripper": 1.0}}, "base": [0.1, -0.2], "heading": 15.0},
        prev_results=(),
        dropped_cmds=0,
        scene_text="(none)",
        include_scene=True,
        new_notes=(),
        image_labels=("left(512x512)",),
        profile=p_casa,
    )
    assert "base=(0.100,-0.200) hdg=15°" in delta_casa and "drive/arc/push_arc/rim_pick" in delta_casa, delta_casa

    # 4. Generalized skills on LIBERO mock (table_z = 0.0m, single arm!)
    ks_lib = RobotKillSwitch()
    be_lib = MockRobotBackend(ks_lib, step_delay_s=0.0, profile="libero")
    sess_lib = RUASession(be_lib, ks_lib, mode="live")
    sess_lib.decider = make_decider("robot-local", sess_lib.ff_config)
    try:
        # LIBERO profile has env_terminated=True, so model_terminated defaults to False unless overridden by env
        assert sess_lib.model_terminated is False
        saved_mt = os.environ.get("RUA_FLOW_MODEL_TERMINATED")
        try:
            os.environ["RUA_FLOW_MODEL_TERMINATED"] = "1"
            sess_lib_manual = RUASession(be_lib, RobotKillSwitch(), mode="live")
            try:
                assert sess_lib_manual.model_terminated is True
            finally:
                sess_lib_manual.close()
        finally:
            if saved_mt is None:
                os.environ.pop("RUA_FLOW_MODEL_TERMINATED", None)
            else:
                os.environ["RUA_FLOW_MODEL_TERMINATED"] = saved_mt
        assert sess_lib.gate.policy.floor_z == -0.05
        sc = be_lib.scan_scene(["red block", "green cup", "tray"])
        assert sc["ok"] and len(sc["measured_ids"]) >= 2, sc
        # Pick & place near z=0.0 (would have been denied/clamped by old table_z=0.765 hardcoding!)
        r_pk = sess_lib.call_sync(sess_lib.dispatch_command(parse_line("pick @T1", profile=p_lib)), timeout=10.0)
        assert r_pk["status"] == "ok", r_pk
        assert be_lib.state_snapshot()["arms"]["arm"]["holding"] is True
        r_pl = sess_lib.call_sync(sess_lib.dispatch_command(parse_line("place @T4", profile=p_lib)), timeout=10.0)
        assert r_pl["status"] == "ok", r_pl
        assert be_lib.state_snapshot()["arms"]["arm"]["holding"] is False
        # Press & push near z=0.0
        r_pr = sess_lib.call_sync(sess_lib.dispatch_command(parse_line("press @T1", profile=p_lib)), timeout=10.0)
        assert r_pr["status"] == "ok", r_pr
        r_pu = sess_lib.call_sync(sess_lib.dispatch_command(parse_line("push @T1 to 0.50 0.05", profile=p_lib)), timeout=10.0)
        assert r_pu["status"] == "ok", r_pu
        # Pour using arm_x_forward kinematics
        r_pk3 = sess_lib.call_sync(sess_lib.dispatch_command(parse_line("pick @T3 pitch=20", profile=p_lib)), timeout=10.0)
        assert r_pk3["status"] == "ok", r_pk3
        r_pour = sess_lib.call_sync(sess_lib.dispatch_command(parse_line("pour @T4 wait=15", profile=p_lib)), timeout=10.0)
        assert r_pour["status"] == "ok", r_pour
        # Verify planner images use agentview (not head)
        imgs_lib = sess_lib._planner_images()
        assert imgs_lib and any("agentview" in (f.label or "") or "som:" in (f.label or "") for f in imgs_lib), [f.label for f in imgs_lib]
    finally:
        sess_lib.close()

    # 5. Generalized skills + drive/rim_pick/arc/push_arc on RoboCasa mock (mobile base, no XY bounds)
    ks_casa = RobotKillSwitch()
    be_casa = MockRobotBackend(ks_casa, step_delay_s=0.0, profile="robocasa")
    sess_casa = RUASession(be_casa, ks_casa, mode="live")
    sess_casa.decider = make_decider("robot-local", sess_casa.ff_config)
    try:
        sc_c = be_casa.scan_scene(["ceramic bowl", "tray"])
        assert sc_c["ok"], sc_c
        # Wide bowl triggers rim_pick suggestion on normal pick
        r_wide = sess_casa.call_sync(sess_casa.dispatch_command(parse_line("pick @T5", profile=p_casa)), timeout=10.0)
        assert r_wide["status"] == "ok" and "rim_pick" in r_wide["summary"], r_wide
        assert be_casa.state_snapshot()["arms"]["arm"]["holding"] is True
        sess_casa.call_sync(sess_casa.dispatch_command(parse_line("grip open", profile=p_casa)), timeout=10.0)
        # Drive across multi-meter kitchen (unbounded XY!)
        r_drv = sess_casa.call_sync(sess_casa.dispatch_command(parse_line("drive forward=1.2 left=-0.3 turn=20", profile=p_casa)), timeout=10.0)
        assert r_drv["status"] == "ok", r_drv
        assert be_casa.state_snapshot()["base"][0] > 1.0
        # rim_pick + arc + push_arc
        r_rim = sess_casa.call_sync(sess_casa.dispatch_command(parse_line("rim_pick @T5 lift=0.08", profile=p_casa)), timeout=10.0)
        assert r_rim["status"] == "ok" and be_casa.state_snapshot()["arms"]["arm"]["holding"] is True, r_rim
        r_arc = sess_casa.call_sync(sess_casa.dispatch_command(parse_line("arc 0.40 0.0 1.00 angle=35", profile=p_casa)), timeout=10.0)
        assert r_arc["status"] == "ok", r_arc
        r_pa = sess_casa.call_sync(sess_casa.dispatch_command(parse_line("push_arc 0.40 0.0 1.00 angle=-45", profile=p_casa)), timeout=10.0)
        assert r_pa["status"] == "ok", r_pa
        # Overview images include BOTH `left` (or SoM) and `right`
        imgs_casa = sess_casa._planner_images()
        lbls_casa = [f.label or "" for f in imgs_casa]
        assert any("right" in l for l in lbls_casa) and any(("left" in l or "som:" in l) for l in lbls_casa), lbls_casa
    finally:
        sess_casa.close()

    # 6. HexaShellBenchBackend unit test with fake CasaSession / CasaHost (including Stop verdict)
    saved_mods = {k: sys.modules.get(k) for k in ("hexashell", "hexashell.kernel", "hexashell.kernel.host")}
    try:
        pkg_hs = types.ModuleType("hexashell")
        pkg_k = types.ModuleType("hexashell.kernel")
        mod_h = types.ModuleType("hexashell.kernel.host")
        CallFailedCls = type("CallFailed", (Exception,), {"__init__": lambda self, kind, text: (Exception.__init__(self, text), setattr(self, "kind", kind), setattr(self, "text", text)) and None})
        StopCls = type("Stop", (Exception,), {})
        mod_h.CallFailed = CallFailedCls
        mod_h.Stop = StopCls
        sys.modules["hexashell"] = pkg_hs
        sys.modules["hexashell.kernel"] = pkg_k
        sys.modules["hexashell.kernel.host"] = mod_h

        img = np.full((64, 64, 3), 80, dtype=np.uint8)
        calls_seen: list[tuple[str, tuple, dict]] = []

        class _FakeCasaHost:
            def __init__(self) -> None:
                self.scene = object()
                self.dropped = False
                self.holding = False
                self.at = [0.35, 0.0, 1.05]
                self.base = [0.0, 0.0]
                self.heading = 0.0
                self._th = types.SimpleNamespace(
                    id=1, label="bowl", found=True, center_xyz=(0.55, 0.0, 0.93), top=0.96, on_z=0.90,
                    size=(0.14, 0.14, 0.06), grip_yaw=0.0, on="counter", round=True, views=["left", "right"],
                    err_mm=2.0, warning=None, masks={}, step=0,
                )

            def _state(self):
                return types.SimpleNamespace(
                    step=sess_fake.step, step_limit=500, at=tuple(self.at), angles=(90.0, 0.0, 0.0),
                    gripper=0.25 if self.holding else 1.0, width_m=0.02 if self.holding else 0.08,
                    holding=self.holding, base=tuple(self.base), heading=self.heading,
                )

            def _things(self):
                return [self._th]

            def pictures(self):
                return {"left": img, "right": img, "wrist": img}

        class _FakeCasaSession:
            def __init__(self) -> None:
                self.step = 0
                self.step_limit = 500
                self.over = False
                self.perception = True
                self.instruction = "Close the fridge door"
                self.facts = {}
                self.host = None
                self.verdict = None
                self.closed = False

            def open(self, settings, rec, attach):
                self.host = _FakeCasaHost()

            def frames(self):
                return self.host.pictures()

            def dispatch(self, name, args, kwargs):
                calls_seen.append((name, args, kwargs))
                if name == "rim_pick" and kwargs.get("dry_run"):
                    return types.SimpleNamespace(executed=True, pinch=(0.52, 0.0, 0.945), holding=False)
                self.step += 5
                if name == "drive":
                    self.host.base[0] += float(kwargs.get("forward", 0.0))
                    return types.SimpleNamespace(reached=True, blocked=False, err_mm=1.0, __str__=lambda s: "Drive: ok")
                if name == "goto":
                    self.host.at = list(kwargs["xyz"])
                    return types.SimpleNamespace(ok=True, reached=True, moved=True, blocked=False, err_mm=0.5, __str__=lambda s: "Move: ok")
                if name == "rim_pick":
                    self.host.holding = True
                    return types.SimpleNamespace(ok=True, executed=True, holding=True, width_m=0.02, top=0.96, on_z=0.90, __str__=lambda s: "RimPick: ok")
                if name == "push_arc":
                    self.over = True
                    self.verdict = {"success": True, "step": self.step, "step_limit": 500}
                    raise StopCls("the environment reports SUCCESS: the task is complete")
                if name == "find":
                    return [types.SimpleNamespace(id=1, label="bowl", score=0.95, robot_share=0.0, box=[10, 10, 40, 40], centroid=(25, 25), area=900, pixels=None)]
                if name == "measure":
                    return self.host._th
                return types.SimpleNamespace(ok=True, __str__=lambda s: f"{name}: ok")

            def conclude(self, timeout_s):
                return self.verdict or {"success": False, "step": self.step, "step_limit": 500}

            def close(self):
                self.closed = True

        sess_fake = _FakeCasaSession()
        ks_b = RobotKillSwitch()
        be_b = HexaShellBenchBackend(ks_b, bench="robocasa", task="CloseFridge", seed=0, sam3_url="", session=sess_fake)
        try:
            snap0 = be_b.open()
            assert snap0["connected"] is True and snap0["profile"] == "robocasa" and snap0["base"] == [0.0, 0.0], snap0
            sc_b = be_b.scan_scene(["bowl"])
            assert sc_b["ok"] and sc_b["measured_ids"] == [1], sc_b
            o_drv = be_b.execute(parse_line("drive forward=0.3", profile=p_casa))
            assert o_drv.ok and be_b.state_snapshot()["base"][0] == 0.3, o_drv
            o_gt = be_b.execute(parse_line("goto 0.50 0.0 1.02 gentle=true", profile=p_casa), (0.50, 0.0, 1.02), None)
            assert o_gt.ok, o_gt
            # Verify `gentle=True` mapped cleanly to `speed=0.10` (no `gentle` kwarg sent to ArmHost!)
            gt_call = [c for c in calls_seen if c[0] == "goto"][-1]
            assert gt_call[1] == () and gt_call[2].get("speed") == 0.18 and "gentle" not in gt_call[2], gt_call
            preview_step = sess_fake.step
            pinch = be_b.preview_rim_pick(parse_line("rim_pick @T1", profile=p_casa), (0.55, 0.0, 0.93))
            assert pinch == (0.52, 0.0, 0.945) and sess_fake.step == preview_step and not sess_fake.host.holding
            o_rim = be_b.execute(parse_line("rim_pick @T1", profile=p_casa), (0.55, 0.0, 0.93), None)
            assert o_rim.ok and o_rim.holding is True, o_rim
            # Stop raises episode_over with verdict success=True
            o_stop = be_b.execute(parse_line("push_arc 0.60 0.20 1.10 angle=-60", profile=p_casa), (0.60, 0.20, 1.10), None)
            assert o_stop.episode_over is True and o_stop.ok is True and o_stop.data["verdict"]["success"] is True, o_stop
            v_fin = be_b.finish()
            assert v_fin and v_fin["success"] is True
        finally:
            be_b.close()
            assert sess_fake.closed is True
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v




def test_harness_v3_geometry_and_parsers() -> None:
    import numpy as np
    from rua_flow.commands import RobotCommand, RobotLineParser, parse_line
    from rua_flow.geometry import (
        archimedean_spiral_offsets,
        detect_dark_cavity_in_roi,
        detect_handle_from_depth,
        estimate_fixture_frame,
        estimate_hinge_from_panel_and_handle,
        resolve_directional_vector,
    )
    from rua_flow.perception import extract_target_queries
    from rua_flow.profiles import ROBOCASA_PROFILE, ROBODOJO_PROFILE

    # 1. HTML/DSML leakage sanitizer
    lp = RobotLineParser(profile=ROBODOJO_PROFILE)
    items = lp.feed('scan "coin" "slot"</br>look head grid</br>\npick left @T1</br>\nscan "nut" "bolt"</｜DSML｜ parameter>\n')
    assert len(items) == 4 and all(isinstance(x, RobotCommand) for x in items), items
    assert items[2].args["ref"] == "T1"
    assert all("DSML" not in q and "</" not in q for q in items[3].args["queries"])

    # 2. Adverb stripping in extract_target_queries
    qs = extract_target_queries("Fully slide the top dishwasher rack out.")
    assert "shelf" in extract_target_queries("Navigate to the shelves."), extract_target_queries("Navigate to the shelves.")
    assert "dishwasher rack" in qs or "rack" in qs, qs

    # 3. Mobile-base fixture outward normal (-Y drawer!)
    fr = estimate_fixture_frame((0.04, 0.58, 0.75), (0.45, 0.06, 0.22), base_xy=(0.04, 0.10))
    assert fr.n_out == (0.0, -1.0, 0.0)
    assert resolve_directional_vector("back", fr, has_mobile_base=True) == (0.0, -1.0, 0.0)

    # 4. Depth protrusion handle detector + Universal Hinge Law (side-hinged cabinet)
    pose = np.eye(4)
    pose[:3, 0] = [0.0, -1.0, 0.0]
    pose[:3, 1] = [0.0, 0.0, 1.0]
    pose[:3, 2] = [-1.0, 0.0, 0.0]
    pose[:3, 3] = [0.0, 0.60, 1.50]
    depth = np.full((256, 256), 0.40, dtype=np.float32)
    depth[100:156, 62:74] = 0.365
    fc = estimate_fixture_frame((0.40, 0.60, 1.50), (0.04, 0.44, 0.60), base_xy=(0.0, 0.60))
    h = detect_handle_from_depth(depth, {"pose": pose, "focal": 256.0, "width": 256, "height": 256}, fc)
    assert h is not None and h.orientation == "vertical" and h.roll_deg == 0.0
    class _FakeCameraInfo:
        position = tuple(float(v) for v in pose[:3, 3])
        rotation = pose[:3, :3].tolist()
        focal_px = 256.0
        fy_px = None
        center_px = (127.5, 127.5)
        width = 256
        height = 256
        k = None
    h_dc = detect_handle_from_depth(depth, _FakeCameraInfo(), fc)
    assert h_dc is not None and h_dc.orientation == "vertical" and abs(h_dc.xyz[1] - h.xyz[1]) < 0.01
    hg = estimate_hinge_from_panel_and_handle(fc, h.xyz, mode="pull")
    assert hg.kind == "side_right" and hg.axis == (0.0, 0.0, 1.0) and hg.angle_deg > 0
    # Verify thick SAM3 cabinet box (depth=0.50m) still anchors hinge on physical door plane near handle, not 25cm off-plane!
    fc_thick = estimate_fixture_frame((0.50, 0.0, 1.56), (0.50, 0.44, 0.60), base_xy=(0.0, 0.0))
    hg_thick = estimate_hinge_from_panel_and_handle(fc_thick, (0.37, 0.16, 1.56), mode="pull")  # thick_box_hinge
    assert abs(hg_thick.hinge_xyz[0] - 0.395) < 0.02, hg_thick
    # Off-center drawer along kitchen counter (0.26, 0.58) with robot facing +X must resolve n_out=(-1, 0, 0)!
    fd_off = estimate_fixture_frame((0.26, 0.58, 0.75), (0.08, 0.45, 0.25), base_xy=(0.0, 0.0), base_heading_deg=0.0)  # offcenter_drawer
    assert fd_off.n_out == (-1.0, 0.0, 0.0), fd_off

    # 4b. v4.3 PCA (length_major, width_minor, height_z) + grip_yaw fixture frames (real RoboCasa & RoboDojo geometry!)
    # Drawer panel: X-constant panel at (0.264, 0.585), long side 44.2cm along World-Y -> grip_yaw=-90 deg
    fd_pca = estimate_fixture_frame(
        (0.264, 0.585, 0.750), (0.442, 0.0003, 0.138),
        panel_grip_yaw_deg=-90.0, base_xy=(0.0, 0.0), base_heading_deg=0.0,
        pour_axis_convention="arm_x_forward",
    )
    assert fd_pca.n_out == (-1.0, 0.0, 0.0) and abs(fd_pca.width_m - 0.442) < 1e-3, fd_pca
    # Upper cabinet door: X-constant panel at (0.373, -0.182), long side 50.9cm along World-Y -> grip_yaw=90 deg
    fc_pca = estimate_fixture_frame(
        (0.373, -0.182, 1.566), (0.5087, 0.0135, 0.2781),
        panel_grip_yaw_deg=90.0, base_xy=(0.0, 0.0), base_heading_deg=0.0,
        pour_axis_convention="arm_x_forward",
    )
    assert fc_pca.n_out == (-1.0, 0.0, 0.0) and abs(fc_pca.width_m - 0.5087) < 1e-3, fc_pca
    # Open tall door: right-side edge-on panel sticking out along +X at (0.437, -0.243), grip_yaw=0 deg -> n_out=(0,+1,0), push closes inward (-90 deg)!
    ff_pca = estimate_fixture_frame(
        (0.437, -0.243, 1.278), (0.338, 0.1171, 0.8395),
        panel_grip_yaw_deg=0.0, base_xy=(0.0, 0.0), base_heading_deg=0.0,
        pour_axis_convention="arm_x_forward",
    )
    assert ff_pca.n_out == (0.0, 1.0, 0.0) and abs(ff_pca.width_m - 0.338) < 1e-3, ff_pca
    hf_close = estimate_hinge_from_panel_and_handle(
        ff_pca, (0.315, -0.200, 1.319), mode="push", default_angle_deg=90.0, base_heading_deg=0.0
    )
    assert hf_close.hinge_xyz[0] > 0.55 and hf_close.angle_deg < 0.0, hf_close
    # RoboDojo PCA convention (arm_y_forward: grip_yaw IS the normal angle)
    fr_rd = estimate_fixture_frame(
        (0.0, 0.55, 0.90), (0.45, 0.02, 0.30),
        panel_grip_yaw_deg=90.0, base_xy=(0.0, 0.0), base_heading_deg=90.0,
        pour_axis_convention="arm_y_forward",
    )
    assert fr_rd.n_out == (0.0, -1.0, 0.0) and abs(fr_rd.width_m - 0.45) < 1e-3, fr_rd

    # 5. Bottom-hinged oven door
    fo = estimate_fixture_frame((0.45, 0.0, 1.05), (0.04, 0.36, 0.24), base_xy=(0.0, 0.0))
    ho = estimate_hinge_from_panel_and_handle(fo, (0.42, 0.0, 1.14), mode="pull")
    assert ho.kind == "bottom" and ho.hinge_xyz[2] < 0.95

    # 6. Wrist dark-cavity slot detector & spiral offsets
    img = np.full((120, 120, 3), 200, dtype=np.uint8)
    img[55:63, 72:78, :] = 30
    cav = detect_dark_cavity_in_roi(img, (60.0, 60.0))
    assert cav is not None and abs(cav[0] - 74.5) < 2.0 and abs(cav[1] - 58.5) < 2.0
    assert len(archimedean_spiral_offsets(0.012, 0.004)) == 12

    # 7. New v3.0 command grammar
    c_ins = parse_line('insert right @T2 query="keyhole" depth=0.03 twist=90', profile=ROBODOJO_PROFILE)
    assert isinstance(c_ins, RobotCommand) and c_ins.verb == "insert" and c_ins.args["twist"] == 90.0
    c_sw = parse_line("swing @T1 mode=pull", profile=ROBOCASA_PROFILE)
    assert isinstance(c_sw, RobotCommand) and c_sw.args["hinge"] == "auto"
    c_pl = parse_line("place 0.40 -0.05 0.965 top=false approach=front", profile=ROBOCASA_PROFILE)
    assert isinstance(c_pl, RobotCommand) and c_pl.args["approach"] == "front"


def test_harness_v3_align_insert_and_ratchet_skills() -> None:
    import asyncio
    from rua_flow.backend import MockRobotBackend
    from rua_flow.commands import RobotCommand
    from rua_flow.profiles import ROBODOJO_PROFILE
    from rua_flow.safety import RobotKillSwitch
    from rua_flow.session import RUASession
    from rua_flow.skills import _skill_align, _skill_insert, _skill_turn_knob

    ks = RobotKillSwitch()
    be = MockRobotBackend(ks, profile=ROBODOJO_PROFILE)
    sess = RUASession(be, ks, mode="live")
    try:
        # Stub wrist visual servo returning 4mm corrected coordinate
        calls = {"n": 0}
        def fake_wrist(cam, target_xyz, **kw):
            calls["n"] += 1
            return {
                "xyz": (0.124, -0.216, float(target_xyz[2])),
                "px": (320.0, 240.0),
                "hint_px": (315.0, 244.0),
                "mm_per_px": 0.45,
                "source": "dark_cavity",
                "score": 0.9,
            }
        be.measure_wrist_target = fake_wrist  # type: ignore[method-assign]

        res_a = asyncio.run(_skill_align(sess, RobotCommand("align", {"arm": "right", "xyz": (0.120, -0.220, 0.780), "z": 0.780, "tol_mm": 2.0}, "align right")))
        assert res_a["status"] == "ok", res_a
        assert abs(res_a["aligned_xyz"][0] - 0.124) < 0.002 and abs(res_a["aligned_xyz"][1] + 0.216) < 0.002, res_a
        assert "right_wrist" in sess._want_wrist_cams, sess._want_wrist_cams

        # Test insert with twist
        res_i = asyncio.run(_skill_insert(sess, RobotCommand("insert", {"arm": "right", "xyz": (0.120, -0.220, 0.790), "depth": 0.025, "twist": 90.0, "align": True}, "insert right")))
        assert res_i["status"] == "ok" and "twisted +90" in res_i["summary"], res_i

        # Test gimbal-lock-free yaw ratcheting in turn_knob (pitch=90, angle=360)
        res_k = asyncio.run(_skill_turn_knob(sess, RobotCommand("turn_knob", {"arm": "left", "xyz": (-0.25, -0.18, 0.80), "angle": 360.0, "pitch": 90.0}, "turn_knob left")))
        assert res_k["status"] == "ok" and "yaw-ratchet" in res_k["summary"], res_k
    finally:
        sess.close()


def test_harness_v4_guards_and_thin_push() -> None:
    import asyncio
    from rua_flow.backend import MockRobotBackend
    from rua_flow.commands import RobotCommand
    from rua_flow.profiles import LIBERO_PROFILE, ROBODOJO_PROFILE
    from rua_flow.safety import RobotKillSwitch
    from rua_flow.session import RUASession
    from rua_flow.skills import _skill_handoff, _skill_place, _skill_push

    # 1. Open-empty gripper guard rejects place and handoff immediately without wasting steps
    ks = RobotKillSwitch()
    be = MockRobotBackend(ks, profile=ROBODOJO_PROFILE, step_delay_s=0.0)
    sess = RUASession(be, ks, mode="live")
    try:
        be.arms["right"]["holding"] = False
        be.arms["right"]["gripper"] = 1.0
        r_pl = asyncio.run(_skill_place(sess, RobotCommand("place", {"arm": "right", "xyz": (0.10, -0.20, 0.77)}, "place right 0.10 -0.20 0.77")))
        assert r_pl["status"] == "failed" and "open and empty" in r_pl["summary"], r_pl

        be.arms["left"]["holding"] = False
        be.arms["left"]["gripper"] = 1.0
        r_ho = asyncio.run(_skill_handoff(sess, RobotCommand("handoff", {"arm": "left"}, "handoff left")))
        assert r_ho["status"] == "failed" and "open and empty" in r_ho["summary"], r_ho
    finally:
        sess.close()

    # 2. Flat-object push clamps overly high explicit z down onto object edge
    ks2 = RobotKillSwitch()
    be2 = MockRobotBackend(ks2, profile=LIBERO_PROFILE, step_delay_s=0.0)
    sess2 = RUASession(be2, ks2, mode="live")
    try:
        _plate = {
            "id": 1,
            "label": "plate",
            "center": [0.70, -0.02, 0.006],
            "top": 0.011,
            "on_z": 0.0,
            "size": [0.16, 0.16, 0.011],
            "views": ["agentview"],
        }
        be2._cached_things = [_plate]
        be2._measured[1] = _plate
        push_zs = []
        orig_exec = be2.execute

        def _cap_exec(c, rxyz=None, ay=None):
            if c.verb == "goto" and "xyz" in c.args:
                push_zs.append(float(c.args["xyz"][2]))
            return orig_exec(c, rxyz, ay)

        be2.execute = _cap_exec  # type: ignore[method-assign]
        r_ps = asyncio.run(_skill_push(sess2, RobotCommand("push", {"arm": "arm", "ref": "T1", "to": (0.52, 0.18), "z": 0.02}, "push @T1 to 0.52 0.18 z=0.02")))
        assert r_ps["status"] == "ok", r_ps
        assert min(push_zs) <= 0.009, f"expected clamped push z <= 0.009m for 1.1cm plate, got {push_zs}"
    finally:
        sess2.close()


def test_p0_p1_harness_hardening_and_regressions() -> None:
    import importlib.util
    import sys
    import tempfile
    import types
    import urllib.error
    import urllib.request
    import numpy as np

    from rua_flow.backends.hexashell_bench import HexaShellBenchBackend
    from rua_flow.backends.hexashell_common import host_is_over
    from rua_flow.commands import is_motion_verb
    from rua_flow.perception import classify_mask_flags, extract_target_queries, parse_hover_hint
    from rua_flow.planner import build_compact_delta, build_sparse_system_prompt
    from rua_flow.profiles import LIBERO_PROFILE, ROBODOJO_PROFILE
    from rua_flow.skills import DEFAULT_SKILL_REGISTRY
    from rua_flow.trace import TracingDecider, _json_safe

    # 1. Unified prompt + dynamic SkillRegistry end-to-end
    p_rd = build_sparse_system_prompt(profile=ROBODOJO_PROFILE, model_terminated=True)
    p_lib = build_sparse_system_prompt(profile=LIBERO_PROFILE, model_terminated=False)
    assert "align <arm>" in p_rd and "insert <arm>" in p_rd and "turn_knob <arm>" in p_rd, p_rd[:600]
    assert "swing " not in p_rd and "inspect_fixture" not in p_rd, p_rd[:600]
    assert "align <@T<id>" in p_lib and "insert <@T<id>" in p_lib and "inspect_fixture" in p_lib, p_lib[:600]
    delta_rd = build_compact_delta(
        turn=1,
        state={"step": 0, "step_limit": 500, "arms": {}},
        prev_results=(),
        dropped_cmds=0,
        scene_text="(none)",
        include_scene=False,
        new_notes=(),
        image_labels=(),
        profile=ROBODOJO_PROFILE,
    )
    assert "align" in delta_rd and "insert" in delta_rd and "turn_knob" in delta_rd, delta_rd

    # Dynamic custom skill registration propagates to parser, prompt, delta, motion verbs, and session dispatch
    custom_called: list[dict[str, Any]] = []

    async def _custom_wipe(sess_obj: RUASession, cmd_obj: RobotCommand) -> dict[str, Any]:
        custom_called.append(dict(cmd_obj.args))
        return {"status": "ok", "summary": f"wiped {cmd_obj.args.get('ref')} x{cmd_obj.args.get('passes', 1)}", "abort_turn": False}

    DEFAULT_SKILL_REGISTRY.register(
        "wipe",
        _custom_wipe,
        description="Custom test wipe skill",
        usage="wipe {arm}<@T<id>> [passes=2]",
        mutating=True,
    )
    try:
        assert ROBODOJO_PROFILE.supports_verb("wipe") is True
        assert is_motion_verb("wipe") is True
        c_wipe = parse_line("wipe left @T1 passes=3", profile=ROBODOJO_PROFILE)
        assert isinstance(c_wipe, RobotCommand) and c_wipe.verb == "wipe" and c_wipe.mutating is True
        assert c_wipe.args == {"arm": "left", "ref": "T1", "passes": 3}, c_wipe.args
        assert "wipe <arm> <@T<id>> [passes=2]" in build_sparse_system_prompt(profile=ROBODOJO_PROFILE)
        ks_w = RobotKillSwitch()
        be_w = MockRobotBackend(ks_w, step_delay_s=0.0)
        sess_w = RUASession(be_w, ks_w, mode="live")
        try:
            r_w = sess_w.call_sync(sess_w.dispatch_command(c_wipe), timeout=5.0)
            assert r_w["status"] == "ok" and "wiped T1 x3" in r_w["summary"] and len(custom_called) == 1, r_w
        finally:
            sess_w.close()
    finally:
        DEFAULT_SKILL_REGISTRY.unregister("wipe")
    assert DEFAULT_SKILL_REGISTRY.get("wipe") is None

    # 2. is_motion_verb covers all new skills/primitives and excludes read-only skills
    for mv in ("drive", "arc", "push_arc", "rim_pick", "pull", "swing", "turn_knob", "align", "insert", "refine"):
        assert is_motion_verb(mv) is True, mv
    for rv in ("look", "find", "measure", "scan", "note", "inspect_fixture", "done"):
        assert is_motion_verb(rv) is False, rv

    # 3. insert horizontal=true parses cleanly
    c_horiz = parse_line("insert right @T1 horizontal=true pitch=15", profile=ROBODOJO_PROFILE)
    assert isinstance(c_horiz, RobotCommand) and c_horiz.args.get("horizontal") is True, c_horiz

    # 4. with_table_z shifts absolute Z envelopes consistently
    rd_shifted = ROBODOJO_PROFILE.with_table_z(0.800)
    assert abs(rd_shifted.min_z - 0.785) < 1e-4, rd_shifted
    assert abs((rd_shifted.hover_cap_z or 0.0) - 1.030) < 1e-4, rd_shifted
    assert abs((rd_shifted.carry_floor_z or 0.0) - 0.935) < 1e-4, rd_shifted
    assert abs((rd_shifted.pour_ceil_z or 0.0) - 1.085) < 1e-4, rd_shifted

    # 5. Perception: tightened metadata regex, profile max_span_m, single-arm hover hint
    qs_view = extract_target_queries("Place the red cup in view of the camera")
    assert "red cup" in qs_view and "camera" in qs_view, qs_view
    assert extract_target_queries("Stack blocks view 0 0 100 initstate 0 noise 39") == ["block"]
    assert "wide>8.2cm" in classify_mask_flags("", ["agentview"], 2.0, (0.082, 0.082, 0.04), "block", max_span_m=0.078)
    assert parse_hover_hint("robot.goto('arm', (0.4, 0.1, 0.2), pitch=60, yaw=0)") == {
        "arm": "arm",
        "xyz": [0.4, 0.1, 0.2],
        "pitch": 60.0,
        "yaw": 0.0,
    }

    # 6. TwinHost callable over() on CallFailed + step-level KillSwitch hook + re-scan stale cleanup
    class _FakeCallFailed(Exception):
        def __init__(self, kind: str, text: str) -> None:
            self.kind = kind
            self.text = text
            super().__init__(text)

    class _FakeStop(Exception):
        pass

    class _FakeRefused(Exception):
        pass

    fake_hk = types.ModuleType("hexashell.kernel.host")
    fake_hk.CallFailed = _FakeCallFailed  # type: ignore[attr-defined]
    fake_hk.Stop = _FakeStop  # type: ignore[attr-defined]
    orig_hk = sys.modules.get("hexashell.kernel.host")
    orig_h = sys.modules.get("hexashell")
    orig_k = sys.modules.get("hexashell.kernel")
    sys.modules.setdefault("hexashell", types.ModuleType("hexashell"))
    sys.modules.setdefault("hexashell.kernel", types.ModuleType("hexashell.kernel"))
    sys.modules["hexashell.kernel.host"] = fake_hk
    try:
        class _TwinLikeHost:
            def __init__(self) -> None:
                self.scene = object()
                self._is_over = False
                self._things_list: list[Any] = []

            def over(self) -> bool:
                return self._is_over

            def _state(self) -> Any:
                return types.SimpleNamespace(
                    step=10,
                    step_limit=500,
                    arms={
                        "left": types.SimpleNamespace(at=[-0.2, 0.0, 0.9], angles=[90.0, 0.0, 0.0], gripper=1.0, holding=False),
                        "right": types.SimpleNamespace(at=[0.2, 0.0, 0.9], angles=[90.0, 0.0, 0.0], gripper=1.0, holding=False),
                    },
                )

            def _things(self) -> list[Any]:
                return list(self._things_list)

        assert host_is_over(_TwinLikeHost()) is False

        ks_b = RobotKillSwitch()
        rpc_calls: list[str] = []

        class _TwinLikeSession:
            def __init__(self) -> None:
                self.host = _TwinLikeHost()
                self.over = False
                self.step = 10
                self.step_limit = 500
                self.instruction = "Pick the red cube"
                self.perception = True
                self.verdict = None
                self._scan_turn = 0

            def open(self, settings: Any, rec: Any, on_attach: Any) -> None:
                return None

            def frames(self) -> dict[str, np.ndarray]:
                return {"head": np.zeros((64, 64, 3), dtype=np.uint8)}

            def call(self, op: str, **kwargs: Any) -> dict[str, Any]:
                rpc_calls.append(op)
                if len(rpc_calls) == 1:
                    ks_b.trigger("emergency stop")
                return {"ok": True}

            def dispatch(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                if name == "goto" and kwargs.get("xyz") == [0.1, 0.1, 0.9]:
                    raise _FakeCallFailed("NotExecuted", "target out of reach")
                if name == "goto" and kwargs.get("xyz") == [0.2, 0.2, 0.9]:
                    raise _FakeRefused("cannot move")
                if name == "goto":
                    self.call("step", n=1)
                    self.call("step", n=2)
                    return types.SimpleNamespace(ok=True, reached=True, blocked=False, dropped=False, moved=True)
                if name == "find":
                    self._scan_turn += 1
                    tid = self._scan_turn
                    return [types.SimpleNamespace(id=tid, label="cube", score=0.95, robot_share=0.0, area=400, centroid=(32, 32), box=(10, 10, 40, 40), pixels=None)]
                if name == "measure":
                    m = args[0]
                    th = types.SimpleNamespace(
                        id=m.id,
                        label="cube",
                        found=True,
                        center_xyz=[0.1 * m.id, 0.0, 0.78],
                        top=0.80,
                        size=[0.04, 0.04, 0.04],
                        grip_yaw=0.0,
                        on="table",
                        on_z=0.74,
                        views=["head"],
                        err_mm=2.0,
                        warning="",
                        masks={"head": m},
                    )
                    self.host._things_list.append(th)
                    return th
                return None

            def conclude(self, timeout: float = 5.0) -> dict[str, Any]:
                return {"success": False}

            def close(self) -> None:
                return None

        be_twin = HexaShellBenchBackend(ks_b, bench="robotwin", task="demo", session=_TwinLikeSession())
        be_twin.open()
        try:
            # CallFailed on TwinHost with callable over() -> False MUST NOT end episode!
            out_cf = be_twin.execute(RobotCommand("goto", {"arm": "right", "xyz": (0.1, 0.1, 0.9)}, "goto right 0.1 0.1 0.9"), resolved_xyz=(0.1, 0.1, 0.9))
            assert out_cf.ok is False and out_cf.not_executed is True and out_cf.episode_over is False, out_cf

            # Refused exception handled cleanly without episode termination
            out_ref = be_twin.execute(RobotCommand("goto", {"arm": "right", "xyz": (0.2, 0.2, 0.9)}, "goto right 0.2 0.2 0.9"), resolved_xyz=(0.2, 0.2, 0.9))
            assert out_ref.ok is False and out_ref.not_executed is True and "Refused" in out_ref.summary, out_ref

            # Re-scan stale cleanup marks old cube @T1 stale when second scan measures @T2
            s1 = be_twin.scan_scene(["cube"], probe_subparts=False)
            assert s1["measured_ids"] == [1], s1
            s2 = be_twin.scan_scene(["cube"], probe_subparts=False)
            assert s2["measured_ids"] == [2], s2
            by_id_t = {int(t["id"]): t for t in be_twin.state_snapshot()["things"]}
            assert "stale" in (by_id_t[1].get("flags") or ()), by_id_t[1]
            assert "stale" not in (by_id_t[2].get("flags") or ()), by_id_t[2]

            # Step-level KillSwitch interrupts mid-motion between RPC #1 and RPC #2
            out_ks = be_twin.execute(RobotCommand("goto", {"arm": "right", "xyz": (0.0, 0.0, 0.9)}, "goto right 0 0 0.9"), resolved_xyz=(0.0, 0.0, 0.9))
            assert out_ks.interrupted is True and len(rpc_calls) == 1, (out_ks, rpc_calls)
        finally:
            be_twin.close()
    finally:
        if orig_hk is None:
            sys.modules.pop("hexashell.kernel.host", None)
        else:
            sys.modules["hexashell.kernel.host"] = orig_hk
        if orig_h is None:
            sys.modules.pop("hexashell", None)
        if orig_k is None:
            sys.modules.pop("hexashell.kernel", None)

    # 7. Trace redaction + per-dir valen seq
    scrubbed = _json_safe({"err": "Failed via http://alice:supersecret@proxy.invalid:8080 with Bearer sk-1234567890abcdef1234567890"})
    assert "supersecret" not in scrubbed["err"] and "sk-1234567890abcdef1234567890" not in scrubbed["err"], scrubbed
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        tr_dec = TracingDecider(make_decider("robot-local"))
        prev_td = os.environ.get("RUA_FLOW_TRACE_DIR")
        try:
            os.environ["RUA_FLOW_TRACE_DIR"] = d1
            asyncio.run(tr_dec.decide([], text="t1"))
            os.environ["RUA_FLOW_TRACE_DIR"] = d2
            asyncio.run(tr_dec.decide([], text="t2"))
            assert (Path(d1) / "valen_0001.json").is_file()
            assert (Path(d2) / "valen_0001.json").is_file()
        finally:
            if prev_td is None:
                os.environ.pop("RUA_FLOW_TRACE_DIR", None)
            else:
                os.environ["RUA_FLOW_TRACE_DIR"] = prev_td

    # 8. ControlServer auth & base_url guard + HeldObjectState + bench_one.validate_tag
    ks_s = RobotKillSwitch()
    be_s = MockRobotBackend(ks_s, step_delay_s=0.0)
    sess_s = RUASession(be_s, ks_s, mode="dry-run")
    try:
        sess_s._held_hang_m["left"] = 0.035
        sess_s._held_pitch_deg["left"] = 85.0
        assert sess_s.get_held("left") is not None and sess_s.get_held("left").hang_m == 0.035
        sess_s.clear_held("left")
        assert sess_s.get_held("left") is None and "left" not in sess_s._held_hang_m and "left" not in sess_s._held_pitch_deg

        # Non-loopback bind without auth_token refused
        raised_remote = False
        try:
            ControlServer(sess_s, host="0.0.0.0", port=0, auth_token="")
        except ValueError:
            raised_remote = True
        assert raised_remote, "expected ValueError on unauthenticated non-loopback bind"

        srv = ControlServer(sess_s, host="127.0.0.1", port=0, auth_token="unit-secret-token")
        srv.start_background()
        try:
            # /api/health open without auth
            with urllib.request.urlopen(f"{srv.url}/api/health", timeout=5.0) as r:
                assert r.status == 200
            # /api/state requires Bearer token
            got_401 = False
            try:
                urllib.request.urlopen(f"{srv.url}/api/state", timeout=5.0)
            except urllib.error.HTTPError as e:
                got_401 = e.code == 401
            assert got_401, "expected 401 on /api/state without Bearer token"
            req_ok = urllib.request.Request(f"{srv.url}/api/state", headers={"Authorization": "Bearer unit-secret-token"})
            with urllib.request.urlopen(req_ok, timeout=5.0) as r:
                assert r.status == 200
            # /api/config blocks base_url mutation by default
            req_cfg = urllib.request.Request(
                f"{srv.url}/api/config",
                data=json.dumps({"base_url": "https://evil.example/v1"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer unit-secret-token"},
                method="POST",
            )
            got_400 = False
            try:
                urllib.request.urlopen(req_cfg, timeout=5.0)
            except urllib.error.HTTPError as e:
                got_400 = e.code == 400
            assert got_400, "expected 400 rejecting base_url override via HTTP"
        finally:
            srv.stop()
    finally:
        sess_s.close()

    # bench_one.validate_tag rejects path traversal
    spec_bo = importlib.util.spec_from_file_location("bench_one_mod", Path(__file__).resolve().parent.parent / "scripts" / "bench_one.py")
    assert spec_bo is not None and spec_bo.loader is not None
    bo_mod = importlib.util.module_from_spec(spec_bo)
    spec_bo.loader.exec_module(bo_mod)
    assert bo_mod.validate_tag("task_01.s0-run") == "task_01.s0-run"
    for bad_tag in ("../escape", "a/b", "bad tag", "..", ""):
        threw = False
        try:
            bo_mod.validate_tag(bad_tag)
        except ValueError:
            threw = True
        assert threw, f"expected ValueError for bad tag {bad_tag!r}"


def test_stop_while_streaming_waits_for_backend() -> None:
    from unittest.mock import patch

    entered, release = threading.Event(), threading.Event()

    class Streaming:
        name = "test"
        prompt_cache_key = "offline"

        async def stream(self, messages, **kwargs):
            yield "wait 1\nwait 2\n"
            await asyncio.Event().wait()

    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0)
    session = RUASession(backend, ks, mode="live")
    session.auto_perception = False
    execute = backend.execute

    def delayed_ack(cmd, *args, **kwargs):
        result = execute(cmd, *args, **kwargs)
        if cmd.verb == "wait" and cmd.args["steps"] == 1:
            entered.set()
            assert release.wait(5)
        return result

    async def stop_before_first_poll():
        await session.start_task("cancel immediately")
        await session.stop("before first poll")
        return await session.wait_task(timeout=3)

    try:
        with patch("rua_flow.session.make_provider", return_value=Streaming()), patch.object(backend, "execute", delayed_ack):
            assert session.call_sync(stop_before_first_poll())["status"] == "stopped"
            assert backend.step == 0
            session.call_sync(session.start_task("test cancellation"))
            assert entered.wait(3), session.events_since()[-3:]
            for action in (session.act(["wait 9"]), session.set_mode("dry-run"), session.update_config(max_turns=1)):
                try:
                    session.call_sync(action, timeout=1)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("manual control allowed during a planner task")
            assert session.call_sync(session.stop("cancel"))["stopping"]
            session.call_sync(session.stop("repeat stop"))
            for operation in (session.resume(), session.start_task("too soon")):
                try:
                    session.call_sync(operation)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("old backend call still in flight")
            assert ks.stopped and backend.step == 1
            release.set()
            assert session.call_sync(session.wait_task(timeout=3))["status"] == "stopped"
            session.call_sync(session.resume())
            assert session.call_sync(session.act(["wait 3"]))[0]["status"] == "ok"
            starts = [e["data"]["command"] for e in session.events_since() if e["kind"] == "exec.start"]
            assert starts == ["wait 1", "wait 3"] and backend.step == 4, starts
    finally:
        release.set()
        session.close()


def test_bad_stream_discards_pending_commands() -> None:
    from rua_flow.planner import run_planner_loop

    async def run(reply, finish="stop"):
        sent = []

        class Provider:
            name = "test"
            prompt_cache_key = "offline"

            async def stream(self, messages, **kwargs):
                yield reply
                if finish == "disconnect":
                    raise ConnectionError("test stream disconnected")
                self.last_usage = {"finish_reason": finish}

        async def dispatch(cmd):
            sent.append(cmd.describe())
            return {"status": "ok", "summary": "ok"}

        await run_planner_loop(
            request="test stream", mode="live", provider=Provider(),
            cfg=PlannerConfig(max_turns=1, max_stream_retries=0),
            get_state=dict, get_images=list, get_notes=list, is_stopped=lambda: False,
            dispatch_command=dispatch, on_event=lambda *_: None,
        )
        return sent

    # The whole reply arrives before the consumer gets scheduled.
    assert asyncio.run(run("goto left 0.1 0.2\ngrip left close\n")) == []
    assert asyncio.run(run("gtoo left 0 0 1\ngrip left close\n")) == []
    assert asyncio.run(run("wait 1\nwait 2\n", "disconnect")) == []
    assert asyncio.run(run("wait 1", "length")) == []
    assert asyncio.run(run("wait 1", None)) == []
    assert asyncio.run(run("wait 1\nwait 2", "length")) == []
    assert asyncio.run(run("wait 1\nwait 2")) == ["wait 1", "wait 2"]


def test_planner_stream_requires_clean_completion() -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    import httpx

    from rua_flow.planner import ProviderError, _wrap_provider

    async def read(tail):
        provider = _wrap_provider(SimpleNamespace(
            vendor="openai-compatible", base_url="https://offline.invalid",
            headers=dict, payload=lambda *_: {},
        ))
        event = 'data: {"choices":[{"delta":{"content":"wait 1"}}]}\n\n'
        transport = httpx.MockTransport(lambda _: httpx.Response(200, text=event + tail))
        async with httpx.AsyncClient(transport=transport) as client:
            with patch("rua_flow.planner._get_planner_http_client", return_value=client):
                chunks = [chunk async for chunk in provider.stream([])]
        return chunks, provider.last_usage["finish_reason"]

    assert asyncio.run(read("data: [DONE]\n\n")) == (["wait 1"], "stop")
    assert asyncio.run(read('data: {"choices":[{"finish_reason":"length"}]}\n\ndata: [DONE]\n\n')) == (["wait 1"], "length")
    for broken in ("", "data: malformed\n\ndata: [DONE]\n\n"):
        try:
            asyncio.run(read(broken))
        except ProviderError as err:
            assert "transport error" in str(err)
        else:
            raise AssertionError("accepted an interrupted or malformed stream")


def test_final_motion_targets_and_paths() -> None:
    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0, profile="robocasa")
    session = RUASession(backend, ks, mode="live")

    def act(line):
        return session.call_sync(session.act([line]))[0]

    try:
        assert act("drive forward=5")["status"] == "deny"
        assert act("drive to=5,0")["status"] == "deny"
        assert act("drive about=3,0 turn=90")["status"] == "deny"
        assert act("drive to=1,0 forward=1")["status"] == "deny"
        cmd = parse_line("drive to=1,0", profile=backend.profile)
        assert session.call_sync(session.gate.check(cmd, state={})).kind == "deny"
        session.gate.policy.z_max = 1.1
        assert act("rim_pick 0.48 -0.14 0.93 lift=0.2")["status"] == "deny"
        assert backend.step == 0
        assert backend.scan_scene(["ceramic bowl"])["ok"]
        assert act("drive to=1,0")["status"] == "ok"
        assert act("drive to=5,0")["status"] == "ok"  # exactly 4 m from the new position
        assert act("drive to=@T5")["status"] == "deny"
        assert backend.base[0] == 5
    finally:
        session.close()

    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0, profile="libero")
    session = RUASession(backend, ks, mode="live")
    try:
        # Both endpoints are at z=0.25 m. The halfway point drops to z=0.05 m.
        session.gate.policy.min_z_override = 0.15
        arc = "arc 0.32 0.2 0.25 axis=1,0,0 angle="
        assert act(arc + "180")["status"] == "deny"
        assert act("arc 0.32 0.2 0.25 axis=0,0,0 angle=30")["status"] == "deny"
        assert backend.step == 0
        assert act(arc + "-90")["status"] == "ok"
        assert abs(backend.arms["arm"]["at"][2] - 0.45) < 1e-6
    finally:
        session.close()

    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0)
    session = RUASession(backend, ks, mode="live")
    try:
        backend.arms["left"].update(holding=True, at=[-0.26, -0.26, 1.055])
        backend._sync(force=True)
        session.gate.policy.min_z_override = 1.0
        # The requested height is legal. The carry correction would lower it to 0.995.
        result = act("goto left -0.16 -0.26 1.055 pitch=90")
        assert result["status"] == "deny" and "table_floor" in result["summary"], result
        assert backend.step == 0
    finally:
        session.close()


def test_serialized_relative_requests_and_stop() -> None:
    from unittest.mock import patch

    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0)
    session = RUASession(backend, ks, mode="live")
    move = "goto left by 0.10 0 0"

    async def exercise(*, stop):
        entered, release = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()
        execute = backend.execute
        start = backend.arms["left"]["at"][0]
        order = []

        def pause_first(cmd, *args):
            order.append(cmd.describe())
            if len(order) == 1:
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
            return execute(cmd, *args)

        with patch.object(backend, "execute", pause_first), patch.object(
            backend, "resolve_goto_xyz", wraps=backend.resolve_goto_xyz,
        ) as resolve:
            first = asyncio.create_task(session.act([move, "wait 1"]))
            try:
                await asyncio.wait_for(entered.wait(), timeout=3)
                second = asyncio.create_task(session.act([move]))
                await asyncio.sleep(0)  # Let the second request reach the session.
                assert resolve.call_count == 1 and not second.done()
                for operation in (session.set_mode("dry-run"), session.start_task("busy")):
                    try:
                        await operation
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("session changed while a request was pending")
                if stop:
                    assert (await session.stop("abort queue"))["stopping"]
                    assert ks.stopped
            finally:
                release.set()
            a, b = await asyncio.gather(first, second)
            if stop:
                assert b[0]["status"] == "stopped" and resolve.call_count == 1, (a, b)
                assert order == [move] and backend.arms["left"]["at"][0] == start
                await session.resume()
            else:
                assert [r["status"] for r in a + b] == ["ok", "ok", "ok"], (a, b)
                assert order == [move, "wait 1", move] and resolve.call_count == 2
                assert abs(backend.arms["left"]["at"][0] - start - 0.20) < 1e-6

    try:
        session.call_sync(exercise(stop=False), timeout=10)
        session.call_sync(exercise(stop=True), timeout=10)
    finally:
        session.close()


def test_skill_subcommands_share_one_request() -> None:
    from rua_flow.skills import DEFAULT_SKILL_REGISTRY

    ks = RobotKillSwitch()
    backend = MockRobotBackend(ks, step_delay_s=0)
    session = RUASession(backend, ks, mode="live")

    async def exercise():
        halfway, release = asyncio.Event(), asyncio.Event()

        async def pair(sess, cmd):
            try:
                await asyncio.create_task(sess.dispatch_command(parse_line("wait 9")))
            except RuntimeError as exc:
                assert "owning task" in str(exc)
            else:
                raise AssertionError("child task must not inherit the skill lock")
            await sess.dispatch_command(parse_line("wait 1"))
            halfway.set()
            await release.wait()
            return await sess.dispatch_command(parse_line("wait 2"))

        DEFAULT_SKILL_REGISTRY.register("test_pair", pair)
        try:
            skill = asyncio.create_task(session.dispatch_command(parse_line("test_pair left")))
            await asyncio.wait_for(halfway.wait(), timeout=2)
            other = asyncio.create_task(session.dispatch_command(parse_line("wait 3")))
            await asyncio.sleep(0)
            release.set()
            assert all(r["status"] == "ok" for r in await asyncio.gather(skill, other))
            commands = [e["data"]["command"] for e in session.events_since() if e["kind"] == "exec.start"]
            assert commands == ["wait 1", "wait 2", "wait 3"], commands
        finally:
            release.set()
            DEFAULT_SKILL_REGISTRY.unregister("test_pair")

    try:
        session.call_sync(exercise(), timeout=6)
    finally:
        session.close()


def test_profile_commands_across_context_modes() -> None:
    from dataclasses import replace
    from rua_flow.planner import build_sparse_system_prompt, run_planner_loop
    from rua_flow.profiles import get_profile, list_profiles
    from rua_flow.skills import DEFAULT_SKILL_REGISTRY

    async def capture(profile, compact, enabled, reply="done ok\n"):
        messages_seen, sent = [], []

        class Provider:
            name = "test"
            prompt_cache_key = "offline"

            async def stream(self, messages, **kwargs):
                messages_seen.extend(messages)
                yield reply

        async def dispatch(cmd):
            sent.append(cmd.verb)
            return {"status": "ok", "summary": "ok"}

        await run_planner_loop(
            request="test capabilities", mode="live", provider=Provider(), profile=profile,
            cfg=PlannerConfig(max_turns=1, compact_kv=compact, enable_skills=enabled,
                              allow_ask=True, model_terminated=not profile.env_terminated),
            get_state=lambda: {"profile": profile.name, "base": [0.1, 0.2] if profile.has_mobile_base else None},
            get_images=list, get_notes=list, is_stopped=lambda: False,
            dispatch_command=dispatch, on_event=lambda *_: None,
        )
        return messages_seen[0].content, messages_seen[-1].content, sent

    async def exercise():
        for name in list_profiles():
            prof = get_profile(name)
            for enabled in (True, False):
                expected = {spec.verb for spec in DEFAULT_SKILL_REGISTRY.supported_specs(prof)} if enabled else set()
                plain, body, sent = await capture(prof, False, enabled)
                compact, delta, sent_kv = await capture(prof, True, enabled)
                assert sent == sent_kv == ["done"]
                assert compact.startswith(plain + "\n\nTask: ") and prof.primary_cam in plain, name
                assert prof.world_frame_hint in plain
                assert ("Base: " in body) == prof.has_mobile_base
                if name != "robodojo":
                    assert "ARX X5" not in plain
                menu = set(delta.split("starting with a verb (")[1].split(")")[0].split("/"))
                declared = [ln.split()[0] for ln in plain.splitlines() if ln.startswith("  ")]
                assert menu == set(declared) and declared.count("goto") == 3 and "ask" in menu, name
                assert menu & DEFAULT_SKILL_REGISTRY.verbs() == expected, (name, enabled, menu)
                assert ("drive" in menu) == prof.has_mobile_base
                assert ("arc" in menu) == prof.supports_arc
                assert ("rim_pick" in menu) == prof.supports_rim_pick
                if not enabled:
                    assert all(hint not in plain for hint in prof.skill_hints.values())
                    assert "`pick`" not in plain and "`pour`" not in plain
                examples = plain.split("Example output", 1)[1].splitlines()[1:]
                assert examples
                for raw in examples:
                    cmd = parse_line(raw, profile=prof, enable_skills=enabled)
                    assert isinstance(cmd, RobotCommand) and cmd.verb in menu, (name, enabled, raw, cmd)
                if not enabled:
                    arm = "" if prof.is_single_arm else f" {prof.default_arm}"
                    _, _, blocked = await capture(prof, True, False, f"pick{arm} @T1\ngrip{arm} close\n")
                    assert not blocked, (name, blocked)

        restricted = replace(get_profile("libero"), enabled_skills=("press",))
        msg = build_sparse_system_prompt(profile=restricted)
        assert "press <" in msg and "pick @T2" not in msg and "`pull " not in msg
        assert isinstance(parse_line("pick @T1", profile=restricted), Rejected)
        assert isinstance(parse_line("press @T1", profile=restricted), RobotCommand)

    asyncio.run(exercise())


def test_demo_performs_one_grasp_per_profile() -> None:
    from rua_flow.profiles import list_profiles

    for name in list_profiles():
        ks = RobotKillSwitch()
        backend = MockRobotBackend(ks, step_delay_s=0, profile=name)
        session = RUASession(backend, ks, mode="live", provider_spec="demo")
        session.enable_skills = False
        try:
            session.call_sync(session.start_task("pick up the red block", max_turns=5))
            result = session.call_sync(session.wait_task(timeout=10))
            events = session.events_since()
            assert not any(e["kind"] == "planner.rejected" for e in events), name
            actions = [e["data"] for e in events if e["kind"] == "exec.done"]
            assert actions[0]["command"] == f"look {backend.profile.primary_cam} grid"
            holds = [r for r in actions if r.get("holding") and r["verb"] == "grip"]
            lifts = [r for r in actions if r.get("holding") and " by " in r["command"]]
            assert len(holds) == len(lifts) == 1 and backend.step > 0, (name, actions)
            assert result["status"] == "done", (name, result)
        finally:
            session.close()


def test_benchmark_url_redaction() -> None:
    from argparse import Namespace
    from unittest.mock import patch

    from rua_flow.backends.runner import summarize_bench_run
    from rua_flow.redact import redact_log_urls, redact_url
    from scripts import bench_one

    url = "https://private_user:private_pass@gateway.test:8100/v1?signature=private_sig&x=private_x#private_frag"
    expected = "https://gateway.test:8100/v1"
    assert redact_url(expected) == expected and redact_url(None) == ""
    assert "private_" not in redact_url("https://[invalid?signature=private_sig")
    error = f"HTTP 403 from {url}"
    events = [{"kind": "planner.error", "data": {"error": error}}]
    verdict = {"success": False, "details": [{"endpoint": url}]}
    shared = dict(instruction="pick", boot_s=1, wall_s=2, task_end={"summary": error},
                  verdict=verdict, events=events, final_robot={})
    args = Namespace(label="check", task="pick", gpu=0, seed=0)
    bench = summarize_bench_run(
        bench="libero", profile="libero", task=args.task, seed=args.seed, label=args.label,
        provider="demo", base_url=url, reasoning_effort="", decider="robot-local", **shared,
    )
    with patch.dict(os.environ, {"RUA_FLOW_BASE_URL": url}):
        dojo = bench_one.summarize(args=args, dropped_events=0, **shared)
        assert os.environ["RUA_FLOW_BASE_URL"] == url
    for summary in (bench, dojo):
        assert summary["base_url"] == expected
        assert summary["planner_errors"][0].startswith("HTTP 403")
        assert "private_" not in json.dumps(summary)
    assert "private_" not in json.dumps(redact_log_urls(events))
    assert events[0]["data"]["error"] == error and verdict["details"][0]["endpoint"] == url


def test_robodojo_launch_environment() -> None:
    import subprocess
    import tempfile

    # Stand in for RoboDojo and XPolicyLab so both real launchers run without a GPU.
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        dojo = base / "RoboDojo"
        (dojo / "scripts").mkdir(parents=True)
        (dojo / "XPolicyLab/policy").mkdir(parents=True)
        (dojo / "XPolicyLab/utils").mkdir()
        probe = r"""set -eu
"$PYTHON" -I -c 'import os; assert os.stat(os.environ["TMPDIR"]).st_mode & 0o777 == 0o700'
printf '%s|%s|%s\n' "$TMPDIR" "${ACCEPT_EULA-unset}" "${OMNI_KIT_ACCEPT_EULA-unset}" >> "$LOG"
"""
        (dojo / "scripts/robodojo.sh").write_text(
            probe + 'bash "$3/setup_eval_env_client.sh" bench task ckpt config action 0 0 env info 1234\n'
        )
        (dojo / "XPolicyLab/utils/setup_env_client.sh").write_text(probe + 'exit "$RC"\n')
        parent = base / "shared tmp"
        parent.mkdir()
        parent.chmod(0o755)
        (parent / "keep").touch()
        config = base / "empty.env"
        config.touch()
        log = base / "launch.log"
        for rc, consent in [(0, {}), (23, {"ACCEPT_EULA": "Y", "OMNI_KIT_ACCEPT_EULA": "YES"})]:
            log.write_text("")
            env = dict(HOME=str(base), PATH=os.defpath, ROBODOJO_ROOT=str(dojo), RUA_FLOW_ENV_FILE=str(config),
                       PYTHON=sys.executable, TMPDIR=parent.name, LOG=str(log), RC=str(rc), **consent)
            result = subprocess.run(["bash", ROOT / "scripts/run_robodojo.sh"], cwd=base, env=env,
                                    capture_output=True, text=True, timeout=20)
            assert result.returncode == rc, result.stderr
            outer, inner = [line.split("|") for line in log.read_text().splitlines()]
            assert outer[1:] == inner[1:] == (["Y", "YES"] if consent else ["unset", "unset"])
            assert Path(outer[0]).parent == parent and Path(inner[0]).parent == Path(outer[0])
            assert parent.stat().st_mode & 0o777 == 0o755
            assert list(parent.iterdir()) == [parent / "keep"]


def test_unified_run_cli() -> None:
    import contextlib
    import io
    from unittest.mock import patch

    from rua_flow.cli import main

    with patch("rua_flow.backends.runner.run_bench_episode", return_value={"status": "done"}) as runner:
        for name in ("libero", "liberopro2", "liberomax", "robocasa", "robotwin"):
            opts = ["run", "--dataset", name, "--task", "example", "--gpu", "0", "--seed", "5"]
            assert main([*opts, "--python", "/sim/python"]) == 0
            config = runner.call_args.kwargs
            assert config["bench"] == name and config["sim_python"] == "/sim/python"
            assert config["egl_device"] == "0" and config["seed"] == 5
            assert config["max_turns"] == 40 and config["max_seconds"] == 600
    with patch("rua_flow.backends.robodojo.run_episode", return_value=3) as dojo:
        assert main(["run", "--dataset", "RoboDojo", "--task", "stack_blocks", "--gpu", "0"]) == 3
        args = dojo.call_args.args[0]
        assert args.dataset == "robodojo" and args.gpu == "0"
    for opts in (["bench", "--dataset", "libero"],
                 ["run", "--bench", "libero"],
                 ["run", "--dataset", "libero", "--egl", "0"],
                 ["run", "--dataset", "robocasa", "--port", "8888"],
                 ["run", "--dataset", "robodojo", "--split", "pretrain"],
                 ["run", "--dataset", "robodojo", "--tag", "../outside"]):
        with contextlib.redirect_stderr(io.StringIO()), patch.dict(os.environ, {"RUA_FLOW_ENV_FILE": os.devnull}):
            try:
                main([*opts, "--task", "test"])
            except SystemExit as exc:
                assert exc.code == 2
            else:
                raise AssertionError(opts)


def test_robodojo_run_cli() -> None:
    import subprocess
    import tempfile

    # Stand in for XPolicyLab. Exercise the real launcher, HTTP client and output files.
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        dojo = base / "fake dojo"
        (dojo / "scripts").mkdir(parents=True)
        (dojo / "XPolicyLab/policy").mkdir(parents=True)
        (dojo / "scripts/robodojo.sh").write_text('exec "$TEST_PYTHON" stub.py "$@"\n')
        (dojo / "stub.py").write_text(r'''
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

flags = dict(zip(sys.argv[2::2], sys.argv[3::2]))
assert sys.argv[1] == "eval" and flags["--task"] == "stack_blocks"
assert flags["--policy-gpu"] == flags["--env-gpu"] == "2" and flags["--seed"] == "7"
assert flags["--eval-env"] == os.environ["TEST_PREFIX"] and flags["--policy-env"] == "policy"
assert Path(flags["--policy-dir"], "deploy.yml").is_file()
assert os.environ["RUA_FLOW_PROVIDER"] == "demo" and os.environ["RUA_FLOW_MODE"] == "dry-run"
assert os.environ["RUA_FLOW_AUTO_START"] == os.environ["RUA_FLOW_AUTO_FINISH"] == "0"
assert os.environ["RUA_FLOW_BASE_URL"].endswith("?signature=private_value")
verdict = {"step": 12, "success": True}
events = []

class Handler(BaseHTTPRequestHandler):
    def reply(self, data):
        assert self.headers.get("Authorization") == "Bearer example_test_token"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        if self.path == "/api/state":
            self.reply({"robot": {"connected": True, "task": {"instruction": "pick"}}})
        else:
            since = int(self.path.split("since=")[1])
            self.reply({"events": events[since:]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/run_task":
            assert body == {"text": "pick", "mode": "dry-run", "max_turns": 3, "max_seconds": 8.5}
            events.append({"seq": 1, "kind": "task.end", "data": {"status": "done"}})
        elif self.path == "/api/finish":
            events.append({"seq": 2, "kind": "hexashell",
                           "data": {"kind": "episode_ended", "verdict": verdict}})
        self.reply({})

server = HTTPServer(("127.0.0.1", int(os.environ["RUA_FLOW_PORT"])), Handler)
while len(events) < 2:
    server.handle_request()
server.handle_request()  # final verdict
server.server_close()
''')
        exe = base / "fake env/bin/python"
        exe.parent.mkdir(parents=True)
        exe.symlink_to(sys.executable)
        config = base / "settings.env"
        config.write_text('export RUA_FLOW_PROVIDER=from_file\nexport RUA_FLOW_API_TOKEN=example_test_token\n'
                          'export RUA_FLOW_BASE_URL="https://gateway.test/v1?signature=private_value"\n')
        out = base / "outputs"
        env = dict(HOME=tmp, PATH=os.defpath, TEST_PYTHON=sys.executable, ROBODOJO_ROOT=str(dojo),
                   TEST_PREFIX=str(exe.parent.parent), PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-m", "rua_flow.cli", "run", "--dataset", "robodojo",
               "--task", "stack_blocks", "--gpu", "2", "--seed", "7", "--python", str(exe),
               "--env-file", str(config), "--policy-env", "policy", "--port", "0", "--boot-timeout", "8",
               "--provider", "demo", "--mode", "dry-run", "--max-seconds", "8.5", "--max-turns", "3",
               "--out-dir", str(out)]
        result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
        tag = "robodojo_stack_blocks_s7"
        assert result.returncode == 0, (result.stderr, result.stdout, (out / f"{tag}.proc.log").read_text())
        summary = json.loads((out / f"{tag}.summary.json").read_text())
        assert summary["bench"] == "robodojo" and summary["provider"] == "demo"
        assert summary["success"] and summary["steps"] == 12 and summary["status"] == "done"
        assert len((out / f"{tag}.events.jsonl").read_text().splitlines()) == 2
        assert summary["base_url"] == "https://gateway.test/v1" and "private_value" not in result.stdout


if __name__ == "__main__":
    test_unified_run_cli()
    test_robodojo_run_cli()
    test_benchmark_url_redaction()
    test_robodojo_launch_environment()
    test_planner_defaults_and_reasoning_effort()
    test_command_parser()
    test_safety_gate_rules()
    test_mock_session_dry_run_live_and_http()
    test_perception_kv_and_optimizations()
    test_ik_path_fallback_and_ghost_cleanup()
    test_command_grammar_perception_and_planner_retries()
    test_skills_guards_and_reasoning_cap()
    test_press_probe_container_place_and_zoom_clamp()
    test_press_fist_open_drift_side_pick_pour_clearance()
    test_release_polish_and_thin_pick()
    test_multi_embodiment_profiles_skills_and_bench_backend()
    test_harness_v3_geometry_and_parsers()
    test_harness_v3_align_insert_and_ratchet_skills()
    test_harness_v4_guards_and_thin_push()
    test_p0_p1_harness_hardening_and_regressions()
    test_stop_while_streaming_waits_for_backend()
    test_bad_stream_discards_pending_commands()
    test_planner_stream_requires_clean_completion()
    test_final_motion_targets_and_paths()
    test_serialized_relative_requests_and_stop()
    test_skill_subcommands_share_one_request()
    test_profile_commands_across_context_modes()
    test_demo_performs_one_grasp_per_profile()
    print("ALL TESTS PASSED")
