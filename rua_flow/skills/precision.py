"""Precision visual-servo alignment and spiral peg-in-hole insertion skills."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from ..commands import RobotCommand
from ..geometry import archimedean_spiral_offsets
from .articulated import _execute_tool_axis_twist
from .common import (
    _arm_state,
    _ceiling_z,
    _ensure_reachable_stance,
    _fail,
    _floor_z,
    _fmt_goto,
    _fmt_goto_by,
    _fmt_grip,
    _is_blocked_res,
    _is_generic_panel,
    _reached_close,
    _resolve_target,
    _terminated,
)

if TYPE_CHECKING:
    from ..session import RUASession


async def _skill_align(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    """Closed-loop millimeter visual-servo alignment using the arm's close-up wrist camera."""
    prof = session.profile
    arm = str(cmd.args["arm"])
    xyz, thing, err = _resolve_target(session, {**cmd.args, "top": True})
    if err is not None or xyz is None:
        return _fail(f"align: {err}")
    tx, ty, tz_raw = xyz
    z_plane = float(cmd.args.get("z", tz_raw))

    wcam = str(cmd.args.get("cam") or "auto")
    if wcam == "auto":
        wcam = prof.wrist_cam_for(arm) or ""
    if not wcam or wcam not in prof.cameras:
        return _fail(f"align: no wrist camera available for {arm} on {prof.name}")

    holding = _arm_state(session, arm).get("holding") is True
    hang_m = float(session._held_hang_m.get(arm, 0.02)) if holding else 0.0
    default_h = (hang_m + 0.065) if holding else 0.090
    height = max(0.035, min(0.22, float(cmd.args.get("height", default_h))))
    pitch = float(cmd.args.get("pitch", 90.0))
    yaw_arg = cmd.args.get("yaw", "auto")
    cur_ang = _arm_state(session, arm).get("angles") or [pitch, 0.0, 0.0]
    yaw_val = float(cur_ang[1]) if (yaw_arg == "auto" and holding and len(cur_ang) >= 2) else (None if yaw_arg == "auto" else float(yaw_arg))
    tol_mm = max(0.8, min(10.0, float(cmd.args.get("tol_mm", 2.5))))
    iters = max(1, min(5, int(cmd.args.get("iters", 3))))
    query = cmd.args.get("query") or (thing.get("label") if (thing is not None and not _is_generic_panel(thing)) else None)
    mode = str(cmd.args.get("mode", "auto"))

    if prof.has_mobile_base:
        st_e = await _ensure_reachable_stance(session, (tx, ty, z_plane), holding=holding)
        if st_e is not None:
            return st_e

    off_x, off_y = session._held_grasp_offset_xy.get(arm, (0.0, 0.0)) if holding else (0.0, 0.0)
    hover_z = min(_ceiling_z(session) - 0.04, max(_floor_z(session) + 0.03, z_plane + height))
    ax, ay = tx, ty

    def _move_kw(gentle: bool) -> dict[str, Any]:
        kw: dict[str, Any] = {"pitch": pitch, "gentle": gentle}
        if yaw_val is not None:
            kw["yaw"] = yaw_val
        if holding:
            kw["grip"] = "close"
        return kw

    hv = await session.dispatch_command(_fmt_goto(arm, (ax - off_x, ay - off_y, hover_z), _move_kw(gentle=holding), profile=prof))
    if _terminated(hv):
        return hv
    if not _reached_close(session, arm, hv, (ax - off_x, ay - off_y, hover_z), tol_m=0.040):
        return _fail(f"align hover failed: {hv.get('summary')}", res=hv)

    last_src = "initial"
    last_mm_px: float | None = None
    last_err_mm = 999.0
    used_iters = 0

    for k in range(iters):
        used_iters = k + 1
        det = await session.backend_call(
            session.backend.measure_wrist_target,
            wcam,
            (ax, ay, z_plane),
            query=str(query) if query else None,
            z_plane=z_plane,
            mode=mode,
        )
        if det is None:
            break
        rx, ry, _ = det["xyz"]
        last_src = str(det.get("source") or "wrist")
        last_mm_px = det.get("mm_per_px")
        dx, dy = rx - ax, ry - ay
        err_mm = math.hypot(dx, dy) * 1000.0
        last_err_mm = err_mm
        if err_mm <= tol_mm:
            ax, ay = rx, ry
            break
        gain = 0.85
        step_x = max(-0.045, min(0.045, gain * dx))
        step_y = max(-0.045, min(0.045, gain * dy))
        ax, ay = ax + step_x, ay + step_y
        mv = await session.dispatch_command(
            _fmt_goto(arm, (ax - off_x, ay - off_y, hover_z), _move_kw(gentle=True), profile=prof)
        )
        if _terminated(mv):
            return mv
        if mv.get("dropped"):
            return _fail(f"align: dropped held object during visual servo ({mv.get('summary')})", res=mv)

    session._last_aligned_xyz[arm] = (round(ax, 4), round(ay, 4), round(z_plane, 4))
    await session.dispatch_command(RobotCommand("look", {"cams": wcam}, f"look {wcam}"))
    mm_txt = f", ~{float(last_mm_px):.2f}mm/px" if last_mm_px is not None else ""
    res_txt = f"{last_err_mm:.1f}mm" if last_err_mm < 900.0 else "no-wrist-det"
    return {
        "status": "ok",
        "summary": f"Aligned {arm} over ({ax:.4f},{ay:.4f},{z_plane:.4f}) via {last_src} in {used_iters} iters (residual={res_txt}{mm_txt})",
        "abort_turn": False,
        "aligned_xyz": (round(ax, 4), round(ay, 4), round(z_plane, 4)),
    }


async def _skill_insert(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    """Closed-loop precision insertion: mm wrist visual servo + compliant descent + spiral peg-in-hole search + optional twist."""
    prof = session.profile
    arm = str(cmd.args["arm"])
    xyz, thing, err = _resolve_target(session, {**cmd.args, "top": True})
    if err is not None or xyz is None:
        return _fail(f"insert: {err}")
    tx, ty, tz_raw = xyz
    z_plane = float(cmd.args.get("z", tz_raw))

    holding = _arm_state(session, arm).get("holding") is True
    hang_m = float(session._held_hang_m.get(arm, 0.018)) if holding else 0.0
    depth = max(0.008, min(0.12, float(cmd.args.get("depth", 0.030))))
    cur_p_ins = float((_arm_state(session, arm).get("angles") or [90.0])[0])
    req_p_ins = float(cmd.args.get("pitch", 90.0))
    pitch = 90.0 if (holding and cur_p_ins >= 70.0 and req_p_ins < 25.0 and not cmd.args.get("horizontal")) else req_p_ins
    twist = float(cmd.args.get("twist", 0.0))
    search_r_mm = max(0.0, min(20.0, float(cmd.args.get("search_r_mm", 12.0))))
    do_align = bool(cmd.args.get("align", True))
    release = bool(cmd.args.get("release", True))
    speed = float(cmd.args.get("speed", 0.10 if prof.has_dual_arm else 0.10))

    ax, ay = tx, ty
    align_note = ""
    if do_align and prof.wrist_cam_for(arm):
        a_args = {k: v for k, v in cmd.args.items() if k in ("arm", "ref", "xyz", "query", "z", "pitch", "yaw", "tol_mm", "iters", "mode", "cam", "offset")}
        a_args["height"] = float(cmd.args.get("height", max(0.055, hang_m + 0.050)))
        a_res = await _skill_align(session, RobotCommand("align", a_args, f"align {arm}"))
        if _terminated(a_res):
            return a_res
        if a_res.get("status") == "ok" and a_res.get("aligned_xyz") is not None:
            ax, ay, z_plane = a_res["aligned_xyz"]
            align_note = " (wrist-aligned)"
    else:
        if prof.has_mobile_base:
            st_e = await _ensure_reachable_stance(session, (ax, ay, z_plane), holding=holding)
            if st_e is not None:
                return st_e

    cur_ang = _arm_state(session, arm).get("angles") or [pitch, 0.0, 0.0]
    yaw_arg = cmd.args.get("yaw", "auto")
    yaw_val = float(cur_ang[1]) if (yaw_arg == "auto" and len(cur_ang) >= 2) else (None if yaw_arg == "auto" else float(yaw_arg))
    off_x, off_y = session._held_grasp_offset_xy.get(arm, (0.0, 0.0)) if holding else (0.0, 0.0)

    def _ins_kw(y_override: float | None = None, slow: bool = True) -> dict[str, Any]:
        kw: dict[str, Any] = {"pitch": pitch, "gentle": True}
        if slow:
            kw["speed"] = speed
        yv = yaw_val if y_override is None else y_override
        if yv is not None:
            kw["yaw"] = yv
        if holding:
            kw["grip"] = "close"
        return kw

    floor_z = _floor_z(session)
    # Never command seat_z below the physical fingertip-clear tabletop floor (table_z + 0.017m on tabletop arms),
    # otherwise IK fallback clamps z above seat_z and causes false "stopped above seat_z" failures even when fully seated!
    min_tcp_z = max(floor_z, float(prof.table_z) + 0.017) if prof.table_z is not None else floor_z
    contact_z = max(min_tcp_z + 0.012, z_plane + hang_m + 0.008)
    seat_z = max(min_tcp_z, z_plane + hang_m - depth)

    c_mv = await session.dispatch_command(_fmt_goto(arm, (ax - off_x, ay - off_y, contact_z), _ins_kw(slow=False), profile=prof))
    if _terminated(c_mv):
        return c_mv
    s_mv = await session.dispatch_command(_fmt_goto(arm, (ax - off_x, ay - off_y, seat_z), _ins_kw(slow=True), profile=prof))
    if _terminated(s_mv):
        return s_mv
    if s_mv.get("dropped"):
        return _fail(f"insert: dropped held object during descent ({s_mv.get('summary')})", res=s_mv)

    at_now = _arm_state(session, arm).get("at") or [ax - off_x, ay - off_y, contact_z]
    z_now = float(at_now[2])
    inserted = (z_now <= seat_z + 0.009) and not (_is_blocked_res(s_mv) and z_now > seat_z + 0.003)
    spiral_used = 0

    if not inserted and search_r_mm >= 2.0:
        rim_z = z_now
        offsets = archimedean_spiral_offsets(max_r_m=search_r_mm * 0.001, step_m=0.004)[:8]
        held_w = session._held_width_m.get(arm)
        try_yaw_jitter = bool(cmd.args.get("yaw_search", held_w is not None and held_w < 0.016))
        probe_speed = max(speed, 0.14)
        for idx, (dx, dy) in enumerate(offsets):
            spiral_used = idx + 1
            lift_z = min(_ceiling_z(session) - 0.04, rim_z + 0.008)
            px_t, py_t = ax - off_x + dx, ay - off_y + dy
            y_try = yaw_val
            if try_yaw_jitter and idx >= 4 and yaw_val is not None:
                y_try = yaw_val + (8.0 if (idx % 2 == 0) else -8.0)
            hop_kw = {**_ins_kw(y_override=y_try, slow=False), "gentle": False}
            sh = await session.dispatch_command(_fmt_goto(arm, (px_t, py_t, lift_z), hop_kw, profile=prof))
            if _terminated(sh):
                return sh
            pr_kw = {**_ins_kw(y_override=y_try, slow=True), "speed": probe_speed, "gentle": False}
            pr = await session.dispatch_command(_fmt_goto(arm, (px_t, py_t, seat_z), pr_kw, profile=prof))
            if _terminated(pr):
                return pr
            at_now = _arm_state(session, arm).get("at") or [px_t, py_t, lift_z]
            z_now = float(at_now[2])
            if z_now <= seat_z + 0.009 or z_now <= rim_z - 0.007:
                ax, ay = px_t + off_x, py_t + off_y
                yaw_val = y_try
                if z_now > seat_z + 0.009:
                    fin = await session.dispatch_command(_fmt_goto(arm, (px_t, py_t, seat_z), _ins_kw(y_override=y_try, slow=True), profile=prof))
                    if _terminated(fin):
                        return fin
                    at_now = _arm_state(session, arm).get("at") or [px_t, py_t, z_now]
                    z_now = float(at_now[2])
                inserted = z_now <= rim_z - 0.007
                break

    twist_note = ""
    if inserted and abs(twist) >= 5.0:
        st_tw = _arm_state(session, arm)
        at_tw = st_tw.get("at") or [ax - off_x, ay - off_y, z_now]
        ang_tw = st_tw.get("angles") or [pitch, yaw_val or 0.0, 0.0]
        tw_done, term = await _execute_tool_axis_twist(
            session,
            arm,
            (float(at_tw[0]), float(at_tw[1]), float(at_tw[2])),
            twist,
            pitch=float(ang_tw[0]),
            yaw=float(ang_tw[1]) if len(ang_tw) >= 2 else 0.0,
            roll=float(ang_tw[2]) if len(ang_tw) >= 3 else 0.0,
            speed=0.10,
            allow_ratchet=False,
        )
        if term is not None:
            return term
        twist_note = f", twisted {tw_done:+.0f}°"

    if release and inserted:
        op = await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
        if _terminated(op):
            return op
        session.clear_held(arm)
        rt = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, 0.09, profile=prof, gentle=True))
        if _terminated(rt):
            return rt

    if not inserted:
        rem_mm = (z_now - seat_z) * 1000.0
        return _fail(
            f"insert: stopped {rem_mm:.0f}mm above seat_z={seat_z:.3f} after {spiral_used} spiral probes{align_note}; "
            "check wrist image for slot yaw/offset",
        )
    sp_note = f" via spiral#{spiral_used}" if spiral_used else ""
    return {
        "status": "ok",
        "summary": f"Inserted with {arm} at ({ax:.4f},{ay:.4f},z={z_now:.3f}){align_note}{sp_note}{twist_note}",
        "abort_turn": False,
    }
