"""Contact manipulation skills: button press, tabletop push, and spout-pivoting pour."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from ..commands import RobotCommand
from ..geometry import resolve_directional_vector
from .common import (
    _arm_state,
    _ceiling_z,
    _clear_idle_other_arm,
    _ensure_reachable_stance,
    _fail,
    _floor_z,
    _fmt_goto,
    _fmt_goto_by,
    _fmt_grip,
    _fmt_home,
    _is_blocked_res,
    _is_reach_refusal,
    _reached_close,
    _resolve_target,
    _table_z,
    _terminated,
)

if TYPE_CHECKING:
    from ..session import RUASession


async def _skill_press(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    prof = session.profile
    arm = str(cmd.args["arm"])
    if _arm_state(session, arm).get("holding") is True:
        return _fail(f"press: {arm} arm is still holding an object; place/release it before pressing")
    explicit_depth = "depth" in cmd.args and cmd.args["depth"] is not None
    depth = float(cmd.args.get("depth", 0.014))
    times = max(1, min(10, int(cmd.args.get("times", 1))))
    xyz, thing, err = _resolve_target(session, {**cmd.args, "top": True}, allow_stale=True)
    if err is not None or xyz is None:
        return _fail(f"press: {err}")
    tx, ty, top_z = xyz
    press_dir = str(cmd.args.get("dir") or "down").lower()
    if prof.has_mobile_base:
        st_e = await _ensure_reachable_stance(session, (tx, ty, top_z), holding=False)
        if st_e is not None:
            return st_e

    # Directional horizontal/upward press for vertical-panel buttons/switches (e.g. microwave, kettle, appliance panels)
    if press_dir != "down":
        cz = float(thing["center"][2]) if (thing is not None and thing.get("center") is not None) else top_z
        dir_vecs = (
            {"forward": (1.0, 0.0, 0.0), "back": (-1.0, 0.0, 0.0), "left": (0.0, 1.0, 0.0), "right": (0.0, -1.0, 0.0), "up": (0.0, 0.0, 1.0)}
            if prof.pour_axis_convention == "arm_x_forward"
            else {"forward": (0.0, 1.0, 0.0), "back": (0.0, -1.0, 0.0), "left": (-1.0, 0.0, 0.0), "right": (1.0, 0.0, 0.0), "up": (0.0, 0.0, 1.0)}
        )
        vx, vy, vz = dir_vecs[press_dir]
        # Start 5.5cm back from the front face of the button along -v
        half_span = 0.0
        if thing is not None and thing.get("size") is not None and len(thing["size"]) >= 3:
            half_span = 0.5 * (abs(vx) * float(thing["size"][0]) + abs(vy) * float(thing["size"][1]) + abs(vz) * float(thing["size"][2]))
        stand_back = min(0.10, max(0.05, half_span + 0.045))
        poke_depth = float(cmd.args.get("depth", 0.045 if not prof.has_dual_arm else 0.030))
        app_xyz = (tx - vx * stand_back, ty - vy * stand_back, cz - vz * stand_back)
        tgt_xyz = (tx + vx * poke_depth, ty + vy * poke_depth, cz + vz * poke_depth)
        p_pitch = float(cmd.args.get("pitch", 0.0 if vz == 0.0 else -30.0))
        p_yaw = float(cmd.args["yaw"]) if ("yaw" in cmd.args and cmd.args["yaw"] != "auto") else round(math.degrees(math.atan2(vy, vx)), 1)
        if prof.has_mobile_base:
            st_pr = await _ensure_reachable_stance(session, (tx, ty, cz), holding=False)
            if st_pr is not None:
                return st_pr
        hv = await session.dispatch_command(
            _fmt_goto(arm, app_xyz, {"pitch": p_pitch, "yaw": p_yaw, "grip": "close"}, profile=prof)
        )
        if _terminated(hv):
            return hv
        if not _reached_close(session, arm, hv, app_xyz, tol_m=0.035):
            rec_pr = False
            if _is_reach_refusal(hv):
                if "from home" in str(hv.get("summary") or "").lower():
                    hm_pr = await session.dispatch_command(_fmt_home(arm, profile=prof))
                    if _terminated(hm_pr):
                        return hm_pr
                elif prof.has_mobile_base:
                    st_pr2 = await _ensure_reachable_stance(session, (tx, ty, cz), force=True)
                    if st_pr2 is not None:
                        return st_pr2
                for pp_alt in (p_pitch, 15.0, 30.0):
                    hv_alt = await session.dispatch_command(
                        _fmt_goto(arm, app_xyz, {"pitch": pp_alt, "yaw": p_yaw, "grip": "close"}, profile=prof)
                    )
                    if _terminated(hv_alt):
                        return hv_alt
                    if _reached_close(session, arm, hv_alt, app_xyz, tol_m=0.045):
                        p_pitch = pp_alt
                        rec_pr = True
                        break
                    hv = hv_alt
            if not rec_pr:
                await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
                return _fail(f"press({press_dir}) approach failed: {hv.get('summary')}", res=hv)
        done_n = 0
        max_pen_mm = -999.0
        last_pos = app_xyz
        pk_kw: dict[str, Any] = (
            {"pitch": p_pitch, "yaw": p_yaw, "contact": True, "gentle": True}
            if prof.has_dual_arm
            else {"pitch": p_pitch, "yaw": p_yaw, "speed": 0.14}
        )
        for _ in range(times):
            pk = await session.dispatch_command(_fmt_goto(arm, tgt_xyz, pk_kw, profile=prof))
            if _terminated(pk):
                return pk
            at_p = _arm_state(session, arm).get("at") or list(app_xyz)
            last_pos = (float(at_p[0]), float(at_p[1]), float(at_p[2]))
            pen_mm = ((last_pos[0] - tx) * vx + (last_pos[1] - ty) * vy + (last_pos[2] - cz) * vz) * 1000.0
            max_pen_mm = max(max_pen_mm, pen_mm)
            if not prof.has_dual_arm:
                wt_p = await session.dispatch_command(RobotCommand("wait", {"steps": 4}, "wait 4"))
                if _terminated(wt_p):
                    return wt_p
            bk = await session.dispatch_command(
                _fmt_goto(arm, app_xyz, {"pitch": p_pitch, "yaw": p_yaw}, profile=prof)
            )
            if _terminated(bk):
                return bk
            done_n += 1
        op_r = await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
        if _terminated(op_r):
            return op_r
        # Retract clearly away from the vertical control panel after releasing so the arm does not occlude or trigger sensors
        _clr_x = tx - vx * 0.22
        _clr_y = ty - vy * 0.22
        _clr_z = max(_floor_z(session) + 0.06, min(_ceiling_z(session) - 0.05, cz - vz * 0.16))
        if prof.x_bounds is not None:
            _clr_x = max(prof.x_bounds[0] + 0.03, min(prof.x_bounds[1] - 0.03, _clr_x))
        if prof.y_bounds is not None:
            _clr_y = max(prof.y_bounds[0] + 0.03, min(prof.y_bounds[1] - 0.03, _clr_y))
        if math.hypot(_clr_x - app_xyz[0], _clr_y - app_xyz[1]) >= 0.05:
            clr_pr = (_clr_x, _clr_y, _clr_z)
            rc_pr = await session.dispatch_command(_fmt_goto(arm, clr_pr, {"pitch": p_pitch, "yaw": p_yaw, "grip": "open"}, profile=prof))
            if _terminated(rc_pr):
                return rc_pr
        if max_pen_mm < -15.0:
            return _fail(
                f"press({press_dir}) stopped {-max_pen_mm:.0f}mm BEFORE target surface at "
                f"({last_pos[0]:.3f},{last_pos[1]:.3f},{last_pos[2]:.3f}) — check target xyz or approach angle"
            )
        return {
            "status": "ok",
            "summary": f"Pressed ({press_dir}) {done_n}x at ({tx:.3f},{ty:.3f},{cz:.3f}) reach=({last_pos[0]:.3f},{last_pos[1]:.3f},{last_pos[2]:.3f}) pen={max_pen_mm:+.0f}mm",
            "abort_turn": False,
        }

    if thing is not None and thing.get("on_z") is not None:
        base_z = float(thing["on_z"])
    elif prof.table_z is not None:
        base_z = float(prof.table_z)
    else:
        base_z = max(_floor_z(session), top_z - 0.05)
    hover_cap = (float(prof.hover_cap_z) - 0.005) if prof.hover_cap_z is not None else min(_ceiling_z(session) - 0.05, top_z + 0.15)
    hover_z = min(hover_cap, top_z + 0.045)
    press_floor = max(_floor_z(session) + 0.005, base_z + float(prof.press_floor_offset_m))
    press_z = max(press_floor, top_z - depth)

    clr_err = await _clear_idle_other_arm(session, arm, (tx, ty, hover_z), min_sep_m=0.20)
    if clr_err is not None:
        return clr_err

    async def _abort_press(msg: str, res_obj: dict[str, Any]) -> dict[str, Any]:
        if not _terminated(res_obj):
            await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
        return _fail(msg, res=res_obj)

    hv = await session.dispatch_command(_fmt_goto(arm, (tx, ty, hover_z), {"pitch": 90.0, "grip": "close"}, profile=prof))
    if _terminated(hv):
        return hv
    if not _reached_close(session, arm, hv, (tx, ty, hover_z), tol_m=0.018, allow_blocked_tol_m=0.015):
        return await _abort_press(f"press hover failed: {hv.get('summary')}", hv)

    act_p = float((_arm_state(session, arm).get("angles") or [90.0, 0.0, 0.0])[0])
    press_p = round(act_p, 1) if act_p < 75.0 else 90.0
    done_n = 0
    contact_hits = 0
    last_z = press_z
    dn_press_kw: dict[str, Any] = (
        {"pitch": press_p, "contact": True, "gentle": True}
        if prof.has_dual_arm
        else {"pitch": press_p, "speed": 0.14}
    )
    for idx in range(times):
        dn = await session.dispatch_command(_fmt_goto(arm, (tx, ty, press_z), dn_press_kw, profile=prof))
        if _terminated(dn):
            return dn
        if dn.get("status") == "deny":
            return await _abort_press(f"press denied: {dn.get('summary')}", dn)
        is_blk = _is_blocked_res(dn)
        not_exec = "NOT executed" in str(dn.get("summary") or "")
        act_at = _arm_state(session, arm).get("at") or [tx, ty, press_z]
        act_x, act_y, act_z = float(act_at[0]), float(act_at[1]), float(act_at[2])
        if idx == 0:
            if not_exec:
                probe_z = max(press_floor + 0.002, min(press_z + 0.010, top_z - 0.008))
                dn2 = await session.dispatch_command(_fmt_goto(arm, (tx, ty, probe_z), {"pitch": press_p, "contact": True, "gentle": True}, profile=prof))
                if _terminated(dn2):
                    return dn2
                if dn2.get("status") != "deny" and "NOT executed" not in str(dn2.get("summary") or ""):
                    is_blk = _is_blocked_res(dn2)
                    act_at = _arm_state(session, arm).get("at") or [tx, ty, probe_z]
                    act_x, act_y, act_z = float(act_at[0]), float(act_at[1]), float(act_at[2])
                    press_z = max(press_floor, act_z - 0.018) if is_blk else probe_z
                    hover_z = min(hover_z, max(act_z + 0.045, base_z + 0.065))
                else:
                    return await _abort_press(f"press failed after 0/{times}x: {dn2.get('summary')}", dn2)
            elif not explicit_depth and not is_blk and act_z > press_floor + 0.006:
                probe_z = max(press_floor, act_z - 0.018)
                dn2 = await session.dispatch_command(_fmt_goto(arm, (tx, ty, probe_z), {"pitch": press_p, "contact": True, "gentle": True}, profile=prof))
                if _terminated(dn2):
                    return dn2
                if dn2.get("status") != "deny" and "NOT executed" not in str(dn2.get("summary") or ""):
                    is_blk = _is_blocked_res(dn2)
                    act_at = _arm_state(session, arm).get("at") or [tx, ty, probe_z]
                    act_x, act_y, act_z = float(act_at[0]), float(act_at[1]), float(act_at[2])
                    press_z = max(press_floor, act_z - 0.018) if is_blk else probe_z
                    hover_z = min(hover_z, max(act_z + 0.045, base_z + 0.065))
            elif is_blk:
                press_z = max(press_floor, act_z - 0.018)
                hover_z = min(hover_z, max(act_z + 0.045, base_z + 0.065))
        if math.hypot(act_x - tx, act_y - ty) > 0.08 or act_z < _floor_z(session) - 0.01 or (idx > 0 and not_exec):
            return await _abort_press(
                f"press aborted after {done_n}/{times}x (at=({act_x:.3f},{act_y:.3f},{act_z:.3f})): {dn.get('summary')}",
                dn,
            )
        if is_blk or act_z <= press_z + 0.004:
            contact_hits += 1
        last_z = act_z
        if not prof.has_dual_arm:
            wt_d = await session.dispatch_command(RobotCommand("wait", {"steps": 4}, "wait 4"))
            if _terminated(wt_d):
                return wt_d
        up_kw: dict[str, Any] = {"pitch": press_p}
        tgt_up_z = hover_z
        if idx == times - 1:
            up_kw["grip"] = "open"
            _clear_retract_dz = float(prof.press_clear_retract_m)
            _retract_cap = min(_ceiling_z(session) - 0.05, float(prof.hover_cap_z) if prof.hover_cap_z is not None else _ceiling_z(session) - 0.05)
            tgt_up_z = min(_retract_cap, max(hover_z, top_z + _clear_retract_dz))
        up = await session.dispatch_command(_fmt_goto(arm, (tx, ty, tgt_up_z), up_kw, profile=prof))
        if _terminated(up):
            return up
        if idx < times - 1:
            wt_rst = await session.dispatch_command(RobotCommand("wait", {"steps": 3}, "wait 3"))
            if _terminated(wt_rst):
                return wt_rst
        done_n += 1
    return {
        "status": "ok",
        "summary": f"Pressed ({tx:.3f},{ty:.3f}) {done_n}x with {arm} (contact={contact_hits}/{done_n}, z={last_z:.3f})",
        "abort_turn": False,
    }


async def _skill_push(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    prof = session.profile
    arm = str(cmd.args["arm"])
    xyz, thing, err = _resolve_target(session, {**cmd.args, "top": False})
    if err is not None or xyz is None:
        return _fail(f"push: {err}")
    x1, y1, z1 = xyz
    x2, y2 = (float(cmd.args["to"][0]), float(cmd.args["to"][1]))
    if thing is not None and thing.get("on_z") is not None:
        base_z = float(thing["on_z"])
    elif prof.table_z is not None:
        base_z = float(prof.table_z)
    else:
        base_z = max(_floor_z(session), z1 - 0.03)
    top_obj = float(thing["top"]) if (thing is not None and thing.get("top") is not None) else (base_z + 0.04)
    if prof.table_z is not None:
        default_pz = min(base_z + 0.022, max(base_z + 0.005, top_obj - 0.002))
    else:
        default_pz = max(_floor_z(session) + 0.015, min(z1, top_obj - 0.002))
    min_pz = min(base_z + 0.015, max(base_z + 0.004, top_obj - 0.003))
    pz = max(min_pz, _floor_z(session) + 0.002, float(cmd.args.get("z", default_pz)))
    if thing is not None and thing.get("top") is not None and (top_obj - base_z) <= 0.032 and pz > top_obj - 0.002:
        pz = max(min_pz, _floor_z(session) + 0.002, top_obj - 0.003)
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 0.01:
        return _fail("push: target point too close to start (<1cm)")
    ux, uy = dx / dist, dy / dist
    obj_rad = 0.0
    if thing is not None and thing.get("size") is not None and len(thing["size"]) >= 2:
        obj_rad = min(0.14, 0.5 * max(float(thing["size"][0]), float(thing["size"][1])))
    stand_push = max(0.06, obj_rad + 0.035)
    bx, by = x1 - stand_push * ux, y1 - stand_push * uy

    hv = await session.dispatch_command(_fmt_goto(arm, (bx, by, pz + 0.07), {"pitch": 90.0, "grip": "close"}, profile=prof))
    if _terminated(hv):
        return hv
    if not _reached_close(session, arm, hv, (bx, by, pz + 0.07), tol_m=0.048, allow_blocked_tol_m=0.035):
        if _is_blocked_res(hv):
            up_clr = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, 0.14, profile=prof))
            if _terminated(up_clr):
                return up_clr
            hv2 = await session.dispatch_command(_fmt_goto(arm, (bx, by, pz + 0.14), {"pitch": 90.0, "grip": "close"}, profile=prof))
            if _terminated(hv2):
                return hv2
            if not _reached_close(session, arm, hv2, (bx, by, pz + 0.14), tol_m=0.045, allow_blocked_tol_m=0.035):
                return _fail(f"push approach failed: {hv2.get('summary')}", res=hv2)
        else:
            return _fail(f"push approach failed: {hv.get('summary')}", res=hv)
    dn = await session.dispatch_command(_fmt_goto(arm, (bx, by, pz), {"pitch": 90.0, "gentle": True}, profile=prof))
    if _terminated(dn):
        return dn
    _at_dn_p = _arm_state(session, arm).get("at")
    if _at_dn_p is not None and float(_at_dn_p[2]) > pz + 0.040:
        # Blocked high behind the object (e.g. cabinet/wall behind a plate); try descending closer / into flat-object center so we never fly over it!
        obj_h = float(thing["size"][2]) if (thing is not None and thing.get("size") is not None and len(thing["size"]) >= 3) else 0.05
        retry_stands = [0.015, 0.0] if obj_h <= 0.035 else [max(0.030, stand_push - 0.045)]
        for st_r in retry_stands:
            bx2, by2 = x1 - st_r * ux, y1 - st_r * uy
            hv_in = await session.dispatch_command(_fmt_goto(arm, (bx2, by2, float(_at_dn_p[2])), {"pitch": 90.0, "grip": "close"}, profile=prof))
            if _terminated(hv_in):
                return hv_in
            dn2 = await session.dispatch_command(_fmt_goto(arm, (bx2, by2, pz), {"pitch": 90.0, "gentle": True}, profile=prof))
            if _terminated(dn2):
                return dn2
            _at_dn_p = _arm_state(session, arm).get("at")
            if _at_dn_p is not None and float(_at_dn_p[2]) <= pz + 0.040:
                if st_r <= 0.02:
                    # Dragging from inside a flat dish/plate center: target (x2, y2) directly (no radius offset)!
                    obj_rad = 0.0
                break
        if _at_dn_p is not None and float(_at_dn_p[2]) > pz + 0.045:
            return _fail(
                f"push: blocked high at z={float(_at_dn_p[2]):.3f} behind target (want z={pz:.3f}); clear obstacle or pick/rim_pick instead",
                res=dn,
            )
    # Stop the pushing finger ~0.55*obj_rad behind (x2, y2) so the object center lands near (x2, y2).
    # Profiles supporting contact=True (e.g. RoboDojo/RoboTwin) enable forceful tabletop sliding via contact=True;
    # single-arm profiles slide at gentle speed without contact halt.
    px_end = x2 - min(0.055, 0.55 * obj_rad) * ux
    py_end = y2 - min(0.055, 0.55 * obj_rad) * uy
    ps_kw: dict[str, Any] = {"pitch": 90.0, "speed": 0.10, "gentle": True}
    if prof.supports_contact_flag:
        ps_kw["contact"] = True
    ps = await session.dispatch_command(_fmt_goto(arm, (px_end, py_end, pz), ps_kw, profile=prof))
    if _terminated(ps):
        return ps
    up = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, 0.08, profile=prof))
    if _terminated(up):
        return up
    return {"status": "ok", "summary": f"Pushed from ({x1:.3f},{y1:.3f}) to ({x2:.3f},{y2:.3f}) with {arm}", "abort_turn": False}


async def _skill_pour(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    prof = session.profile
    arm = str(cmd.args["arm"])
    st0 = _arm_state(session, arm)
    cur_p = float((st0.get("angles") or [15.0, 0.0, 0.0])[0])
    if st0.get("holding") is True and cur_p >= 65.0 and "pitch" not in cmd.args:
        return _fail(
            f"pour: {arm} arm is holding at steep pitch={cur_p:.0f}° (top-down); "
            "set the container down and re-grasp its mid-body from the side with `pick ... pitch=20` before pouring."
        )
    wait_steps = max(15, min(140, int(cmd.args.get("wait", 55))))
    side = str(cmd.args.get("side", "auto")).lower()
    if side == "auto":
        sign = 1.0 if arm == "left" else -1.0
    elif side == "right":
        sign = 1.0
    else:
        sign = -1.0

    xyz, thing, err = _resolve_target(session, {**cmd.args, "top": True})
    if err is not None or xyz is None:
        return _fail(f"pour: {err}")
    tx, ty, top_z = xyz
    if thing is not None and thing.get("on_z") is not None:
        base_z = float(thing["on_z"])
    elif prof.table_z is not None:
        base_z = float(prof.table_z)
    else:
        base_z = max(_floor_z(session), top_z - 0.12)
    ceil_z = float(prof.pour_ceil_z) if prof.pour_ceil_z is not None else (_ceiling_z(session) - 0.05)
    p_g = float(session._held_pitch_deg.get(arm, cur_p if cur_p <= 55.0 else 20.0))
    pitch = float(cmd.args.get("pitch", max(10.0, min(28.0, p_g if p_g <= 50.0 else 20.0))))
    above_m = float(session._held_above_m.get(arm, 0.085))
    hang_m = float(session._held_hang_m.get(arm, 0.10))
    views = len(thing.get("views") or ()) if thing is not None else 2
    spout_z = min(ceil_z - 0.02, top_z + (0.065 if views >= 2 else 0.085))
    body_r = 0.045
    x_fwd = prof.pour_axis_convention == "arm_x_forward"

    def _hand_pose(r_deg: float, cur_spout_z: float) -> tuple[float, float, float]:
        rr = math.radians(r_deg)
        pr = math.radians(pitch)
        pgr = math.radians(p_g)
        if x_fwd:
            # ArmHost frame: yaw=0 -> forward +x, +pitch tips nose toward -z, +roll tips top (+z) toward -y.
            bx = -math.sin(pgr) * math.cos(pr) + math.cos(pgr) * math.cos(rr) * math.sin(pr)
            by = -math.cos(pgr) * math.sin(rr)
            bz = math.sin(pgr) * math.sin(pr) + math.cos(pgr) * math.cos(rr) * math.cos(pr)
            lat = abs(by)
        else:
            # RoboDojo frame: yaw=0 -> forward +y, +pitch tips nose toward -z, +roll tips top (+z) toward +x.
            bx = math.cos(pgr) * math.sin(rr)
            by = math.cos(pgr) * math.cos(rr) * math.sin(pr) - math.sin(pgr) * math.cos(pr)
            bz = math.cos(pgr) * math.cos(rr) * math.cos(pr) + math.sin(pgr) * math.sin(pr)
            lat = abs(bx)
        hx = tx - above_m * bx
        hy = ty - above_m * by
        min_z = base_z + hang_m * max(0.0, bz) + body_r * lat + 0.06
        hz = min(ceil_z, max(cur_spout_z - above_m * bz, min_z))
        return (hx, hy, hz)

    stage_off = max(0.06, min(0.11, 0.80 * above_m))
    if x_fwd:
        px0 = tx - above_m * 0.20 * math.sin(math.radians(max(0.0, p_g)))
        py0 = ty + sign * stage_off
    else:
        px0 = tx - sign * stage_off
        py0 = ty + above_m * 0.20 * math.sin(math.radians(max(0.0, p_g)))
    pz0 = min(ceil_z, max(spout_z + 0.02, base_z + hang_m + 0.055))

    async def _checked(stage: str, sub: RobotCommand) -> tuple[dict[str, Any], dict[str, Any] | None]:
        r = await session.dispatch_command(sub)
        if _terminated(r):
            return r, r
        if r.get("dropped") or _arm_state(session, arm).get("holding") is not True:
            session.clear_held(arm)
            return r, _fail(f"pour: dropped held container during {stage} ({r.get('summary')})", res=r)
        return r, None

    def _wait_cmd(steps: int) -> RobotCommand:
        samp = 2 if steps >= 30 else 1
        return RobotCommand("wait", {"steps": steps, "sample": samp}, f"wait {steps} sample={samp}")

    hv_xyz = (px0, py0, min(ceil_z, pz0 + 0.06))
    hv, bad = await _checked("hover", _fmt_goto(arm, hv_xyz, {"pitch": pitch, "yaw": 0.0, "roll": 0.0, "gentle": True}, profile=prof))
    if bad is not None:
        return bad
    if not _reached_close(session, arm, hv, hv_xyz, tol_m=0.025, allow_blocked_tol_m=0.024):
        return _fail(f"pour hover failed: {hv.get('summary')}", res=hv)
    _, bad = await _checked("lower", _fmt_goto(arm, (px0, py0, pz0), {"pitch": pitch, "yaw": 0.0, "roll": 0.0, "gentle": True}, profile=prof))
    if bad is not None:
        return bad

    final_roll = 0.0
    slipped_after_pour = False
    last_xyz = (px0, py0, pz0)
    cur_spout_z = spout_z
    for ang, pause in ((55.0, 0), (100.0, 12), (138.0, wait_steps)):
        r_ang = sign * ang
        tgt_xyz = _hand_pose(r_ang, cur_spout_z)
        tr, bad = await _checked(f"tilt({r_ang:.0f})", _fmt_goto(arm, tgt_xyz, {"pitch": pitch, "yaw": 0.0, "roll": r_ang, "gentle": True}, profile=prof))
        if bad is not None:
            return bad
        cur_roll = float((_arm_state(session, arm).get("angles") or [pitch, 0.0, r_ang])[2])
        final_roll = cur_roll
        if "NOT executed" in str(tr.get("summary") or ""):
            if pause > 0:
                _, bad = await _checked(f"wait({pause})", _wait_cmd(pause))
                if bad is not None:
                    return bad
            break
        if _is_blocked_res(tr):
            cur_spout_z = min(ceil_z - 0.01, cur_spout_z + 0.025)
        last_xyz = tgt_xyz
        if pause > 0:
            wt_p = await session.dispatch_command(_wait_cmd(pause))
            if _terminated(wt_p):
                return wt_p
            if _arm_state(session, arm).get("holding") is False or wt_p.get("dropped"):
                if abs(final_roll) >= 90.0:
                    slipped_after_pour = True
                    break
                return _fail(f"pour: dropped held container during wait({pause}) ({wt_p.get('summary')})", res=wt_p)

    for r_back in (sign * 70.0, 0.0):
        if abs(final_roll) <= abs(r_back) + 5.0 and r_back != 0.0:
            continue
        bx_u, by_u, bz_u = (px0, py0, pz0) if r_back == 0.0 else _hand_pose(r_back, cur_spout_z)
        bz_u = min(ceil_z, max(bz_u, last_xyz[2] - 0.04))
        bk = await session.dispatch_command(_fmt_goto(arm, (bx_u, by_u, bz_u), {"pitch": pitch, "yaw": 0.0, "roll": r_back, "gentle": True}, profile=prof))
        if _terminated(bk):
            return bk
    up = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, 0.07, profile=prof, gentle=True))
    if _terminated(up):
        return up
    slip_note = " (note: container slipped during post-pour hold — verify target image)" if slipped_after_pour else ""
    return {"status": "ok", "summary": f"Poured into ({tx:.3f},{ty:.3f}) with {arm} (roll={final_roll:.0f}, wait={wait_steps}){slip_note}", "abort_turn": False}
