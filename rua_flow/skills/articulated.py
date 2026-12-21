"""Articulated fixture skills: fixture inspection, pull, swing, and rotary knob/bolt turning."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from ..commands import RobotCommand
from ..geometry import (
    estimate_fixture_frame,
    estimate_hinge_from_panel_and_handle,
    resolve_directional_vector,
)
from .common import (
    _arm_state,
    _ceiling_z,
    _counter_lip_z,
    _dist3,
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
    _shoulder_z,
    _table_z,
    _terminated,
)

if TYPE_CHECKING:
    from ..session import RUASession


async def _inspect_panel_handle_and_hinge(
    session: RUASession,
    arm: str,
    xyz: tuple[float, float, float],
    thing: dict[str, Any] | None,
    *,
    mode: str = "pull",
    default_angle_deg: float = 75.0,
    move_to_inspect: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Ensure clean facing stance, optionally move wrist to front inspection pose, and probe handle+hinge."""
    prof = session.profile
    st_b = session.backend.state_snapshot()
    bxy = st_b.get("base")
    bh = st_b.get("heading")
    psize = thing.get("size") if (thing is not None and thing.get("size") is not None) else None
    pgrip_yaw = float(thing["grip_yaw"]) if (thing is not None and thing.get("grip_yaw") is not None) else None
    pcenter = tuple(float(v) for v in (thing["center"] if (thing is not None and thing.get("center") is not None) else xyz))

    frame = estimate_fixture_frame(
        pcenter,
        psize,
        panel_grip_yaw_deg=pgrip_yaw,
        base_xy=bxy,
        base_heading_deg=bh,
        pour_axis_convention=prof.pour_axis_convention,
    )
    is_wide_panel = psize is not None and len(psize) >= 3 and max(float(v) for v in psize[:3]) >= 0.16
    wcam = prof.wrist_cam_for(arm)

    # Skip wrist inspection dive for edge-on open doors in push mode (overview views already see the door cleanly, and diving into n_out hits the open door!)
    edge_on_push = False
    if str(mode).lower() == "push" and bh is not None:
        _hr = math.radians(float(bh))
        edge_on_push = (frame.n_out[0] * (-math.cos(_hr)) + frame.n_out[1] * (-math.sin(_hr))) < 0.45

    below_counter = frame.front_center[2] < _counter_lip_z(session)
    if move_to_inspect and is_wide_panel and not below_counter and not edge_on_push and wcam and not prof.has_dual_arm and _arm_state(session, arm).get("holding") is not True:
        nx, ny, _ = frame.n_out
        fx, fy, fz = frame.front_center
        insp_xyz = (fx + nx * 0.24, fy + ny * 0.24, max(_floor_z(session) + 0.05, min(_ceiling_z(session) - 0.08, fz)))
        y_face = round(math.degrees(math.atan2(-ny, -nx)), 1)
        iv = await session.dispatch_command(
            _fmt_goto(arm, insp_xyz, {"pitch": 12.0, "yaw": y_face, "grip": "open"}, profile=prof)
        )
        if _terminated(iv):
            return {}, iv

    geo = await session.backend_call(
        session.backend.probe_fixture_geometry,
        pcenter,
        psize,
        panel_grip_yaw_deg=pgrip_yaw,
        base_xy=session.backend.state_snapshot().get("base"),
        base_heading_deg=session.backend.state_snapshot().get("heading"),
        prefer_cams=([wcam] if wcam else []) + list(prof.overview_cams),
        mode=mode,
        default_angle_deg=default_angle_deg,
    )
    return geo, None


async def _grasp_handle_with_bracket(
    session: RUASession,
    arm: str,
    h_xyz: tuple[float, float, float],
    n_out: tuple[float, float, float],
    t_left: tuple[float, float, float],
    *,
    pitch: float,
    yaw: float,
    roll: float,
    orientation: str = "horizontal",
) -> tuple[bool, bool, str, dict[str, Any] | None]:
    """Approach and pinch a bar/knob handle with a compact tactile bracket on empty close."""
    prof = session.profile
    hx, hy, hz = h_xyz
    nx, ny, nz = n_out
    tx_l, ty_l, _ = t_left

    orth = (tx_l, ty_l, 0.0) if orientation == "vertical" else (0.0, 0.0, 1.0)
    probes = [
        (0.0, 0.0, 0.0),
        (-0.018 * nx, -0.018 * ny, -0.018 * nz),
        (-0.010 * nx + 0.020 * orth[0], -0.010 * ny + 0.020 * orth[1], -0.010 * nz + 0.020 * orth[2]),
        (-0.010 * nx - 0.020 * orth[0], -0.010 * ny - 0.020 * orth[1], -0.010 * nz - 0.020 * orth[2]),
    ]
    last_err = ""
    for idx, (dx, dy, dz) in enumerate(probes):
        if idx > 0:
            op = await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
            if _terminated(op):
                return False, False, "", op
        gx, gy, gz = hx + dx, hy + dy, hz + dz
        g_kw: dict[str, Any] = {"pitch": pitch, "yaw": yaw, "gentle": True}
        if abs(roll) >= 1.0:
            g_kw["roll"] = roll
        mv = await session.dispatch_command(_fmt_goto(arm, (gx, gy, gz), g_kw, profile=prof))
        if _terminated(mv):
            return False, False, "", mv
        if "NOT executed" in str(mv.get("summary") or ""):
            last_err = str(mv.get("summary") or "probe unreachable")
            continue
        cl = await session.dispatch_command(_fmt_grip(arm, "close", profile=prof))
        if _terminated(cl):
            return False, False, "", cl
        st = _arm_state(session, arm)
        wm = (cl.get("data") or {}).get("width_m")
        cl_sum = str(cl.get("summary") or "")
        nearly_open = (wm is not None and float(wm) >= prof.max_grip_width_m - 0.004) or ("nearly fully open" in cl_sum.lower())
        if (st.get("holding") is True or (wm is not None and float(wm) >= 0.004)) and not nearly_open:
            return True, False, cl_sum, None
        last_err = str(cl.get("summary") or "closed empty on handle")
        if prof.has_dual_arm and idx >= 1:
            break

    if prof.has_mobile_base:
        await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
        return False, False, last_err, None
    return False, True, last_err, None


async def _skill_inspect_fixture(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    """Multi-view fixture panel normal, handle 3D localization, bar roll, and hinge-axis readout."""
    prof = session.profile
    arm = str(cmd.args["arm"])
    xyz, thing, err = _resolve_target(session, {**cmd.args, "top": False})
    if err is not None or xyz is None:
        return _fail(f"inspect_fixture: {err}")
    if prof.has_mobile_base:
        st_e = await _ensure_reachable_stance(session, xyz, holding=False)
        if st_e is not None:
            return st_e
    mode = str(cmd.args.get("mode", "pull")).lower()
    ang = float(cmd.args.get("angle", 75.0))
    geo, term = await _inspect_panel_handle_and_hinge(session, arm, xyz, thing, mode=mode, default_angle_deg=ang, move_to_inspect=True)
    if term is not None:
        return term
    ref_key = str(cmd.args.get("ref") or f"{xyz[0]:.3f},{xyz[1]:.3f},{xyz[2]:.3f}")
    session._fixture_cache[ref_key] = geo
    fr = geo["frame"]
    h = geo["handle"]
    hg = geo["hinge"]
    return {
        "status": "ok",
        "summary": (
            f"Fixture {ref_key}: n_out=({fr.n_out[0]:+.2f},{fr.n_out[1]:+.2f}) "
            f"handle=({h.xyz[0]:.3f},{h.xyz[1]:.3f},{h.xyz[2]:.3f}) [{h.orientation} roll={h.roll_deg:.0f}° via {h.source} conf={h.confidence:.2f}] "
            f"hinge=({hg.hinge_xyz[0]:.3f},{hg.hinge_xyz[1]:.3f},{hg.hinge_xyz[2]:.3f}) axis=({hg.axis[0]:.1f},{hg.axis[1]:.1f},{hg.axis[2]:.1f}) "
            f"{mode}_angle={hg.angle_deg:+.0f}° ({hg.kind})"
        ),
        "abort_turn": False,
    }


async def _skill_pull(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    """Closed-loop prismatic pull with multi-view handle localization and robot-relative outward normal."""
    prof = session.profile
    arm = str(cmd.args["arm"])
    already_holding_handle = False
    if _arm_state(session, arm).get("holding") is True:
        st_h0 = _arm_state(session, arm).get("at")
        xyz_chk, _, _ = _resolve_target(session, {**cmd.args, "top": False})
        if st_h0 is not None and xyz_chk is not None and _dist3(st_h0, xyz_chk) <= 0.16:
            already_holding_handle = True
        else:
            return _fail(f"pull: {arm} arm is already holding an object; release it first")

    xyz, thing, err = _resolve_target(session, {**cmd.args, "top": False})
    if err is not None or xyz is None:
        return _fail(f"pull: {err}")
    tx, ty, tz = xyz
    pgrip_yaw = float(thing["grip_yaw"]) if (thing is not None and thing.get("grip_yaw") is not None) else None
    if prof.has_mobile_base:
        st_pre = session.backend.state_snapshot()
        pre_fr = estimate_fixture_frame(
            (tx, ty, tz),
            thing.get("size") if (thing is not None and thing.get("size") is not None) else None,
            panel_grip_yaw_deg=pgrip_yaw,
            base_xy=st_pre.get("base"),
            base_heading_deg=st_pre.get("heading"),
            pour_axis_convention=prof.pour_axis_convention,
        )
        st_e = await _ensure_reachable_stance(
            session, (tx, ty, tz), holding=already_holding_handle, face_normal=(pre_fr.n_out[0], pre_fr.n_out[1])
        )
        if st_e is not None:
            return st_e

    st_b = session.backend.state_snapshot()
    psize = thing.get("size") if (thing is not None and thing.get("size") is not None) else None
    is_wide_panel = psize is not None and len(psize) >= 3 and max(float(v) for v in psize[:3]) >= 0.16
    find_handle = bool(cmd.args.get("find_handle", is_wide_panel))

    handle_est = None
    frame = estimate_fixture_frame(
        (tx, ty, tz),
        psize,
        panel_grip_yaw_deg=pgrip_yaw,
        base_xy=st_b.get("base"),
        base_heading_deg=st_b.get("heading"),
        pour_axis_convention=prof.pour_axis_convention,
    )
    if find_handle and is_wide_panel:
        geo, term = await _inspect_panel_handle_and_hinge(session, arm, (tx, ty, tz), thing, mode="pull", move_to_inspect=True)
        if term is not None:
            return term
        if geo:
            frame = geo["frame"]
            handle_est = geo["handle"]

    if "by" in cmd.args:
        bx, by, bz = (float(v) for v in cmd.args["by"])
        dist = math.sqrt(bx * bx + by * by + bz * bz)
        if dist < 1e-4:
            return _fail("pull: zero `by` vector")
        ux, uy, uz = bx / dist, by / dist, bz / dist
    else:
        dist = max(0.03, min(0.45, float(cmd.args.get("dist", 0.24))))
        pdir = str(cmd.args.get("dir") or "auto").lower()
        ux, uy, uz = resolve_directional_vector(
            pdir,
            frame,
            has_mobile_base=prof.has_mobile_base,
            pour_axis_convention=prof.pour_axis_convention,
        )

    if handle_est is not None and handle_est.source != "panel_fallback":
        hx, hy, hz = handle_est.xyz
        h_orient = handle_est.orientation
        h_roll = float(cmd.args.get("roll", handle_est.roll_deg))
        h_src = handle_est.source
    else:
        half_depth = 0.0
        if psize is not None and len(psize) >= 3 and max(float(v) for v in psize[:3]) >= 0.12:
            if abs(uz) > 0.7:
                half_depth = 0.5 * frame.height_m
            elif abs(ux * frame.n_out[0] + uy * frame.n_out[1]) > 0.6:
                half_depth = 0.5 * frame.thickness_m
            else:
                half_depth = 0.5 * min(frame.thickness_m, frame.width_m)
        hx, hy, hz = tx + ux * half_depth, ty + uy * half_depth, tz + uz * half_depth
        h_orient = "horizontal"
        h_roll = float(cmd.args.get("roll", 0.0))
        h_src = "target"

    tbl = _table_z(session)
    lip_z_p = _counter_lip_z(session)
    if "pitch" in cmd.args:
        p_deg = float(cmd.args["pitch"])
    elif prof.has_mobile_base and hz < lip_z_p and abs(uz) < 0.5:
        p_deg = 55.0
    elif (not prof.has_mobile_base) and abs(uz) < 0.5 and hz < tbl + 0.15:
        p_deg = 52.0
    else:
        p_deg = 22.0 if (abs(uz) < 0.5 and hz >= tbl + 0.05) else 65.0
    if "yaw" in cmd.args and cmd.args["yaw"] != "auto":
        y_deg = float(cmd.args["yaw"])
    else:
        y_deg = round(math.degrees(math.atan2(-uy, -ux)), 1) if math.hypot(ux, uy) > 0.1 else 0.0

    stand = 0.085
    app_xyz = (hx + ux * stand, hy + uy * stand, hz + uz * stand)
    app_kw: dict[str, Any] = {"pitch": p_deg, "yaw": y_deg, "grip": "open"}
    if abs(h_roll) >= 1.0:
        app_kw["roll"] = h_roll
    if already_holding_handle:
        grasped, thin_hook, last_err = True, False, ""
    else:
        # Clear countertop lip far outside the counter overhang BEFORE descending to below-counter handles!
        cur_at_p = _arm_state(session, arm).get("at")
        lip_z = _counter_lip_z(session)
        if cur_at_p is not None and float(cur_at_p[2]) > lip_z + 0.02 and hz < lip_z and abs(uz) < 0.5:
            lip_clear = 0.25
            drop_z = max(_floor_z(session) + 0.12, min(hz + 0.015, lip_z - 0.07))
            clr_xyz = (hx + ux * lip_clear, hy + uy * lip_clear, drop_z)
            backed_m = 0.0
            if prof.has_mobile_base:
                # Ensure base sits ~0.42m behind the clear-air drop point (too close to chest causes IK refusal!)
                stb_l = session.backend.state_snapshot()
                bxy_l = stb_l.get("base")
                if bxy_l is not None and len(bxy_l) >= 2:
                    d_clr = math.hypot(clr_xyz[0] - float(bxy_l[0]), clr_xyz[1] - float(bxy_l[1]))
                    if d_clr < 0.38:
                        need_bk = min(0.24, max(0.12, 0.43 - d_clr))
                        dr_bk0 = await session.dispatch_command(
                            RobotCommand("drive", {"forward": round(-need_bk, 3)}, f"drive forward={-need_bk:.3f}")
                        )
                        if _terminated(dr_bk0):
                            return dr_bk0
                        if dr_bk0.get("status") == "ok":
                            backed_m += need_bk
            dropped_below = False
            for dp_try in (55.0, 70.0, 40.0):
                dn_lip = await session.dispatch_command(
                    _fmt_goto(arm, clr_xyz, {"pitch": dp_try, "yaw": y_deg, "grip": "open"}, profile=prof)
                )
                if _terminated(dn_lip):
                    return dn_lip
                at_lip = _arm_state(session, arm).get("at")
                if at_lip is not None and float(at_lip[2]) <= lip_z - 0.04:
                    dropped_below = True
                    # Once fingertips are below the countertop lip, flatten pitch to ~15 deg so the wrist/forearm stays
                    # underneath the countertop overhang instead of colliding with it 6cm before the drawer handle!
                    p_deg = 15.0 if "pitch" not in cmd.args else float(cmd.args["pitch"])
                    app_kw["pitch"] = p_deg
                    break
            if not dropped_below and prof.has_mobile_base:
                dr_bk1 = await session.dispatch_command(RobotCommand("drive", {"forward": -0.16}, "drive forward=-0.160"))
                if _terminated(dr_bk1):
                    return dr_bk1
                if dr_bk1.get("status") == "ok":
                    backed_m += 0.16
                # Keep the SAME clr_xyz (now 0.16m farther in front of the backed-up base!)
                dn_lip2 = await session.dispatch_command(
                    _fmt_goto(arm, clr_xyz, {"pitch": 55.0, "yaw": y_deg, "grip": "open"}, profile=prof)
                )
                if _terminated(dn_lip2):
                    return dn_lip2
                at_lip = _arm_state(session, arm).get("at")
                dropped_below = at_lip is not None and float(at_lip[2]) <= lip_z - 0.04
            if dropped_below and prof.has_mobile_base:
                # Hand is safely below countertop — advance base to ~0.44m from handle so flat pitch=10..20 roll=+-90 reaches cleanly under the overhang!
                _stb_in = session.backend.state_snapshot()
                _bxy_in = _stb_in.get("base")
                _bhd_in = math.radians(float(_stb_in.get("heading") or 0.0))
                _need_fwd = backed_m
                if _bxy_in is not None and len(_bxy_in) >= 2:
                    _ah_in = (hx - float(_bxy_in[0])) * math.cos(_bhd_in) + (hy - float(_bxy_in[1])) * math.sin(_bhd_in)
                    _need_fwd = max(_need_fwd, _ah_in - 0.44)
                if _need_fwd >= 0.07:
                    fwd_in = round(min(0.32, _need_fwd), 3)
                    dr_in = await session.dispatch_command(RobotCommand("drive", {"forward": fwd_in}, f"drive forward={fwd_in:.3f}"))
                else:
                    dr_in = {"status": "ok"}
                if _terminated(dr_in):
                    return dr_in
        hv = await session.dispatch_command(_fmt_goto(arm, app_xyz, app_kw, profile=prof))
        if _terminated(hv):
            return hv
        if not _reached_close(session, arm, hv, app_xyz, tol_m=0.045):
            recovered = False
            if _is_reach_refusal(hv):
                if "from home" in str(hv.get("summary") or "").lower():
                    hm_r = await session.dispatch_command(_fmt_home(arm, profile=prof))
                    if _terminated(hm_r):
                        return hm_r
                elif prof.has_mobile_base:
                    st_e2 = await _ensure_reachable_stance(session, (hx, hy, hz), force=True)
                    if st_e2 is not None:
                        return st_e2
                _alt_r = -h_roll if abs(h_roll) >= 45.0 else h_roll
                cand_opts = (
                    [(15.0, _alt_r), (25.0, _alt_r), (35.0, _alt_r), (25.0, h_roll), (35.0, h_roll), (10.0, _alt_r), (55.0, h_roll), (25.0, 0.0)]
                    if p_deg < 45.0
                    else [(70.0, h_roll), (42.0, h_roll), (22.0, _alt_r), (22.0, h_roll), (55.0, 0.0)]
                )
                for alt_p, alt_r in cand_opts:
                    try_kw = {k: v for k, v in app_kw.items() if k != "roll"}
                    try_kw["pitch"] = alt_p
                    if abs(alt_r) >= 1.0:
                        try_kw["roll"] = alt_r
                    hv2 = await session.dispatch_command(_fmt_goto(arm, app_xyz, try_kw, profile=prof))
                    if _terminated(hv2):
                        return hv2
                    if _reached_close(session, arm, hv2, app_xyz, tol_m=0.050):
                        p_deg = alt_p
                        h_roll = alt_r
                        recovered = True
                        break
                    if "from home" in str(hv2.get("summary") or "").lower():
                        hm_r = await session.dispatch_command(_fmt_home(arm, profile=prof))
                        if _terminated(hm_r):
                            return hm_r
                        hv3 = await session.dispatch_command(_fmt_goto(arm, app_xyz, try_kw, profile=prof))
                        if _terminated(hv3):
                            return hv3
                        if _reached_close(session, arm, hv3, app_xyz, tol_m=0.050):
                            p_deg = alt_p
                            h_roll = alt_r
                            recovered = True
                            break
                        hv = hv3
                    else:
                        hv = hv2
            elif _is_blocked_res(hv):
                app_far = (hx + ux * 0.13, hy + uy * 0.13, hz + uz * 0.13)
                hv2 = await session.dispatch_command(_fmt_goto(arm, app_far, app_kw, profile=prof))
                if _terminated(hv2):
                    return hv2
                if _reached_close(session, arm, hv2, app_far, tol_m=0.050):
                    app_xyz = app_far
                    recovered = True
                else:
                    hv = hv2
            if not recovered:
                return _fail(f"pull approach failed: {hv.get('summary')}", res=hv)

        grasped, thin_hook, last_err, term = await _grasp_handle_with_bracket(
            session,
            arm,
            (hx, hy, hz),
            (ux, uy, uz),
            frame.t_left,
            pitch=p_deg,
            yaw=y_deg,
            roll=h_roll,
            orientation=h_orient,
        )
        if term is not None:
            return term
        if not grasped and not thin_hook:
            return _fail(
                f"pull: missed handle at ({hx:.3f},{hy:.3f},{hz:.3f}) [{h_src}, {h_orient} roll={h_roll:.0f}°] ({last_err}); "
                "try inspecting wrist view or passing exact handle coordinates",
            )

    speed = float(cmd.args.get("speed", 0.14 if not prof.has_dual_arm else 0.10))
    n_segs = 2 if (prof.has_mobile_base and dist > 0.12) else 1
    pulled = 0.0
    p_kw_move: dict[str, Any] = {"pitch": p_deg, "yaw": y_deg, "speed": speed}
    if abs(h_roll) >= 1.0:
        p_kw_move["roll"] = h_roll
    for seg in range(n_segs):
        step_d = dist / n_segs
        cur_at = _arm_state(session, arm).get("at") or [hx, hy, hz]
        nxt = (float(cur_at[0]) + ux * step_d, float(cur_at[1]) + uy * step_d, float(cur_at[2]) + uz * step_d)
        pr = await session.dispatch_command(_fmt_goto(arm, nxt, p_kw_move, profile=prof))
        if _terminated(pr):
            return pr
        after_at = _arm_state(session, arm).get("at") or list(nxt)
        seg_d = math.sqrt(sum((float(after_at[i]) - float(cur_at[i])) ** 2 for i in range(3)))
        pulled += seg_d
        if prof.has_mobile_base and seg_d < 0.45 * step_d and _is_reach_refusal(pr):
            # Try a gentler 60% arm pull first while keeping full grip, then back mobile base cleanly if still needed
            nxt_h = (float(cur_at[0]) + ux * step_d * 0.55, float(cur_at[1]) + uy * step_d * 0.55, float(cur_at[2]) + uz * step_d * 0.55)
            pr_h = await session.dispatch_command(_fmt_goto(arm, nxt_h, p_kw_move, profile=prof))
            if _terminated(pr_h):
                return pr_h
            after_h = _arm_state(session, arm).get("at") or list(cur_at)
            seg_h = math.sqrt(sum((float(after_h[i]) - float(cur_at[i])) ** 2 for i in range(3)))
            pulled += seg_h
            rem_total = max(0.0, dist - pulled)
            if rem_total >= 0.06 and _arm_state(session, arm).get("holding") is not False:
                bk_total = min(0.44, rem_total + 0.04)
                bk_steps = [round(bk_total * 0.5, 3), round(bk_total - round(bk_total * 0.5, 3), 3)] if bk_total > 0.24 else [round(bk_total, 3)]
                for bk_s in bk_steps:
                    if bk_s < 0.03:
                        continue
                    bk = await session.dispatch_command(RobotCommand("drive", {"forward": round(-bk_s, 3)}, f"drive forward={-bk_s:.3f}"))
                    if _terminated(bk):
                        return bk
                    _slipped = (
                        "slipped" in str(bk.get("summary") or "").lower()
                        or _arm_state(session, arm).get("holding") is False
                        or bk.get("dropped")
                    )
                    if _slipped:
                        pulled += bk_s * 0.45
                        break
                    pulled += bk_s * 0.90
                if pulled >= dist * 0.85:
                    break
        if (not thin_hook and _arm_state(session, arm).get("holding") is False) or pr.get("dropped"):
            break

    release = bool(cmd.args.get("release", True))
    if release:
        op = await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
        if _terminated(op):
            return op
        await session.dispatch_command(_fmt_goto_by(arm, ux * 0.06, uy * 0.06, 0.04, profile=prof, gentle=True))
    return {
        "status": "ok",
        "summary": f"Pulled handle ({h_src}, {h_orient}) {pulled*100:.1f}cm along ({ux:+.2f},{uy:+.2f},{uz:+.2f})",
        "abort_turn": False,
    }


async def _skill_swing(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    """Closed-loop revolute door/lid/lever swing with automatic multi-view handle & hinge-axis estimation."""
    prof = session.profile
    arm = str(cmd.args["arm"])
    xyz, thing, err = _resolve_target(session, {**cmd.args, "top": False})
    if err is not None or xyz is None:
        return _fail(f"swing: {err}")
    tx, ty, tz = xyz
    mode = str(cmd.args.get("mode", "pull")).lower()

    pgrip_yaw = float(thing["grip_yaw"]) if (thing is not None and thing.get("grip_yaw") is not None) else None
    if prof.has_mobile_base:
        st_pre = session.backend.state_snapshot()
        pre_fr = estimate_fixture_frame(
            (tx, ty, tz),
            thing.get("size") if (thing is not None and thing.get("size") is not None) else None,
            panel_grip_yaw_deg=pgrip_yaw,
            base_xy=st_pre.get("base"),
            base_heading_deg=st_pre.get("heading"),
            pour_axis_convention=prof.pour_axis_convention,
        )
        _sw_fn: tuple[float, float] | None = (pre_fr.n_out[0], pre_fr.n_out[1])
        # Never turn the mobile base +-90 deg sideways into an already-open edge-on door when pushing it shut!
        if mode == "push" and st_pre.get("heading") is not None:
            _hr = math.radians(float(st_pre["heading"]))
            if (pre_fr.n_out[0] * (-math.cos(_hr)) + pre_fr.n_out[1] * (-math.sin(_hr))) < 0.55:
                _sw_fn = None
        st_e = await _ensure_reachable_stance(
            session,
            (tx, ty, tz),
            holding=(_arm_state(session, arm).get("holding") is True),
            face_normal=_sw_fn,
        )
        if st_e is not None:
            return st_e

    auto_hinge = cmd.args.get("hinge") == "auto" or "hinge" not in cmd.args
    psize = thing.get("size") if (thing is not None and thing.get("size") is not None) else None
    is_wide_panel = psize is not None and len(psize) >= 3 and max(float(v) for v in psize[:3]) >= 0.16
    find_handle = bool(cmd.args.get("find_handle", auto_hinge or is_wide_panel))

    frame = estimate_fixture_frame(
        (tx, ty, tz),
        psize,
        panel_grip_yaw_deg=pgrip_yaw,
        base_xy=session.backend.state_snapshot().get("base"),
        base_heading_deg=session.backend.state_snapshot().get("heading"),
        pour_axis_convention=prof.pour_axis_convention,
    )
    h_orient = "vertical" if frame.height_m >= frame.width_m else "horizontal"
    h_roll = 0.0 if h_orient == "vertical" else 90.0
    h_src = "target"
    hinge_info = ""

    if auto_hinge or (find_handle and is_wide_panel):
        ref_key = str(cmd.args.get("ref") or "")
        geo = session._fixture_cache.get(ref_key) if ref_key else None
        if geo is None:
            geo, term = await _inspect_panel_handle_and_hinge(
                session,
                arm,
                (tx, ty, tz),
                thing,
                mode=mode,
                default_angle_deg=abs(float(cmd.args.get("angle", 90.0))),
                move_to_inspect=True,
            )
            if term is not None:
                return term
        if geo:
            frame = geo["frame"]
            h_est = geo["handle"]
            if h_est.source != "panel_fallback":
                tx, ty, tz = h_est.xyz
                h_orient = h_est.orientation
                h_roll = h_est.roll_deg
                h_src = h_est.source
            _sw_hdg = session.backend.state_snapshot().get("heading")
            # For an edge-on open door without a distinct detected handle, push near its free front edge (not dead center) for clean lever arm!
            if mode == "push" and h_est.source == "panel_fallback" and _sw_hdg is not None and frame.width_m >= 0.20:
                _hr2 = math.radians(float(_sw_hdg))
                _dot_b2 = frame.n_out[0] * (-math.cos(_hr2)) + frame.n_out[1] * (-math.sin(_hr2))
                if _dot_b2 < 0.45:
                    _free_sign = -1.0 if (frame.t_left[0] * math.cos(_hr2) + frame.t_left[1] * math.sin(_hr2)) >= 0.0 else 1.0
                    _lever = 0.30 * frame.width_m
                    tx = frame.center[0] + _free_sign * _lever * frame.t_left[0]
                    ty = frame.center[1] + _free_sign * _lever * frame.t_left[1]
            hg = estimate_hinge_from_panel_and_handle(
                frame,
                (tx, ty, tz),
                mode=mode,
                default_angle_deg=abs(float(cmd.args.get("angle", 90.0))),
                base_heading_deg=_sw_hdg,
            )
            if auto_hinge:
                hinge = hg.hinge_xyz
                axis = hg.axis if (cmd.args.get("axis") in (None, "auto")) else tuple(float(v) for v in cmd.args["axis"])
                angle = hg.angle_deg if "angle" not in cmd.args else float(cmd.args["angle"])
                hinge_info = f" [auto-{hg.kind} hinge=({hinge[0]:.2f},{hinge[1]:.2f},{hinge[2]:.2f}) {h_src}]"
            else:
                hinge = tuple(float(v) for v in cmd.args["hinge"])
                axis = hg.axis if cmd.args.get("axis") == "auto" else tuple(float(v) for v in cmd.args.get("axis", (0.0, 0.0, 1.0)))
                angle = float(cmd.args["angle"])
        else:
            return _fail("swing: could not auto-estimate hinge geometry")
    else:
        hinge = tuple(float(v) for v in cmd.args["hinge"])
        axis = tuple(float(v) for v in cmd.args.get("axis", (0.0, 0.0, 1.0)))
        angle = float(cmd.args["angle"])

    an = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
    if an < 1e-6:
        return _fail("swing: zero hinge axis")
    ax, ay, az = axis[0] / an, axis[1] / an, axis[2] / an
    rx, ry, rz = tx - hinge[0], ty - hinge[1], tz - hinge[2]
    rdot = rx * ax + ry * ay + rz * az
    px, py, pz = rx - rdot * ax, ry - rdot * ay, rz - rdot * az
    rad = math.sqrt(px * px + py * py + pz * pz)
    if rad < 0.025:
        return _fail(f"swing: target ({tx:.3f},{ty:.3f},{tz:.3f}) is too close to hinge ({hinge[0]:.3f},{hinge[1]:.3f},{hinge[2]:.3f}); target the handle/outer edge")

    sgn = 1.0 if angle >= 0.0 else -1.0
    tan_x = sgn * (ay * pz - az * py) / rad
    tan_y = sgn * (az * px - ax * pz) / rad
    tan_z = sgn * (ax * py - ay * px) / rad

    if mode == "push":
        # For tall vertical-axis doors, clamp push height to comfortable shoulder-relative envelope
        _max_push_z = _shoulder_z(session) + 0.44
        if abs(az) > 0.7 and prof.has_mobile_base and tz > _max_push_z:
            tz = _shoulder_z(session) + 0.40
            hinge = (hinge[0], hinge[1], tz)
        p_pitch = float(cmd.args.get("pitch", 25.0 if abs(tan_z) < 0.5 else 60.0))
        app_xyz = (tx - tan_x * 0.06, ty - tan_y * 0.06, tz - tan_z * 0.06)
        y_face = round(math.degrees(math.atan2(tan_y, tan_x)), 1) if math.hypot(tan_x, tan_y) > 0.1 else 0.0
        # If approaching the outer face of an already-open edge-on vertical door from the inner side,
        # route AROUND the front free tip of the door instead of driving straight through the door panel!
        if abs(az) > 0.7 and prof.has_mobile_base:
            _st_cl = session.backend.state_snapshot()
            _cur_h = _arm_state(session, arm).get("at")
            _hdg_cl = _st_cl.get("heading")
            if _cur_h is not None and _hdg_cl is not None:
                _hr_cl = math.radians(float(_hdg_cl))
                _hx_d, _hy_d = math.cos(_hr_cl), math.sin(_hr_cl)
                _dot_b_cl = frame.n_out[0] * (-_hx_d) + frame.n_out[1] * (-_hy_d)
                if _dot_b_cl < 0.45:
                    _s_cur = (float(_cur_h[0]) - frame.center[0]) * frame.n_out[0] + (float(_cur_h[1]) - frame.center[1]) * frame.n_out[1]
                    _s_app = (app_xyz[0] - frame.center[0]) * frame.n_out[0] + (app_xyz[1] - frame.center[1]) * frame.n_out[1]
                    if _s_cur * _s_app < 0.0:
                        _free_sgn = -1.0 if (frame.t_left[0] * _hx_d + frame.t_left[1] * _hy_d) >= 0.0 else 1.0
                        _tip_x = frame.center[0] + _free_sgn * (0.5 * frame.width_m + 0.10) * frame.t_left[0]
                        _tip_y = frame.center[1] + _free_sgn * (0.5 * frame.width_m + 0.10) * frame.t_left[1]
                        _out_sgn = -1.0 if _s_app < 0.0 else 1.0
                        _wp_tip = (_tip_x + _out_sgn * 0.12 * frame.n_out[0], _tip_y + _out_sgn * 0.12 * frame.n_out[1], tz)
                        _cl1 = await session.dispatch_command(
                            _fmt_goto(arm, _wp_tip, {"pitch": p_pitch, "yaw": y_face, "grip": "close"}, profile=prof)
                        )
                        if _terminated(_cl1):
                            return _cl1
        hv = await session.dispatch_command(
            _fmt_goto(arm, app_xyz, {"pitch": p_pitch, "yaw": y_face, "grip": "close"}, profile=prof)
        )
        if _terminated(hv):
            return hv
        if not _reached_close(session, arm, hv, app_xyz, tol_m=0.055, allow_blocked_tol_m=0.16):
            recovered_p = False
            if _is_reach_refusal(hv):
                if "from home" in str(hv.get("summary") or "").lower():
                    hm_p = await session.dispatch_command(_fmt_home(arm, profile=prof))
                    if _terminated(hm_p):
                        return hm_p
                elif prof.has_mobile_base:
                    st_p2 = await _ensure_reachable_stance(session, (tx, ty, tz), force=True)
                    if st_p2 is not None:
                        return st_p2
                for alt_pp in (p_pitch, 45.0, 0.0, 65.0):
                    hv_p2 = await session.dispatch_command(
                        _fmt_goto(arm, app_xyz, {"pitch": alt_pp, "yaw": y_face, "grip": "close"}, profile=prof)
                    )
                    if _terminated(hv_p2):
                        return hv_p2
                    if _reached_close(session, arm, hv_p2, app_xyz, tol_m=0.065):
                        p_pitch = alt_pp
                        recovered_p = True
                        break
                    hv = hv_p2
            if not recovered_p:
                return _fail(f"swing(push) approach failed: {hv.get('summary')}", res=hv)
        if prof.supports_push_arc:
            pa_args: dict[str, Any] = {
                "arm": arm,
                "center": hinge,
                "axis": (ax, ay, az),
                "angle": angle,
                "push": (tan_x, tan_y, tan_z),
                "press": float(cmd.args.get("press", 0.035)),
                "tilt": float(cmd.args.get("tilt", 20.0)),
            }
            pa = await session.dispatch_command(
                RobotCommand("push_arc", pa_args, f"push_arc {hinge[0]:.3f} {hinge[1]:.3f} {hinge[2]:.3f} angle={angle:.1f}")
            )
            if _terminated(pa):
                return pa
            pa_low = str(pa.get("summary") or "").lower()
            _m_pa0 = re.search(r"went\s+([-+]?\d+(?:\.\d+)?)\s+of\s+([-+]?\d+(?:\.\d+)?)\s+deg", str(pa.get("summary") or ""))
            _pa_good_enough = bool(_m_pa0 and abs(float(_m_pa0.group(1))) >= 0.55 * max(1.0, abs(float(_m_pa0.group(2)))))
            if (not _pa_good_enough) and pa.get("status") != "ok" and ("touched nothing" in pa_low or "no touch" in pa_low or "went 0 of" in pa_low):
                nt = await session.dispatch_command(
                    _fmt_goto(arm, (tx, ty, tz), {"pitch": p_pitch, "yaw": y_face, "grip": "close", "gentle": True}, profile=prof)
                )
                if _terminated(nt):
                    return nt
                pa2 = await session.dispatch_command(
                    RobotCommand("push_arc", {**pa_args, "press": 0.05}, f"push_arc {hinge[0]:.3f} {hinge[1]:.3f} {hinge[2]:.3f} angle={angle:.1f}")
                )
                if _terminated(pa2):
                    return pa2
                pa = pa2
            _pa_total_went = float(_m_pa0.group(1)) if _m_pa0 else 0.0
            if (not _pa_good_enough) and pa.get("status") != "ok" and "strain" in pa_low:
                if abs(_pa_total_went) >= 15.0 and prof.has_mobile_base:
                    # Door IS swinging in the right direction, arm just hit reach edge — step base slightly closer & finish remaining arc!
                    _rem_pa = angle - _pa_total_went
                    if abs(_rem_pa) >= 18.0:
                        _dr_pa = await session.dispatch_command(RobotCommand("drive", {"forward": 0.07}, "drive forward=0.070"))
                        if _terminated(_dr_pa):
                            return _dr_pa
                        _pa_fin = await session.dispatch_command(
                            RobotCommand(
                                "push_arc",
                                {**pa_args, "angle": round(_rem_pa, 1)},
                                f"push_arc {hinge[0]:.3f} {hinge[1]:.3f} {hinge[2]:.3f} angle={_rem_pa:.1f}",
                            )
                        )
                        if _terminated(_pa_fin):
                            return _pa_fin
                        _m_pf2 = re.search(r"went\s+([-+]?\d+(?:\.\d+)?)\s+of\s+([-+]?\d+(?:\.\d+)?)\s+deg", str(_pa_fin.get("summary") or ""))
                        if _m_pf2:
                            _pa_total_went += float(_m_pf2.group(1))
                        if _pa_fin.get("status") == "ok" or abs(_pa_total_went) >= 0.65 * max(1.0, abs(angle)):
                            pa = _pa_fin
                elif auto_hinge and abs(_pa_total_went) < 10.0:
                    # Pushing against the mechanical hinge stop (<10 deg movement) — mirror hinge to the opposite edge and flip sweep angle!
                    h_alt = (
                        round(2.0 * frame.center[0] - hinge[0], 4),
                        round(2.0 * frame.center[1] - hinge[1], 4),
                        hinge[2],
                    )
                    a_alt = -angle
                    pa_alt = await session.dispatch_command(
                        RobotCommand(
                            "push_arc",
                            {**pa_args, "center": h_alt, "angle": a_alt, "push": (-tan_x, -tan_y, -tan_z)},
                            f"push_arc {h_alt[0]:.3f} {h_alt[1]:.3f} {h_alt[2]:.3f} angle={a_alt:.1f}",
                        )
                    )
                    if _terminated(pa_alt):
                        return pa_alt
                    if pa_alt.get("status") == "ok":
                        pa = pa_alt
                        angle = a_alt
                        hinge = h_alt
            await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
            pa_ok = pa.get("status") == "ok" or abs(_pa_total_went) >= 0.65 * max(1.0, abs(angle))
            if not pa_ok:
                m_turn = re.search(r"went\s+([-+]?\d+(?:\.\d+)?)\s+of\s+([-+]?\d+(?:\.\d+)?)\s+deg", str(pa.get("summary") or ""))
                if m_turn:
                    went_d, req_d = abs(float(m_turn.group(1))), max(1.0, abs(float(m_turn.group(2))))
                    if went_d >= 0.65 * req_d:
                        pa_ok = True
            if pa_ok and prof.has_mobile_base:
                _hm_pa = await session.dispatch_command(_fmt_home(arm, profile=prof))
                if _terminated(_hm_pa):
                    return _hm_pa
            return {
                "status": "ok" if pa_ok else "failed",
                "summary": f"Swing(push_arc {angle:+.0f}°{hinge_info}): {pa.get('summary')}",
                "abort_turn": not pa_ok,
            }
    else:
        if _arm_state(session, arm).get("holding") is not True:
            # For vertical-axis hinged doors on mobile-base robots, position the base BEFORE grasping so it centers
            # laterally toward the hinge (0.35*handle + 0.65*hinge) and stands ~0.48m back from the door plane —
            # this keeps BOTH the start (0°) and end (90°) of the arc inside a single unbroken arm sweep!
            if prof.has_mobile_base and abs(az) > 0.7 and rad >= 0.14:
                _nx_s, _ny_s, _ = frame.n_out
                _aim_x = 0.25 * tx + 0.75 * hinge[0]
                _aim_y = 0.25 * ty + 0.75 * hinge[1]
                _st_s = session.backend.state_snapshot()
                _bxy_s = _st_s.get("base")
                _bhd_s = math.radians(float(_st_s.get("heading") or 0.0))
                if _bxy_s is not None and len(_bxy_s) >= 2:
                    _des_bx = _aim_x + _nx_s * 0.48
                    _des_by = _aim_y + _ny_s * 0.48
                    _ddx, _ddy = _des_bx - float(_bxy_s[0]), _des_by - float(_bxy_s[1])
                    _dfwd = _ddx * math.cos(_bhd_s) + _ddy * math.sin(_bhd_s)
                    _dlat = -_ddx * math.sin(_bhd_s) + _ddy * math.cos(_bhd_s)
                    if math.hypot(_dfwd, _dlat) >= 0.10:
                        _fwd_c = round(max(-0.28, min(0.28, _dfwd)), 3) if abs(_dfwd) >= 0.05 else 0.0
                        _lat_c = round(max(-0.42, min(0.42, _dlat)), 3) if abs(_dlat) >= 0.05 else 0.0
                        # Back out into clear aisle FIRST before lateral strafing (prevents diagonal scraping against counter corners!)
                        if _fwd_c < -0.04 and abs(_lat_c) >= 0.06:
                            _dr_b = await session.dispatch_command(RobotCommand("drive", {"forward": _fwd_c}, f"drive forward={_fwd_c:.3f}"))
                            if _terminated(_dr_b):
                                return _dr_b
                            _dr_l = await session.dispatch_command(RobotCommand("drive", {"left": _lat_c}, f"drive left={_lat_c:.3f}"))
                            if _terminated(_dr_l):
                                return _dr_l
                            if _is_blocked_res(_dr_l):
                                # Counter/appliance corner blocked lateral strafe — step 16cm deeper into aisle ONLY if clear behind!
                                _dr_b2 = await session.dispatch_command(RobotCommand("drive", {"forward": -0.16}, "drive forward=-0.160"))
                                if _terminated(_dr_b2):
                                    return _dr_b2
                                if not _is_blocked_res(_dr_b2):
                                    _bxy_u = session.backend.state_snapshot().get("base")
                                    if _bxy_u is not None and len(_bxy_u) >= 2:
                                        _udx, _udy = _des_bx - float(_bxy_u[0]), _des_by - float(_bxy_u[1])
                                        _ulat = round(max(-0.42, min(0.42, -_udx * math.sin(_bhd_s) + _udy * math.cos(_bhd_s))), 3)
                                        if abs(_ulat) >= 0.05:
                                            _dr_l2 = await session.dispatch_command(RobotCommand("drive", {"left": _ulat}, f"drive left={_ulat:.3f}"))
                                            if _terminated(_dr_l2):
                                                return _dr_l2
                                    _dr_f2 = await session.dispatch_command(RobotCommand("drive", {"forward": 0.12}, "drive forward=0.120"))
                                    if _terminated(_dr_f2):
                                        return _dr_f2
                                elif abs(_lat_c) >= 0.15:
                                    # Tight L-shaped corner blocks both lateral strafe and backing up — yaw base in place toward hinge!
                                    _turn_deg = round(max(-30.0, min(30.0, math.degrees(math.atan2(_dlat, max(0.35, abs(_des_bx - float(_bxy_s[0])) + 0.45))))), 1)
                                    if abs(_turn_deg) >= 8.0:
                                        _dr_tr = await session.dispatch_command(RobotCommand("drive", {"turn": _turn_deg}, f"drive turn={_turn_deg:.1f}"))
                                        if _terminated(_dr_tr):
                                            return _dr_tr
                        elif _fwd_c != 0.0 or _lat_c != 0.0:
                            _da: dict[str, Any] = {}
                            if _fwd_c != 0.0:
                                _da["forward"] = _fwd_c
                            if _lat_c != 0.0:
                                _da["left"] = _lat_c
                            _ds = " ".join(f"{k}={v:.3f}" for k, v in _da.items())
                            _dr_pre = await session.dispatch_command(RobotCommand("drive", _da, f"drive {_ds}"))
                            if _terminated(_dr_pre):
                                return _dr_pre
            nx, ny, nz = frame.n_out
            p_pitch = float(cmd.args.get("pitch", 20.0 if abs(az) > 0.5 else 55.0))
            y_face = round(math.degrees(math.atan2(-ny, -nx)), 1) if math.hypot(nx, ny) > 0.1 else 0.0
            app_xyz = (tx + nx * 0.085, ty + ny * 0.085, tz + nz * 0.085)
            app_kw: dict[str, Any] = {"pitch": p_pitch, "yaw": y_face, "grip": "open"}
            if abs(h_roll) >= 1.0:
                app_kw["roll"] = h_roll
            hv = await session.dispatch_command(_fmt_goto(arm, app_xyz, app_kw, profile=prof))
            if _terminated(hv):
                return hv
            grasped, thin_hook, last_err, term = await _grasp_handle_with_bracket(
                session,
                arm,
                (tx, ty, tz),
                (nx, ny, nz),
                frame.t_left,
                pitch=p_pitch,
                yaw=y_face,
                roll=h_roll,
                orientation=h_orient,
            )
            if term is not None:
                return term
            if not grasped and not thin_hook:
                return _fail(f"swing(pull): missed handle at ({tx:.3f},{ty:.3f},{tz:.3f}){hinge_info} ({last_err})")
        if prof.supports_arc:
            arc_args: dict[str, Any] = {
                "arm": arm,
                "center": hinge,
                "axis": (ax, ay, az),
                "angle": angle,
                "speed": float(cmd.args.get("speed", 0.12)),
            }
            ar = await session.dispatch_command(
                RobotCommand("arc", arc_args, f"arc {hinge[0]:.3f} {hinge[1]:.3f} {hinge[2]:.3f} angle={angle:.1f}")
            )
            if _terminated(ar):
                return ar
            achieved_deg = angle if ar.get("status") == "ok" else 0.0
            if ar.get("status") != "ok" and _is_reach_refusal(ar) and abs(angle) > 35.0:
                rem_a = angle
                for _chunk_i in range(3):
                    if abs(rem_a) < 12.0:
                        break
                    chunk_ok = False
                    for frac_c in (0.55 if _chunk_i == 0 else 1.0, 0.50, 0.30):
                        try_a = round(rem_a * frac_c, 1) if abs(rem_a * frac_c) >= 12.0 else round(rem_a, 1)
                        ar_c = await session.dispatch_command(
                            RobotCommand("arc", {**arc_args, "angle": try_a}, f"arc {hinge[0]:.3f} {hinge[1]:.3f} {hinge[2]:.3f} angle={try_a:.1f}")
                        )
                        if _terminated(ar_c):
                            return ar_c
                        if ar_c.get("status") == "ok":
                            achieved_deg += try_a
                            rem_a -= try_a
                            ar = ar_c
                            chunk_ok = True
                            break
                        if not _is_reach_refusal(ar_c):
                            ar = ar_c
                            break
                    if abs(rem_a) < 12.0 or not chunk_ok:
                        break
            if abs(achieved_deg) >= 15.0:
                rem_after = angle - achieved_deg
                hit_mech_stop = False
                if bool(cmd.args.get("release", True)):
                    await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
                    nx, ny, _ = frame.n_out
                    if abs(az) > 0.7:
                        _ra = math.radians(achieved_deg * (1.0 if az >= 0 else -1.0))
                        rnx = nx * math.cos(_ra) - ny * math.sin(_ra)
                        rny = nx * math.sin(_ra) + ny * math.cos(_ra)
                    else:
                        rnx, rny = nx, ny
                    # If door is already >=35 deg open with >=18 deg left and push_arc is available, finish the swing cleanly by pushing the inside of the open door!
                    if prof.supports_push_arc and abs(az) > 0.7 and abs(achieved_deg) >= 35.0 and abs(rem_after) >= 18.0:
                        _cur_f = _arm_state(session, arm).get("at")
                        if _cur_f is not None:
                            _rfx, _rfy = float(_cur_f[0]) - hinge[0], float(_cur_f[1]) - hinge[1]
                            _rfn = math.hypot(_rfx, _rfy)
                            if _rfn >= 0.10:
                                _sgn_r = 1.0 if rem_after >= 0.0 else -1.0
                                _ptx = _sgn_r * (-az * _rfy) / _rfn
                                _pty = _sgn_r * (az * _rfx) / _rfn
                                # Step hand 5.5cm clear on the inside of the open door (opposite push dir), keeping current wrist yaw (NO 180-deg spin into the door!), close fist, and push_arc the remaining angle!
                                _in_pt = (float(_cur_f[0]) - 0.055 * _ptx, float(_cur_f[1]) - 0.055 * _pty, float(_cur_f[2]))
                                _cur_ang_f = _arm_state(session, arm).get("angles") or [20.0, 0.0, 0.0]
                                _y_pf = round(float(_cur_ang_f[1]) if len(_cur_ang_f) >= 2 else 0.0, 1)
                                _mv_in = await session.dispatch_command(_fmt_goto(arm, _in_pt, {"pitch": 20.0, "yaw": _y_pf, "grip": "close"}, profile=prof))
                                if _terminated(_mv_in):
                                    return _mv_in
                                _pa_f = await session.dispatch_command(
                                    RobotCommand(
                                        "push_arc",
                                        {
                                            "arm": arm,
                                            "center": hinge,
                                            "axis": (ax, ay, az),
                                            "angle": round(rem_after, 1),
                                            "push": (_ptx, _pty, 0.0),
                                            "press": 0.035,
                                            "tilt": 20.0,
                                        },
                                        f"push_arc {hinge[0]:.3f} {hinge[1]:.3f} {hinge[2]:.3f} angle={rem_after:.1f}",
                                    )
                                )
                                if _terminated(_pa_f):
                                    return _pa_f
                                _pf_sum = str(_pa_f.get("summary") or "")
                                if "stopped turning" in _pf_sum.lower() and _reached_close(session, arm, _mv_in, _in_pt, tol_m=0.045):
                                    hit_mech_stop = True
                                _m_pf = re.search(r"went\s+([-+]?\d+(?:\.\d+)?)\s+of", _pf_sum)
                                if _m_pf:
                                    achieved_deg += float(_m_pf.group(1))
                                elif _pa_f.get("status") == "ok":
                                    achieved_deg += rem_after
                                await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
                    _ret_sw = await session.dispatch_command(_fmt_goto_by(arm, rnx * 0.10, rny * 0.10, -0.04 if prof.has_mobile_base else 0.03, profile=prof, gentle=True))
                    if _terminated(_ret_sw):
                        return _ret_sw
                    if prof.has_mobile_base:
                        _hm_sw = await session.dispatch_command(_fmt_home(arm, profile=prof))
                        if _terminated(_hm_sw):
                            return _hm_sw
                full_ok = hit_mech_stop or (abs(achieved_deg) >= 0.75 * abs(angle))
                ang_str = (
                    f"{achieved_deg:+.0f}° (reached mechanical open stop — door fully open!)"
                    if hit_mech_stop
                    else (f"{achieved_deg:+.0f}°" if full_ok else f"{achieved_deg:+.0f}° of {angle:+.0f}° (partial)")
                )
                return {
                    "status": "ok",
                    "summary": f"Swing(arc {ang_str}{hinge_info}): {ar.get('summary')}",
                    "abort_turn": False,
                }
            if not _is_reach_refusal(ar):
                if bool(cmd.args.get("release", True)):
                    await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
                return {
                    "status": "failed",
                    "summary": f"Swing(arc {angle:+.0f}°{hinge_info}): {ar.get('summary')}",
                    "abort_turn": True,
                }

    n_pts = max(3, min(6, int(abs(angle) / 20.0) + 1))
    speed = float(cmd.args.get("speed", 0.10))
    st_sw0 = _arm_state(session, arm)
    ang_sw0 = st_sw0.get("angles") or [20.0, 0.0, 0.0]
    sw_p0 = float(ang_sw0[0])
    sw_y0 = float(ang_sw0[1]) if len(ang_sw0) >= 2 else 0.0
    sw_r0 = float(ang_sw0[2]) if len(ang_sw0) >= 3 else 0.0
    wp_ok_n = 0
    for k in range(1, n_pts + 1):
        frac = k / n_pts
        th = math.radians(angle * frac)
        ct, st_th = math.cos(th), math.sin(th)
        kxr = (ay * rz - az * ry, az * rx - ax * rz, ax * ry - ay * rx)
        wx = hinge[0] + rx * ct + kxr[0] * st_th + ax * rdot * (1.0 - ct)
        wy = hinge[1] + ry * ct + kxr[1] * st_th + ay * rdot * (1.0 - ct)
        wz = hinge[2] + rz * ct + kxr[2] * st_th + az * rdot * (1.0 - ct)
        wp_kw: dict[str, Any] = {"pitch": sw_p0, "speed": speed, "gentle": True}
        if abs(az) > 0.7:
            wp_kw["yaw"] = ((sw_y0 + angle * frac + 180.0) % 360.0) - 180.0
        if abs(sw_r0) >= 1.0:
            wp_kw["roll"] = sw_r0
        wp = await session.dispatch_command(_fmt_goto(arm, (wx, wy, wz), wp_kw, profile=prof))
        if _terminated(wp):
            return wp
        if wp.get("status") == "ok":
            wp_ok_n += 1
        elif _is_reach_refusal(wp) and prof.has_mobile_base:
            bk_w = await session.dispatch_command(RobotCommand("drive", {"forward": -0.15}, "drive forward=-0.150"))
            if _terminated(bk_w):
                return bk_w
            wp2 = await session.dispatch_command(_fmt_goto(arm, (wx, wy, wz), wp_kw, profile=prof))
            if _terminated(wp2):
                return wp2
            if wp2.get("status") == "ok":
                wp_ok_n += 1
    if bool(cmd.args.get("release", True)):
        await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
        nx_e, ny_e, _ = frame.n_out
        await session.dispatch_command(_fmt_goto_by(arm, nx_e * 0.06, ny_e * 0.06, 0.03, profile=prof, gentle=True))
        if prof.has_mobile_base:
            _hm_wp = await session.dispatch_command(_fmt_home(arm, profile=prof))
            if _terminated(_hm_wp):
                return _hm_wp
    if wp_ok_n == 0:
        return {"status": "failed", "summary": f"Swing({mode} {angle:+.0f}°{hinge_info} via {n_pts} waypoints) failed: all waypoints blocked/unreachable", "abort_turn": True}
    return {"status": "ok", "summary": f"Swing({mode} {angle:+.0f}°{hinge_info} via {wp_ok_n}/{n_pts} waypoints) done", "abort_turn": False}


async def _execute_tool_axis_twist(
    session: RUASession,
    arm: str,
    xyz: tuple[float, float, float],
    angle_deg: float,
    *,
    pitch: float,
    yaw: float,
    roll: float,
    speed: float = 0.12,
    allow_ratchet: bool = True,
) -> tuple[float, dict[str, Any] | None]:
    """Gimbal-lock-free rotation around the tool axis (yaw at pitch>=65, roll at pitch<65) with auto ratcheting."""
    prof = session.profile
    cx, cy, cz = xyz
    use_yaw = abs(pitch) >= 65.0
    sign = 1.0 if angle_deg >= 0.0 else -1.0
    rem = abs(angle_deg)
    max_stroke = 110.0 if use_yaw else 85.0
    achieved = 0.0

    while rem > 1.0:
        stroke = min(rem, max_stroke) if allow_ratchet else rem
        n_sub = 2 if stroke > 50.0 else 1
        base_ang = yaw if use_yaw else roll
        for s_idx in range(1, n_sub + 1):
            delta = sign * stroke * (s_idx / n_sub)
            kw: dict[str, Any] = {"pitch": pitch, "speed": speed, "gentle": True}
            if use_yaw:
                kw["yaw"] = round(((base_ang + delta + 180.0) % 360.0) - 180.0, 1)
                kw["roll"] = roll
            else:
                kw["yaw"] = yaw
                kw["roll"] = round(base_ang + delta, 1)
            tw = await session.dispatch_command(_fmt_goto(arm, (cx, cy, cz), kw, profile=prof))
            if _terminated(tw):
                return achieved, tw
        achieved += stroke
        rem -= stroke
        if rem > 5.0 and allow_ratchet:
            op = await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
            if _terminated(op):
                return achieved, op
            uw_kw: dict[str, Any] = {"pitch": pitch, "yaw": yaw, "roll": roll}
            if use_yaw:
                # Open fingers (~8.9cm) clear nuts/bolts — unwind yaw IN PLACE without vertical lift/drop (2.7x faster!)
                uw = await session.dispatch_command(_fmt_goto(arm, (cx, cy, cz), {**uw_kw, "speed": 0.22}, profile=prof))
                if _terminated(uw):
                    return achieved, uw
            else:
                lift_z = min(_ceiling_z(session) - 0.04, cz + 0.03)
                up = await session.dispatch_command(_fmt_goto(arm, (cx, cy, lift_z), {"pitch": pitch, "gentle": True}, profile=prof))
                if _terminated(up):
                    return achieved, up
                uw = await session.dispatch_command(_fmt_goto(arm, (cx, cy, lift_z), uw_kw, profile=prof))
                if _terminated(uw):
                    return achieved, uw
                dn = await session.dispatch_command(_fmt_goto(arm, (cx, cy, cz), {**uw_kw, "gentle": True}, profile=prof))
                if _terminated(dn):
                    return achieved, dn
            cl = await session.dispatch_command(_fmt_grip(arm, "close", profile=prof))
            if _terminated(cl):
                return achieved, cl
        else:
            break
    return sign * achieved, None


async def _skill_turn_knob(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    """Closed-loop gimbal-lock-free rotary knob/bolt/screw twist or lever/faucet arc sweep."""
    prof = session.profile
    arm = str(cmd.args["arm"])
    xyz, thing, err = _resolve_target(session, {**cmd.args, "top": True}, allow_stale=True)
    if err is not None or xyz is None:
        return _fail(f"turn_knob: {err}")
    tx, ty, tz = xyz
    angle = float(cmd.args.get("angle", 90.0))
    tdir = str(cmd.args.get("dir", "")).lower()
    if tdir in ("ccw", "left") and angle > 0:
        angle = -angle
    elif tdir in ("cw", "right") and angle < 0:
        angle = -angle
    radius = float(cmd.args.get("radius", 0.0))
    pitch = float(cmd.args.get("pitch", 90.0))
    yaw_arg = cmd.args.get("yaw", "auto")
    yaw_val = None if yaw_arg == "auto" else float(yaw_arg)

    if prof.has_mobile_base:
        st_e = await _ensure_reachable_stance(session, (tx, ty, tz), holding=False)
        if st_e is not None:
            return st_e

    st_b = session.backend.state_snapshot()
    frame = estimate_fixture_frame(
        (tx, ty, tz),
        thing.get("size") if (thing is not None and thing.get("size") is not None) else None,
        panel_grip_yaw_deg=(float(thing["grip_yaw"]) if (thing is not None and thing.get("grip_yaw") is not None) else None),
        base_xy=st_b.get("base"),
        base_heading_deg=st_b.get("heading"),
        pour_axis_convention=prof.pour_axis_convention,
    )
    nx, ny, _ = frame.n_out

    if pitch >= 50.0:
        app_xyz = (tx, ty, min(_ceiling_z(session) - 0.04, tz + 0.07))
    else:
        app_xyz = (tx + nx * 0.07, ty + ny * 0.07, tz)
    hv_kw: dict[str, Any] = {"pitch": pitch, "grip": "open"}
    if yaw_val is not None:
        hv_kw["yaw"] = yaw_val
    hv = await session.dispatch_command(_fmt_goto(arm, app_xyz, hv_kw, profile=prof))
    if _terminated(hv):
        return hv
    if not _reached_close(session, arm, hv, app_xyz, tol_m=0.048, allow_blocked_tol_m=0.035):
        alt_p = 45.0 if pitch >= 65.0 else 25.0
        app_alt = (tx + nx * 0.05, ty + ny * 0.05, min(_ceiling_z(session) - 0.04, tz + 0.06))
        hv2 = await session.dispatch_command(_fmt_goto(arm, app_alt, {**hv_kw, "pitch": alt_p}, profile=prof))
        if _terminated(hv2):
            return hv2
        if _reached_close(session, arm, hv2, app_alt, tol_m=0.055, allow_blocked_tol_m=0.040):
            pitch = alt_p
            app_xyz = app_alt
        else:
            return _fail(f"turn_knob approach failed: {hv2.get('summary')}", res=hv2)

    dn_kw: dict[str, Any] = {"pitch": pitch, "gentle": True}
    if yaw_val is not None:
        dn_kw["yaw"] = yaw_val
    dn = await session.dispatch_command(_fmt_goto(arm, (tx, ty, tz), dn_kw, profile=prof))
    if _terminated(dn):
        return dn

    # If top-down descent was blocked >3.5cm above knob (e.g. front-panel stove/oven dial under counter/grate overhang),
    # automatically switch to frontal horizontal approach (pitch=12°) + pure tool-axis roll twist!
    at_dn_k = _arm_state(session, arm).get("at")
    blocked_over_knob = (
        pitch >= 50.0
        and (
            (at_dn_k is not None and float(at_dn_k[2]) > tz + 0.035)
            or _is_reach_refusal(dn)
        )
    )
    if blocked_over_knob:
        y_front = round(math.degrees(math.atan2(-ny, -nx)), 1) if math.hypot(nx, ny) > 0.1 else 0.0
        cur_zk = float(at_dn_k[2]) if at_dn_k is not None else (tz + 0.09)
        clr_front_hi = (tx + nx * 0.11, ty + ny * 0.11, max(cur_zk, tz + 0.04))
        app_front = (tx + nx * 0.09, ty + ny * 0.09, tz)
        await session.dispatch_command(_fmt_goto(arm, clr_front_hi, {"pitch": 15.0, "yaw": y_front, "grip": "open"}, profile=prof))
        hf = await session.dispatch_command(_fmt_goto(arm, app_front, {"pitch": 12.0, "yaw": y_front, "grip": "open"}, profile=prof))
        if _terminated(hf):
            return hf
        if not _reached_close(session, arm, hf, app_front, tol_m=0.055) and prof.has_mobile_base and _is_reach_refusal(hf):
            # Base too close to counter for horizontal wrist — back up 18cm and retry at pitch=0° / 12°!
            bk_k = await session.dispatch_command(RobotCommand("drive", {"forward": -0.18}, "drive forward=-0.180"))
            if _terminated(bk_k):
                return bk_k
            for pf_try in (0.0, 12.0, 25.0):
                hf2 = await session.dispatch_command(_fmt_goto(arm, app_front, {"pitch": pf_try, "yaw": y_front, "grip": "open"}, profile=prof))
                if _terminated(hf2):
                    return hf2
                if _reached_close(session, arm, hf2, app_front, tol_m=0.055):
                    hf = hf2
                    pitch = pf_try
                    break
        if _reached_close(session, arm, hf, app_front, tol_m=0.055):
            if pitch >= 50.0:
                pitch = 12.0
            yaw_val = y_front
            app_xyz = app_front
            dn_f = await session.dispatch_command(_fmt_goto(arm, (tx, ty, tz), {"pitch": pitch, "yaw": y_front, "gentle": True}, profile=prof))
            if _terminated(dn_f):
                return dn_f
    at_pre_cl = _arm_state(session, arm).get("at")
    if at_pre_cl is not None and _dist3(at_pre_cl, (tx, ty, tz)) > 0.050 and prof.has_mobile_base:
        return _fail(
            f"turn_knob: blocked {_dist3(at_pre_cl, (tx, ty, tz))*100:.1f}cm away from knob ({tx:.3f},{ty:.3f},{tz:.3f}) "
            f"at ({float(at_pre_cl[0]):.3f},{float(at_pre_cl[1]):.3f},{float(at_pre_cl[2]):.3f}); try backing up or passing pitch=0"
        )

    cl = await session.dispatch_command(_fmt_grip(arm, "close", profile=prof))
    if _terminated(cl):
        return cl
    if prof.has_mobile_base:
        st_kcl = _arm_state(session, arm)
        wm_k = (cl.get("data") or {}).get("width_m")
        if st_kcl.get("holding") is False and (wm_k is None or float(wm_k) < 0.004):
            # One tactile depth nudge (-18mm deeper along approach axis) before declaring miss
            op_kn = await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
            if _terminated(op_kn):
                return op_kn
            if pitch < 45.0:
                nudge_xyz = (tx - nx * 0.018, ty - ny * 0.018, tz)
            else:
                nudge_xyz = (tx, ty, max(_floor_z(session) + 0.05, tz - 0.016))
            nd_kw: dict[str, Any] = {"pitch": pitch, "gentle": True}
            if yaw_val is not None:
                nd_kw["yaw"] = yaw_val
            nd_mv = await session.dispatch_command(_fmt_goto(arm, nudge_xyz, nd_kw, profile=prof))
            if _terminated(nd_mv):
                return nd_mv
            cl2 = await session.dispatch_command(_fmt_grip(arm, "close", profile=prof))
            if _terminated(cl2):
                return cl2
            st_kcl = _arm_state(session, arm)
            wm_k = (cl2.get("data") or {}).get("width_m")
            if st_kcl.get("holding") is False and (wm_k is None or float(wm_k) < 0.004):
                await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
                return _fail(f"turn_knob: missed knob at ({tx:.3f},{ty:.3f},{tz:.3f}) ({cl2.get('summary')})")

    st = _arm_state(session, arm)
    cur_at = st.get("at") or [tx, ty, tz]
    cur_ang = st.get("angles") or [pitch, yaw_val or 0.0, 0.0]
    cx, cy, cz = float(cur_at[0]), float(cur_at[1]), float(cur_at[2])
    cur_p = float(cur_ang[0])
    cur_y = float(cur_ang[1]) if len(cur_ang) >= 2 else 0.0
    cur_r = float(cur_ang[2]) if len(cur_ang) >= 3 else 0.0

    achieved = angle
    if radius > 0.005:
        pivot = (cx - nx * radius, cy - ny * radius, cz)
        if prof.supports_arc:
            ar = await session.dispatch_command(
                RobotCommand(
                    "arc",
                    {"arm": arm, "center": pivot, "axis": (0.0, 0.0, 1.0), "angle": angle, "speed": 0.14},
                    f"arc {pivot[0]:.3f} {pivot[1]:.3f} {pivot[2]:.3f} angle={angle:.1f}",
                )
            )
            if _terminated(ar):
                return ar
        else:
            rx0, ry0 = cx - pivot[0], cy - pivot[1]
            for k in (1, 2, 3):
                th = math.radians(angle * k / 3.0)
                wx = pivot[0] + rx0 * math.cos(th) - ry0 * math.sin(th)
                wy = pivot[1] + rx0 * math.sin(th) + ry0 * math.cos(th)
                mv = await session.dispatch_command(_fmt_goto(arm, (wx, wy, cz), {"pitch": cur_p, "speed": 0.14}, profile=prof))
                if _terminated(mv):
                    return mv
    else:
        achieved, term = await _execute_tool_axis_twist(
            session,
            arm,
            (cx, cy, cz),
            angle,
            pitch=cur_p,
            yaw=cur_y,
            roll=cur_r,
            speed=0.14,
            allow_ratchet=True,
        )
        if term is not None:
            return term

    if bool(cmd.args.get("release", True)):
        op = await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
        if _terminated(op):
            return op
        await session.dispatch_command(_fmt_goto(arm, app_xyz, {"pitch": cur_p}, profile=prof))
    axis_note = "yaw-ratchet" if (radius <= 0.005 and abs(cur_p) >= 65.0) else ("lever-arc" if radius > 0.005 else "roll")
    return {
        "status": "ok",
        "summary": f"Turned knob at ({tx:.3f},{ty:.3f},{tz:.3f}) by {achieved:+.0f}° ({axis_note}, radius={radius*100:.1f}cm)",
        "abort_turn": False,
    }
