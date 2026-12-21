"""Pick, place, rim-grasp, and dual-arm handoff closed-loop skills."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from ..commands import RobotCommand
from ..perception import is_container_label, is_flat_surface_label, needs_refine
from .common import (
    _arm_state,
    _ceiling_z,
    _clear_idle_other_arm,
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
    _seg_dist_2d,
    _table_z,
    _terminated,
)

if TYPE_CHECKING:
    from ..session import RUASession


async def _skill_rim_grasp_local(
    session: RUASession,
    arm: str,
    *,
    tx: float,
    ty: float,
    top_z: float,
    on_z: float,
    sz: list[float] | tuple[float, ...],
    lift: float,
    lbl: str,
) -> dict[str, Any]:
    """Closed-loop geometric rim-grasp for wide containers on benches without a native `rim_pick` primitive.

    Straddles the container wall radially (1 finger inside, 1 outside), verifies non-empty grasp,
    lifts, and stores exact grasp_offset_xy so subsequent `place` centers the object accurately.
    """
    prof = session.profile
    sx = float(sz[0]) if len(sz) >= 1 else 0.12
    sy = float(sz[1]) if len(sz) >= 2 else 0.12
    rx = max(0.028, min(0.11, 0.5 * sx - 0.008))
    ry = max(0.028, min(0.11, 0.5 * sy - 0.008))

    # Candidate rim wall points + radial finger-closure yaw:
    # - In arm_x_forward (LIBERO/RoboCasa): yaw=90 closes fingers along x (straddles +/-x rim wall),
    #   yaw=0 closes fingers along y (straddles +/-y rim wall).
    # - In robodojo (+y away): yaw=0 closes fingers along x (straddles +/-x wall), yaw=90 along y.
    if prof.pour_axis_convention == "arm_x_forward":
        cands = [
            (tx - rx, ty, 90.0, "front(-x)"),
            (tx, ty + (ry if ty <= 0.0 else -ry), 0.0, "side(y)"),
        ]
    else:
        cands = [
            (tx, ty - ry, 90.0, "front(-y)"),
            (tx + (rx if tx <= 0.0 else -rx), ty, 0.0, "side(x)"),
        ]

    grasp_floor = max(on_z + 0.006, _floor_z(session) + 0.005)
    grasp_z = max(grasp_floor, top_z - 0.018)
    hover_cap = float(prof.hover_cap_z) if prof.hover_cap_z is not None else min(_ceiling_z(session) - 0.05, top_z + 0.22)
    hover_margin = float(prof.hover_margin_m)
    hover_z = min(hover_cap, max(top_z + hover_margin, grasp_z + 0.055))
    last_err = ""

    for idx, (gx, gy, gyaw, side_name) in enumerate(cands):
        hv = await session.dispatch_command(
            _fmt_goto(arm, (gx, gy, hover_z), {"pitch": 90.0, "yaw": gyaw, "grip": "open"}, profile=prof)
        )
        if _terminated(hv):
            return hv
        if not _reached_close(session, arm, hv, (gx, gy, hover_z), tol_m=0.022):
            last_err = str(hv.get("summary") or f"rim hover {side_name} failed")
            continue

        dn = await session.dispatch_command(
            _fmt_goto(arm, (gx, gy, grasp_z), {"pitch": 90.0, "yaw": gyaw, "gentle": True}, profile=prof)
        )
        if _terminated(dn):
            return dn
        if not _reached_close(session, arm, dn, (gx, gy, grasp_z), tol_m=0.028, allow_blocked_tol_m=0.024):
            _at_r = _arm_state(session, arm).get("at") or [gx, gy, grasp_z]
            _summ_r = str(dn.get("summary") or "").lower()
            _can_try_close = (
                "short of target" in _summ_r
                and "not executed" not in _summ_r
                and dn.get("status") != "deny"
                and math.hypot(float(_at_r[0]) - gx, float(_at_r[1]) - gy) <= 0.032
                and abs(float(_at_r[2]) - grasp_z) <= 0.035
            )
            if not _can_try_close:
                last_err = str(dn.get("summary") or f"rim descent {side_name} failed")
                await session.dispatch_command(_fmt_goto(arm, (gx, gy, hover_z), {"pitch": 90.0, "yaw": gyaw, "grip": "open"}, profile=prof))
                continue

        cl = await session.dispatch_command(_fmt_grip(arm, "close", profile=prof))
        if _terminated(cl):
            return cl
        st = _arm_state(session, arm)
        holding = st.get("holding")
        wm = (cl.get("data") or {}).get("width_m")
        if holding is True or (wm is not None and float(wm) >= 0.003):
            at_now = st.get("at") or [gx, gy, grasp_z]
            act_x, act_y, act_z = float(at_now[0]), float(at_now[1]), float(at_now[2])
            hang_m = max(0.015, min(0.16, act_z - on_z))
            above_m = max(0.020, min(0.14, top_z - act_z))
            session._held_hang_m[arm] = hang_m
            session._held_above_m[arm] = above_m
            angs = st.get("angles") or [90.0, gyaw, 0.0]
            session._held_pitch_deg[arm] = float(angs[0])
            session._held_grasp_offset_xy[arm] = (act_x - tx, act_y - ty)
            session._held_grasp_yaw[arm] = float(angs[1]) if len(angs) >= 2 else gyaw

            lv = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, lift, profile=prof, gentle=prof.has_dual_arm))
            if _terminated(lv):
                return lv
            st_after = _arm_state(session, arm)
            if st_after.get("holding") is False:
                session.clear_held(arm)
                last_err = f"rim grasp {side_name} slipped during lift"
                continue
            az = float((st_after.get("at") or [act_x, act_y, act_z])[2])
            ox, oy = session._held_grasp_offset_xy[arm]
            return {
                "status": "ok",
                "summary": (
                    f"Rim-picked {lbl} ({side_name}) with {arm} z={az:.3f} "
                    f"offset=({ox:+.3f},{oy:+.3f})m (place will auto-compensate)"
                ),
                "abort_turn": False,
            }
        last_err = str(cl.get("summary") or f"rim grip {side_name} closed empty")
        if idx == 0:
            await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
            await session.dispatch_command(_fmt_goto(arm, (gx, gy, hover_z), {"pitch": 90.0, "yaw": gyaw, "grip": "open"}, profile=prof))

    return _fail(f"pick {lbl} auto rim-grasp failed after {len(cands)} walls: {last_err}")


async def _skill_pick(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    prof = session.profile
    arm = str(cmd.args["arm"])
    tz = _table_z(session)
    lift = float(cmd.args.get("lift", getattr(prof, "pick_lift_m", 0.12)))
    do_refine = cmd.args.get("refine", True)

    ref = str(cmd.args.get("ref") or "").strip()
    query = str(cmd.args.get("query") or "").strip()
    if not ref and query:
        s_res = await session.dispatch_command(RobotCommand("scan", {"queries": [query], "subparts": True}, f'scan "{query}"'))
        if _terminated(s_res):
            return s_res
        ids = (s_res.get("data") or {}).get("measured_ids") or []
        if not ids:
            return _fail(f"pick: could not find {query!r}")
        ref = f"T{ids[0]}"

    thing, meta = session.backend.get_thing_meta(ref) if ref else (None, {})
    if ref and thing is None:
        return _fail(f"pick: unknown @{ref}; run `scan` first")
    if thing is not None and "stale" in (thing.get("flags") or ()):
        return _fail(f"pick: @{ref} is stale; run `scan` first")

    # Pre-position mobile base if target is far or off-heading
    if thing is not None and thing.get("center") is not None:
        _c0 = thing["center"]
        _st_err = await _ensure_reachable_stance(session, (float(_c0[0]), float(_c0[1]), float(_c0[2])), holding=False)
        if _st_err is not None:
            return _st_err
    elif "xyz" in cmd.args:
        _st_err = await _ensure_reachable_stance(session, tuple(float(v) for v in cmd.args["xyz"]), holding=False)
        if _st_err is not None:
            return _st_err

    # Handle overly wide objects automatically via subpart, native rim_pick, or closed-loop geometric rim-grasp
    max_span = float(prof.skill_max_width_m)
    if thing is not None:
        sz = thing.get("size")
        t_lbl = str(thing.get("label") or "")
        is_wide = bool(sz and len(sz) >= 2 and min(float(sz[0]), float(sz[1])) > max_span)
        if is_wide:
            tid = int(thing["id"])
            if not is_container_label(t_lbl):
                parts = [
                    t for t in (session.backend.state_snapshot().get("things") or ())
                    if t.get("parent_id") == tid and "stale" not in (t.get("flags") or ())
                ]
                if parts:
                    p_hint = ", ".join(f"@T{p['id']}({p.get('label','part')})" for p in parts[:3])
                    return _fail(f"pick: @T{tid} is wider than {max_span*100:.1f}cm gripper; pick a narrower subpart instead: {p_hint}")
            if prof.supports_rim_pick:
                rp_cmd = RobotCommand("rim_pick", {"arm": arm, "ref": f"T{tid}", "lift": lift}, f"rim_pick @T{tid} lift={lift:.2f}")
                rp_res = await session.dispatch_command(rp_cmd)
                if _terminated(rp_res):
                    return rp_res
                if rp_res.get("status") == "ok":
                    return {"status": "ok", "summary": f"Auto rim_pick @T{tid}: {rp_res.get('summary')}", "abort_turn": False}
                # If rim_pick asked to turn/drive base closer, reposition and retry once
                if prof.has_mobile_base and thing.get("center") is not None:
                    c_rp = thing["center"]
                    st_e2 = await _ensure_reachable_stance(session, (float(c_rp[0]), float(c_rp[1]), float(c_rp[2])), force=True)
                    if st_e2 is not None:
                        return st_e2
                    rp_res2 = await session.dispatch_command(rp_cmd)
                    if _terminated(rp_res2):
                        return rp_res2
                    if rp_res2.get("status") == "ok":
                        return {"status": "ok", "summary": f"Auto rim_pick @T{tid} (after stance): {rp_res2.get('summary')}", "abort_turn": False}
                    # On flat lids / non-hollow wide objects where rim_pick fails, fall through to center/knob top-down grasp!
                    if not is_container_label(t_lbl):
                        pass
                    elif "not a dish" not in str(rp_res2.get("summary") or "").lower():
                        return _fail(f"pick: auto rim_pick @T{tid} failed: {rp_res2.get('summary')}", res=rp_res2)
                elif is_container_label(t_lbl) and "not a dish" not in str(rp_res.get("summary") or "").lower():
                    return _fail(f"pick: auto rim_pick @T{tid} failed: {rp_res.get('summary')}", res=rp_res)
            if is_container_label(t_lbl) and prof.supports_local_rim_grasp and thing.get("center") is not None:
                c_w = thing["center"]
                top_w = float(thing["top"]) if thing.get("top") is not None else float(c_w[2])
                on_w = float(thing["on_z"]) if thing.get("on_z") is not None else (
                    float(prof.table_z) if prof.table_z is not None else max(_floor_z(session), top_w - float(sz[2]))
                )
                return await _skill_rim_grasp_local(
                    session,
                    arm,
                    tx=float(c_w[0]),
                    ty=float(c_w[1]),
                    top_z=top_w,
                    on_z=on_w,
                    sz=sz,
                    lift=lift,
                    lbl=f"@T{tid}({t_lbl})",
                )

    # Optional automatic single-view wrist refine before grasping
    if thing is not None and do_refine and needs_refine(
        {"hover": meta.get("hover") or thing.get("hover"), "flags": meta.get("flags") or thing.get("flags")},
        thing.get("views"),
        thing.get("err_mm"),
    ):
        tid = int(thing["id"])
        r_res = await session.dispatch_command(RobotCommand("refine", {"target": f"T{tid}"}, f"refine @T{tid}"))
        if _terminated(r_res):
            return r_res
        thing, meta = session.backend.get_thing_meta(f"T{tid}")

    if thing is not None:
        c = thing.get("center")
        if c is None:
            return _fail(f"pick: @{ref} has no 3D center")
        tx, ty = float(c[0]), float(c[1])
        top_z = float(thing["top"]) if thing.get("top") is not None else float(c[2])
        sz = thing.get("size") or [0.04, 0.04, 0.04]
        h = float(sz[2]) if len(sz) >= 3 else 0.04
        if thing.get("on_z") is not None:
            on_z = float(thing["on_z"])
        elif prof.table_z is not None:
            on_z = float(prof.table_z)
        else:
            on_z = max(_floor_z(session), top_z - max(0.02, h))
        is_round = bool(thing.get("round"))
        _tbl_ref = float(prof.table_z) if prof.table_z is not None else on_z
        _phys_h = top_z - _tbl_ref
        is_thin = bool(cmd.args.get("thin")) or (h < 0.012 and _phys_h < 0.012)
        auto_yaw = float(thing["grip_yaw"]) if thing.get("grip_yaw") is not None else None
        lbl = f"@T{thing['id']}({thing.get('label','obj')})"
    elif "xyz" in cmd.args:
        tx, ty, top_z = (float(v) for v in cmd.args["xyz"])
        on_z = float(prof.table_z) if prof.table_z is not None else max(_floor_z(session), top_z - 0.05)
        raw_h = top_z - on_z
        h = max(0.02, raw_h)
        is_round = False
        is_thin = bool(cmd.args.get("thin")) or (raw_h < 0.012)
        auto_yaw = None
        lbl = f"({tx:.3f},{ty:.3f},{top_z:.3f})"
    else:
        return _fail('pick: missing target (@T<id>, "query", or x y z)')

    off = cmd.args.get("offset") or (0.0, 0.0, 0.0)
    tx += float(off[0])
    ty += float(off[1])
    base_pitch = float(cmd.args.get("pitch", 90.0))
    if "dz" in cmd.args and cmd.args["dz"] is not None:
        grasp_z = top_z + float(cmd.args["dz"])
    else:
        if base_pitch <= 45.0:
            drop_below = min(0.08, 0.45 * h)
        else:
            drop_below = min(0.035, 0.35 * h) if h >= 0.08 else min(0.020, 0.50 * h)
        grasp_z = top_z - drop_below
    min_clear = float(prof.shallow_pick_min_clear_m) if h < 0.045 else 0.015
    grasp_floor = max(on_z + min_clear, _floor_z(session) + 0.005)
    grasp_z = max(grasp_z, grasp_floor)
    hover_cap = float(prof.hover_cap_z) if prof.hover_cap_z is not None else min(_ceiling_z(session) - 0.05, top_z + 0.22)
    hover_margin = float(prof.hover_margin_m)
    hover_z = min(hover_cap, max(top_z + hover_margin, grasp_z + 0.055))

    yaw_arg = cmd.args.get("yaw", "auto")
    if yaw_arg == "auto":
        if base_pitch <= 45.0:
            if auto_yaw is not None:
                folded = ((auto_yaw + 90.0) % 180.0) - 90.0
                base_yaw = folded if abs(folded) <= 35.0 else 0.0
            else:
                base_yaw = 0.0
        else:
            base_yaw = auto_yaw
    else:
        base_yaw = float(yaw_arg)

    min_w = min(float(sz[0]), float(sz[1])) if (thing is not None and sz and len(sz) >= 2) else 0.08
    last_err = ""
    blocked_z: float | None = None
    clr_err = await _clear_idle_other_arm(session, arm, (tx, ty, hover_z), min_sep_m=0.20)
    if clr_err is not None:
        return clr_err
    for attempt in range(2):
        if attempt == 0 or base_yaw is None:
            cur_yaw = base_yaw
        elif base_pitch <= 45.0:
            cur_yaw = 0.0 if abs(base_yaw) > 10.0 else (-25.0 if arm == "left" else 25.0)
        else:
            cur_yaw = ((base_yaw + 90.0 + 180.0) % 360.0) - 180.0
        cur_z = grasp_z
        pre_grip: Any = "open"
        if attempt == 1:
            if blocked_z is not None:
                z_cap = top_z + (0.025 if thing is None else 0.004)
                cur_z = max(grasp_floor, min(z_cap, max(grasp_z, blocked_z + 0.004)))
                if min_w <= 0.055:
                    pre_grip = 0.78
            elif base_pitch <= 45.0:
                cur_z = max(grasp_floor, grasp_z - 0.010)
            elif is_round or base_yaw is None:
                cur_z = max(grasp_floor, grasp_z + 0.012 if "BLOCKED" in last_err else grasp_z - 0.008)
        cur_pitch = base_pitch

        g_kw: dict[str, Any] = {"pitch": cur_pitch, "grip": pre_grip}
        if cur_yaw is not None:
            g_kw["yaw"] = cur_yaw
        h_res = await session.dispatch_command(_fmt_goto(arm, (tx, ty, hover_z), g_kw, profile=prof))
        if _terminated(h_res):
            return h_res
        if not _reached_close(session, arm, h_res, (tx, ty, hover_z), tol_m=0.018):
            if h_res.get("status") == "deny":
                return _fail(f"pick {lbl} hover denied: {h_res.get('summary')}", res=h_res)
            last_err = str(h_res.get("summary") or "hover failed")
            if attempt == 0 and _is_reach_refusal(h_res):
                if "from home" in last_err.lower() or "home()" in last_err.lower():
                    hm_u = await session.dispatch_command(_fmt_home(arm, profile=prof))
                    if _terminated(hm_u):
                        return hm_u
                elif prof.has_mobile_base:
                    st_e = await _ensure_reachable_stance(session, (tx, ty, hover_z), force=True)
                    if st_e is not None:
                        return st_e
                if base_pitch >= 80.0 and ((not prof.has_dual_arm) or base_yaw is None):
                    base_pitch = 65.0
            continue

        act_p = float((_arm_state(session, arm).get("angles") or [cur_pitch, 0.0, 0.0])[0])
        desc_pitch = round(act_p, 1) if abs(act_p - cur_pitch) >= 15.0 else cur_pitch
        d_kw: dict[str, Any] = {"pitch": desc_pitch, "gentle": True}
        if cur_yaw is not None:
            d_kw["yaw"] = cur_yaw
        d_res = await session.dispatch_command(_fmt_goto(arm, (tx, ty, cur_z), d_kw, profile=prof))
        if _terminated(d_res):
            return d_res
        if not _reached_close(
            session, arm, d_res, (tx, ty, cur_z), tol_m=0.018, allow_blocked_tol_m=(0.018 if is_round else 0.012)
        ):
            last_err = str(d_res.get("summary") or "descent failed")
            if d_res.get("status") == "deny":
                return _fail(f"pick {lbl} descent denied: {last_err}", res=d_res)
            _at_d = _arm_state(session, arm).get("at") or [tx, ty, cur_z]
            _short_close_ok = (
                "short of target" in last_err.lower()
                and not _is_reach_refusal(d_res)
                and math.hypot(float(_at_d[0]) - tx, float(_at_d[1]) - ty) <= 0.032
                and abs(float(_at_d[2]) - cur_z) <= 0.035
            )
            if not _short_close_ok:
                if attempt == 0 and _is_blocked_res(d_res):
                    blocked_z = float(_at_d[2])
                    await session.dispatch_command(_fmt_goto(arm, (tx, ty, hover_z), {"pitch": desc_pitch, "grip": "open"}, profile=prof))
                    continue
                if attempt == 0 and _is_reach_refusal(d_res):
                    if "from home" in last_err.lower() or "home()" in last_err.lower():
                        hm_u = await session.dispatch_command(_fmt_home(arm, profile=prof))
                        if _terminated(hm_u):
                            return hm_u
                    elif prof.has_mobile_base:
                        st_e = await _ensure_reachable_stance(session, (tx, ty, cur_z), force=True)
                        if st_e is not None:
                            return st_e
                    if base_pitch >= 80.0:
                        base_pitch = 65.0
                    continue
                return _fail(f"pick {lbl} descent failed: {last_err}", res=d_res)

        c_res = await session.dispatch_command(_fmt_grip(arm, "close", profile=prof))
        if _terminated(c_res):
            return c_res
        st = _arm_state(session, arm)
        holding = st.get("holding")
        wm = (c_res.get("data") or {}).get("width_m")
        if holding is True or (is_thin and c_res.get("status") == "ok" and holding is False):
            act_z = float((st.get("at") or [tx, ty, cur_z])[2])
            hang_m = max(0.012, min(0.18, act_z - on_z))
            above_m = max(0.025, min(0.16, top_z - act_z))
            session._held_hang_m[arm] = hang_m
            session._held_above_m[arm] = above_m
            session._held_pitch_deg[arm] = float((st.get("angles") or [desc_pitch, 0.0, 0.0])[0])
            session._held_grasp_offset_xy.pop(arm, None)
            session._held_grasp_yaw.pop(arm, None)
            for sid, (sx, sy, _) in list(session._stack_top_z.items()):
                if math.hypot(sx - tx, sy - ty) <= 0.06:
                    session._stack_top_z.pop(sid, None)
            l_res = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, lift, profile=prof, gentle=prof.has_dual_arm))
            if _terminated(l_res):
                return l_res
            st_after = _arm_state(session, arm)
            if holding is True and st_after.get("holding") is not True:
                session.clear_held(arm)
                last_err = f"dropped during lift ({l_res.get('summary')})"
                if attempt == 0:
                    # Re-open at hover and retry with orthogonal yaw (+90°) and slightly deeper grasp!
                    await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
                    continue
                return _fail(f"pick {lbl}: {last_err}", res=l_res)
            az = float((st_after.get("at") or [tx, ty, act_z])[2])
            w_txt = f" w={wm*100:.1f}cm" if wm is not None else ""
            thin_txt = " (thin item: verify wrist image)" if (is_thin and holding is not True) else ""
            att_txt = " (retry)" if attempt == 1 else ""
            return {
                "status": "ok",
                "summary": f"Picked {lbl} with {arm}{w_txt} hang={hang_m*100:.1f}cm z={az:.3f}{att_txt}{thin_txt}",
                "abort_turn": False,
            }

        last_err = str(c_res.get("summary") or "grip missed")
        if attempt == 0:
            up_res = await session.dispatch_command(_fmt_goto(arm, (tx, ty, hover_z), {"pitch": cur_pitch, "grip": "open"}, profile=prof))
            if _terminated(up_res):
                return up_res
            continue

    return _fail(f"pick {lbl} failed after 2 attempts: {last_err}")


async def _skill_place(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    prof = session.profile
    arm = str(cmd.args["arm"])
    _st_pl0 = _arm_state(session, arm)
    _grip_pl0 = _st_pl0.get("gripper")
    if _st_pl0.get("holding") is False and _grip_pl0 is not None and float(_grip_pl0) >= 0.75:
        return _fail(f"place: {arm} gripper is open and empty — pick an object before placing or handing off")
    tz = _table_z(session)
    retract = float(cmd.args.get("retract", getattr(prof, "place_retract_m", 0.10)))
    clear = bool(cmd.args.get("clear", False))

    xyz, thing, err = _resolve_target(session, cmd.args)
    if err is not None or xyz is None:
        return _fail(f"place: {err}")
    tx, ty, surf_z = xyz
    # Object-centric placement: if holding via off-center rim grasp, shift TCP by grasp offset so OBJECT lands centered!
    grasp_off = session._held_grasp_offset_xy.get(arm)
    if grasp_off is not None and not cmd.args.get("offset"):
        ox0, oy0 = float(grasp_off[0]), float(grasp_off[1])
        gy0 = session._held_grasp_yaw.get(arm)
        st_y = _arm_state(session, arm)
        cur_y_deg = float((st_y.get("angles") or [90.0, 0.0, 0.0])[1])
        tgt_y_deg = float(cmd.args["yaw"]) if ("yaw" in cmd.args and cmd.args["yaw"] != "auto") else cur_y_deg
        dyaw = math.radians(tgt_y_deg - gy0) if gy0 is not None else 0.0
        tx += ox0 * math.cos(dyaw) - oy0 * math.sin(dyaw)
        ty += ox0 * math.sin(dyaw) + oy0 * math.cos(dyaw)
    t_label = str(thing.get("label") or "") if thing is not None else ""
    is_flat = thing is not None and is_flat_surface_label(t_label)
    if is_flat and len(thing.get("views") or ()) <= 1:
        on_z = float(thing["on_z"]) if thing.get("on_z") is not None else tz
        surf_z = min(surf_z, on_z + 0.012)
    # For overhang front-approach (`approach=front` with `top=false`), a target like a dispenser/appliance/shelf
    # has its 3D box center halfway up the overhang — use its measured `bottom` floor surface when available!
    _app_mode_pre = str(cmd.args.get("approach", "auto")).lower()
    _want_ov_pre = _app_mode_pre in ("front", "side") or bool(cmd.args.get("overhang", False))
    if _want_ov_pre and not bool(cmd.args.get("top", True)) and thing is not None:
        bot_z: float | None = None
        if thing.get("on_z") is not None:
            bot_z = float(thing["on_z"])
        elif thing.get("bottom") is not None:
            bot_z = float(thing["bottom"])
        elif thing.get("center") is not None and thing.get("size") is not None and len(thing["size"]) >= 3:
            bot_z = float(thing["center"][2]) - 0.5 * float(thing["size"][2])
        if bot_z is not None and surf_z - bot_z >= 0.04:
            surf_z = bot_z + 0.015
    is_cont = thing is not None and is_container_label(t_label) and not is_flat
    dst_id = int(thing["id"]) if (thing is not None and thing.get("id") is not None) else None
    has_dz = "dz" in cmd.args and cmd.args["dz"] is not None
    if dst_id is not None and not is_cont and not is_flat and not has_dz and dst_id in session._stack_top_z:
        surf_z = max(surf_z, session._stack_top_z[dst_id][2])
    hang_m = float(session._held_hang_m.get(arm, 0.03))
    above_m_held = float(session._held_above_m.get(arm, 0.02))
    if has_dz:
        release_z = surf_z + float(cmd.args["dz"])
    elif is_cont:
        frac = float(getattr(prof, "container_release_hang_frac", 0.45))
        min_clr = 0.010 if frac < 0.30 else 0.025
        release_z = surf_z + max(min_clr, frac * hang_m)
    else:
        release_z = surf_z + hang_m + 0.008
    rel_floor = (tz + 0.015) if prof.table_z is not None else (_floor_z(session) + 0.015)
    release_z = max(release_z, rel_floor)

    base_carry_floor = float(prof.carry_floor_z) if prof.carry_floor_z is not None else (surf_z + prof.carry_clearance_m)
    clr_err = await _clear_idle_other_arm(session, arm, (tx, ty, max(surf_z + 0.08, base_carry_floor)))
    if clr_err is not None:
        return clr_err

    st0 = _arm_state(session, arm)
    cur_at = st0.get("at") or [tx, ty, base_carry_floor]
    cur_x, cur_y, cur_z = float(cur_at[0]), float(cur_at[1]), float(cur_at[2])
    if prof.hover_cap_z is not None:
        max_carry_z = (float(prof.pour_ceil_z) if prof.pour_ceil_z is not None else float(prof.hover_cap_z) + 0.055) if is_cont else float(prof.hover_cap_z)
        obs_cap_z = max_carry_z - 0.01 if is_cont else max_carry_z + 0.045
    else:
        max_carry_z = min(_ceiling_z(session) - 0.04, max(cur_z, surf_z) + prof.max_carry_above_surface_m)
        obs_cap_z = max_carry_z
    carry_z = min(max_carry_z, max(cur_z, release_z + 0.05, surf_z + hang_m + 0.04, base_carry_floor))
    obs_cleared = False
    for ot in (session.backend.state_snapshot().get("things") or ()):
        if "stale" in (ot.get("flags") or ()):
            continue
        if dst_id is not None and ot.get("id") == dst_id:
            continue
        oc = ot.get("center")
        otop = ot.get("top")
        if oc is None or otop is None:
            continue
        ox, oy, otop_f = float(oc[0]), float(oc[1]), float(otop)
        if math.hypot(ox - cur_x, oy - cur_y) < 0.06:
            continue
        if math.hypot(ox - tx, oy - ty) < 0.045 and otop_f <= surf_z + 0.06:
            continue
        osz = ot.get("size")
        rad = min(0.18, 0.5 * max(float(osz[0]), float(osz[1]))) if (osz and len(osz) >= 2) else 0.04
        if _seg_dist_2d(ox, oy, cur_x, cur_y, tx, ty) <= rad + 0.045 and otop_f > surf_z + 0.03:
            need_z = min(obs_cap_z, otop_f + hang_m + 0.025)
            if need_z > carry_z:
                carry_z = need_z
                obs_cleared = True
    cur_p = float((st0.get("angles") or [60, 0, 0])[0])
    _carry_gentle = bool(getattr(prof, "carry_gentle", True))
    _want_front = bool(cmd.args.get('overhang')) or str(cmd.args.get('approach') or 'auto').lower() in ('front', 'side')
    _steep_carry_lim = (
        min(float(prof.hover_cap_z) - 0.035, tz + 0.195)
        if prof.hover_cap_z is not None
        else (tz + 0.195)
    )
    if cur_z < carry_z - 0.03 and not _want_front:
        if prof.wrist_steep_pitch_compat and obs_cleared and carry_z > _steep_carry_lim and "pitch" not in cmd.args and cur_p >= 85.0:
            up = await session.dispatch_command(_fmt_goto(arm, (cur_x, cur_y, carry_z), {"pitch": 60.0, "gentle": _carry_gentle}, profile=prof))
        else:
            up = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, carry_z - cur_z, profile=prof, gentle=_carry_gentle))
        if _terminated(up):
            return up

    m_kw: dict[str, Any] = {"gentle": _carry_gentle}
    if "yaw" in cmd.args and cmd.args["yaw"] != "auto":
        m_kw["yaw"] = float(cmd.args["yaw"])
    if "pitch" in cmd.args:
        m_kw["pitch"] = float(cmd.args["pitch"])
    if "roll" in cmd.args:
        m_kw["roll"] = float(cmd.args["roll"])
    if prof.wrist_steep_pitch_compat and "pitch" not in m_kw and cur_p >= 85.0:
        _steep_cont_lim = tz + 0.155
        if (is_cont and surf_z > _steep_cont_lim) or (obs_cleared and carry_z > _steep_carry_lim):
            m_kw["pitch"] = 60.0
        elif surf_z + 0.03 <= _steep_carry_lim:
            carry_z = min(carry_z, _steep_carry_lim)
    def _transport_ok(res_mv: dict[str, Any], tgt_z: float) -> bool:
        if _reached_close(session, arm, res_mv, (tx, ty, tgt_z), tol_m=0.028):
            return True
        if res_mv.get("status") in ("deny", "rejected", "interrupted") or res_mv.get("dropped"):
            return False
        s_mv = str(res_mv.get("summary") or "")
        if "NOT executed" in s_mv or "slipped out" in s_mv or "DENIED" in s_mv:
            return False
        at_mv = _arm_state(session, arm).get("at")
        if at_mv is None:
            return False
        return math.hypot(float(at_mv[0]) - tx, float(at_mv[1]) - ty) <= 0.018 and float(at_mv[2]) >= release_z + 0.015

    overhang_used = False
    overhang_dir_xy = (1.0, 0.0)
    approach_mode = str(cmd.args.get("approach") or "auto").lower()
    want_overhang = bool(cmd.args.get("overhang")) or approach_mode in ("front", "side")
    if not want_overhang and not prof.has_dual_arm and not cmd.args.get("top", True):
        try:
            for th in session.backend.state_snapshot().get("things") or ():
                tc = th.get("center")
                ttop = th.get("top")
                tsize = th.get("size")
                if not tc or ttop is None or not tsize or len(tsize) < 3:
                    continue
                if math.hypot(float(tc[0]) - tx, float(tc[1]) - ty) <= max(0.14, 0.55 * max(float(tsize[0]), float(tsize[1]))):
                    if float(ttop) > release_z + 0.14 and float(tsize[2]) >= 0.12:
                        want_overhang = True
                        break
        except Exception:
            pass

    async def _do_overhang_slide(start_z: float) -> tuple[bool, dict[str, Any] | None]:
        nonlocal carry_z, overhang_used, overhang_dir_xy, tx, ty
        st_b = session.backend.state_snapshot()
        bxy = st_b.get("base") or [cur_x - 0.35, cur_y]
        vx, vy = tx - float(bxy[0]), ty - float(bxy[1])
        vn = math.hypot(vx, vy)
        if vn < 0.05:
            vx, vy, vn = tx - cur_x, ty - cur_y, math.hypot(tx - cur_x, ty - cur_y)
        ux, uy = (vx / vn, vy / vn) if vn >= 0.05 else (1.0, 0.0)
        overhang_dir_xy = (ux, uy)

        # Only drive BEFORE staging if target is genuinely far (>0.72m) or far off-axis;
        # staging at stage_x = tx - 0.22*ux needs ~0.55-0.68m standoff so stage_x is ~0.38-0.45m from base!
        if prof.has_mobile_base and vn > 0.72:
            hdg = math.radians(float(st_b.get("heading") or 0.0))
            ahead = vx * math.cos(hdg) + vy * math.sin(hdg)
            aside = -vx * math.sin(hdg) + vy * math.cos(hdg)
            fwd_step = max(-0.12, min(0.28, ahead - 0.60))
            lat_step = max(-0.25, min(0.25, aside))
            if math.hypot(fwd_step, lat_step) >= 0.06:
                d_args: dict[str, Any] = {}
                d_parts: list[str] = []
                if abs(fwd_step) >= 0.04:
                    d_args["forward"] = round(fwd_step, 3)
                    d_parts.append(f"forward={fwd_step:.3f}")
                if abs(lat_step) >= 0.04:
                    d_args["left"] = round(lat_step, 3)
                    d_parts.append(f"left={lat_step:.3f}")
                if d_args:
                    dr_ov = await session.dispatch_command(RobotCommand("drive", d_args, "drive " + " ".join(d_parts)))
                    if _terminated(dr_ov):
                        return False, dr_ov

        stage_x, stage_y = tx - 0.22 * ux, ty - 0.22 * uy
        low_z = max(rel_floor, release_z + 0.020)
        low_pitch = min(float(m_kw.get("pitch", 60.0) or 60.0), 45.0)
        bk_lo = await session.dispatch_command(
            _fmt_goto(arm, (stage_x, stage_y, start_z), {"pitch": low_pitch, "gentle": True}, profile=prof)
        )
        if _terminated(bk_lo):
            return False, bk_lo
        dn_lo = await session.dispatch_command(
            _fmt_goto(arm, (stage_x, stage_y, low_z), {"pitch": low_pitch, "gentle": True}, profile=prof)
        )
        if _terminated(dn_lo):
            return False, dn_lo
        at_dn = _arm_state(session, arm).get("at")
        if (at_dn is None or float(at_dn[2]) > low_z + 0.06) and (_is_reach_refusal(dn_lo) or _is_blocked_res(dn_lo)):
            if prof.has_mobile_base:
                bk_dr = await session.dispatch_command(RobotCommand("drive", {"forward": -0.14}, "drive forward=-0.140"))
                if _terminated(bk_dr):
                    return False, bk_dr
            for p_try in (45.0, 35.0, 55.0):
                dn_lo2 = await session.dispatch_command(
                    _fmt_goto(arm, (stage_x, stage_y, low_z), {"pitch": p_try, "gentle": True}, profile=prof)
                )
                if _terminated(dn_lo2):
                    return False, dn_lo2
                at_dn = _arm_state(session, arm).get("at")
                if at_dn is not None and float(at_dn[2]) <= low_z + 0.06:
                    low_pitch = p_try
                    break
        at_dn = _arm_state(session, arm).get("at")
        if at_dn is None or float(at_dn[2]) > low_z + 0.08:
            return False, dn_lo

        sl_kw = {**m_kw, "pitch": low_pitch, "gentle": True}
        sl_in = await session.dispatch_command(_fmt_goto(arm, (tx, ty, low_z), sl_kw, profile=prof))
        if _terminated(sl_in):
            return False, sl_in

        def _is_joint_limit(r: dict[str, Any]) -> bool:
            low_s = str(r.get("summary") or "").lower()
            return ("joint" in low_s and "end of" in low_s) or "joint limit" in low_s or "stretched" in low_s

        at_sl = _arm_state(session, arm).get("at")
        rem_m = math.hypot(float(at_sl[0]) - tx, float(at_sl[1]) - ty) if at_sl is not None else 9.9
        if rem_m > 0.065 and not _transport_ok(sl_in, low_z):
            if prof.has_mobile_base and (_is_joint_limit(sl_in) or _is_reach_refusal(sl_in)):
                step_in = min(0.18, max(0.08, rem_m))
                dr_in = await session.dispatch_command(
                    RobotCommand("drive", {"forward": round(step_in, 3)}, f"drive forward={step_in:.3f}")
                )
                if _terminated(dr_in):
                    return False, dr_in
                sl_in = await session.dispatch_command(_fmt_goto(arm, (tx, ty, low_z), {**sl_kw, "pitch": 50.0}, profile=prof))
                if _terminated(sl_in):
                    return False, sl_in
            elif _is_blocked_res(sl_in) and not _is_joint_limit(sl_in):
                adv_pre = math.hypot(float(at_sl[0]) - stage_x, float(at_sl[1]) - stage_y) if at_sl is not None else 0.0
                if adv_pre < 0.095 and low_z > rel_floor + 0.045:
                    # Held object struck an upper overhang (e.g. spout/shelf lip) — back to stage, lower 8cm, and slide underneath!
                    low_z = max(rel_floor + 0.010, low_z - 0.085)
                    st_ret = await session.dispatch_command(
                        _fmt_goto(arm, (stage_x, stage_y, low_z), {"pitch": min(low_pitch, 40.0), "gentle": True}, profile=prof)
                    )
                    if _terminated(st_ret):
                        return False, st_ret
                    sl_in = await session.dispatch_command(
                        _fmt_goto(arm, (tx, ty, low_z), {**sl_kw, "pitch": min(low_pitch, 40.0)}, profile=prof)
                    )
                    if _terminated(sl_in):
                        return False, sl_in
                elif low_pitch > 32.0:
                    sl_in = await session.dispatch_command(_fmt_goto(arm, (tx, ty, low_z), {**sl_kw, "pitch": 30.0}, profile=prof))
                    if _terminated(sl_in):
                        return False, sl_in
            at_sl = _arm_state(session, arm).get("at")
            rem_m = math.hypot(float(at_sl[0]) - tx, float(at_sl[1]) - ty) if at_sl is not None else 9.9

        adv_m = math.hypot(float(at_sl[0]) - stage_x, float(at_sl[1]) - stage_y) if at_sl is not None else 0.0
        seated_contact = _is_blocked_res(sl_in) and (not _is_joint_limit(sl_in)) and adv_m >= 0.09 and rem_m <= 0.115
        if _transport_ok(sl_in, low_z) or rem_m <= 0.060 or seated_contact:
            if seated_contact and at_sl is not None:
                tx, ty = float(at_sl[0]), float(at_sl[1])
            carry_z = low_z
            overhang_used = True
            return True, None
        return False, sl_in

    if want_overhang and not prof.has_dual_arm:
        ok_ov, ov_res = await _do_overhang_slide(max(cur_z, release_z + 0.08))
        if ov_res is not None and _terminated(ov_res):
            return ov_res

    if not overhang_used:
        mv = await session.dispatch_command(_fmt_goto(arm, (tx, ty, carry_z), m_kw, profile=prof))
        if _terminated(mv):
            return mv
        if not _transport_ok(mv, carry_z):
            if mv.get("dropped"):
                return _fail(f"place transport dropped object: {mv.get('summary')}", res=mv)
            if mv.get("status") == "deny":
                return _fail(f"place transport failed: {mv.get('summary')}", res=mv)
            if prof.has_mobile_base and _is_reach_refusal(mv):
                st_e = await _ensure_reachable_stance(session, (tx, ty, carry_z), holding=True, force=True)
                if st_e is not None:
                    return st_e
                mv_dr = await session.dispatch_command(_fmt_goto(arm, (tx, ty, carry_z), m_kw, profile=prof))
                if _terminated(mv_dr):
                    return mv_dr
                if _transport_ok(mv_dr, carry_z):
                    mv = mv_dr
            now_at = _arm_state(session, arm).get("at") or [cur_x, cur_y, carry_z]
            retry_floor = (float(prof.hover_cap_z) - 0.005) if prof.hover_cap_z is not None else (carry_z + 0.05)
            if not _transport_ok(mv, carry_z):
                if _is_blocked_res(mv) and not prof.has_dual_arm and (carry_z - release_z) >= 0.14:
                    ok_ov2, ov_res2 = await _do_overhang_slide(float(now_at[2]))
                    if ov_res2 is not None and _terminated(ov_res2):
                        return ov_res2
                    if ok_ov2:
                        mv = {"status": "ok"}
                if not overhang_used and not _transport_ok(mv, carry_z) and _is_reach_refusal(mv):
                    # Out-of-reach at high carry_z (e.g. 0.99-1.04m on tabletop arms): lower into widest reach equator
                    # and relax yaw/pitch BEFORE attempting an even higher altitude!
                    low_cz = max(
                        release_z + 0.045,
                        float(prof.carry_floor_z) if prof.carry_floor_z is not None else 0.0,
                        surf_z + hang_m + 0.030,
                    )
                    low_cz = min(carry_z, low_cz)
                    reach_cands: list[tuple[float, float | None]] = [
                        (float(m_kw.get("pitch", 90.0) or 90.0), m_kw.get("yaw")),
                        (90.0, 0.0),
                        (65.0, 0.0),
                        (65.0, 90.0 if arm == "left" else -90.0),
                    ]
                    for rp_c, ry_c in reach_cands:
                        rk: dict[str, Any] = {k: v for k, v in m_kw.items() if k not in ("pitch", "yaw")}
                        rk["pitch"] = rp_c
                        if ry_c is not None:
                            rk["yaw"] = ry_c
                        mv_r = await session.dispatch_command(_fmt_goto(arm, (tx, ty, low_cz), rk, profile=prof))
                        if _terminated(mv_r):
                            return mv_r
                        if _transport_ok(mv_r, low_cz):
                            mv = mv_r
                            carry_z = low_cz
                            break
                if not overhang_used and not _transport_ok(mv, carry_z):
                    retry_z = min(obs_cap_z, max(carry_z + 0.05, float(now_at[2]) + 0.04, retry_floor))
                    r_up = await session.dispatch_command(
                        _fmt_goto(arm, (float(now_at[0]), float(now_at[1]), retry_z), {"pitch": 60.0, "gentle": True}, profile=prof)
                    )
                    if _terminated(r_up):
                        return r_up
                    r_kw: dict[str, Any] = {**m_kw, "pitch": 60.0}
                    if prof.supports_path_mode:
                        r_kw["path"] = "swing"
                    mv2 = await session.dispatch_command(_fmt_goto(arm, (tx, ty, retry_z), r_kw, profile=prof))
                    if _terminated(mv2):
                        return mv2
                    if not _transport_ok(mv2, retry_z):
                        if _is_blocked_res(mv2) and not prof.has_dual_arm and (retry_z - release_z) >= 0.14:
                            ok_ov3, ov_res3 = await _do_overhang_slide(retry_z)
                            if ov_res3 is not None and _terminated(ov_res3):
                                return ov_res3
                            if not ok_ov3:
                                return _fail(f"place transport failed (overhang slide also blocked): {mv2.get('summary')}", res=mv2)
                        else:
                            return _fail(f"place transport failed: {mv2.get('summary')}", res=mv2)
                    else:
                        carry_z = retry_z

    if release_z < carry_z - 0.015:
        d_kw = {k: v for k, v in m_kw.items() if k != "pitch"}
        d_kw["gentle"] = True
        if "pitch" in cmd.args:
            d_kw["pitch"] = float(cmd.args["pitch"])
        dn = await session.dispatch_command(_fmt_goto(arm, (tx, ty, release_z), d_kw, profile=prof))
        if _terminated(dn):
            return dn
        if dn.get("dropped"):
            session.clear_held(arm)
            return _fail(f"place: object slipped out during descent ({dn.get('summary')})", res=dn)
        if not _reached_close(session, arm, dn, (tx, ty, release_z), tol_m=0.015):
            st_dn = _arm_state(session, arm)
            at_dn = st_dn.get("at") or [tx, ty, release_z]
            act_x, act_y, act_z = float(at_dn[0]), float(at_dn[1]), float(at_dn[2])
            xy_err = math.hypot(act_x - tx, act_y - ty)
            summ_dn = str(dn.get("summary") or "")
            is_near_stop = _is_blocked_res(dn) or "short of target" in summ_dn.lower()
            ok_xy_tol = 0.055 if prof.has_mobile_base else 0.030
            ok_surface = is_near_stop and xy_err <= ok_xy_tol and (act_z - release_z) <= 0.025
            ok_cont_drop = is_cont and is_near_stop and xy_err <= 0.04 and (act_z - hang_m) <= surf_z + 0.015
            if not (ok_surface or ok_cont_drop):
                if not overhang_used and not prof.has_dual_arm and _is_blocked_res(dn) and act_z > release_z + 0.060:
                    ok_ov_dn, ov_res_dn = await _do_overhang_slide(act_z)
                    if ov_res_dn is not None and _terminated(ov_res_dn):
                        return ov_res_dn
                    if ok_ov_dn:
                        dn2 = await session.dispatch_command(_fmt_goto(arm, (tx, ty, release_z), {**d_kw, "pitch": 45.0}, profile=prof))
                        if _terminated(dn2):
                            return dn2
                        dn = dn2
                        at_dn2 = _arm_state(session, arm).get("at") or [tx, ty, release_z]
                        act_z = float(at_dn2[2])
                        ok_surface = act_z <= release_z + 0.050
                if not (ok_surface or ok_cont_drop):
                    await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, 0.03, profile=prof, gentle=True))
                    return _fail(f"place blocked high (act_z={act_z:.3f} vs target {release_z:.3f}); still holding: {dn.get('summary')}", res=dn)

    op = await session.dispatch_command(_fmt_grip(arm, "open", profile=prof))
    session.clear_held(arm)
    if _terminated(op):
        return op
    if dst_id is not None and not is_cont and not is_flat:
        session._stack_top_z[dst_id] = (tx, ty, max(surf_z, release_z + above_m_held))

    if retract > 0.005:
        if prof.has_mobile_base:
            wt_s = await session.dispatch_command(RobotCommand("wait", {"steps": 3}, "wait 3"))
            if _terminated(wt_s):
                return wt_s
        st_r = _arm_state(session, arm).get("at") or [tx, ty, release_z]
        if overhang_used:
            ux_o, uy_o = overhang_dir_xy
            rt_bk = await session.dispatch_command(
                _fmt_goto_by(arm, -0.20 * ux_o, -0.20 * uy_o, 0.02, profile=prof, gentle=True)
            )
            if _terminated(rt_bk):
                return rt_bk
            safe_dz = min(max(0.08, retract * 0.6), max(0.06, _ceiling_z(session) - 0.05 - float(st_r[2])))
            rt = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, safe_dz, profile=prof))
        else:
            safe_dz = min(retract, max(0.06, _ceiling_z(session) - 0.05 - float(st_r[2])))
            back_dx, back_dy = 0.0, 0.0
            if prof.has_mobile_base and retract >= 0.20:
                hdg_r = math.radians(float(session.backend.state_snapshot().get("heading") or 0.0))
                back_dx = -0.10 * math.cos(hdg_r)
                back_dy = -0.10 * math.sin(hdg_r)
            rt = await session.dispatch_command(_fmt_goto_by(arm, back_dx, back_dy, safe_dz, profile=prof))
        if _terminated(rt):
            return rt

    xr = prof.center_clear_x_range
    auto_clear = prof.has_dual_arm and (clear or (xr is not None and xr[0] <= tx <= xr[1] and ty <= 0.0))
    cleared_txt = ""
    if auto_clear:
        cx = float(prof.clear_x.get(arm, -0.30 if arm == "left" else 0.30))
        yr = prof.clear_y_range or (-0.30, -0.12)
        cy = max(yr[0], min(yr[1], ty))
        cz = min(_ceiling_z(session) - 0.05, tz + prof.clear_z_above_table)
        cl = await session.dispatch_command(_fmt_goto(arm, (cx, cy, cz), {"pitch": 60.0}, profile=prof))
        if _terminated(cl):
            return cl
        cleared_txt = f" (retracted clear to x={cx:.2f})"

    return {
        "status": "ok",
        "summary": f"Placed with {arm} at ({tx:.3f},{ty:.3f},{release_z:.3f}){cleared_txt}",
        "abort_turn": False,
    }


async def _skill_handoff(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    prof = session.profile
    if not prof.has_dual_arm:
        return _fail(f"handoff requires a dual-arm robot (not supported on {prof.name})")
    arm = str(cmd.args["arm"])
    other = "right" if arm == "left" else "left"
    def_x, def_y = prof.handoff_xy or (-0.04, -0.20)
    rx, ry = (float(cmd.args.get("x", def_x)), float(cmd.args.get("y", def_y)))
    tz = _table_z(session)
    p_args: dict[str, Any] = {"arm": arm, "xyz": (rx, ry, tz), "retract": 0.10, "clear": True}
    p_cmd = RobotCommand("place", p_args, f"place {arm} {rx:.3f} {ry:.3f} {tz:.3f} retract=0.10 clear=true")
    res = await _skill_place(session, p_cmd)
    if res.get("status") != "ok" and not _terminated(res) and "NOT executed" in str(res.get("summary") or ""):
        p_args2 = {**p_args, "yaw": 0.0}
        res = await _skill_place(session, RobotCommand("place", p_args2, f"place {arm} {rx:.3f} {ry:.3f} {tz:.3f} yaw=0 retract=0.10 clear=true"))
    if res.get("status") != "ok":
        return res
    return {
        "status": "ok",
        "summary": f"Handoff relay: {arm} set item at ({rx:.3f},{ry:.3f}) and retracted clear; {other} arm can now pick or scan it.",
        "abort_turn": False,
    }
