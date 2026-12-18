"""General closed-loop local tabletop manipulation skills for RUA-Flow.

Each skill executes a short sequence of primitive `goto` / `grip` / `refine` / `scan` / `wait`
commands locally (zero extra Planner LLM round-trips), reusing the session's safety gate,
KillSwitch, pre-pitch guard, IK fallback, and telemetry events. Zero privileged info is used:
all decisions rely strictly on measured Things and proprioception.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

from .commands import RobotCommand
from .perception import GRIPPER_MAX_SPAN_M, is_container_label, is_flat_surface_label, needs_refine

if TYPE_CHECKING:
    from .session import RUASession

SKILL_VERBS = frozenset({"pick", "place", "handoff", "press", "push", "pour"})


def _dist3(a: Any, b: Any) -> float:
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def _seg_dist_2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-8:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _is_blocked_res(res: dict[str, Any]) -> bool:
    s = str(res.get("summary") or "")
    return bool(res.get("blocked")) or "BLOCKED" in s or "[contact" in s


def _arm_state(session: RUASession, arm: str) -> dict[str, Any]:
    return dict(((session.backend.state_snapshot().get("arms") or {}).get(arm)) or {})


def _table_z(session: RUASession) -> float:
    return float(session.gate.policy.table_z)


def _fmt_goto(arm: str, xyz: tuple[float, float, float], kw: dict[str, Any]) -> RobotCommand:
    rx, ry, rz = (round(float(v), 4) for v in xyz)
    args: dict[str, Any] = {"arm": arm, "xyz": (rx, ry, rz), **kw}
    parts = [f"goto {arm} {rx:.3f} {ry:.3f} {rz:.3f}"]
    for k in ("pitch", "yaw", "roll"):
        if k in kw and kw[k] is not None:
            parts.append(f"{k}={float(kw[k]):.0f}")
    if kw.get("grip") is not None:
        parts.append(f"grip={kw['grip']}")
    if kw.get("gentle"):
        parts.append("gentle=true")
    if kw.get("contact"):
        parts.append("contact=true")
    if kw.get("path"):
        parts.append(f"path={kw['path']}")
    return RobotCommand("goto", args, " ".join(parts))


def _fmt_goto_by(arm: str, dx: float, dy: float, dz: float, **kw: Any) -> RobotCommand:
    args: dict[str, Any] = {"arm": arm, "by": (round(dx, 4), round(dy, 4), round(dz, 4)), **kw}
    parts = [f"goto {arm} by {dx:.3f} {dy:.3f} {dz:.3f}"]
    if kw.get("gentle"):
        parts.append("gentle=true")
    if kw.get("contact"):
        parts.append("contact=true")
    if kw.get("grip") is not None:
        parts.append(f"grip={kw['grip']}")
    return RobotCommand("goto", args, " ".join(parts))


def _reached_close(
    session: RUASession,
    arm: str,
    res: dict[str, Any],
    target_xyz: tuple[float, float, float],
    tol_m: float = 0.015,
    *,
    allow_blocked_tol_m: float = 0.0,
) -> bool:
    """True when a goto succeeded or ended acceptably close (`short of target` within `tol_m`)."""
    if res.get("status") == "ok":
        return True
    if res.get("status") in ("deny", "rejected", "interrupted") or res.get("interrupted") or res.get("episode_over"):
        return False
    summ = str(res.get("summary") or "")
    if "NOT executed" in summ or "slipped out" in summ or "DENIED" in summ:
        return False
    st = _arm_state(session, arm)
    at = st.get("at")
    if at is None:
        return False
    d = _dist3(at, target_xyz)
    if "BLOCKED" in summ:
        return allow_blocked_tol_m > 0.0 and d <= allow_blocked_tol_m
    if "short of target" in summ.lower():
        return d <= tol_m
    return False


async def _clear_idle_other_arm(
    session: RUASession, arm: str, target_xyz: tuple[float, float, float], min_sep_m: float = 0.20
) -> dict[str, Any] | None:
    """If the opposite arm is idle (not holding) and parked near `target_xyz`, slide it aside first."""
    other = "right" if arm == "left" else "left"
    ost = _arm_state(session, other)
    if ost.get("holding") is True:
        return None
    oat = ost.get("at")
    if oat is None:
        return None
    if _dist3(oat, target_xyz) >= min_sep_m and math.hypot(float(oat[0]) - target_xyz[0], float(oat[1]) - target_xyz[1]) >= min_sep_m:
        return None
    cx = -0.32 if other == "left" else 0.32
    cy = max(-0.32, min(-0.14, float(oat[1])))
    cz = 0.96
    res = await session.dispatch_command(_fmt_goto(other, (cx, cy, cz), {"pitch": 60.0}))
    if _terminated(res):
        return res
    return None


def _resolve_target(
    session: RUASession, args: dict[str, Any]
) -> tuple[tuple[float, float, float] | None, dict[str, Any] | None, str | None]:
    if "xyz" in args:
        x, y, z = (float(v) for v in args["xyz"])
        off = args.get("offset") or (0.0, 0.0, 0.0)
        return (x + float(off[0]), y + float(off[1]), z + float(off[2])), None, None
    ref = str(args.get("ref") or "").strip()
    if not ref:
        return None, None, "missing target (@T<id> or x y z)"
    thing, _ = session.backend.get_thing_meta(ref)
    if thing is None:
        return None, None, f"unknown reference @{ref}; run `scan` or `measure` first"
    if "stale" in (thing.get("flags") or ()):
        c = thing.get("center")
        on_z = float(thing["on_z"]) if thing.get("on_z") is not None else _table_z(session)
        if c is not None:
            return None, None, (
                f"reference @{ref} is stale (former spot: x={float(c[0]):.3f}, y={float(c[1]):.3f}, "
                f"base_z={on_z:.3f}); pass raw xyz to place at its former spot, or `scan` to re-find it"
            )
        return None, None, f"reference @{ref} is stale; run `scan` or `measure` first"
    c = thing.get("center")
    if c is None:
        return None, None, f"reference @{ref} has no 3D center"
    use_top = bool(args.get("top", True)) and thing.get("top") is not None
    z_base = float(thing["top"] if use_top else c[2])
    off = args.get("offset") or (0.0, 0.0, 0.0)
    return (float(c[0]) + float(off[0]), float(c[1]) + float(off[1]), z_base + float(off[2])), thing, None


def _terminated(res: dict[str, Any]) -> bool:
    return bool(res.get("interrupted") or res.get("episode_over"))


def _fail(summary: str, *, res: dict[str, Any] | None = None, abort: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": "interrupted" if (res and res.get("interrupted")) else ("done" if (res and res.get("episode_over")) else "failed"),
        "summary": summary,
        "abort_turn": abort or _terminated(res or {}),
    }
    if res and res.get("interrupted"):
        out["interrupted"] = True
    if res and res.get("episode_over"):
        out["episode_over"] = True
    return out


async def execute_skill(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    """Execute one high-level closed-loop skill command via `session.dispatch_command`."""
    if session.kill_switch.stopped:
        return {
            "status": "stopped",
            "summary": f"KillSwitch active: {session.kill_switch.reason}",
            "interrupted": True,
            "abort_turn": True,
        }
    t0 = time.perf_counter()
    step0 = int(session.backend.state_snapshot().get("step") or 0)
    session.emit("skill.start", {"command": cmd.describe(), "verb": cmd.verb, "args": {k: str(v) for k, v in cmd.args.items()}})
    if cmd.verb == "pick":
        res = await _skill_pick(session, cmd)
    elif cmd.verb == "place":
        res = await _skill_place(session, cmd)
    elif cmd.verb == "handoff":
        res = await _skill_handoff(session, cmd)
    elif cmd.verb == "press":
        res = await _skill_press(session, cmd)
    elif cmd.verb == "push":
        res = await _skill_push(session, cmd)
    elif cmd.verb == "pour":
        res = await _skill_pour(session, cmd)
    else:
        res = _fail(f"unknown skill {cmd.verb!r}")
    step1 = int(session.backend.state_snapshot().get("step") or 0)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    session.emit(
        "skill.done",
        {
            "command": cmd.describe(),
            "verb": cmd.verb,
            "ok": res.get("status") == "ok",
            "status": res.get("status"),
            "exec_ms": ms,
            "steps_delta": max(0, step1 - step0),
            "summary": str(res.get("summary") or "")[:240],
        },
    )
    return res


async def _skill_pick(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    arm = str(cmd.args["arm"])
    tz = _table_z(session)
    lift = float(cmd.args.get("lift", 0.12))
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

    # Guard against grasping overly wide parent objects when narrower child subparts exist
    if thing is not None and not is_container_label(str(thing.get("label") or "")):
        sz = thing.get("size")
        if sz and len(sz) >= 2 and min(float(sz[0]), float(sz[1])) > GRIPPER_MAX_SPAN_M:
            tid = int(thing["id"])
            parts = [
                t for t in (session.backend.state_snapshot().get("things") or ())
                if t.get("parent_id") == tid and "stale" not in (t.get("flags") or ())
            ]
            if parts:
                p_hint = ", ".join(f"@T{p['id']}({p.get('label','part')})" for p in parts[:3])
                return _fail(f"pick: @T{tid} is wider than 8.5cm gripper; pick a narrower subpart instead: {p_hint}")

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
        on_z = float(thing["on_z"]) if thing.get("on_z") is not None else tz
        sz = thing.get("size") or [0.04, 0.04, 0.04]
        h = float(sz[2]) if len(sz) >= 3 else 0.04
        is_round = bool(thing.get("round"))
        is_thin = h < 0.012
        auto_yaw = float(thing["grip_yaw"]) if thing.get("grip_yaw") is not None else None
        lbl = f"@T{thing['id']}({thing.get('label','obj')})"
    elif "xyz" in cmd.args:
        tx, ty, top_z = (float(v) for v in cmd.args["xyz"])
        on_z = tz
        raw_h = top_z - on_z
        h = max(0.02, raw_h)
        is_round = False
        is_thin = raw_h < 0.012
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
    grasp_z = max(grasp_z, on_z + 0.015)
    hover_z = min(0.995, max(top_z + 0.075, grasp_z + 0.06))

    yaw_arg = cmd.args.get("yaw", "auto")
    if yaw_arg == "auto":
        if base_pitch <= 45.0:
            # Side grasps must approach from -y toward +y; backward/sideways PCA angles (e.g. 80/170 deg) fail IK.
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
                # Step just above the blocked height (e.g. basket floor/neighbor); allow extra margin for raw xyz
                # targets (such as handoff relays where exact object height is not re-measured).
                z_cap = top_z + (0.025 if thing is None else 0.004)
                cur_z = max(on_z + 0.015, min(z_cap, max(grasp_z, blocked_z + 0.004)))
                if min_w <= 0.055:
                    pre_grip = 0.78
            elif base_pitch <= 45.0:
                cur_z = max(on_z + 0.015, grasp_z - 0.010)
            elif is_round or base_yaw is None:
                cur_z = max(on_z + 0.015, grasp_z + 0.012 if "BLOCKED" in last_err else grasp_z - 0.008)
        cur_pitch = base_pitch

        g_kw: dict[str, Any] = {"pitch": cur_pitch, "grip": pre_grip}
        if cur_yaw is not None:
            g_kw["yaw"] = cur_yaw
        h_res = await session.dispatch_command(_fmt_goto(arm, (tx, ty, hover_z), g_kw))
        if _terminated(h_res):
            return h_res
        if not _reached_close(session, arm, h_res, (tx, ty, hover_z), tol_m=0.018):
            if h_res.get("status") == "deny":
                return _fail(f"pick {lbl} hover denied: {h_res.get('summary')}", res=h_res)
            last_err = str(h_res.get("summary") or "hover failed")
            continue

        act_p = float((_arm_state(session, arm).get("angles") or [cur_pitch, 0.0, 0.0])[0])
        desc_pitch = round(act_p, 1) if abs(act_p - cur_pitch) >= 15.0 else cur_pitch
        d_kw: dict[str, Any] = {"pitch": desc_pitch, "gentle": True}
        if cur_yaw is not None:
            d_kw["yaw"] = cur_yaw
        d_res = await session.dispatch_command(_fmt_goto(arm, (tx, ty, cur_z), d_kw))
        if _terminated(d_res):
            return d_res
        if not _reached_close(
            session, arm, d_res, (tx, ty, cur_z), tol_m=0.014, allow_blocked_tol_m=(0.016 if is_round else 0.010)
        ):
            last_err = str(d_res.get("summary") or "descent failed")
            if d_res.get("status") == "deny":
                return _fail(f"pick {lbl} descent denied: {last_err}", res=d_res)
            if attempt == 0 and _is_blocked_res(d_res):
                blocked_z = float((_arm_state(session, arm).get("at") or [tx, ty, cur_z])[2])
                await session.dispatch_command(_fmt_goto(arm, (tx, ty, hover_z), {"pitch": desc_pitch, "grip": "open"}))
                continue
            return _fail(f"pick {lbl} descent failed: {last_err}", res=d_res)

        c_res = await session.dispatch_command(RobotCommand("grip", {"arm": arm, "opening": "close"}, f"grip {arm} close"))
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
            for sid, (sx, sy, _) in list(session._stack_top_z.items()):
                if math.hypot(sx - tx, sy - ty) <= 0.06:
                    session._stack_top_z.pop(sid, None)
            l_res = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, lift, gentle=True))
            if _terminated(l_res):
                return l_res
            st_after = _arm_state(session, arm)
            if holding is True and st_after.get("holding") is not True:
                session._held_hang_m.pop(arm, None)
                session._held_above_m.pop(arm, None)
                session._held_pitch_deg.pop(arm, None)
                return _fail(f"pick {lbl}: dropped during lift ({l_res.get('summary')})", res=l_res)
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
            up_res = await session.dispatch_command(_fmt_goto(arm, (tx, ty, hover_z), {"pitch": cur_pitch, "grip": "open"}))
            if _terminated(up_res):
                return up_res
            continue

    return _fail(f"pick {lbl} failed after 2 attempts: {last_err}")


async def _skill_place(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    arm = str(cmd.args["arm"])
    tz = _table_z(session)
    retract = float(cmd.args.get("retract", 0.10))
    clear = bool(cmd.args.get("clear", False))

    xyz, thing, err = _resolve_target(session, cmd.args)
    if err is not None or xyz is None:
        return _fail(f"place: {err}")
    tx, ty, surf_z = xyz
    t_label = str(thing.get("label") or "") if thing is not None else ""
    is_flat = thing is not None and is_flat_surface_label(t_label)
    if is_flat and len(thing.get("views") or ()) <= 1:
        # 1-view depth on flat mats/pads reads 1-2+ cm high; clamp near tabletop to avoid high drops.
        on_z = float(thing["on_z"]) if thing.get("on_z") is not None else tz
        surf_z = min(surf_z, on_z + 0.012)
    is_cont = thing is not None and is_container_label(t_label) and not is_flat
    dst_id = int(thing["id"]) if (thing is not None and thing.get("id") is not None) else None
    has_dz = "dz" in cmd.args and cmd.args["dz"] is not None
    if dst_id is not None and not is_cont and not is_flat and not has_dz and dst_id in session._stack_top_z:
        # Planner re-referenced the base object after already stacking something on it before the next scan.
        surf_z = max(surf_z, session._stack_top_z[dst_id][2])
    hang_m = float(session._held_hang_m.get(arm, 0.03))
    above_m_held = float(session._held_above_m.get(arm, 0.02))
    if has_dz:
        release_z = surf_z + float(cmd.args["dz"])
    elif is_cont:
        # Account for hanging length below the grasp point so tall items do not slam container floors/walls.
        release_z = surf_z + max(0.025, 0.45 * hang_m)
    else:
        release_z = surf_z + hang_m + 0.008
    release_z = max(release_z, tz + 0.015)

    clr_err = await _clear_idle_other_arm(session, arm, (tx, ty, max(surf_z + 0.08, 0.90)))
    if clr_err is not None:
        return clr_err

    st0 = _arm_state(session, arm)
    cur_at = st0.get("at") or [tx, ty, 0.90]
    cur_x, cur_y, cur_z = float(cur_at[0]), float(cur_at[1]), float(cur_at[2])
    max_z = 1.05 if is_cont else 0.995
    carry_z = min(max_z, max(cur_z, release_z + 0.05, surf_z + hang_m + 0.04, 0.90))
    # Clear taller measured obstacles (e.g. open container lids, bottles) lying along the horizontal path.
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
            need_z = min(1.04, otop_f + hang_m + 0.025)
            if need_z > carry_z:
                carry_z = need_z
                obs_cleared = True
    cur_p = float((st0.get("angles") or [60, 0, 0])[0])
    if cur_z < carry_z - 0.03:
        if obs_cleared and carry_z > 0.96 and "pitch" not in cmd.args and cur_p >= 85.0:
            up = await session.dispatch_command(_fmt_goto(arm, (cur_x, cur_y, carry_z), {"pitch": 60.0, "gentle": True}))
        else:
            up = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, carry_z - cur_z, gentle=True))
        if _terminated(up):
            return up

    m_kw: dict[str, Any] = {"gentle": True}
    if "yaw" in cmd.args and cmd.args["yaw"] != "auto":
        m_kw["yaw"] = float(cmd.args["yaw"])
    if "pitch" in cmd.args:
        m_kw["pitch"] = float(cmd.args["pitch"])
    if "roll" in cmd.args:
        m_kw["roll"] = float(cmd.args["roll"])
    if "pitch" not in m_kw and cur_p >= 85.0:
        if (is_cont and surf_z > 0.92) or (obs_cleared and carry_z > 0.96):
            m_kw["pitch"] = 60.0
        elif surf_z + 0.03 <= 0.96:
            carry_z = min(carry_z, 0.96)
    mv = await session.dispatch_command(_fmt_goto(arm, (tx, ty, carry_z), m_kw))
    if _terminated(mv):
        return mv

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

    if not _transport_ok(mv, carry_z):
        if mv.get("dropped"):
            return _fail(f"place transport dropped object: {mv.get('summary')}", res=mv)
        if mv.get("status") == "deny":
            return _fail(f"place transport failed: {mv.get('summary')}", res=mv)
        now_at = _arm_state(session, arm).get("at") or [cur_x, cur_y, carry_z]
        retry_z = min(1.04, max(carry_z + 0.05, float(now_at[2]) + 0.04, 0.99))
        r_up = await session.dispatch_command(
            _fmt_goto(arm, (float(now_at[0]), float(now_at[1]), retry_z), {"pitch": 60.0, "gentle": True})
        )
        if _terminated(r_up):
            return r_up
        r_kw = {**m_kw, "pitch": 60.0, "path": "swing"}
        mv2 = await session.dispatch_command(_fmt_goto(arm, (tx, ty, retry_z), r_kw))
        if _terminated(mv2):
            return mv2
        if not _transport_ok(mv2, retry_z):
            return _fail(f"place transport failed: {mv2.get('summary')}", res=mv2)
        carry_z = retry_z

    if release_z < carry_z - 0.015:
        d_kw = {k: v for k, v in m_kw.items() if k != "pitch"}
        if "pitch" in cmd.args:
            d_kw["pitch"] = float(cmd.args["pitch"])
        dn = await session.dispatch_command(_fmt_goto(arm, (tx, ty, release_z), d_kw))
        if _terminated(dn):
            return dn
        if not _reached_close(session, arm, dn, (tx, ty, release_z), tol_m=0.015):
            st_dn = _arm_state(session, arm)
            at_dn = st_dn.get("at") or [tx, ty, release_z]
            act_x, act_y, act_z = float(at_dn[0]), float(at_dn[1]), float(at_dn[2])
            xy_err = math.hypot(act_x - tx, act_y - ty)
            summ_dn = str(dn.get("summary") or "")
            is_near_stop = _is_blocked_res(dn) or "short of target" in summ_dn.lower()
            ok_surface = is_near_stop and xy_err <= 0.025 and (act_z - release_z) <= 0.025
            ok_cont_drop = is_cont and is_near_stop and xy_err <= 0.04 and (act_z - hang_m) <= surf_z + 0.015
            if not (ok_surface or ok_cont_drop):
                await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, 0.03, gentle=True))
                return _fail(f"place blocked high (act_z={act_z:.3f} vs target {release_z:.3f}); still holding: {dn.get('summary')}", res=dn)

    op = await session.dispatch_command(RobotCommand("grip", {"arm": arm, "opening": "open"}, f"grip {arm} open"))
    session._held_hang_m.pop(arm, None)
    session._held_above_m.pop(arm, None)
    session._held_pitch_deg.pop(arm, None)
    if _terminated(op):
        return op
    if dst_id is not None and not is_cont and not is_flat:
        session._stack_top_z[dst_id] = (tx, ty, max(surf_z, release_z + above_m_held))

    if retract > 0.005:
        rt = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, retract))
        if _terminated(rt):
            return rt

    auto_clear = clear or (-0.14 <= tx <= 0.14 and ty <= 0.0)
    cleared_txt = ""
    if auto_clear:
        cx = -0.30 if arm == "left" else 0.30
        cy = max(-0.30, min(-0.12, ty))
        cz = 0.95
        cl = await session.dispatch_command(_fmt_goto(arm, (cx, cy, cz), {"pitch": 60.0}))
        if _terminated(cl):
            return cl
        cleared_txt = f" (retracted clear to x={cx:.2f})"

    return {
        "status": "ok",
        "summary": f"Placed with {arm} at ({tx:.3f},{ty:.3f},{release_z:.3f}){cleared_txt}",
        "abort_turn": False,
    }


async def _skill_handoff(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    arm = str(cmd.args["arm"])
    other = "right" if arm == "left" else "left"
    rx, ry = (float(cmd.args.get("x", -0.04)), float(cmd.args.get("y", -0.20)))
    tz = _table_z(session)
    p_args: dict[str, Any] = {"arm": arm, "xyz": (rx, ry, tz), "retract": 0.10, "clear": True}
    p_cmd = RobotCommand("place", p_args, f"place {arm} {rx:.3f} {ry:.3f} {tz:.3f} retract=0.10 clear=true")
    res = await _skill_place(session, p_cmd)
    if res.get("status") != "ok" and not _terminated(res) and "NOT executed" in str(res.get("summary") or ""):
        # Retry once with neutral yaw=0 when current wrist yaw blocks center-zone IK.
        p_args2 = {**p_args, "yaw": 0.0}
        res = await _skill_place(session, RobotCommand("place", p_args2, f"place {arm} {rx:.3f} {ry:.3f} {tz:.3f} yaw=0 retract=0.10 clear=true"))
    if res.get("status") != "ok":
        return res
    return {
        "status": "ok",
        "summary": f"Handoff relay: {arm} set item at ({rx:.3f},{ry:.3f}) and retracted clear; {other} arm can now pick or scan it.",
        "abort_turn": False,
    }


async def _skill_press(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    arm = str(cmd.args["arm"])
    if _arm_state(session, arm).get("holding") is True:
        return _fail(f"press: {arm} arm is still holding an object; place/release it before pressing")
    explicit_depth = "depth" in cmd.args and cmd.args["depth"] is not None
    depth = float(cmd.args.get("depth", 0.014))
    times = max(1, min(10, int(cmd.args.get("times", 1))))
    xyz, _, err = _resolve_target(session, {**cmd.args, "top": True})
    if err is not None or xyz is None:
        return _fail(f"press: {err}")
    tx, ty, top_z = xyz
    tz = _table_z(session)
    hover_z = min(0.99, top_z + 0.045)
    press_floor = tz + 0.016
    press_z = max(press_floor, top_z - depth)

    clr_err = await _clear_idle_other_arm(session, arm, (tx, ty, hover_z), min_sep_m=0.20)
    if clr_err is not None:
        return clr_err

    async def _abort_press(msg: str, res_obj: dict[str, Any]) -> dict[str, Any]:
        # Re-open empty fist so false-positive `holding=True` does not block future presses or arm clearing.
        if not _terminated(res_obj):
            await session.dispatch_command(RobotCommand("grip", {"arm": arm, "opening": "open"}, f"grip {arm} open"))
        return _fail(msg, res=res_obj)

    hv = await session.dispatch_command(_fmt_goto(arm, (tx, ty, hover_z), {"pitch": 90.0, "grip": "close"}))
    if _terminated(hv):
        return hv
    if not _reached_close(session, arm, hv, (tx, ty, hover_z), tol_m=0.018, allow_blocked_tol_m=0.015):
        return await _abort_press(f"press hover failed: {hv.get('summary')}", hv)

    act_p = float((_arm_state(session, arm).get("angles") or [90.0, 0.0, 0.0])[0])
    press_p = round(act_p, 1) if act_p < 75.0 else 90.0
    done_n = 0
    contact_hits = 0
    last_z = press_z
    for idx in range(times):
        dn = await session.dispatch_command(_fmt_goto(arm, (tx, ty, press_z), {"pitch": press_p, "contact": True, "gentle": True}))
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
                dn2 = await session.dispatch_command(_fmt_goto(arm, (tx, ty, probe_z), {"pitch": press_p, "contact": True, "gentle": True}))
                if _terminated(dn2):
                    return dn2
                if dn2.get("status") != "deny" and "NOT executed" not in str(dn2.get("summary") or ""):
                    is_blk = _is_blocked_res(dn2)
                    act_at = _arm_state(session, arm).get("at") or [tx, ty, probe_z]
                    act_x, act_y, act_z = float(act_at[0]), float(act_at[1]), float(act_at[2])
                    press_z = max(press_floor, act_z - 0.004) if is_blk else probe_z
                    hover_z = min(hover_z, max(act_z + 0.045, tz + 0.065))
                else:
                    return await _abort_press(f"press failed after 0/{times}x: {dn2.get('summary')}", dn2)
            elif not explicit_depth and not is_blk and act_z > press_floor + 0.006:
                probe_z = max(press_floor, act_z - 0.018)
                dn2 = await session.dispatch_command(_fmt_goto(arm, (tx, ty, probe_z), {"pitch": press_p, "contact": True, "gentle": True}))
                if _terminated(dn2):
                    return dn2
                if dn2.get("status") != "deny" and "NOT executed" not in str(dn2.get("summary") or ""):
                    is_blk = _is_blocked_res(dn2)
                    act_at = _arm_state(session, arm).get("at") or [tx, ty, probe_z]
                    act_x, act_y, act_z = float(act_at[0]), float(act_at[1]), float(act_at[2])
                    # Calibrate 4mm past measured bottom-out (not min with deep probe_z) to avoid overdriving stops.
                    press_z = max(press_floor, act_z - 0.004) if is_blk else probe_z
                    hover_z = min(hover_z, max(act_z + 0.045, tz + 0.065))
            elif is_blk:
                press_z = max(press_floor, act_z - 0.004)
                hover_z = min(hover_z, max(act_z + 0.045, tz + 0.065))
        if math.hypot(act_x - tx, act_y - ty) > 0.08 or act_z < tz - 0.01 or (idx > 0 and not_exec):
            return await _abort_press(
                f"press aborted after {done_n}/{times}x (at=({act_x:.3f},{act_y:.3f},{act_z:.3f})): {dn.get('summary')}",
                dn,
            )
        if is_blk:
            contact_hits += 1
        last_z = act_z
        up_kw: dict[str, Any] = {"pitch": press_p}
        if idx == times - 1:
            up_kw["grip"] = "open"
        up = await session.dispatch_command(_fmt_goto(arm, (tx, ty, hover_z), up_kw))
        if _terminated(up):
            return up
        done_n += 1
    return {
        "status": "ok",
        "summary": f"Pressed ({tx:.3f},{ty:.3f}) {done_n}x with {arm} (contact={contact_hits}/{done_n}, z={last_z:.3f})",
        "abort_turn": False,
    }


async def _skill_push(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    arm = str(cmd.args["arm"])
    xyz, _, err = _resolve_target(session, {**cmd.args, "top": False})
    if err is not None or xyz is None:
        return _fail(f"push: {err}")
    x1, y1, _ = xyz
    x2, y2 = (float(cmd.args["to"][0]), float(cmd.args["to"][1]))
    tz = _table_z(session)
    pz = max(tz + 0.015, float(cmd.args.get("z", tz + 0.022)))
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 0.01:
        return _fail("push: target point too close to start (<1cm)")
    ux, uy = dx / dist, dy / dist
    bx, by = x1 - 0.06 * ux, y1 - 0.06 * uy

    hv = await session.dispatch_command(_fmt_goto(arm, (bx, by, pz + 0.07), {"pitch": 90.0, "grip": "close"}))
    if _terminated(hv):
        return hv
    if not _reached_close(session, arm, hv, (bx, by, pz + 0.07), tol_m=0.018):
        return _fail(f"push approach failed: {hv.get('summary')}", res=hv)
    dn = await session.dispatch_command(_fmt_goto(arm, (bx, by, pz), {"pitch": 90.0, "gentle": True}))
    if _terminated(dn):
        return dn
    ps = await session.dispatch_command(_fmt_goto(arm, (x2, y2, pz), {"pitch": 90.0, "contact": True, "gentle": True}))
    if _terminated(ps):
        return ps
    up = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, 0.08))
    if _terminated(up):
        return up
    return {"status": "ok", "summary": f"Pushed from ({x1:.3f},{y1:.3f}) to ({x2:.3f},{y2:.3f}) with {arm}", "abort_turn": False}


async def _skill_pour(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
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
    tz = _table_z(session)
    p_g = float(session._held_pitch_deg.get(arm, cur_p if cur_p <= 55.0 else 20.0))
    pitch = float(cmd.args.get("pitch", max(10.0, min(28.0, p_g if p_g <= 50.0 else 20.0))))
    above_m = float(session._held_above_m.get(arm, 0.085))
    hang_m = float(session._held_hang_m.get(arm, 0.10))
    views = len(thing.get("views") or ()) if thing is not None else 2
    spout_z = min(1.03, top_z + (0.065 if views >= 2 else 0.085))
    body_r = 0.045

    def _hand_pose(r_deg: float, cur_spout_z: float) -> tuple[float, float, float]:
        # Exact 3D Rodrigues rotation of the upright-at-grasp container axis around the pitched hand axis
        # (yaw=0 -> forward +y, +pitch tips nose toward -z, +roll tips top toward +x).
        # Anchors the spout directly over (tx, ty, cur_spout_z) while keeping vessel bottom+body clear of table.
        rr = math.radians(r_deg)
        pr = math.radians(pitch)
        pgr = math.radians(p_g)
        bx = math.cos(pgr) * math.sin(rr)
        by = math.cos(pgr) * math.cos(rr) * math.sin(pr) - math.sin(pgr) * math.cos(pr)
        bz = math.cos(pgr) * math.cos(rr) * math.cos(pr) + math.sin(pgr) * math.sin(pr)
        hx = tx - above_m * bx
        hy = ty - above_m * by
        min_z = tz + hang_m * max(0.0, bz) + body_r * abs(bx) + 0.06
        hz = min(1.05, max(cur_spout_z - above_m * bz, min_z))
        return (hx, hy, hz)

    px0 = tx - sign * max(0.06, min(0.11, 0.80 * above_m))
    py0 = ty + above_m * 0.20 * math.sin(math.radians(max(0.0, p_g)))
    pz0 = min(1.05, max(spout_z + 0.02, tz + hang_m + 0.055))

    async def _checked(stage: str, sub: RobotCommand) -> tuple[dict[str, Any], dict[str, Any] | None]:
        r = await session.dispatch_command(sub)
        if _terminated(r):
            return r, r
        if r.get("dropped") or _arm_state(session, arm).get("holding") is not True:
            session._held_hang_m.pop(arm, None)
            session._held_above_m.pop(arm, None)
            session._held_pitch_deg.pop(arm, None)
            return r, _fail(f"pour: dropped held container during {stage} ({r.get('summary')})", res=r)
        return r, None

    def _wait_cmd(steps: int) -> RobotCommand:
        samp = 2 if steps >= 30 else 1
        return RobotCommand("wait", {"steps": steps, "sample": samp}, f"wait {steps} sample={samp}")

    hv_xyz = (px0, py0, min(1.05, pz0 + 0.06))
    hv, bad = await _checked("hover", _fmt_goto(arm, hv_xyz, {"pitch": pitch, "yaw": 0.0, "roll": 0.0, "gentle": True}))
    if bad is not None:
        return bad
    if not _reached_close(session, arm, hv, hv_xyz, tol_m=0.022):
        return _fail(f"pour hover failed: {hv.get('summary')}", res=hv)
    _, bad = await _checked("lower", _fmt_goto(arm, (px0, py0, pz0), {"pitch": pitch, "yaw": 0.0, "roll": 0.0, "gentle": True}))
    if bad is not None:
        return bad

    # Stage wrist roll smoothly while pivoting about the spout over (tx, ty, spout_z).
    final_roll = 0.0
    last_xyz = (px0, py0, pz0)
    cur_spout_z = spout_z
    for ang, pause in ((55.0, 0), (100.0, 12), (138.0, wait_steps)):
        r_ang = sign * ang
        tgt_xyz = _hand_pose(r_ang, cur_spout_z)
        tr, bad = await _checked(f"tilt({r_ang:.0f})", _fmt_goto(arm, tgt_xyz, {"pitch": pitch, "yaw": 0.0, "roll": r_ang, "gentle": True}))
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
            cur_spout_z = min(1.04, cur_spout_z + 0.025)
        last_xyz = tgt_xyz
        if pause > 0:
            _, bad = await _checked(f"wait({pause})", _wait_cmd(pause))
            if bad is not None:
                return bad

    for r_back in (sign * 70.0, 0.0):
        if abs(final_roll) <= abs(r_back) + 5.0 and r_back != 0.0:
            continue
        bx_u, by_u, bz_u = (px0, py0, pz0) if r_back == 0.0 else _hand_pose(r_back, cur_spout_z)
        bz_u = min(1.05, max(bz_u, last_xyz[2] - 0.04))
        bk = await session.dispatch_command(_fmt_goto(arm, (bx_u, by_u, bz_u), {"pitch": pitch, "yaw": 0.0, "roll": r_back, "gentle": True}))
        if _terminated(bk):
            return bk
    up = await session.dispatch_command(_fmt_goto_by(arm, 0.0, 0.0, 0.07, gentle=True))
    if _terminated(up):
        return up
    return {"status": "ok", "summary": f"Poured into ({tx:.3f},{ty:.3f}) with {arm} (roll={final_roll:.0f}, wait={wait_steps})", "abort_turn": False}
