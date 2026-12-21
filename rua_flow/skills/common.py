"""Shared helper primitives for closed-loop RUA-Flow manipulation skills."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from ..commands import RobotCommand
from ..profiles import EmbodimentProfile

if TYPE_CHECKING:
    from ..session import RUASession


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
    if session.profile.table_z is not None:
        return float(session.profile.table_z)
    return float(session.gate.policy.table_z)


def _shoulder_z(session: RUASession) -> float:
    """Approximate arm shoulder mount height in world Z, derived from EmbodimentProfile."""
    prof = session.profile
    if prof.shoulder_z is not None:
        return float(prof.shoulder_z)
    return _table_z(session) + 0.30


def _counter_lip_z(session: RUASession) -> float:
    """Approximate height below which fixtures sit underneath an overhanging work surface."""
    tz = _table_z(session)
    if session.profile.has_mobile_base and tz < 0.25:
        return _shoulder_z(session) - 0.10
    return tz - 0.04


def _floor_z(session: RUASession) -> float:
    return float(session.gate.policy.floor_z)


def _ceiling_z(session: RUASession) -> float:
    return float(session.gate.policy.z_max)


def _fmt_goto(
    arm: str,
    xyz: tuple[float, float, float],
    kw: dict[str, Any],
    *,
    profile: EmbodimentProfile | None = None,
) -> RobotCommand:
    rx, ry, rz = (round(float(v), 4) for v in xyz)
    clean_kw = dict(kw)
    if profile is not None:
        if not profile.supports_contact_flag:
            clean_kw.pop("contact", None)
        if not profile.supports_path_mode:
            clean_kw.pop("path", None)
    args: dict[str, Any] = {"arm": arm, "xyz": (rx, ry, rz), **clean_kw}
    prefix = "goto" if (profile is not None and profile.is_single_arm) else f"goto {arm}"
    parts = [f"{prefix} {rx:.3f} {ry:.3f} {rz:.3f}"]
    for k in ("pitch", "yaw", "roll"):
        if k in clean_kw and clean_kw[k] is not None:
            parts.append(f"{k}={float(clean_kw[k]):.0f}")
    if clean_kw.get("grip") is not None:
        parts.append(f"grip={clean_kw['grip']}")
    if clean_kw.get("gentle"):
        parts.append("gentle=true")
    if clean_kw.get("contact"):
        parts.append("contact=true")
    if clean_kw.get("path"):
        parts.append(f"path={clean_kw['path']}")
    return RobotCommand("goto", args, " ".join(parts))


def _fmt_goto_by(
    arm: str,
    dx: float,
    dy: float,
    dz: float,
    *,
    profile: EmbodimentProfile | None = None,
    **kw: Any,
) -> RobotCommand:
    clean_kw = dict(kw)
    if profile is not None:
        if not profile.supports_contact_flag:
            clean_kw.pop("contact", None)
        if not profile.supports_path_mode:
            clean_kw.pop("path", None)
    args: dict[str, Any] = {"arm": arm, "by": (round(dx, 4), round(dy, 4), round(dz, 4)), **clean_kw}
    prefix = "goto by" if (profile is not None and profile.is_single_arm) else f"goto {arm} by"
    parts = [f"{prefix} {dx:.3f} {dy:.3f} {dz:.3f}"]
    if clean_kw.get("gentle"):
        parts.append("gentle=true")
    if clean_kw.get("contact"):
        parts.append("contact=true")
    if clean_kw.get("grip") is not None:
        parts.append(f"grip={clean_kw['grip']}")
    return RobotCommand("goto", args, " ".join(parts))


def _fmt_grip(arm: str, opening: Any, *, profile: EmbodimentProfile | None = None) -> RobotCommand:
    raw = f"grip {opening}" if (profile is not None and profile.is_single_arm) else f"grip {arm} {opening}"
    return RobotCommand("grip", {"arm": arm, "opening": opening}, raw)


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
    prof = session.profile
    if not prof.has_dual_arm:
        return None
    other = "right" if arm == "left" else "left"
    ost = _arm_state(session, other)
    if ost.get("holding") is True:
        return None
    oat = ost.get("at")
    if oat is None:
        return None
    if _dist3(oat, target_xyz) >= min_sep_m and math.hypot(float(oat[0]) - target_xyz[0], float(oat[1]) - target_xyz[1]) >= min_sep_m:
        return None
    cx = float(prof.clear_x.get(other, -0.32 if other == "left" else 0.32))
    yr = prof.clear_y_range or (-0.32, -0.14)
    cy = max(yr[0], min(yr[1], float(oat[1])))
    tz = _table_z(session)
    cz = min(_ceiling_z(session) - 0.05, tz + prof.clear_z_above_table)
    res = await session.dispatch_command(_fmt_goto(other, (cx, cy, cz), {"pitch": 60.0}, profile=prof))
    if _terminated(res):
        return res
    return None


def _resolve_target(
    session: RUASession, args: dict[str, Any], *, allow_stale: bool = False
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
    if (not allow_stale) and "stale" in (thing.get("flags") or ()):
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


def _is_reach_refusal(res: dict[str, Any]) -> bool:
    low = str(res.get("summary") or "").lower()
    return (
        "not executed" in low
        or "out of reach" in low
        or "gets within" in low
        or "stretched" in low
        or "from home" in low
        or "no pose of the arm" in low
    )


async def _ensure_reachable_stance(
    session: RUASession,
    target_xyz: tuple[float, float, float],
    *,
    holding: bool = False,
    force: bool = False,
    face_normal: tuple[float, float] | None = None,
) -> dict[str, Any] | None:
    """On mobile-base robots, position the base using 3D-sphere shoulder reach and optional fixture-normal alignment."""
    prof = session.profile
    if not prof.has_mobile_base:
        return None
    st = session.backend.state_snapshot()
    base = st.get("base")
    if base is None or len(base) < 2:
        return None
    bx, by = float(base[0]), float(base[1])
    hdg_deg = float(st.get("heading") or 0.0)
    hdg = math.radians(hdg_deg)
    tx, ty = float(target_xyz[0]), float(target_xyz[1])
    tz_t = float(target_xyz[2]) if len(target_xyz) >= 3 else 1.0
    dx, dy = tx - bx, ty - by
    dist = math.hypot(dx, dy)
    if dist < 0.05:
        return None
    ahead = dx * math.cos(hdg) + dy * math.sin(hdg)
    aside = -dx * math.sin(hdg) + dy * math.cos(hdg)
    ang_deg = math.degrees(math.atan2(aside, ahead))

    sh_z = _shoulder_z(session)
    is_below_counter = tz_t < _counter_lip_z(session)
    is_elevated = tz_t > sh_z + 0.29
    # 3D spherical shoulder-reach standoff: elevated targets need closer horizontal base stance so elbow does not lock straight
    if is_below_counter:
        stand = max(float(prof.ideal_stand_dist_m or 0.42), 0.60)
    elif is_elevated:
        dz_sh = tz_t - sh_z
        r_xy = math.sqrt(max(0.10, 0.68 * 0.68 - dz_sh * dz_sh))
        stand = max(0.32, min(0.42, r_xy - 0.06))
    else:
        stand = float(prof.ideal_stand_dist_m or 0.44)

    desired_ang = ang_deg
    if face_normal is not None and math.hypot(face_normal[0], face_normal[1]) > 0.5:
        des_hdg = math.degrees(math.atan2(-float(face_normal[1]), -float(face_normal[0])))
        desired_ang = (des_hdg - hdg_deg + 180.0) % 360.0 - 180.0

    need_drive = (
        force
        or dist > (0.62 if is_elevated else 0.78)
        or abs(desired_ang) > (38.0 if face_normal is not None else 62.0)
        or ahead < (0.50 if is_below_counter else 0.08)
        or (is_elevated and abs(aside) > 0.25)
    )
    if not need_drive:
        return None

    turn_thresh = 30.0 if face_normal is not None else 45.0
    if abs(desired_ang) > turn_thresh and not holding:
        turn_deg = max(-110.0, min(110.0, round(desired_ang, 1)))
        dr = await session.dispatch_command(
            RobotCommand("drive", {"turn": turn_deg}, f"drive turn={turn_deg:.1f}")
        )
        if _terminated(dr):
            return dr
        if dr.get("status") != "ok" and "blocked" in str(dr.get("summary") or "").lower():
            # Base corner wedged against counter/island while rotating — back up 22cm into clear aisle and retry turn!
            bk = await session.dispatch_command(RobotCommand("drive", {"forward": -0.22}, "drive forward=-0.220"))
            if _terminated(bk):
                return bk
            dr2 = await session.dispatch_command(
                RobotCommand("drive", {"turn": turn_deg}, f"drive turn={turn_deg:.1f}")
            )
            if _terminated(dr2):
                return dr2
        st = session.backend.state_snapshot()
        base = st.get("base") or [bx, by]
        bx, by = float(base[0]), float(base[1])
        hdg = math.radians(float(st.get("heading") or 0.0))
        dx, dy = tx - bx, ty - by
        ahead = dx * math.cos(hdg) + dy * math.sin(hdg)
        aside = -dx * math.sin(hdg) + dy * math.cos(hdg)

    step_fwd = max(-0.36 if is_below_counter else -0.22, min(0.45, ahead - stand))
    step_left = max(-0.55, min(0.55, aside))
    if math.hypot(step_fwd, step_left) >= 0.07:
        d_args: dict[str, Any] = {}
        parts: list[str] = []
        if abs(step_fwd) >= 0.04:
            d_args["forward"] = round(step_fwd, 3)
            parts.append(f"forward={step_fwd:.3f}")
        if abs(step_left) >= 0.04:
            d_args["left"] = round(step_left, 3)
            parts.append(f"left={step_left:.3f}")
        if d_args:
            dr = await session.dispatch_command(RobotCommand("drive", d_args, "drive " + " ".join(parts)))
            if _terminated(dr):
                return dr
    return None


def _fmt_home(arm: str, *, profile: EmbodimentProfile | None = None) -> RobotCommand:
    raw = "home" if (profile is not None and profile.is_single_arm) else f"home {arm}"
    return RobotCommand("home", {"arm": arm}, raw)


def _is_generic_panel(thing: dict[str, Any]) -> bool:
    sz = thing.get("size")
    return sz is not None and len(sz) >= 3 and max(float(v) for v in sz[:3]) >= 0.16
