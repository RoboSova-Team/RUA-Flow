"""Headless Physical Safety Gate (allow / deny) and resettable KillSwitch wrapping Freefall."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from ._vendor.freefall.decide.base import Decider
from ._vendor.freefall.safety.killswitch import KillSwitch
from ._vendor.freefall.types import Frame

from .commands import RobotCommand
from .decider import action_risk
from .geometry import arc_extrema
from .profiles import EmbodimentProfile

DecisionKind = Literal["allow", "deny"]


class MotionInterrupted(RuntimeError):
    """Raised inside InterruptibleBridge.act() when the KillSwitch fires mid-trajectory."""


class RobotKillSwitch:
    """Resettable KillSwitch wrapping Freefall so a robot session can stop mid-trajectory and resume."""

    def __init__(self) -> None:
        self._ks = KillSwitch()

    def trigger(self, reason: str) -> None:
        self._ks.trigger(reason)

    @property
    def stopped(self) -> bool:
        return self._ks.stopped

    @property
    def reason(self) -> str | None:
        return self._ks.reason

    def reset(self) -> None:
        self._ks = KillSwitch()


@dataclass
class SafetyPolicy:
    # Defaults mirror HexaShell hexashell/world.py (RoboDojo dual ARX X5)
    table_z: float = 0.765
    min_z_margin: float = -0.015
    min_z_override: float | None = None
    x_bounds: tuple[float, float] | None = (-0.75, 0.75)
    y_bounds: tuple[float, float] | None = (-0.65, 0.55)
    z_max: float = 1.45
    max_step_dist_m: float = 0.65
    max_drive_m: float = 4.0
    confirm_dist_m: float = 0.25
    confirm_dual_arm_m: float = 0.14
    max_wait_steps: int = 200
    confirm_drop_height_m: float = 0.04
    confirm_contact: bool = True
    has_dual_arm: bool = True
    has_mobile_base: bool = False
    risk_threshold: float = 0.6
    risk_timeout_s: float = 8.0

    @classmethod
    def from_profile(cls, profile: EmbodimentProfile) -> SafetyPolicy:
        tz = float(profile.table_z) if profile.table_z is not None else float(profile.min_z)
        return cls(
            table_z=tz,
            min_z_margin=-0.015,
            min_z_override=float(profile.min_z),
            x_bounds=profile.x_bounds,
            y_bounds=profile.y_bounds,
            z_max=float(profile.max_z),
            max_step_dist_m=float(profile.max_step_dist_m),
            max_drive_m=float(profile.max_drive_m),
            max_wait_steps=int(profile.max_wait_steps),
            has_dual_arm=bool(profile.has_dual_arm),
            has_mobile_base=bool(profile.has_mobile_base),
        )

    @property
    def floor_z(self) -> float:
        if self.min_z_override is not None:
            return float(self.min_z_override)
        return float(self.table_z + self.min_z_margin)


@dataclass
class SafetyVerdict:
    kind: DecisionKind
    reason: str
    rule: str
    risk_score: float | None = None
    dry_run_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "reason": self.reason,
            "rule": self.rule,
            "risk_score": self.risk_score,
            "dry_run_note": self.dry_run_note,
        }


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


class RobotSafetyGate:
    """Evaluates every RobotCommand before execution.

    Headless order:
    1. Hard DENY rules (workspace fence, floor/ceiling, invalid wait/drive/arc, huge single jump).
    2. Soft physical warning rules (high release, contact=True, large move, dual-arm proximity)
       are logged as non-blocking `allow` (`<rule>_flagged`) so headless eval never stalls.
    3. Optional Decider risk score (for `goto` and `grip`) with timeout and fallback.
    """

    def __init__(self, policy: SafetyPolicy | None = None) -> None:
        self.policy = policy or SafetyPolicy()

    async def _score_risk(
        self,
        cmd: RobotCommand,
        q_state: dict[str, Any],
        decider: Decider | None,
        images: Sequence[Frame],
        mode: str,
        ok_reason: str,
        ok_rule: str,
        target_label: str | None = None,
    ) -> SafetyVerdict:
        if decider is None:
            return SafetyVerdict("allow", ok_reason, ok_rule)
        p = self.policy
        levels = 5
        desc = cmd.describe() if not target_label else f"{cmd.describe()} (target object: {target_label})"
        q_state = {**q_state, "command": desc}
        if target_label:
            q_state["target_label"] = target_label
        try:
            answers = await asyncio.wait_for(
                decider.decide([action_risk(levels)], text=desc, images=images, state=q_state),
                timeout=p.risk_timeout_s,
            )
            if answers and answers[0].score is not None:
                norm = float(answers[0].score) / (levels - 1)
                if norm >= p.risk_threshold:
                    return self._maybe_confirm(
                        f"decider ({decider.name}) flagged risk {norm:.2f} >= {p.risk_threshold:.2f}",
                        "decider_risk",
                        mode,
                        risk_score=round(norm, 3),
                    )
                return SafetyVerdict("allow", ok_reason, ok_rule, risk_score=round(norm, 3))
        except Exception as exc:
            return SafetyVerdict("allow", f"{ok_reason}; decider skipped ({exc})", f"{ok_rule}_fallback")
        return SafetyVerdict("allow", ok_reason, ok_rule)

    def _workspace_denial(
        self, xyz: Sequence[float], margin: float = 0.0, *, extra_xy: float = 0.0,
    ) -> SafetyVerdict | None:
        p = self.policy
        x, y, z = map(float, xyz)
        if not all(math.isfinite(v) for v in (x, y, z)):
            return SafetyVerdict("deny", "non-finite motion target", "invalid_xyz")
        xy_margin = margin + extra_xy
        for value, bounds in ((x, p.x_bounds), (y, p.y_bounds)):
            if bounds is not None and not bounds[0] + xy_margin <= value <= bounds[1] - xy_margin:
                return SafetyVerdict("deny", f"target ({x:.3f}, {y:.3f}, {z:.3f}) outside workspace XY "
                                     f"{p.x_bounds} x {p.y_bounds}", "workspace_xy")
        if z - margin < p.floor_z:
            return SafetyVerdict("deny", f"target z={z:.3f}m violates safety floor {p.floor_z:.3f}m "
                                 f"(table_z={p.table_z:.3f}m)", "table_floor")
        if z + margin > p.z_max:
            return SafetyVerdict("deny", f"target z={z:.3f}m violates ceiling {p.z_max:.3f}m", "workspace_z_max")
        return None

    def _check_drive(self, args: dict[str, Any], state: dict[str, Any]) -> SafetyVerdict:
        p = self.policy
        if not p.has_mobile_base:
            return SafetyVerdict("deny", "drive denied on fixed-base robot", "no_mobile_base")
        fwd, left, turn = (float(args.get(k, 0.0)) for k in ("forward", "left", "turn"))
        if not all(math.isfinite(v) for v in (fwd, left, turn, float(args.get("heading", 0.0)))):
            return SafetyVerdict("deny", "non-finite drive parameter", "drive_bounds")
        if abs(turn) > 360.0:
            return SafetyVerdict("deny", f"drive turn {turn:.1f} deg exceeds +-360", "drive_turn")
        if ("to" in args or "heading" in args) and (fwd or left or turn or "about" in args):
            return SafetyVerdict("deny", "cannot mix absolute and relative drive modes", "drive_mode")
        distance = math.hypot(fwd, left)
        if "to" in args or "about" in args:
            base = state.get("base")
            point = args.get("to", args.get("about"))
            if not all(isinstance(pt, (tuple, list)) and len(pt) >= 2
                       and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pt[:2])
                       for pt in (base, point)):
                return SafetyVerdict("deny", "drive requires current base and resolved XY", "drive_pose")
            distance = math.dist(base[:2], point[:2])
            if "about" in args:
                if fwd or left or not 0.0 < abs(turn) < 180.0:
                    return SafetyVerdict("deny", "drive about requires only a nonzero turn below 180 degrees", "drive_mode")
                distance *= abs(math.radians(turn))
        if not math.isfinite(distance) or distance > p.max_drive_m:
            return SafetyVerdict("deny", f"drive distance {distance:.2f}m exceeds {p.max_drive_m:.1f}m", "drive_bounds")
        return SafetyVerdict("allow", "mobile base drive within bounds", "drive_ok")

    def _check_arc(self, cmd: RobotCommand, start: Any, center: Any) -> SafetyVerdict:
        angle = float(cmd.args.get("angle") or 0.0)
        if not 0.0 < abs(angle) <= 180.0:
            return SafetyVerdict("deny", f"{cmd.verb} angle must be nonzero and within +/-180", "arc_angle")
        margin = 0.0
        if cmd.verb == "push_arc":
            margin = float(cmd.args.get("press", 0.03))
            if not 0.01 <= margin <= 0.05 or not 0 <= float(cmd.args.get("tilt", 25)) <= 60:
                return SafetyVerdict("deny", "push_arc requires press=0.01..0.05 and tilt=0..60", "arc_push")
        try:
            length, points = arc_extrema(start, center, cmd.args.get("axis", (0, 0, 1)), angle)
        except (TypeError, ValueError) as exc:
            return SafetyVerdict("deny", str(exc), "arc_geometry")
        if not math.isfinite(length) or length + margin > self.policy.max_step_dist_m:
            return SafetyVerdict("deny", f"{cmd.verb} sweep exceeds motion limit", "max_step_dist")
        for pt in points:
            denial = self._workspace_denial(pt, margin)
            if denial is not None:
                return denial
        return SafetyVerdict("allow", f"{cmd.verb} {angle:.1f} deg", f"{cmd.verb}_ok")

    def _check_rim(self, cmd: RobotCommand, arm: dict[str, Any], pinch: Any) -> SafetyVerdict:
        if arm.get("holding") is True:
            return SafetyVerdict("deny", "rim_pick: arm is already holding an object", "already_holding")
        if pinch is None or arm.get("at") is None:
            return SafetyVerdict("deny", "rim_pick requires a resolved pinch and current pose", "unresolved_target")
        lift = float(cmd.args.get("lift", 0.10))
        if not 0 <= lift <= 0.25:
            return SafetyVerdict("deny", "rim_pick lift must be in 0..0.25m", "rim_lift")
        x, y, z = pinch
        # HexaShell approaches from 10 cm above the pinch and may retry 7 mm farther out.
        retry_xy = 0.007 if float(cmd.args.get("inset", 0.012)) >= 0.011 else 0.0
        prev = arm["at"]
        for target in ((x, y, z + 0.10), pinch, (x, y, z + lift)):
            denial = self._workspace_denial(target, extra_xy=retry_xy)
            if denial is not None:
                return denial
            distance = math.dist(prev, target)
            if not math.isfinite(distance) or distance > self.policy.max_step_dist_m:
                return SafetyVerdict("deny", "rim_pick leg exceeds motion limit", "max_step_dist")
            prev = target
        return SafetyVerdict("allow", "rim_pick within bounds", "rim_pick_ok")

    async def check(
        self,
        cmd: RobotCommand,
        *,
        state: dict[str, Any],
        resolved_xyz: tuple[float, float, float] | None = None,
        decider: Decider | None = None,
        images: Sequence[Frame] = (),
        mode: str = "dry-run",
        target_label: str | None = None,
    ) -> SafetyVerdict:
        p = self.policy
        if not cmd.mutating:
            return SafetyVerdict("allow", "read-only command", "readonly")

        if cmd.verb == "wait":
            steps = int(cmd.args["steps"])
            if not (1 <= steps <= p.max_wait_steps):
                return SafetyVerdict("deny", f"wait {steps} exceeds 1..{p.max_wait_steps}", "wait_bounds")
            return SafetyVerdict("allow", f"hold still for {steps} steps", "wait_ok")

        arms = state.get("arms") or {}
        if cmd.verb == "home":
            arm = cmd.args["arm"]
            targets = list(arms.keys()) if arm == "both" else [arm]
            held = [a for a in targets if (arms.get(a) or {}).get("holding") is True]
            if held:
                return self._maybe_confirm(f"homing while holding object in {held}", "home_while_holding", mode)
            return SafetyVerdict("allow", "return arm(s) to home pose", "home_ok")

        if cmd.verb == "drive":
            return self._check_drive(cmd.args, state)

        if cmd.verb in ("arc", "push_arc"):
            start = (arms.get(cmd.args["arm"]) or {}).get("at")
            return self._check_arc(cmd, start, resolved_xyz or cmd.args.get("center"))

        if cmd.verb == "rim_pick":
            return self._check_rim(cmd, arms.get(cmd.args["arm"]) or {}, resolved_xyz)

        if cmd.verb == "grip":
            arm = cmd.args["arm"]
            opening = cmd.args["opening"]
            arm_st = arms.get(arm) or {}
            at = arm_st.get("at") or (0.0, 0.0, p.table_z)
            is_open = opening == "open" or (isinstance(opening, (int, float)) and opening > 0.35)
            height = float(at[2]) - p.table_z
            if is_open and arm_st.get("holding") is True and height > p.confirm_drop_height_m:
                return self._maybe_confirm(
                    f"opening {arm} gripper while holding an object {height * 100:.1f} cm above table",
                    "release_while_holding",
                    mode,
                )
            q_state = {
                "verb": cmd.verb,
                "command": cmd.describe(),
                "holding": arm_st.get("holding"),
                "height_above_table_m": round(height, 3),
                "release_while_holding": bool(is_open and arm_st.get("holding") is True),
            }
            return await self._score_risk(cmd, q_state, decider, images, mode, f"set {arm} gripper to {opening}", "grip_ok")

        if cmd.verb == "goto":
            arm = cmd.args["arm"]
            if resolved_xyz is None:
                return SafetyVerdict("deny", "goto target could not be resolved to 3D xyz", "unresolved_target")
            x, y, z = (float(v) for v in resolved_xyz)
            denial = self._workspace_denial(resolved_xyz)
            if denial is not None:
                return denial

            arm_st = arms.get(arm) or {}
            cur = arm_st.get("at")
            if cur is None:
                return SafetyVerdict("deny", "goto requires a current arm pose", "unresolved_pose")
            dist = math.dist(cur, (x, y, z))
            if not math.isfinite(dist) or dist > p.max_step_dist_m:
                return SafetyVerdict(
                    "deny",
                    f"single move distance {dist:.3f}m exceeds hard limit {p.max_step_dist_m:.2f}m",
                    "max_step_dist",
                )

            if cmd.args.get("contact") and p.confirm_contact:
                return self._maybe_confirm(f"{arm} goto with contact=True (forceful push/insert)", "contact_mode", mode)

            if p.has_dual_arm:
                other = "right" if arm == "left" else "left"
                other_at = (arms.get(other) or {}).get("at")
                if other_at is not None:
                    sep = _dist((x, y, z), other_at)
                    if sep < p.confirm_dual_arm_m:
                        return self._maybe_confirm(
                            f"{arm} target is {sep * 100:.1f} cm from {other} arm (< {p.confirm_dual_arm_m * 100:.0f} cm)",
                            "dual_arm_proximity",
                            mode,
                        )

            if dist > p.confirm_dist_m:
                return self._maybe_confirm(
                    f"large {arm} move ({dist * 100:.1f} cm > {p.confirm_dist_m * 100:.0f} cm)",
                    "large_move",
                    mode,
                )

            grip = cmd.args.get("grip")
            is_open = grip == "open" or (isinstance(grip, (int, float)) and grip > 0.35)
            if is_open and arm_st.get("holding") is True:
                return self._maybe_confirm(f"{arm} moving while opening gripper on held object", "release_in_motion", mode)

            q_state = {
                "verb": cmd.verb,
                "command": cmd.describe(),
                "move_dist_m": round(dist, 3),
                "contact": bool(cmd.args.get("contact")),
                "holding": arm_st.get("holding"),
                "release_while_holding": bool(is_open and arm_st.get("holding") is True),
            }
            return await self._score_risk(
                cmd, q_state, decider, images, mode, f"within fence ({dist * 100:.1f} cm)", "goto_ok", target_label=target_label
            )

        return SafetyVerdict("deny", f"unhandled mutating verb {cmd.verb!r}", "unknown")

    def _maybe_confirm(self, reason: str, rule: str, mode: str, risk_score: float | None = None) -> SafetyVerdict:
        return SafetyVerdict("allow", f"{reason} (non-blocking)", f"{rule}_flagged", risk_score=risk_score)
