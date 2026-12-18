"""Headless Physical Safety Gate (allow / deny) and resettable KillSwitch wrapping Freefall."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from freefall.decide.base import Decider
from freefall.safety.killswitch import KillSwitch
from freefall.types import Frame

from .commands import RobotCommand
from .decider import action_risk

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
    x_bounds: tuple[float, float] = (-0.75, 0.75)
    y_bounds: tuple[float, float] = (-0.65, 0.55)
    z_max: float = 1.45
    max_step_dist_m: float = 0.65
    confirm_dist_m: float = 0.25
    confirm_dual_arm_m: float = 0.14
    max_wait_steps: int = 200
    confirm_drop_height_m: float = 0.04
    confirm_contact: bool = True
    risk_threshold: float = 0.6
    risk_timeout_s: float = 8.0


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
    1. Hard DENY rules (workspace fence, table collision floor, invalid wait, huge single jump).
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
            held = [a for a, info in arms.items() if info.get("holding") is True]
            if held and (cmd.args["arm"] == "both" or cmd.args["arm"] in held):
                return self._maybe_confirm(f"homing while holding object in {held}", "home_while_holding", mode)
            return SafetyVerdict("allow", "return arm(s) to home pose", "home_ok")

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
            min_z = p.table_z + p.min_z_margin
            if not (p.x_bounds[0] <= x <= p.x_bounds[1] and p.y_bounds[0] <= y <= p.y_bounds[1]):
                return SafetyVerdict(
                    "deny",
                    f"target ({x:.3f}, {y:.3f}, {z:.3f}) outside workspace XY {p.x_bounds} x {p.y_bounds}",
                    "workspace_xy",
                )
            if z < min_z:
                return SafetyVerdict(
                    "deny",
                    f"target z={z:.3f}m below table safety floor {min_z:.3f}m (table_z={p.table_z:.3f}m)",
                    "table_floor",
                )
            if z > p.z_max:
                return SafetyVerdict("deny", f"target z={z:.3f}m above ceiling {p.z_max:.3f}m", "workspace_z_max")

            arm_st = arms.get(arm) or {}
            cur = arm_st.get("at")
            dist = _dist(cur, (x, y, z)) if cur is not None else 0.0
            if dist > p.max_step_dist_m:
                return SafetyVerdict(
                    "deny",
                    f"single move distance {dist:.3f}m exceeds hard limit {p.max_step_dist_m:.2f}m",
                    "max_step_dist",
                )

            if cmd.args.get("contact") and p.confirm_contact:
                return self._maybe_confirm(f"{arm} goto with contact=True (forceful push/insert)", "contact_mode", mode)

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
