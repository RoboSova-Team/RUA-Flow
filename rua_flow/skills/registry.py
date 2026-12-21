"""Extensible SkillRegistry and dispatch runner for RUA-Flow closed-loop skills."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable

if TYPE_CHECKING:
    from ..commands import RobotCommand
    from ..profiles import EmbodimentProfile
    from ..session import RUASession

SkillHandler = Callable[["RUASession", "RobotCommand"], Awaitable[dict[str, Any]]]
SkillParser = Callable[[list[str], "EmbodimentProfile", str], "RobotCommand"]


@dataclass(frozen=True)
class SkillSpec:
    verb: str
    handler: SkillHandler
    require_dual_arm: bool = False
    require_mobile_base: bool = False
    description: str = ""
    usage: str = ""
    mutating: bool = True
    opt_in: bool = False
    parser: SkillParser | None = None

    def format_usage(self, profile: EmbodimentProfile) -> str:
        arm_tok = "" if profile.is_single_arm else "<arm> "
        if not self.usage:
            desc = f"  # {self.description}" if self.description else ""
            return f"{self.verb} {arm_tok}<@T<id> or x y z>{desc}"
        hx, hy = profile.handoff_xy or (0.0, -0.15)
        press_depth = 0.014 if profile.name == "robodojo" else 0.04
        return self.usage.format(
            arm=arm_tok,
            lift=f"{profile.pick_lift_m:.2f}",
            retract=f"{profile.place_retract_m:.2f}",
            handoff_xy=f"({hx:.2f},{hy:.2f})",
            press_depth=f"{press_depth:.3g}",
            table_z=f"{profile.table_z:.3f}" if profile.table_z is not None else "surface_z",
        )


class SkillRegistry:
    """Extensible registry mapping skill verbs to capability-gated async handlers."""

    def __init__(self) -> None:
        self._specs: dict[str, SkillSpec] = {}

    def register(
        self,
        verb: str,
        handler: SkillHandler,
        *,
        require_dual_arm: bool = False,
        require_mobile_base: bool = False,
        description: str = "",
        usage: str = "",
        mutating: bool = True,
        opt_in: bool = False,
        parser: SkillParser | None = None,
    ) -> None:
        key = verb.strip().lower()
        self._specs[key] = SkillSpec(
            verb=key,
            handler=handler,
            require_dual_arm=require_dual_arm,
            require_mobile_base=require_mobile_base,
            description=description,
            usage=usage,
            mutating=mutating,
            opt_in=opt_in,
            parser=parser,
        )

    def unregister(self, verb: str) -> bool:
        return self._specs.pop(verb.strip().lower(), None) is not None

    def get(self, verb: str) -> SkillSpec | None:
        return self._specs.get(verb.strip().lower())

    def specs(self) -> tuple[SkillSpec, ...]:
        return tuple(self._specs.values())

    def verbs(self) -> frozenset[str]:
        return frozenset(self._specs.keys())

    def mutating_verbs(self) -> frozenset[str]:
        return frozenset(k for k, s in self._specs.items() if s.mutating)

    def is_supported(self, verb: str, profile: EmbodimentProfile) -> bool:
        spec = self.get(verb)
        if spec is None:
            return False
        if spec.require_dual_arm and not profile.has_dual_arm:
            return False
        if spec.require_mobile_base and not profile.has_mobile_base:
            return False
        if spec.opt_in:
            return spec.verb in profile.enabled_skills
        return True

    def supported_specs(self, profile: EmbodimentProfile) -> list[SkillSpec]:
        return [spec for spec in self._specs.values() if self.is_supported(spec.verb, profile)]


DEFAULT_SKILL_REGISTRY = SkillRegistry()


async def execute_skill(session: RUASession, cmd: RobotCommand) -> dict[str, Any]:
    """Execute one high-level closed-loop skill command via `session.dispatch_command`."""
    if session.kill_switch.stopped:
        return {
            "status": "stopped",
            "summary": f"KillSwitch active: {session.kill_switch.reason}",
            "interrupted": True,
            "abort_turn": True,
        }
    spec = DEFAULT_SKILL_REGISTRY.get(cmd.verb)
    if spec is None:
        return {"status": "failed", "summary": f"unknown skill {cmd.verb!r}", "abort_turn": True}
    if not DEFAULT_SKILL_REGISTRY.is_supported(cmd.verb, session.profile):
        return {
            "status": "failed",
            "summary": f"skill {cmd.verb!r} is not supported on {session.profile.name}",
            "abort_turn": True,
        }
    t0 = time.perf_counter()
    step0 = int(session.backend.state_snapshot().get("step") or 0)
    session.emit("skill.start", {"command": cmd.describe(), "verb": cmd.verb, "args": {k: str(v) for k, v in cmd.args.items()}})
    res = await spec.handler(session, cmd)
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
