"""General closed-loop local manipulation skills and extensible SkillRegistry for RUA-Flow.

Each skill executes a short sequence of primitive `goto` / `grip` / `refine` / `scan` / `wait`
commands locally (zero extra Planner LLM round-trips), reusing the session's safety gate,
KillSwitch, EmbodimentProfile, IK fallback, and telemetry events. Zero privileged info is used:
all decisions rely strictly on measured Things and proprioception.
"""

from __future__ import annotations

from .articulated import (
    _execute_tool_axis_twist,
    _grasp_handle_with_bracket,
    _inspect_panel_handle_and_hinge,
    _skill_inspect_fixture,
    _skill_pull,
    _skill_swing,
    _skill_turn_knob,
)
from .contact import _skill_pour, _skill_press, _skill_push
from .pick_place import _skill_handoff, _skill_pick, _skill_place, _skill_rim_grasp_local
from .precision import _skill_align, _skill_insert
from .registry import (
    DEFAULT_SKILL_REGISTRY,
    SkillHandler,
    SkillParser,
    SkillRegistry,
    SkillSpec,
    execute_skill,
)

DEFAULT_SKILL_REGISTRY.register(
    "pick",
    _skill_pick,
    opt_in=True,
    description="Closed-loop pick with hover, descent, grasp, retry, lift",
    usage='pick {arm}<@T<id> or x y z or "obj"> [yaw=auto|deg] [pitch=90] [dz=...] [lift={lift}] [refine=auto] [thin=true]',
)
DEFAULT_SKILL_REGISTRY.register(
    "place",
    _skill_place,
    opt_in=True,
    description="Closed-loop place with obstacle clearance, transport, release, retract",
    usage="place {arm}<@T<id> or x y z> [top=true] [dx=0] [dy=0] [dz=...] [yaw=deg] [pitch=deg] [retract={retract}] [clear=true] [approach=auto|top|front|side]  # raw z = SUPPORT SURFACE height, NOT object top",
)
DEFAULT_SKILL_REGISTRY.register(
    "handoff",
    _skill_handoff,
    require_dual_arm=True,
    opt_in=True,
    description="Dual-arm relay via shared center",
    usage="handoff <from_arm> [x y]            # relay onto center {handoff_xy} and retract <from_arm> clear",
)
DEFAULT_SKILL_REGISTRY.register(
    "press",
    _skill_press,
    opt_in=True,
    description="Closed-loop button/key press with contact calibration",
    usage="press {arm}<@T<id> or x y z> [dir=down|forward|back|left|right] [depth={press_depth}] [times=1]",
)
DEFAULT_SKILL_REGISTRY.register(
    "push",
    _skill_push,
    opt_in=True,
    description="Closed-loop tabletop push from start to destination",
    usage="push {arm}<@T<id> or x y z> to <x2> <y2> [z=...]",
)
DEFAULT_SKILL_REGISTRY.register(
    "pull",
    _skill_pull,
    opt_in=True,
    description="Closed-loop prismatic drawer/rack/handle pull with multi-view handle localization",
    usage="pull {arm}<@T<id> or x y z> [dist=0.18] [dir=auto|back|forward|left|right|up] [pitch=auto]",
)
DEFAULT_SKILL_REGISTRY.register(
    "swing",
    _skill_swing,
    opt_in=True,
    description="Closed-loop revolute door/lid/lever swing with auto hinge-axis estimation",
    usage="swing {arm}<@T<id> or x y z> [hinge=auto|hx,hy,hz] [angle=<deg>] [axis=auto|0,0,1] [mode=push|pull]",
)
DEFAULT_SKILL_REGISTRY.register(
    "turn_knob",
    _skill_turn_knob,
    opt_in=True,
    description="Closed-loop gimbal-lock-free rotary knob/bolt twist or faucet lever sweep",
    usage="turn_knob {arm}<@T<id> or x y z> [angle=90] [pitch=90] [radius=0] [dir=cw|ccw]  # supports multi-stroke yaw ratcheting at pitch=90",
)
DEFAULT_SKILL_REGISTRY.register(
    "align",
    _skill_align,
    opt_in=True,
    description="Closed-loop millimeter wrist-camera visual-servo alignment",
    usage='align {arm}<@T<id> or x y z> [query="..."] [z=<plane_z>] [height=0.08] [pitch=90] [tol_mm=2.5]  # closed-loop wrist-camera mm visual servoing',
)
DEFAULT_SKILL_REGISTRY.register(
    "insert",
    _skill_insert,
    opt_in=True,
    description="Closed-loop millimeter visual-servo + spiral peg-in-hole insertion",
    usage='insert {arm}<@T<id> or x y z> [query="..."] [z=<plane_z>] [depth=0.03] [pitch=90] [twist=0] [search_r_mm=12] [release=true]  # mm visual-servo align + spiral peg-in-hole insertion',
)
DEFAULT_SKILL_REGISTRY.register(
    "pour",
    _skill_pour,
    opt_in=True,
    description="Closed-loop spout-pivoting wrist-roll pour",
    usage="pour {arm}<@T<id> or x y z> [wait=55] [side=auto|left|right]",
)
DEFAULT_SKILL_REGISTRY.register(
    "inspect_fixture",
    _skill_inspect_fixture,
    mutating=False,
    opt_in=True,
    description="Multi-view fixture normal, handle 3D, and hinge-axis estimation",
    usage="inspect_fixture {arm}<@T<id> or x y z> [mode=pull|push]  # multi-view handle + hinge axis probe",
)

SKILL_VERBS = DEFAULT_SKILL_REGISTRY.verbs()

__all__ = [
    "DEFAULT_SKILL_REGISTRY",
    "SKILL_VERBS",
    "SkillHandler",
    "SkillParser",
    "SkillRegistry",
    "SkillSpec",
    "execute_skill",
    "_execute_tool_axis_twist",
    "_grasp_handle_with_bracket",
    "_inspect_panel_handle_and_hinge",
    "_skill_align",
    "_skill_handoff",
    "_skill_insert",
    "_skill_inspect_fixture",
    "_skill_pick",
    "_skill_place",
    "_skill_pour",
    "_skill_press",
    "_skill_pull",
    "_skill_push",
    "_skill_rim_grasp_local",
    "_skill_swing",
    "_skill_turn_knob",
]
