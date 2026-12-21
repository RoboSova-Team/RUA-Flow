"""Embodiment & benchmark capability profiles for RUA-Flow.

Centralizes robot geometry, camera topology, coordinate conventions, workspace safety limits,
and supported action capabilities so core planning, streaming execution, safety gating, and
closed-loop skills generalize cleanly across diverse benchmarks without scattered hardcoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class EmbodimentProfile:
    """Declarative physical & capability contract for a robot/simulator bench."""

    name: str
    display_name: str
    arms: tuple[str, ...]
    default_arm: str
    cameras: tuple[str, ...]
    overview_cams: tuple[str, ...]
    wrist_cams: dict[str, str] = field(default_factory=dict)
    camera_aliases: dict[str, str] = field(default_factory=dict)

    # Workspace & physical geometry (table_z may be refined dynamically at episode open)
    table_z: float | None = 0.765
    min_z: float = 0.750
    max_z: float = 1.45
    x_bounds: tuple[float, float] | None = (-0.75, 0.75)
    y_bounds: tuple[float, float] | None = (-0.65, 0.55)
    max_step_dist_m: float = 0.65
    max_wait_steps: int = 200
    max_drive_m: float = 4.0
    max_grip_width_m: float = 0.089
    skill_max_width_m: float = 0.085

    # Relative clearances & optional embodiment-specific Z envelopes for closed-loop skills
    carry_clearance_m: float = 0.14
    max_carry_above_surface_m: float = 0.28
    clear_z_above_table: float = 0.185
    hover_cap_z: float | None = None
    hover_margin_m: float = 0.075
    carry_floor_z: float | None = None
    press_floor_offset_m: float = 0.004
    press_clear_retract_m: float = 0.18
    pour_ceil_z: float | None = None
    shallow_pick_min_clear_m: float = 0.003
    swing_fallback_min_z_above_table: float = 0.075
    swing_fallback_holding_min_z_above_table: float = 0.115
    wrist_steep_pitch_compat: bool = False
    arm_reach_m: float = 0.85
    shoulder_z: float | None = None
    ideal_stand_dist_m: float = 0.50
    gentle_speed_mps: float | None = None
    min_speed_mps: float = 0.01
    place_retract_m: float = 0.10
    pick_lift_m: float = 0.12
    container_release_hang_frac: float = 0.45
    carry_gentle: bool = True

    # Optional dual-arm staging geometry
    handoff_xy: tuple[float, float] | None = None
    clear_x: dict[str, float] = field(default_factory=dict)
    clear_y_range: tuple[float, float] | None = None
    center_clear_x_range: tuple[float, float] | None = None

    # Capability flags
    has_dual_arm: bool = False
    has_mobile_base: bool = False
    supports_arc: bool = False
    supports_push_arc: bool = False
    supports_rim_pick: bool = False
    supports_local_rim_grasp: bool = True
    supports_path_mode: bool = False
    supports_contact_flag: bool = False
    supports_light_grip: bool = False
    supports_roll_pour: bool = True
    env_terminated: bool = False  # True when the benchmark auto-stops immediately upon success
    pour_axis_convention: str = "robodojo"  # "robodojo" (+y forward) | "arm_x_forward" (+x forward)

    # Enabled high-level skill verbs and prompt descriptors
    enabled_skills: tuple[str, ...] = ("pick", "place", "press", "push", "pour")
    world_frame_hint: str = ""
    physics_hints: tuple[str, ...] = ()
    # A hint may mention its skill only when that skill is available for this run.
    skill_hints: dict[str, str] = field(default_factory=dict)

    @property
    def primary_cam(self) -> str:
        return self.overview_cams[0] if self.overview_cams else self.cameras[0]

    @property
    def is_single_arm(self) -> bool:
        return len(self.arms) == 1

    def wrist_cam_for(self, arm: str | None) -> str | None:
        if arm and arm in self.wrist_cams:
            return self.wrist_cams[arm]
        if self.is_single_arm:
            return self.wrist_cams.get(self.default_arm)
        return None

    def all_wrist_cams(self) -> tuple[str, ...]:
        seen: list[str] = []
        for cam in self.wrist_cams.values():
            if cam not in seen:
                seen.append(cam)
        return tuple(seen)

    def resolve_cam(self, raw: str, *, allow_all: bool = False) -> str:
        low = raw.strip().lower()
        if allow_all and low == "all":
            return "all"
        if low in self.cameras:
            return low
        if low in self.camera_aliases:
            mapped = self.camera_aliases[low]
            if mapped in self.cameras:
                return mapped
        raise ValueError(f"unknown camera {raw!r} for {self.name} (expected {', '.join(self.cameras)})")

    def supports_verb(self, verb: str) -> bool:
        v = verb.strip().lower()
        if v == "drive":
            return self.has_mobile_base
        if v == "arc":
            return self.supports_arc
        if v == "push_arc":
            return self.supports_push_arc
        if v == "rim_pick":
            return self.supports_rim_pick
        from .skills import DEFAULT_SKILL_REGISTRY

        if DEFAULT_SKILL_REGISTRY.get(v) is not None:
            return DEFAULT_SKILL_REGISTRY.is_supported(v, self)
        return True

    def with_table_z(self, table_z: float) -> EmbodimentProfile:
        """Return a copy with updated runtime-detected table height (e.g. from RoboTwin/LIBERO)."""
        tz = float(table_z)
        delta = tz - (float(self.table_z) if self.table_z is not None else tz)
        return replace(
            self,
            table_z=tz,
            min_z=round(self.min_z + delta, 4),
            hover_cap_z=None if self.hover_cap_z is None else round(self.hover_cap_z + delta, 4),
            carry_floor_z=None if self.carry_floor_z is None else round(self.carry_floor_z + delta, 4),
            pour_ceil_z=None if self.pour_ceil_z is None else round(self.pour_ceil_z + delta, 4),
        )


ROBODOJO_PROFILE = EmbodimentProfile(
    name="robodojo",
    display_name="ARX X5 Dual-Arm Tabletop (RoboDojo)",
    arms=("left", "right"),
    default_arm="right",
    cameras=("head", "left_wrist", "right_wrist"),
    overview_cams=("head",),
    wrist_cams={"left": "left_wrist", "right": "right_wrist"},
    camera_aliases={"left": "left_wrist", "right": "right_wrist"},
    table_z=0.765,
    min_z=0.750,
    max_z=1.45,
    x_bounds=(-0.75, 0.75),
    y_bounds=(-0.65, 0.55),
    max_step_dist_m=0.65,
    max_wait_steps=200,
    max_grip_width_m=0.089,
    skill_max_width_m=0.085,
    carry_clearance_m=0.14,
    max_carry_above_surface_m=0.28,
    clear_z_above_table=0.185,
    hover_cap_z=0.995,
    hover_margin_m=0.075,
    carry_floor_z=0.90,
    press_floor_offset_m=0.016,
    press_clear_retract_m=0.08,
    pour_ceil_z=1.05,
    shallow_pick_min_clear_m=0.015,
    wrist_steep_pitch_compat=True,
    arm_reach_m=0.68,
    handoff_xy=(-0.04, -0.20),
    clear_x={"left": -0.30, "right": 0.30},
    clear_y_range=(-0.30, -0.12),
    center_clear_x_range=(-0.14, 0.14),
    has_dual_arm=True,
    has_mobile_base=False,
    supports_arc=False,
    supports_push_arc=False,
    supports_rim_pick=False,
    supports_local_rim_grasp=False,
    supports_path_mode=True,
    supports_contact_flag=True,
    supports_light_grip=False,
    supports_roll_pour=True,
    pour_axis_convention="robodojo",
    enabled_skills=("pick", "place", "handoff", "press", "push", "pour", "pull", "turn_knob", "align", "insert"),
    world_frame_hint="ARX X5, left/right arms",
    physics_hints=(
        "World: +x right, +y away, +z up. Fence: x in [-0.75,0.75], y in [-0.65,0.55], z >= 0.75; max single move 0.65m. Gripper gap: `g=1.0 -> 8.9cm`, `0.6 -> 4.6cm`, `0.5 -> 3.5cm`, touches at `~0.18`.",
        "Arm choice: `left` for x < -0.02, `right` for x >= -0.02. Choose the arm for the FULL transfer — check uncertain poses with `goto <arm> ... dry_run=true` (0 steps) before picking; `pitch=30..60` reaches farther than `pitch=90`.",
        "Top-down grasp: hover `dz=0.06..0.08` above `top` with `pitch=90 yaw=auto grip=open`, descend `1.5-2cm` below `top` (`z >= 0.780` on table), `gentle=true`, `grip <arm> close`, then lift clear. Never use `contact=true` on pickups.",
        "Inspect the wrist frame before retrying thin or deformable objects. Grasp tall bottles/tools near the neck or from the side (pitch=0..30), wide hollow rims at the wall (1.5-2cm below rim), and enter narrow slots end-first.",
        "When stacking, leave the base untouched and add stack height when hovering. For 'lift by X cm' aim at least X + 0.05m higher.",
    ),
    skill_hints={
        "pick": "For thin or deformable items pass `thin=true` to `pick`.",
        "handoff": "For cross-table transfer use `handoff <from_arm>` to relay via the center and retract clear.",
        "align": "For millimeter wrist-camera centering use `align <arm> @T<id> height=0.04`.",
        "insert": "For tight peg-in-hole or slot insertions use `insert <arm> @T<id> depth=0.025 pitch=90`.",
        "turn_knob": "For multi-turn fasteners use `turn_knob <arm> @T<id> angle=<deg> dir=cw|ccw` at pitch=90.",
    },
)

ROBOTWIN_PROFILE = EmbodimentProfile(
    name="robotwin",
    display_name="Dual-Arm Tabletop (RoboTwin 2.0)",
    arms=("left", "right"),
    default_arm="right",
    cameras=("head", "left_wrist", "right_wrist"),
    overview_cams=("head",),
    wrist_cams={"left": "left_wrist", "right": "right_wrist"},
    camera_aliases={"left": "left_wrist", "right": "right_wrist"},
    table_z=0.740,
    min_z=0.680,
    max_z=1.45,
    x_bounds=(-0.80, 0.80),
    y_bounds=(-0.60, 0.65),
    max_step_dist_m=0.70,
    max_wait_steps=250,
    max_grip_width_m=0.090,
    skill_max_width_m=0.085,
    carry_clearance_m=0.14,
    max_carry_above_surface_m=0.28,
    clear_z_above_table=0.185,
    handoff_xy=(0.0, -0.10),
    clear_x={"left": -0.30, "right": 0.30},
    clear_y_range=(-0.25, 0.05),
    center_clear_x_range=(-0.14, 0.14),
    has_dual_arm=True,
    has_mobile_base=False,
    supports_arc=False,
    supports_push_arc=False,
    supports_rim_pick=False,
    supports_path_mode=True,
    supports_contact_flag=True,
    supports_light_grip=False,
    supports_roll_pour=True,
    env_terminated=True,
    pour_axis_convention="robodojo",
    enabled_skills=("pick", "place", "handoff", "press", "push", "pour", "pull", "turn_knob", "align", "insert"),
    world_frame_hint="Dual-arm tabletop (RoboTwin 2.0, left/right arms, +x right, +y away, +z up)",
    physics_hints=(
        "World: +x right, +y away, +z up; use the measured table height for this episode.",
        "Arm choice: `left` for x < 0, `right` for x >= 0.",
        "Cameras: `head`, `left_wrist`, `right_wrist`. Measure objects with `scan` before grasping.",
        "Asymmetric objects: PCA `yaw` is mod 180° — visually confirm object orientation in overview cameras before final placement or calling `done`.",
    ),
    skill_hints={
        "handoff": "Use `handoff` for transfers across the workspace.",
        "insert": "Use `insert <arm> <target> depth=0.03` for wrist visual servo and spiral search.",
        "align": "Use `align <arm> <target>` for tight alignment.",
        "turn_knob": "Use `turn_knob <arm> <target> angle=<deg> pitch=90` for rotary fasteners.",
    },
)

LIBERO_PROFILE = EmbodimentProfile(
    name="libero",
    display_name="Franka Panda Single-Arm Tabletop (LIBERO)",
    arms=("arm",),
    default_arm="arm",
    cameras=("agentview", "wrist"),
    overview_cams=("agentview",),
    wrist_cams={"arm": "wrist"},
    camera_aliases={
        "head": "agentview",
        "agent": "agentview",
        "agent_view": "agentview",
        "front": "agentview",
        "eye_in_hand": "wrist",
        "robot0_eye_in_hand": "wrist",
        "hand": "wrist",
    },
    table_z=0.0,
    min_z=-0.05,
    max_z=1.10,
    x_bounds=(-0.45, 1.15),
    y_bounds=(-0.85, 0.85),
    max_step_dist_m=0.80,
    max_wait_steps=300,
    max_grip_width_m=0.080,
    skill_max_width_m=0.078,
    carry_clearance_m=0.12,
    max_carry_above_surface_m=0.30,
    hover_margin_m=0.065,
    gentle_speed_mps=0.18,
    min_speed_mps=0.12,
    place_retract_m=0.10,
    pick_lift_m=0.10,
    container_release_hang_frac=0.18,
    carry_gentle=False,
    has_dual_arm=False,
    has_mobile_base=False,
    supports_arc=True,
    supports_push_arc=False,
    supports_rim_pick=False,
    supports_path_mode=False,
    supports_contact_flag=False,
    supports_light_grip=False,
    supports_roll_pour=True,
    env_terminated=True,
    pour_axis_convention="arm_x_forward",
    enabled_skills=("pick", "place", "press", "push", "pour", "pull", "swing", "turn_knob", "align", "insert", "inspect_fixture"),
    world_frame_hint="Single-arm Franka Panda (LIBERO, arm-base frame: +x forward, +y left, +z up)",
    physics_hints=(
        "Frame: origin at arm base plate; +x forward (toward workspace), +y left, +z up; measure objects before selecting a height.",
        "Single arm: omit `<arm>` (e.g. `goto 0.45 0.05 0.12 pitch=90`, `grip close`, `home`).",
        "Angles: `pitch=0` level (+x), `pitch=90` straight down; `yaw=0` along +x (at pitch=90 fingers close along y), `yaw=90` along +y (fingers close along x). Max gripper opening is 8.0cm.",
        "Cameras: `agentview` (facing robot; picture left = -y, right = +y, front = +x, back = -x) and `wrist` (eye-in-hand).",
    ),
    skill_hints={
        "pull": "Use `pull @T<id> dir=auto` for sliding drawers or trays.",
        "swing": "Use `swing @T<id> mode=pull|push` for hinged doors or lids.",
        "turn_knob": "Use `turn_knob @T<id> angle=<deg>` for rotary controls.",
        "place": "Under overhangs use `place @T<id> approach=front`.",
    },
)

LIBEROPRO2_PROFILE = replace(
    LIBERO_PROFILE,
    name="liberopro2",
    display_name="Franka Panda Single-Arm Tabletop (LIBERO-Pro 2.0)",
    world_frame_hint="Single-arm Franka Panda (LIBERO-Pro 2.0, arm-base frame: +x forward, +y left, +z up)",
)

LIBEROMAX_PROFILE = replace(
    LIBERO_PROFILE,
    name="liberomax",
    display_name="Franka Panda Single-Arm Tabletop (LIBERO-MAX)",
    world_frame_hint="Single-arm Franka Panda (LIBERO-MAX, arm-base frame: +x forward, +y left, +z up)",
)

ROBOCASA_PROFILE = EmbodimentProfile(
    name="robocasa",
    display_name="PandaOmron Mobile Manipulator (RoboCasa365)",
    arms=("arm",),
    default_arm="arm",
    cameras=("left", "right", "wrist"),
    overview_cams=("left", "right"),
    wrist_cams={"arm": "wrist"},
    camera_aliases={
        "head": "left",
        "agentview_left": "left",
        "robot0_agentview_left": "left",
        "agentview_right": "right",
        "robot0_agentview_right": "right",
        "eye_in_hand": "wrist",
        "robot0_eye_in_hand": "wrist",
        "hand": "wrist",
    },
    table_z=None,
    min_z=0.05,
    max_z=2.25,
    x_bounds=None,
    y_bounds=None,
    max_step_dist_m=1.65,
    max_wait_steps=400,
    max_drive_m=4.0,
    max_grip_width_m=0.080,
    skill_max_width_m=0.078,
    carry_clearance_m=0.14,
    max_carry_above_surface_m=0.35,
    shoulder_z=0.96,
    ideal_stand_dist_m=0.42,
    gentle_speed_mps=0.18,
    min_speed_mps=0.12,
    place_retract_m=0.28,
    pick_lift_m=0.12,
    container_release_hang_frac=0.20,
    has_dual_arm=False,
    has_mobile_base=True,
    supports_arc=True,
    supports_push_arc=True,
    supports_rim_pick=True,
    supports_path_mode=False,
    supports_contact_flag=False,
    supports_light_grip=True,
    supports_roll_pour=True,
    env_terminated=True,
    pour_axis_convention="arm_x_forward",
    enabled_skills=("pick", "place", "press", "push", "pour", "pull", "swing", "turn_knob", "align", "insert", "inspect_fixture"),
    world_frame_hint="Mobile manipulator PandaOmron (RoboCasa365, fixed episode start frame: +x forward, +y left, +z up, floor z=0.0m)",
    physics_hints=(
        "Frame: fixed episode start frame with origin on the floor under the starting base; +x forward, +y left, +z up. Countertops vary (~0.85-0.95m), cabinets/appliances span 0.20-1.90m.",
        "Mobile base: drive closer before reaching distant fixtures using `drive forward=... left=... turn=...` or `drive to=x,y heading=...` (check `state.base` and `state.heading`).",
        "Single arm: omit `<arm>` (e.g. `goto x y z pitch=90`, `grip close`, `grip light`, `home`). Max gripper opening is 8.0cm.",
        "Cameras: `left` and `right` (base-mounted views moving with the robot) and `wrist` (eye-in-hand).",
    ),
    skill_hints={
        "swing": "Use `swing @T<id> mode=pull|push` for hinged doors or lids. It locates the handle and hinge edge.",
        "pull": "Use `pull @T<id> dir=auto` for sliding drawers or racks.",
        "place": "Beneath overhangs use `place <target> top=false approach=front`.",
    },
)


_REGISTRY: dict[str, EmbodimentProfile] = {}


def register_profile(profile: EmbodimentProfile) -> None:
    _REGISTRY[profile.name.strip().lower()] = profile


def get_profile(name: str | EmbodimentProfile | None = None) -> EmbodimentProfile:
    if isinstance(name, EmbodimentProfile):
        return name
    key = (name or "robodojo").strip().lower()
    if key not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown embodiment profile {name!r} (available: {known})")
    return _REGISTRY[key]


def list_profiles() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


for _p in (
    ROBODOJO_PROFILE,
    ROBOTWIN_PROFILE,
    LIBERO_PROFILE,
    LIBEROPRO2_PROFILE,
    LIBEROMAX_PROFILE,
    ROBOCASA_PROFILE,
):
    register_profile(_p)
