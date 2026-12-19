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

    # Relative clearances used by closed-loop skills (avoids absolute Z hardcoding)
    carry_clearance_m: float = 0.14
    max_carry_above_surface_m: float = 0.28
    clear_z_above_table: float = 0.185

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
        if verb == "handoff":
            return self.has_dual_arm and "handoff" in self.enabled_skills
        if verb == "drive":
            return self.has_mobile_base
        if verb == "arc":
            return self.supports_arc
        if verb == "push_arc":
            return self.supports_push_arc
        if verb == "rim_pick":
            return self.supports_rim_pick
        if verb in ("pick", "place", "press", "push", "pour"):
            return verb in self.enabled_skills
        return True

    def with_table_z(self, table_z: float) -> EmbodimentProfile:
        """Return a copy with updated runtime-detected table height (e.g. from RoboTwin/LIBERO)."""
        delta = table_z - (self.table_z if self.table_z is not None else table_z)
        return replace(self, table_z=float(table_z), min_z=round(self.min_z + delta, 4))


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
    handoff_xy=(-0.04, -0.20),
    clear_x={"left": -0.30, "right": 0.30},
    clear_y_range=(-0.30, -0.12),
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
    pour_axis_convention="robodojo",
    enabled_skills=("pick", "place", "handoff", "press", "push", "pour"),
    world_frame_hint="ARX X5, left/right arms, table_z=0.765m",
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
    enabled_skills=("pick", "place", "handoff", "press", "push", "pour"),
    world_frame_hint="Dual-arm tabletop (RoboTwin 2.0, left/right arms, +x right, +y away, +z up)",
    physics_hints=(
        "World: +x right, +y away, +z up; table height is reported dynamically in state (typically ~0.74m).",
        "Arm choice: `left` for x < 0, `right` for x >= 0; use `handoff` when transferring across the workspace.",
        "Cameras: `head`, `left_wrist`, `right_wrist`. Measure objects with `scan` before grasping.",
    ),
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
    enabled_skills=("pick", "place", "press", "push", "pour"),
    world_frame_hint="Single-arm Franka Panda (LIBERO, arm-base frame: +x forward, +y left, +z up, table near z≈0.0m)",
    physics_hints=(
        "Frame: origin at arm base plate; +x forward (toward workspace), +y left, +z up; table surface lies near z≈0.0m (measure objects rather than guessing z).",
        "Single arm: omit `<arm>` (e.g. `pick @T1`, `place @T2`, `goto 0.45 0.05 0.12 pitch=90`, `grip close`, `home`).",
        "Angles: `pitch=0` level (+x), `pitch=90` straight down; `yaw=0` along +x (at pitch=90 fingers close along y), `yaw=90` along +y (fingers close along x). Max gripper opening is 8.0cm.",
        "Cameras: `agentview` (facing robot; picture left = -y, right = +y, front = +x, back = -x) and `wrist` (eye-in-hand).",
        "For hinged doors/drawers/knobs, grasp the handle/knob then pull straight with `goto by ...` or swing around the hinge with `arc <cx> <cy> <cz> angle=<deg>`.",
    ),
)

LIBEROPRO2_PROFILE = replace(
    LIBERO_PROFILE,
    name="liberopro2",
    display_name="Franka Panda Single-Arm Tabletop (LIBERO-Pro 2.0)",
    world_frame_hint="Single-arm Franka Panda (LIBERO-Pro 2.0, arm-base frame: +x forward, +y left, +z up, table near z≈0.0m)",
)

LIBEROMAX_PROFILE = replace(
    LIBERO_PROFILE,
    name="liberomax",
    display_name="Franka Panda Single-Arm Tabletop (LIBERO-MAX)",
    world_frame_hint="Single-arm Franka Panda (LIBERO-MAX, arm-base frame: +x forward, +y left, +z up, table near z≈0.0m)",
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
    max_step_dist_m=1.10,
    max_wait_steps=400,
    max_drive_m=4.0,
    max_grip_width_m=0.080,
    skill_max_width_m=0.078,
    carry_clearance_m=0.14,
    max_carry_above_surface_m=0.35,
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
    enabled_skills=("pick", "place", "press", "push", "pour"),
    world_frame_hint="Mobile manipulator PandaOmron (RoboCasa365, fixed episode start frame: +x forward, +y left, +z up, floor z=0.0m)",
    physics_hints=(
        "Frame: fixed episode start frame with origin on the floor under the starting base; +x forward, +y left, +z up. Countertops vary (~0.85-0.95m), cabinets/appliances span 0.20-1.90m.",
        "Mobile base: drive closer before reaching distant fixtures using `drive forward=... left=... turn=...` or `drive to=x,y heading=...` (check `state.base` and `state.heading`).",
        "Single arm: omit `<arm>` (e.g. `pick @T1`, `place @T2`, `goto x y z pitch=90`, `grip close`, `grip light`, `home`). Max gripper opening is 8.0cm.",
        "Cameras: `left` and `right` (base-mounted views moving with the robot) and `wrist` (eye-in-hand).",
        "Kitchen fixtures: for hinged doors/lids/knobs, FIRST move the hand to the handle or outer edge (away from the hinge) with `goto`, then pass the HINGE coordinates `(cx cy cz)` (NOT the door center) to `arc` (while holding) or `push_arc` (pushing shut without grasping). Use `rim_pick @T<id>` for wide bowls/plates/pans (>7.8cm).",
    ),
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
