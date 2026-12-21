"""Robot backend abstraction: HexaShell+RoboDojo (real sim) and MockRobotBackend (instant demo)."""

from __future__ import annotations

import io
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from ._vendor.freefall.capture.gate import ChangeGate, downscale, encode_jpeg
from ._vendor.freefall.capture.ring import FrameRing
from ._vendor.freefall.types import Frame
from .backends.hexashell_common import (
    HexaShellMixin,
    classify_call_failed,
    host_is_over,
    render_wait_strip,
)

from .commands import RobotCommand
from .geometry import (
    HandleEstimate,
    arc_extrema,
    detect_dark_cavity_in_roi,
    detect_handle_from_depth,
    estimate_fixture_frame,
    estimate_hinge_from_panel_and_handle,
)

from .perception import (
    GRASP_SUBPART_QUERIES,
    classify_mask_flags,
    estimate_mask_color,
    fallback_queries,
    format_thing_compact,
    is_container_label,
    mask_iou,
    needs_refine,
    parse_hover_hint,
    query_root,
    render_som_overlay,
)
from .profiles import EmbodimentProfile, get_profile
from .safety import MotionInterrupted, RobotKillSwitch

CAMERAS = ("head", "left_wrist", "right_wrist")


@dataclass
class ExecOutcome:
    ok: bool
    summary: str
    blocked: bool = False
    dropped: bool = False
    not_executed: bool = False
    interrupted: bool = False
    episode_over: bool = False
    lag_mm: float = 0.0
    holding: bool | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "summary": self.summary,
            "blocked": self.blocked,
            "dropped": self.dropped,
            "not_executed": self.not_executed,
            "interrupted": self.interrupted,
            "episode_over": self.episode_over,
            "lag_mm": self.lag_mm,
            "holding": self.holding,
            "data": self.data,
        }


def _to_frame(
    rgb: np.ndarray,
    t: float,
    label: str,
    *,
    gate: ChangeGate | None = None,
    max_edge: int = 960,
    quality: int = 85,
    force: bool = False,
) -> Frame | None:
    img = downscale(Image.fromarray(np.asarray(rgb, dtype=np.uint8)), max_edge)
    changed, diff = True, 0.0
    if gate is not None:
        keep, changed, diff = gate.check(img, t)
        if not keep and not force:
            return None
    jpeg = encode_jpeg(img, quality=quality)
    return Frame(jpeg=jpeg, width=img.width, height=img.height, t=t, changed=changed, diff=round(diff, 2), label=label)


class BaseRobotBackend:
    kind: str = "base"

    def __init__(
        self,
        kill_switch: RobotKillSwitch,
        *,
        on_frame: Callable[[str, Frame], None] | None = None,
        profile: str | EmbodimentProfile | None = None,
    ) -> None:
        self.profile: EmbodimentProfile = get_profile(profile)
        self.kill_switch = kill_switch
        self.on_frame = on_frame
        self._start_t = time.monotonic()
        self._cache_lock = threading.Lock()
        self._exec_lock = threading.Lock()
        self._gates: dict[str, ChangeGate] = {c: ChangeGate(threshold=0.8, heartbeat_s=2.0) for c in self.profile.cameras}
        self._rings: dict[str, FrameRing] = {c: FrameRing(size=8) for c in (*self.profile.cameras, "overlay")}
        self._cached_state: dict[str, Any] = {
            "connected": False,
            "backend": self.kind,
            "profile": self.profile.name,
            "arms": {},
            "step": 0,
            "step_limit": None,
        }
        self._cached_things: list[dict[str, Any]] = []
        self._thing_meta: dict[int, dict[str, Any]] = {}
        self._cached_task: dict[str, Any] = {"instruction": "", "task_name": ""}
        self._overlay_caption: str = ""
        self._overlay_step: int | None = None
        self._overlay_is_som: bool = False
        self._pending_attachments: list[tuple[int | None, str, Frame]] = []
        self._scan_gen: int = 0
        self._resized_cache: dict[tuple[str, int, int, int], Frame] = {}
        self._frame_seq: int = 0
        self._frames_offered: int = 0
        self._frames_kept: int = 0

    def _now_t(self) -> float:
        return time.monotonic() - self._start_t

    def _store_frame(self, cam: str, frame: Frame) -> Frame:
        ring = self._rings.setdefault(cam, FrameRing(size=8))
        stored = ring.push(frame)
        with self._cache_lock:
            self._frame_seq += 1
        if self.on_frame is not None:
            try:
                self.on_frame(cam, stored)
            except Exception:
                pass
        return stored

    @property
    def frame_seq(self) -> int:
        with self._cache_lock:
            return self._frame_seq

    def _push_attachment(self, step: int | None, kind: str, frame: Frame) -> None:
        with self._cache_lock:
            self._pending_attachments.append((step, kind, frame))
            if len(self._pending_attachments) > 4:
                self._pending_attachments = self._pending_attachments[-4:]

    def drain_attachments(self, cur_step: int | None = None) -> list[tuple[str, Frame]]:
        """Return and clear pending per-turn attached frames (keeping only those from `cur_step` when set)."""
        with self._cache_lock:
            items = list(self._pending_attachments)
            self._pending_attachments.clear()
        if cur_step is None:
            return [(k, f) for _, k, f in items]
        return [(k, f) for st, k, f in items if st is None or st == cur_step]

    def clear_attachments(self) -> None:
        with self._cache_lock:
            self._pending_attachments.clear()

    def mark_cameras_shown(self, cams: Sequence[str]) -> None:
        return None

    def latest_frame(self, cam: str | None = None) -> Frame | None:
        key = self.profile.primary_cam if cam is None else cam
        ring = self._rings.get(key)
        return None if ring is None else ring.newest()

    def get_frame_resized(self, cam: str, max_edge: int, quality: int = 70) -> Frame | None:
        """Return the newest frame for `cam`, downscaled/re-encoded to cut upload bytes & image tokens."""
        f = self.latest_frame(cam)
        if f is None:
            return None
        if max(f.width, f.height) <= max_edge and quality >= 78:
            return f
        key = (cam, id(f.jpeg), max_edge, quality)
        with self._cache_lock:
            hit = self._resized_cache.get(key)
        if hit is not None:
            return hit
        try:
            im = Image.open(io.BytesIO(f.jpeg)).convert("RGB")
            im = downscale(im, max_edge)
            jpeg = encode_jpeg(im, quality=quality)
            out = Frame(jpeg=jpeg, width=im.width, height=im.height, t=f.t, changed=f.changed, diff=f.diff, label=f.label)
        except Exception:
            out = f
        with self._cache_lock:
            if len(self._resized_cache) > 24:
                self._resized_cache.clear()
            self._resized_cache[key] = out
        return out

    def _ingest_cam(self, cam: str, rgb: np.ndarray, t_now: float, *, force: bool = False) -> Frame | None:
        with self._cache_lock:
            self._frames_offered += 1
        gate = self._gates.setdefault(cam, ChangeGate(threshold=0.8, heartbeat_s=2.0))
        frame = _to_frame(rgb, t_now, cam, gate=gate, force=force)
        if frame is not None:
            with self._cache_lock:
                self._frames_kept += 1
            return self._store_frame(cam, frame)
        return None

    def state_snapshot(self) -> dict[str, Any]:
        with self._cache_lock:
            return {
                **self._cached_state,
                "arms": {k: dict(v) for k, v in (self._cached_state.get("arms") or {}).items()},
                "things": [dict(t) for t in self._cached_things],
                "task": dict(self._cached_task),
                "overlay_caption": self._overlay_caption,
                "overlay_step": self._overlay_step,
                "overlay_is_som": self._overlay_is_som,
                "frame_seq": self._frame_seq,
                "capture_stats": {
                    "offered": self._frames_offered,
                    "kept": self._frames_kept,
                    "dropped": self._frames_offered - self._frames_kept,
                },
            }

    def resolve_goto_xyz(self, cmd: RobotCommand) -> tuple[tuple[float, float, float] | None, float | None, str | None]:
        """Resolve a goto command to (xyz, auto_yaw, error_msg) without moving."""
        st = self.state_snapshot()
        arm = cmd.args["arm"]
        arm_st = (st.get("arms") or {}).get(arm)
        if arm_st is None:
            return None, None, f"arm {arm!r} state unavailable (robot not connected?)"

        auto_yaw: float | None = None
        if "xyz" in cmd.args:
            base = list(cmd.args["xyz"])
        elif "by" in cmd.args:
            cur = arm_st["at"]
            d = cmd.args["by"]
            base = [cur[0] + d[0], cur[1] + d[1], cur[2] + d[2]]
        elif "ref" in cmd.args:
            ref = cmd.args["ref"]
            thing = self._match_thing(ref, st.get("things") or [])
            if thing is None:
                return None, None, f"unknown reference @{ref}; run `measure` first"
            if "stale" in (thing.get("flags") or ()):
                c = thing.get("center")
                def_z = self.profile.table_z if self.profile.table_z is not None else self.profile.min_z
                on_z = float(thing["on_z"]) if thing.get("on_z") is not None else float(def_z)
                if c is not None:
                    return None, None, (
                        f"reference @{ref} is stale (former spot: x={float(c[0]):.3f}, y={float(c[1]):.3f}, "
                        f"base_z={on_z:.3f}); pass raw xyz for its former spot, or run `scan` to re-find it"
                    )
                return None, None, f"reference @{ref} is stale (moved, released, or grasped empty); run `scan` or `measure` first"
            center = thing.get("center")
            if center is None:
                return None, None, f"reference @{ref} has no 3D center"
            use_top = cmd.args.get("top") and thing.get("top") is not None
            base = [float(center[0]), float(center[1]), float(thing["top"] if use_top else center[2])]
            if thing.get("grip_yaw") is not None:
                auto_yaw = float(thing["grip_yaw"])
        else:
            return None, None, "goto missing target"

        off = cmd.args.get("offset")
        if off:
            base[0] += float(off[0])
            base[1] += float(off[1])
            base[2] += float(off[2])
        return (round(base[0], 4), round(base[1], 4), round(base[2], 4)), auto_yaw, None

    @staticmethod
    def _match_thing(ref: str, things: list[dict[str, Any]]) -> dict[str, Any] | None:
        token = ref.strip().lstrip("@").strip()
        low = token.lower()
        for t in reversed(things):
            tid = str(t.get("id"))
            if low in (f"t{tid}", f"thing#{tid}", tid):
                return t
        for t in reversed(things):
            if low == str(t.get("label", "")).strip().lower():
                return t
        for t in reversed(things):
            if low and low in str(t.get("label", "")).strip().lower():
                return t
        return None

    def resolve_point_ref(self, ref: str) -> tuple[tuple[float, float, float] | None, str | None]:
        """Resolve `@T<id>` or object label into a 3D world center for `drive`/`arc`/`push_arc`/`rim_pick`."""
        st = self.state_snapshot()
        thing = self._match_thing(ref, st.get("things") or [])
        if thing is None:
            return None, f"unknown reference @{ref.lstrip('@')}; run `scan` or `measure` first"
        if "stale" in (thing.get("flags") or ()):
            return None, f"reference @{ref.lstrip('@')} is stale; run `scan` or `measure` first"
        c = thing.get("center")
        if c is None:
            return None, f"reference @{ref.lstrip('@')} has no 3D center"
        return (round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)), None

    def resolve_ref_label(self, cmd: RobotCommand) -> str | None:
        ref = cmd.args.get("ref")
        if not ref:
            return None
        thing = self._match_thing(ref, self.state_snapshot().get("things") or [])
        return None if thing is None else str(thing.get("label") or "")

    def get_thing_meta(self, ref: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Return `(thing_dict, meta_dict)` for `@T<id>` or label, or `(None, {})`."""
        st = self.state_snapshot()
        thing = self._match_thing(ref, st.get("things") or [])
        if thing is None:
            return None, {}
        with self._cache_lock:
            meta = dict(self._thing_meta.get(int(thing["id"])) or {})
        return thing, meta

    def scan_scene(
        self,
        queries: Sequence[str],
        *,
        probe_subparts: bool = True,
        max_per_query: int = 6,
        max_total: int = 10,
        render_som: bool = True,
    ) -> dict[str, Any]:
        return {"ok": False, "measured_ids": [], "refine_ids": [], "elapsed_ms": 0.0, "summary": "scan unsupported"}

    def render_current_som(self) -> bool:
        return False

    def preview_rim_pick(
        self, cmd: RobotCommand, xyz: tuple[float, float, float] | None,
    ) -> tuple[float, float, float]:
        """Resolve the planned pinch without moving. Unknown backends must opt in."""
        raise ValueError("rim_pick preview unavailable")

    def preview_goto(self, cmd: RobotCommand, xyz: tuple[float, float, float], auto_yaw: float | None) -> tuple[bool, str]:
        return True, f"dry-run target ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})"

    def execute(
        self,
        cmd: RobotCommand,
        resolved_xyz: tuple[float, float, float] | None = None,
        auto_yaw: float | None = None,
    ) -> ExecOutcome:
        raise NotImplementedError

    def finish(self) -> None:
        return None

    def _dispatch_host(self, name: str, args: tuple = (), kwargs: dict[str, Any] | None = None) -> Any:
        """Low-level dispatch to underlying simulator host (find/measure/to_world/to_pixel/depth/camera/image)."""
        return None

    def measure_wrist_target(
        self,
        cam: str,
        target_xyz: Sequence[float],
        *,
        query: str | None = None,
        z_plane: float | None = None,
        search_radius_px: int = 115,
        mode: str = "auto",
    ) -> dict[str, Any] | None:
        """Sub-millimeter visual-servo feature localization in a close-up wrist camera.

        Projects `target_xyz` into `cam`, re-localizes the feature via SAM3 text/point or
        dark-cavity ROI refinement, and unprojects back to 3D via `to_world`.
        """
        tx, ty, tz = (float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2]))
        try:
            with self._exec_lock:
                px = self._dispatch_host("to_pixel", ([tx, ty, tz], cam), {})
                if px is None:
                    return None
                u_hint, v_hint = float(px[0]), float(px[1])
                rgb = None
                try:
                    rgb = self._dispatch_host("image", (cam,), {})
                except Exception:
                    rgb = None
                if rgb is not None:
                    arr = np.asarray(rgb)
                    h, w = arr.shape[:2]
                else:
                    h, w = 480, 640
                if not (-40 <= u_hint <= w + 40 and -40 <= v_hint <= h + 40):
                    return None
                u_cl = max(4.0, min(w - 5.0, u_hint))
                v_cl = max(4.0, min(h - 5.0, v_hint))
                frame_area = float(h * w)

                def _valid_mask(m: Any, max_frac: float) -> tuple[float, float, float, float] | None:
                    cent = getattr(m, "centroid", None)
                    if cent is None or len(cent) < 2:
                        return None
                    mu, mv = float(cent[0]), float(cent[1])
                    dist = math.hypot(mu - u_cl, mv - v_cl)
                    if dist > float(search_radius_px):
                        return None
                    pix = getattr(m, "pixels", None)
                    area = int(np.count_nonzero(pix)) if pix is not None else 0
                    box = getattr(m, "box", None)
                    if area == 0 and box is not None and len(box) == 4:
                        area = max(1, int((box[2] - box[0]) * (box[3] - box[1])))
                    if area > int(max_frac * frame_area):
                        return None
                    # Ignore masks hugging the very bottom edge (typically gripper fingers in wrist cam)
                    if box is not None and len(box) == 4 and float(box[3]) >= h - 3 and area > int(0.08 * frame_area):
                        return None
                    sc = float(getattr(m, "score", 0.5) or 0.5)
                    return (mu, mv, dist, sc)

                chosen_uv: tuple[float, float] | None = None
                chosen_src = ""
                chosen_score = 0.0

                # Tier 1: SAM3 text query filtered by proximity to projected hint
                if query and query.strip():
                    try:
                        masks = self._dispatch_host("find", (cam, query.strip()), {}) or []
                    except Exception:
                        masks = []
                    best_d = 1e9
                    for m in masks:
                        vm = _valid_mask(m, 0.22)
                        if vm is None:
                            continue
                        mu, mv, dist, sc = vm
                        if sc >= 0.20 and dist < best_d:
                            best_d = dist
                            chosen_uv = (mu, mv)
                            chosen_src = "sam3_text"
                            chosen_score = sc

                # Tier 2: SAM3 point prompt at projected pixel
                if chosen_uv is None and mode != "slot":
                    try:
                        masks = self._dispatch_host("find", (cam, None), {"at": (u_cl, v_cl)}) or []
                    except Exception:
                        masks = []
                    best_d = 1e9
                    for m in masks:
                        vm = _valid_mask(m, 0.14)
                        if vm is None:
                            continue
                        mu, mv, dist, sc = vm
                        if sc >= 0.28 and dist < best_d:
                            best_d = dist
                            chosen_uv = (mu, mv)
                            chosen_src = "sam3_point"
                            chosen_score = sc

                # Tier 3: Pure-NumPy dark recessed cavity/slot detector in close-up wrist ROI
                if chosen_uv is None and rgb is not None and mode in ("auto", "slot", "hole"):
                    cav = detect_dark_cavity_in_roi(np.asarray(rgb), (u_cl, v_cl), radius_px=min(48, int(search_radius_px * 0.45)))
                    if cav is not None:
                        chosen_uv = (cav[0], cav[1])
                        chosen_src = "dark_cavity"
                        chosen_score = min(0.95, cav[2] / 120.0)

                if chosen_uv is None:
                    return None

                # Unproject refined wrist pixel back to 3D
                tw_kw: dict[str, Any] = {}
                if z_plane is not None:
                    tw_kw["z"] = float(z_plane)
                spot = None
                try:
                    spot = self._dispatch_host("to_world", (cam, (chosen_uv[0], chosen_uv[1])), tw_kw)
                except Exception:
                    spot = None
                if (spot is None or getattr(spot, "xyz", None) is None) and "z" not in tw_kw:
                    try:
                        spot = self._dispatch_host("to_world", (cam, (chosen_uv[0], chosen_uv[1])), {"z": tz})
                    except Exception:
                        spot = None
                if spot is None or getattr(spot, "xyz", None) is None:
                    return None
                sxyz = tuple(float(v) for v in spot.xyz[:3])
                # Sanity reject wild depth outliers (> 12cm jump from hint)
                if math.hypot(sxyz[0] - tx, sxyz[1] - ty) > 0.12:
                    return None
                return {
                    "xyz": (round(sxyz[0], 4), round(sxyz[1], 4), round(sxyz[2], 4)),
                    "px": (round(chosen_uv[0], 1), round(chosen_uv[1], 1)),
                    "hint_px": (round(u_cl, 1), round(v_cl, 1)),
                    "mm_per_px": getattr(spot, "mm_per_px", None),
                    "source": chosen_src,
                    "score": round(float(chosen_score), 3),
                }
        except Exception:
            return None

    def probe_fixture_geometry(
        self,
        panel_center: Sequence[float],
        panel_size: Sequence[float] | None,
        *,
        panel_grip_yaw_deg: float | None = None,
        base_xy: Sequence[float] | None = None,
        base_heading_deg: float | None = None,
        prefer_cams: Sequence[str] | None = None,
        mode: str = "pull",
        default_angle_deg: float = 75.0,
    ) -> dict[str, Any]:
        """Multi-view fixture panel normal, handle 3D localization, and hinge-axis estimation."""
        frame = estimate_fixture_frame(
            panel_center,
            panel_size,
            panel_grip_yaw_deg=panel_grip_yaw_deg,
            base_xy=base_xy,
            base_heading_deg=base_heading_deg,
            pour_axis_convention=self.profile.pour_axis_convention,
        )
        cams = list(prefer_cams) if prefer_cams else [
            *[c for c in self.profile.all_wrist_cams() if c in self.profile.cameras],
            *[c for c in self.profile.overview_cams if c in self.profile.cameras],
        ]
        seen_c: list[str] = []
        for c in cams:
            if c not in seen_c:
                seen_c.append(c)

        best_handle: HandleEstimate | None = None

        # Pass 1: Metric-depth protrusion ridge detection across views (zero semantic dependency)
        for cam in seen_c:
            try:
                with self._exec_lock:
                    dmap = self._dispatch_host("depth", (cam,), {})
                    cinfo = self._dispatch_host("camera", (cam,), {})
                    if dmap is None or cinfo is None:
                        continue
                    def _verify(u: float, v: float) -> tuple[float, float, float] | None:
                        sp = self._dispatch_host("to_world", (cam, (u, v)), {})
                        if sp is None or getattr(sp, "xyz", None) is None:
                            return None
                        return (float(sp.xyz[0]), float(sp.xyz[1]), float(sp.xyz[2]))
                    est = detect_handle_from_depth(np.asarray(dmap), cinfo, frame, verify_fn=_verify)
                if est is not None and (best_handle is None or est.confidence > best_handle.confidence):
                    best_handle = est
                    if best_handle.confidence >= 0.82:
                        break
            except Exception:
                continue

        # Pass 2: Multi-view SAM3 handle/knob detection inside the panel 3D volume
        if best_handle is None or best_handle.confidence < 0.72:
            c_arr = np.asarray(frame.center, dtype=np.float64)
            n_arr = np.asarray(frame.n_out, dtype=np.float64)
            t_arr = np.asarray(frame.t_left, dtype=np.float64)
            half_w = max(0.08, 0.5 * frame.width_m)
            half_h = max(0.06, 0.5 * frame.height_m)
            half_th = max(0.04, 0.5 * frame.thickness_m)

            for cam in seen_c[:2]:
                for q in ("handle", "knob"):
                    try:
                        with self._exec_lock:
                            masks = self._dispatch_host("find", (cam, q), {}) or []
                            for m in masks[:5]:
                                sc = float(getattr(m, "score", 0.0) or 0.0)
                                cent = getattr(m, "centroid", None)
                                if sc < 0.22 or cent is None:
                                    continue
                                sp = self._dispatch_host("to_world", (cam, (float(cent[0]), float(cent[1]))), {})
                                if sp is None or getattr(sp, "xyz", None) is None:
                                    continue
                                p3 = np.asarray(sp.xyz[:3], dtype=np.float64)
                                rel = p3 - c_arr
                                dn = float(rel @ n_arr)
                                dt = abs(float(rel @ t_arr))
                                dz = abs(float(rel[2]))
                                if dt > half_w + 0.05 or dz > half_h + 0.05 or not (-half_th - 0.04 <= dn <= half_th + 0.14):
                                    continue
                                box = getattr(m, "box", None)
                                mm_px = float(getattr(sp, "mm_per_px", 2.0) or 2.0) * 0.001
                                if box is not None and len(box) == 4:
                                    bw_m = max(0.015, abs(float(box[2]) - float(box[0])) * mm_px)
                                    bh_m = max(0.015, abs(float(box[3]) - float(box[1])) * mm_px)
                                else:
                                    bw_m, bh_m = 0.05, 0.05
                                if max(bw_m, bh_m) > 0.32:
                                    continue
                                if bw_m >= 1.35 * bh_m and bw_m >= 0.045:
                                    orient, roll = "horizontal", 90.0
                                elif bh_m >= 1.35 * bw_m and bh_m >= 0.045:
                                    orient, roll = "vertical", 0.0
                                else:
                                    orient, roll = "knob", 0.0
                                cand = HandleEstimate(
                                    xyz=(round(float(p3[0]), 4), round(float(p3[1]), 4), round(float(p3[2]), 4)),
                                    width_tan_m=round(bw_m, 4),
                                    height_z_m=round(bh_m, 4),
                                    protrusion_m=round(max(0.0, dn - 0.5 * frame.thickness_m), 4),
                                    orientation=orient,
                                    roll_deg=roll,
                                    confidence=round(min(0.95, 0.45 + 0.5 * sc), 3),
                                    source=f"sam3_{cam}",
                                )
                                if best_handle is None or cand.confidence > best_handle.confidence:
                                    best_handle = cand
                    except Exception:
                        continue
                if best_handle is not None and best_handle.confidence >= 0.72:
                    break

        if best_handle is None:
            best_handle = HandleEstimate(
                xyz=tuple(round(v, 4) for v in frame.front_center),
                width_tan_m=0.04,
                height_z_m=0.04,
                protrusion_m=0.0,
                orientation="knob",
                roll_deg=0.0,
                confidence=0.25,
                source="panel_fallback",
            )

        hinge = estimate_hinge_from_panel_and_handle(
            frame,
            best_handle.xyz,
            mode=mode,
            default_angle_deg=default_angle_deg,
            base_heading_deg=base_heading_deg,
        )
        return {
            "frame": frame,
            "handle": best_handle,
            "hinge": hinge,
        }



# ---------------------------------------------------------------------------
# 1. HexaShell + RoboDojo backend
# ---------------------------------------------------------------------------


class InterruptibleBridge:
    """Wraps HexaShell's Bridge so KillSwitch aborts Driver.transmit between simulation steps."""

    def __init__(self, raw_bridge: Any, kill_switch: RobotKillSwitch) -> None:
        self.raw = raw_bridge
        self.kill_switch = kill_switch

    def act(self, action: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.kill_switch.stopped:
            raise MotionInterrupted(self.kill_switch.reason or "kill switch triggered")
        res = self.raw.act(action)
        if self.kill_switch.stopped:
            raise MotionInterrupted(self.kill_switch.reason or "kill switch triggered")
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self.raw, name)


class HexaShellBackend(HexaShellMixin, BaseRobotBackend):
    """Drives RoboDojo (or any HexaShell RobotHost) with step-level KillSwitch and SAM3 perception."""

    kind = "hexashell-robodojo"

    def __init__(
        self,
        kill_switch: RobotKillSwitch,
        *,
        sam3_url: str = "http://127.0.0.1:18400",
        motion_speed: str = "v2",
        on_frame: Callable[[str, Frame], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__(kill_switch, on_frame=on_frame)
        self.sam3_url = sam3_url
        self.motion_speed = motion_speed
        self.on_event = on_event or (lambda ev: None)
        self.raw_bridge: Any = None
        self.bridge: InterruptibleBridge | None = None
        self.host: Any = None
        self.perception_ok: bool = False
        self.perception_error: str | None = None
        self._masks: dict[str, Any] = {}
        self._last_mask_id: str | None = None
        self._last_step_render: float = 0.0
        self._detailed_instruction: str = ""
        self._arm_picked_ids: dict[str, set[int]] = {}

    @property
    def connected(self) -> bool:
        return self.host is not None and not host_is_over(self.host)

    def _dispatch_host(self, name: str, args: tuple = (), kwargs: dict[str, Any] | None = None) -> Any:
        if self.host is None:
            return None
        return self.host.dispatch(name, args, kwargs or {})

    def attach_bridge(self, raw_bridge: Any, info: dict[str, Any] | None = None) -> None:
        from hexashell.motion.ik import speed_named
        from hexashell.robot.host import RobotHost
        from hexashell.state import parse_obs

        seq, obs = raw_bridge.latest()
        if obs is None:
            raise RuntimeError("HexaShell bridge has no initial observation")
        extra_info = obs.get("extra_info") or obs.get("additional_info") or {}
        self._detailed_instruction = str(extra_info.get("detailed_instruction") or "")
        first = parse_obs(obs, seq)
        scene = None
        self.perception_ok = False
        self.perception_error = None
        if self.sam3_url:
            try:
                from hexashell.vision.scene import Scene

                scene = Scene(self.sam3_url, log=self._log)
                self.perception_ok = True
            except Exception as exc:
                self.perception_error = str(exc)
                self._log({"kind": "perception_unavailable", "error": str(exc)})

        wrapped = InterruptibleBridge(raw_bridge, self.kill_switch)
        with self._exec_lock:
            self.raw_bridge = raw_bridge
            self.bridge = wrapped
            self._masks.clear()
            self._last_mask_id = None
            with self._cache_lock:
                self._thing_meta.clear()
                self._arm_picked_ids.clear()
                self._overlay_step = None
                self._overlay_is_som = False
                self._pending_attachments.clear()
                self._scan_gen = 0
                self._resized_cache.clear()
            self.host = RobotHost(
                wrapped,
                first,
                scene=scene,
                log=self._log,
                attach=self._on_attach,
                on_step=self._on_step,
                speed=speed_named(self.motion_speed),
                two_hands=False,
            )
            self._refresh_cache(force_frames=True, info=info)
        self._log(
            {
                "kind": "episode_attached",
                "task_name": (info or {}).get("task_name") or first.info.get("task_name"),
                "perception": self.perception_ok,
                "perception_error": self.perception_error,
            }
        )

    def detach_verdict(self, verdict: dict[str, Any] | None) -> None:
        with self._cache_lock:
            self._cached_state["connected"] = False
            self._cached_state["verdict"] = dict(verdict or {})
        self._log({"kind": "episode_ended", "verdict": dict(verdict or {})})

    def _on_attach(self, kind: str, image: np.ndarray, caption: str) -> None:
        arr = np.asarray(image, dtype=np.uint8)
        h, w = arr.shape[:2]
        edge = 1280 if (kind == "wait" or (h > 0 and (w / h) > 2.2)) else 1024
        frame = _to_frame(arr, self._now_t(), caption or kind, force=True, max_edge=edge, quality=88)
        if frame is not None:
            with self._cache_lock:
                cur_step = self._cached_state.get("step")
                self._overlay_caption = caption
                self._overlay_step = cur_step
                self._overlay_is_som = False
            self._store_frame("overlay", frame)
            self._push_attachment(cur_step, kind, frame)

    def mark_cameras_shown(self, cams: Sequence[str]) -> None:
        host = self.host
        if host is None or host.snap is None:
            return
        try:
            shown = getattr(host, "shown", None)
            if isinstance(shown, dict):
                for c in cams:
                    if c in CAMERAS:
                        shown[c] = host.snap
            drv = getattr(host, "driver", None)
            if drv is not None and callable(getattr(drv, "new_turn", None)):
                drv.new_turn()
        except Exception:
            pass

    def _on_step(self, seq: int, obs: dict[str, Any], action: dict[str, Any] | None) -> None:
        now = time.monotonic()
        throttle_ok = (now - self._last_step_render) >= 0.25
        if throttle_ok:
            self._last_step_render = now
        self._refresh_cache(force_frames=False, render_frames=throttle_ok)

    def _refresh_cache(
        self,
        *,
        force_frames: bool = False,
        render_frames: bool = True,
        info: dict[str, Any] | None = None,
    ) -> None:
        host = self.host
        if host is None:
            return
        try:
            status = host._state()
            arms = {
                arm: {
                    "at": list(st.at),
                    "angles": list(st.angles),
                    "gripper": float(st.gripper),
                    "holding": st.holding,
                }
                for arm, st in status.arms.items()
            }
            step, step_limit = status.step, status.step_limit
        except Exception:
            arms, step, step_limit = {}, None, None

        things_out: list[dict[str, Any]] = []
        try:
            with self._cache_lock:
                meta_snap = {k: dict(v) for k, v in self._thing_meta.items()}
            for t in host._things():
                things_out.append(self._build_thing_dict(t, meta_snap))
        except Exception:
            pass

        with self._cache_lock:
            self._cached_state = {
                "connected": not host_is_over(host),
                "backend": self.kind,
                "perception": self.perception_ok,
                "sam3_url": self.sam3_url,
                "step": step,
                "step_limit": step_limit,
                "arms": arms,
                "verdict": host.verdict,
            }
            self._cached_things = things_out
            if host.snap is not None:
                self._cached_task = {
                    "instruction": host.snap.instruction or "",
                    "detailed_instruction": self._detailed_instruction,
                    "task_name": (info or {}).get("task_name") or (host.snap.info or {}).get("task_name") or "",
                }

        if render_frames and host.snap is not None:
            t_now = self._now_t()
            for cam in CAMERAS:
                img = host.snap.images.get(cam)
                if img is None:
                    continue
                self._ingest_cam(cam, img, t_now, force=force_frames)

    def _resync_after_interrupt(self) -> None:
        from hexashell.xpl.adapter import hold_still

        host = self.host
        if host is None:
            return
        d = host.driver
        for arm in host.rig.arms:
            d.command[arm] = d.now.arms[arm].joints.copy()
            d.grip_goal[arm] = float(np.clip(d.now.arms[arm].gripper, 0.0, 1.0))
            d.aim[arm] = None
            d.asked[arm] = None
        if self.raw_bridge is not None and not self.raw_bridge.over:
            _, obs = self.raw_bridge.latest()
            if obs is not None:
                try:
                    self.raw_bridge.act(hold_still(obs))
                except Exception:
                    pass

    def _goto_kwargs(
        self,
        cmd: RobotCommand,
        xyz: tuple[float, float, float],
        auto_yaw: float | None,
        dry_run: bool,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {"xyz": list(xyz), "dry_run": dry_run}
        for key in ("pitch", "roll", "grip", "path", "contact", "gentle"):
            if key in cmd.args:
                kw[key] = cmd.args[key]
        if "yaw" in cmd.args:
            if cmd.args["yaw"] == "auto":
                if auto_yaw is not None:
                    kw["yaw"] = auto_yaw
            else:
                kw["yaw"] = cmd.args["yaw"]
        elif auto_yaw is not None and "ref" in cmd.args:
            kw["yaw"] = auto_yaw
        return kw

    def preview_goto(self, cmd: RobotCommand, xyz: tuple[float, float, float], auto_yaw: float | None) -> tuple[bool, str]:
        if not self.connected:
            return False, "robot not connected"
        with self._exec_lock:
            try:
                kw = self._goto_kwargs(cmd, xyz, auto_yaw, dry_run=True)
                mv = self.host.dispatch("goto", (cmd.args["arm"],), kw)
                txt = str(mv)
                return bool(mv.reached) and ("NOT executed" not in txt), txt
            except Exception as exc:
                return False, f"dry-run failed: {exc}"

    def _snapshot_carried(self) -> tuple[dict[str, set[int]], dict[str, bool | None], dict[str, list[float]]]:
        carried: dict[str, set[int]] = {}
        holding: dict[str, bool | None] = {}
        poses: dict[str, list[float]] = {}
        if self.host is None:
            return carried, holding, poses
        scene = getattr(self.host, "scene", None)
        if scene is not None and getattr(scene, "carried", None):
            for arm, d in scene.carried.items():
                carried[arm] = {int(k) for k in (d or {}).keys()}
        try:
            st = self.host._state()
            for arm, ast in st.arms.items():
                holding[arm] = ast.holding
                poses[arm] = [float(v) for v in ast.at]
        except Exception:
            pass
        return carried, holding, poses

    def _update_pick_release_stale(
        self,
        prev_carried: dict[str, set[int]],
        prev_holding: dict[str, bool | None],
        *,
        dropped: bool = False,
        empty_close_arm: str | None = None,
    ) -> list[int]:
        cur_carried, cur_holding, cur_poses = self._snapshot_carried()
        to_stale: set[int] = set()
        arms = set(prev_holding) | set(cur_holding) | set(prev_carried) | set(cur_carried)
        with self._cache_lock:
            merged = list(self._cached_things)
            for arm in arms:
                ph = prev_holding.get(arm)
                nh = cur_holding.get(arm)
                pc = prev_carried.get(arm, set())
                nc = cur_carried.get(arm, set())
                if ph is not True and nh is True:
                    picked = set(nc)
                    if not picked and arm in cur_poses:
                        px, py, pz = cur_poses[arm]
                        best_d, best_id = 0.095, None
                        for t in merged:
                            c = t.get("center")
                            if not c or "stale" in (t.get("flags") or ()) or is_container_label(str(t.get("label") or "")):
                                continue
                            d = math.sqrt((float(c[0]) - px) ** 2 + (float(c[1]) - py) ** 2 + (float(c[2]) - pz) ** 2)
                            if d < best_d:
                                best_d, best_id = d, int(t["id"])
                        if best_id is not None:
                            picked.add(best_id)
                    if picked:
                        self._arm_picked_ids[arm] = picked
                elif (ph is True and nh is not True) or (dropped and (ph is True or pc or self._arm_picked_ids.get(arm))):
                    to_stale.update(pc)
                    to_stale.update(self._arm_picked_ids.pop(arm, set()))
                elif pc - nc:
                    to_stale.update(pc - nc)
                if nc:
                    self._arm_picked_ids.setdefault(arm, set()).update(nc)
            # Empty close right at a measured object's old location proves it is gone (moved/knocked over)
            if empty_close_arm and empty_close_arm in cur_poses and cur_holding.get(empty_close_arm) is not True:
                px, py, pz = cur_poses[empty_close_arm]
                best_d, best_id = 0.095, None
                for t in merged:
                    c = t.get("center")
                    if not c or "stale" in (t.get("flags") or ()) or str(t.get("on", "")).startswith("held by") or is_container_label(str(t.get("label") or "")):
                        continue
                    d = math.sqrt((float(c[0]) - px) ** 2 + (float(c[1]) - py) ** 2 + (float(c[2]) - pz) ** 2)
                    if d < best_d:
                        best_d, best_id = d, int(t["id"])
                if best_id is not None:
                    to_stale.add(best_id)
            return self._mark_ids_stale_locked(sorted(to_stale), skip_containers=True)

    def scan_scene(
        self,
        queries: Sequence[str],
        *,
        probe_subparts: bool = True,
        max_per_query: int = 6,
        max_total: int = 10,
        render_som: bool = True,
    ) -> dict[str, Any]:
        """Batch SAM3 find + measure + optional sub-part probing + combined Set-of-Mark overlay."""
        t0 = time.perf_counter()
        if self.host is None or self.host.over():
            return {"ok": False, "measured_ids": [], "refine_ids": [], "elapsed_ms": 0.0, "summary": "robot not connected"}
        if not self.perception_ok or getattr(self.host, "scene", None) is None:
            return {"ok": False, "measured_ids": [], "refine_ids": [], "elapsed_ms": 0.0, "summary": "perception unavailable"}

        clean_queries = [str(q).strip() for q in queries if str(q).strip()]
        if not clean_queries:
            return {"ok": True, "measured_ids": [], "refine_ids": [], "elapsed_ms": 0.0, "summary": "no queries"}

        measured_ids: list[int] = []
        seen_masks: list[Any] = []
        wide_parents: list[tuple[int, Any, dict[str, Any]]] = []
        som_items: dict[int, dict[str, Any]] = {}
        query_hits: dict[str, int] = {}
        occluded_roots: set[str] = set()

        def _is_dup(m: Any) -> bool:
            mp = getattr(m, "pixels", None)
            mc = getattr(m, "centroid", None)
            ma = max(1, int(getattr(m, "area", 1)))
            for s in seen_masks:
                sp = getattr(s, "pixels", None)
                if mp is not None and sp is not None and mask_iou(mp, sp) > 0.45:
                    return True
                sc = getattr(s, "centroid", None)
                sa = max(1, int(getattr(s, "area", 1)))
                if mc is not None and sc is not None:
                    d = math.hypot(float(mc[0]) - float(sc[0]), float(mc[1]) - float(sc[1]))
                    ratio = ma / sa
                    if d < 14.0 and 0.45 <= ratio <= 2.2:
                        return True
            return False

        with self._exec_lock:
            self._scan_gen += 1
            cur_gen = self._scan_gen
            head_rgb = self.host.snap.images.get("head") if self.host.snap is not None else None
            cur_step = int(self.host._state().step or 0)

            for q in clean_queries:
                if len(measured_ids) >= max_total:
                    break
                masks: list[Any] = []
                used_q = q
                for cand in (q, *fallback_queries(q)):
                    try:
                        res = list(self.host.dispatch("find", ("head", cand), {}) or [])
                    except Exception:
                        continue
                    if res and not masks:
                        masks = res
                        used_q = cand
                    # Ignore robot-arm-dominated or low-score masks when deciding whether to stop trying synonyms.
                    if any(
                        float(getattr(m, "score", 0.0)) >= 0.40 and float(getattr(m, "robot_share", 0.0)) <= 0.45
                        for m in res
                    ):
                        masks = res
                        used_q = cand
                        break
                raw_masks = list(masks)
                q_root = query_root(q) or query_root(used_q)
                if q_root and any(float(getattr(m, "score", 0.0)) >= 0.40 and float(getattr(m, "robot_share", 0.0)) > 0.45 for m in raw_masks):
                    occluded_roots.add(q_root)
                masks = [m for m in raw_masks if float(getattr(m, "robot_share", 0.0)) <= 0.45 and float(getattr(m, "score", 0.0)) >= 0.40]
                masks.sort(key=lambda m: -float(getattr(m, "score", 0.0)))
                query_hits[used_q] = len(masks)

                kept_for_q = 0
                for m in masks:
                    if kept_for_q >= max_per_query or len(measured_ids) >= max_total:
                        break
                    self._masks[f"M{m.id}"] = m
                    if _is_dup(m):
                        continue
                    try:
                        thing = self.host.dispatch("measure", (m,), {})
                    except Exception:
                        continue
                    if not getattr(thing, "found", False) or getattr(thing, "center_xyz", None) is None:
                        continue
                    meta = self._record_thing_meta(thing, head_rgb=head_rgb, mask=m)
                    tid = int(thing.id)
                    if tid not in measured_ids:
                        measured_ids.append(tid)
                    seen_masks.append(m)
                    kept_for_q += 1
                    som_items[tid] = {
                        "id": tid,
                        "box": meta.get("box") or list(m.box),
                        "pixels": getattr(m, "pixels", None),
                        "color": meta.get("color"),
                        "subpart": False,
                    }
                    if probe_subparts and any(f.startswith("wide>") for f in meta.get("flags") or ()) and not is_container_label(thing.label):
                        wide_parents.append((tid, m, meta))

            for pid, pmask, pmeta in wide_parents:
                if len(measured_ids) >= max_total:
                    break
                pbox = pmeta.get("box") or list(pmask.box)
                parea = max(1, int(pmeta.get("area") or pmask.area or 1))
                px0, py0, px1, py1 = pbox[0] - 12, pbox[1] - 12, pbox[2] + 12, pbox[3] + 12
                cands: list[tuple[float, str, Any]] = []
                for sq in GRASP_SUBPART_QUERIES:
                    try:
                        sres = list(self.host.dispatch("find", ("head", sq), {}) or [])
                    except Exception:
                        continue
                    for sm in sres:
                        sc = float(getattr(sm, "score", 0.0))
                        if sc < 0.50 or float(getattr(sm, "robot_share", 0.0)) > 0.35:
                            continue
                        sa = int(getattr(sm, "area", 0))
                        if sa < 120 or sa >= int(0.75 * parea):
                            continue
                        cx, cy = getattr(sm, "centroid", (-1, -1))
                        if not (px0 <= cx <= px1 and py0 <= cy <= py1):
                            continue
                        cands.append((sc, sq, sm))
                cands.sort(key=lambda x: -x[0])
                picked_masks: list[Any] = []
                picked_labels: set[str] = set()
                for sc, sq, sm in cands:
                    if len(picked_masks) >= 2 or len(measured_ids) >= max_total:
                        break
                    if sq in picked_labels and len(picked_masks) >= 1 and any(c[1] not in picked_labels for c in cands):
                        continue
                    sp = getattr(sm, "pixels", None)
                    if sp is not None and any(getattr(pm, "pixels", None) is not None and mask_iou(sp, pm.pixels) > 0.35 for pm in picked_masks):
                        continue
                    self._masks[f"M{sm.id}"] = sm
                    try:
                        st = self.host.dispatch("measure", (sm,), {})
                    except Exception:
                        continue
                    if not getattr(st, "found", False) or getattr(st, "center_xyz", None) is None:
                        continue
                    stid = int(st.id)
                    if stid == pid:
                        continue
                    smeta = self._record_thing_meta(st, head_rgb=head_rgb, mask=sm, parent_id=pid, subpart=True)
                    if stid not in measured_ids:
                        measured_ids.append(stid)
                    picked_masks.append(sm)
                    picked_labels.add(sq)
                    som_items[stid] = {
                        "id": stid,
                        "box": smeta.get("box") or list(sm.box),
                        "pixels": getattr(sm, "pixels", None),
                        "color": None,
                        "subpart": True,
                    }

            try:
                all_things = list(self.host._things())
                _, cur_holding, _ = self._snapshot_carried()
                self._mark_rescan_stale(
                    clean_queries=clean_queries,
                    query_hits=query_hits,
                    measured_ids=measured_ids,
                    cur_gen=cur_gen,
                    occluded_roots=occluded_roots,
                    all_things=all_things,
                    any_arm_holding=any(v is True for v in cur_holding.values()),
                )
            except Exception:
                pass

            if render_som and head_rgb is not None:
                with self._cache_lock:
                    meta_snap = dict(self._thing_meta)
                try:
                    for t in self.host._things():
                        tid = int(t.id)
                        if tid in som_items or not getattr(t, "found", False):
                            continue
                        if str(getattr(t, "on", "")).startswith("held by"):
                            continue
                        m = meta_snap.get(tid) or {}
                        if "stale" in (m.get("flags") or ()):
                            continue
                        if m.get("box"):
                            som_items[tid] = {"id": tid, "box": m["box"], "pixels": None, "color": m.get("color"), "subpart": m.get("subpart", False)}
                except Exception:
                    pass
                som_rgb = render_som_overlay(
                    head_rgb,
                    [som_items[k] for k in sorted(som_items)],
                    title=f"SoM scan ({len(som_items)} objs) | step {cur_step}",
                )
                frame = _to_frame(som_rgb, self._now_t(), f"som:{cur_step}", force=True, max_edge=640, quality=85)
                if frame is not None:
                    with self._cache_lock:
                        self._overlay_caption = f"scan: {', '.join(clean_queries)} -> {len(som_items)}"
                        self._overlay_step = cur_step
                        self._overlay_is_som = True
                    self._store_frame("overlay", frame)

            self._refresh_cache(force_frames=False)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        things = self.state_snapshot().get("things") or []
        by_id = {int(t["id"]): t for t in things}
        refine_ids = [
            tid
            for tid in measured_ids
            if tid in by_id and needs_refine({"hover": by_id[tid].get("hover"), "flags": by_id[tid].get("flags")}, by_id[tid].get("views"), by_id[tid].get("err_mm"))
        ]
        lines = [format_thing_compact(by_id[tid]) for tid in measured_ids if tid in by_id]
        summary = f"Scanned {clean_queries} in {elapsed_ms:.0f}ms -> {len(measured_ids)} measured" + (
            f" (refine: {', '.join(f'@T{i}' for i in refine_ids)})" if refine_ids else ""
        )
        return {
            "ok": bool(measured_ids),
            "queries": clean_queries,
            "query_hits": query_hits,
            "measured_ids": measured_ids,
            "refine_ids": refine_ids,
            "elapsed_ms": elapsed_ms,
            "lines": lines,
            "summary": summary,
        }

    def render_current_som(self) -> bool:
        """Re-draw non-stale Set-of-Mark `@T<id>` tags onto the latest `head` frame."""
        if self.host is None or self.host.snap is None:
            return False
        with self._exec_lock:
            head_rgb = self.host.snap.images.get("head")
            if head_rgb is None:
                return False
            cur_step = int(self.host._state().step or 0)
            with self._cache_lock:
                meta_snap = dict(self._thing_meta)
                held_ids = set().union(*self._arm_picked_ids.values()) if self._arm_picked_ids else set()
            som_items: list[dict[str, Any]] = []
            for t in self.host._things():
                if not getattr(t, "found", False):
                    continue
                tid = int(t.id)
                if tid in held_ids or str(getattr(t, "on", "")).startswith("held by"):
                    continue
                m = meta_snap.get(tid) or {}
                if "stale" in (m.get("flags") or ()):
                    continue
                box = m.get("box")
                if not box and getattr(t, "masks", None):
                    try:
                        hm = t.masks.get("head") if hasattr(t.masks, "get") else None
                        if hm is not None and getattr(hm, "box", None) is not None:
                            box = [int(v) for v in hm.box]
                    except Exception:
                        pass
                if box:
                    som_items.append({"id": tid, "box": box, "pixels": None, "color": m.get("color"), "subpart": m.get("subpart", False)})
            som_rgb = render_som_overlay(head_rgb, som_items, title=f"SoM ({len(som_items)} objs) | step {cur_step}")
            frame = _to_frame(som_rgb, self._now_t(), f"som:{cur_step}", force=True, max_edge=640, quality=85)
            if frame is None:
                return False
            with self._cache_lock:
                self._overlay_caption = f"SoM ({len(som_items)} objs)"
                self._overlay_step = cur_step
                self._overlay_is_som = True
            self._store_frame("overlay", frame)
            return True

    def execute(
        self,
        cmd: RobotCommand,
        resolved_xyz: tuple[float, float, float] | None = None,
        auto_yaw: float | None = None,
    ) -> ExecOutcome:
        from hexashell.kernel.host import CallFailed, Stop

        if self.host is None or self.host.over():
            return ExecOutcome(False, "No active RoboDojo episode connected.", episode_over=self.host is not None)

        prev_carried_exc: dict[str, set[int]] = {}
        prev_holding_exc: dict[str, bool | None] = {}
        with self._exec_lock:
            try:
                if cmd.verb in ("goto", "grip", "home"):
                    prev_carried_exc, prev_holding_exc, _ = self._snapshot_carried()
                if cmd.verb == "look":
                    masks_arg = cmd.args.get("masks")
                    masks: Any = None
                    if isinstance(masks_arg, list):
                        resolved_masks: list[Any] = []
                        things_cache: list[Any] | None = None
                        for ref in masks_arg:
                            key = str(ref).strip().lstrip("@").upper()
                            if key in self._masks:
                                resolved_masks.append(self._masks[key])
                            elif key.startswith("T") and key[1:].isdigit():
                                tid = int(key[1:])
                                if things_cache is None:
                                    things_cache = list(self.host._things())
                                for ex in things_cache:
                                    if int(ex.id) == tid:
                                        resolved_masks.append(ex)
                                        break
                        masks = resolved_masks or None
                    elif masks_arg:
                        masks = list(self._masks.values()) or None
                    look_kw: dict[str, Any] = {
                        "cams": cmd.args["cams"],
                        "grid": bool(cmd.args.get("grid")),
                        "masks": masks,
                        "tile": bool(cmd.args.get("tile")),
                    }
                    if cmd.args.get("marks"):
                        look_kw["marks"] = cmd.args["marks"]
                    if cmd.args.get("crop") is not None:
                        look_kw["crop"] = cmd.args["crop"]
                    if cmd.args.get("zoom") is not None:
                        look_kw["zoom"] = cmd.args["zoom"]
                    res = self.host.dispatch("look", (), look_kw)
                    self.host.pictures_shown()
                    self._refresh_cache(force_frames=True)
                    return ExecOutcome(True, str(res))

                if cmd.verb == "find":
                    cam = cmd.args["cam"]
                    kw: dict[str, Any] = {}
                    for opt in ("at", "box", "points", "labels"):
                        if opt in cmd.args:
                            kw[opt] = cmd.args[opt]
                    query = None if kw else cmd.args.get("query")
                    masks = self.host.dispatch("find", (cam, query), kw)
                    items = []
                    for m in masks:
                        self._masks[f"M{m.id}"] = m
                        items.append(
                            {
                                "id": f"M{m.id}",
                                "label": m.label,
                                "score": round(float(m.score), 3),
                                "centroid": [round(float(v), 1) for v in m.centroid],
                            }
                        )
                    if items:
                        self._last_mask_id = items[0]["id"]
                    if masks:
                        try:
                            self.host.dispatch("look", (), {"cams": cam, "masks": masks, "note": f"find {query or kw}"})
                        except Exception:
                            pass
                    self._refresh_cache(force_frames=False)
                    return ExecOutcome(
                        bool(items),
                        str(masks) if items else f"No match for {query or kw} in {cam}",
                        data={"masks": items},
                    )

                if cmd.verb == "to_world":
                    kw_tw: dict[str, Any] = {}
                    if "z" in cmd.args:
                        kw_tw["z"] = cmd.args["z"]
                    if "pair" in cmd.args:
                        kw_tw["pair"] = cmd.args["pair"]
                    spot = self.host.dispatch("to_world", (cmd.args["cam"], cmd.args["xy"]), kw_tw)
                    return ExecOutcome(True, str(spot))

                if cmd.verb == "to_pixel":
                    px = self.host.dispatch("to_pixel", (cmd.args["xyz"], cmd.args["cam"]), {})
                    cam_name = cmd.args["cam"]
                    if px is None:
                        return ExecOutcome(False, f"{cmd.args['xyz']} is outside {cam_name} view")
                    return ExecOutcome(True, f"{cam_name} pixel ({px[0]:.1f}, {px[1]:.1f})")

                if cmd.verb == "measure":
                    target_raw = cmd.args["target"].strip()
                    key = target_raw.lstrip("@").upper()
                    if key in ("LAST", "M_LAST", "MLAST"):
                        last_mid = getattr(self, "_last_mask_id", None)
                        if not last_mid:
                            return ExecOutcome(False, "No prior `find` mask for @last; run `find` first.")
                        key = str(last_mid).upper()
                    target: Any = None
                    if key in self._masks:
                        target = self._masks[key]
                    elif key.startswith("T") and key[1:].isdigit():
                        tid = int(key[1:])
                        for existing in self.host._things():
                            if existing.id == tid:
                                target = existing
                                break
                    if target is None:
                        target = target_raw[1:] if target_raw.startswith("@") else target_raw
                    thing = self.host.dispatch("measure", (target,), {})
                    if thing.found:
                        head_rgb = self.host.snap.images.get("head") if self.host.snap is not None else None
                        self._record_thing_meta(thing, head_rgb=head_rgb)
                        with self._cache_lock:
                            self._scan_gen += 1
                            m_upd = dict(self._thing_meta.get(int(thing.id)) or {})
                            m_upd["scan_gen"] = self._scan_gen
                            m_upd["flags"] = [f for f in (m_upd.get("flags") or ()) if f != "stale"]
                            self._thing_meta[int(thing.id)] = m_upd
                    if thing.found and getattr(thing, "masks", None):
                        try:
                            self.host.dispatch("look", (), {"cams": "head", "masks": thing, "note": f"measure T{thing.id}"})
                        except Exception:
                            pass
                    self._refresh_cache(force_frames=False)
                    return ExecOutcome(
                        bool(thing.found),
                        str(thing),
                        data={"thing_id": f"T{thing.id}" if thing.found else None, "found": bool(thing.found)},
                    )

                if cmd.verb == "goto":
                    assert resolved_xyz is not None
                    if cmd.args.get("dry_run"):
                        kw = self._goto_kwargs(cmd, resolved_xyz, auto_yaw, dry_run=True)
                        mv = self.host.dispatch("goto", (cmd.args["arm"],), kw)
                        txt = str(mv)
                        ok_prev = bool(getattr(mv, "reached", False)) and ("NOT executed" not in txt)
                        tag = "REACHABLE" if ok_prev else "UNREACHABLE"
                        return ExecOutcome(ok=ok_prev, summary=f"[DRY-RUN {tag}] {txt}", not_executed=not ok_prev)
                    kw = self._goto_kwargs(cmd, resolved_xyz, auto_yaw, dry_run=False)
                    mv = self.host.dispatch("goto", (cmd.args["arm"],), kw)
                    stale_marked = self._update_pick_release_stale(prev_carried_exc, prev_holding_exc, dropped=bool(mv.dropped))
                    self._refresh_cache(force_frames=True)
                    arm_st = self.state_snapshot()["arms"].get(cmd.args["arm"]) or {}
                    return ExecOutcome(
                        ok=bool(mv.ok),
                        summary=str(mv),
                        blocked=bool(mv.blocked),
                        dropped=bool(mv.dropped),
                        not_executed=not bool(getattr(mv, "moved", True)),
                        lag_mm=float(mv.lag_mm),
                        holding=arm_st.get("holding"),
                        data={"stale_marked": stale_marked} if stale_marked else {},
                    )

                if cmd.verb == "grip":
                    gp = self.host.dispatch("gripper", (cmd.args["arm"], cmd.args["opening"]), {})
                    opening = cmd.args["opening"]
                    was_close = opening == "close" or (isinstance(opening, (int, float)) and float(opening) <= 0.25)
                    empty_arm = str(cmd.args["arm"]) if (was_close and gp.holding is False) else None
                    stale_marked = self._update_pick_release_stale(
                        prev_carried_exc, prev_holding_exc, dropped=False, empty_close_arm=empty_arm
                    )
                    self._refresh_cache(force_frames=True)
                    gp_data: dict[str, Any] = {}
                    if stale_marked:
                        gp_data["stale_marked"] = stale_marked
                    wm = getattr(gp, "width_m", None)
                    if wm is not None:
                        gp_data["width_m"] = float(wm)
                    return ExecOutcome(
                        ok=not bool(gp.halt or gp.refused),
                        summary=str(gp),
                        blocked=bool(gp.halt == "Blocked"),
                        not_executed=bool(gp.refused),
                        holding=gp.holding,
                        data=gp_data,
                    )

                if cmd.verb == "home":
                    hm = self.host.dispatch("home", (cmd.args["arm"],), {})
                    self._refresh_cache(force_frames=True)
                    return ExecOutcome(ok=bool(hm.ok), summary=str(hm), dropped=bool(getattr(hm, "dropped", False)))

                if cmd.verb == "wait":
                    steps = int(cmd.args["steps"])
                    sample = int(cmd.args["sample"]) if "sample" in cmd.args else (3 if steps >= 40 else 1)
                    sample = max(1, min(6, sample, steps))
                    if sample <= 1:
                        wt = self.host.dispatch("wait", (steps,), {})
                        self._refresh_cache(force_frames=True)
                        return ExecOutcome(ok=True, summary=str(wt))
                    base_chunk = steps // sample
                    rem = steps % sample
                    chunks = [base_chunk + (1 if i < rem else 0) for i in range(sample)]
                    snaps: list[tuple[int, int | None, np.ndarray]] = []
                    elapsed = 0
                    wt_last: Any = None
                    try:
                        for ch in chunks:
                            if self.kill_switch.stopped:
                                raise MotionInterrupted(self.kill_switch.reason or "stopped")
                            wt_last = self.host.dispatch("wait", (ch,), {})
                            elapsed += ch
                            if self.host.snap is not None:
                                hrgb = self.host.snap.images.get("head")
                                if hrgb is not None:
                                    snaps.append((elapsed, self.host.snap.step, np.asarray(hrgb, dtype=np.uint8).copy()))
                    finally:
                        self._refresh_cache(force_frames=True)
                        if len(snaps) >= 2:
                            self._on_attach("wait", render_wait_strip(snaps, steps), f"wait: {len(snaps)} head frames over {steps} steps")
                    return ExecOutcome(ok=True, summary=f"Waited {elapsed} steps (captured {len(snaps)} head frames)")

                return ExecOutcome(False, f"unsupported backend command {cmd.verb!r}")
            except MotionInterrupted as exc:
                self._resync_after_interrupt()
                self._refresh_cache(force_frames=True)
                return ExecOutcome(False, f"INTERRUPTED: {exc}", interrupted=True)
            except CallFailed as exc:
                kind, summary, is_blocked, is_dropped, is_not_exec = classify_call_failed(exc)
                stale_marked: list[int] = []
                if cmd.verb in ("goto", "grip", "home") and (prev_holding_exc or prev_carried_exc):
                    stale_marked = self._update_pick_release_stale(prev_carried_exc, prev_holding_exc, dropped=is_dropped)
                self._refresh_cache(force_frames=True)
                arm_name = cmd.args.get("arm")
                arm_st = (self.state_snapshot().get("arms") or {}).get(arm_name) if isinstance(arm_name, str) else None
                return ExecOutcome(
                    False,
                    summary,
                    blocked=is_blocked,
                    dropped=is_dropped,
                    not_executed=is_not_exec,
                    holding=arm_st.get("holding") if arm_st else None,
                    data={"call_failed_kind": kind, **({"stale_marked": stale_marked} if stale_marked else {})},
                )
            except Stop as exc:
                self._refresh_cache(force_frames=True)
                return ExecOutcome(False, f"EpisodeOver: {exc}", episode_over=True)
            except Exception as exc:
                if type(exc).__name__ == "Refused":
                    self._refresh_cache(force_frames=False)
                    return ExecOutcome(False, f"Refused: {exc}", not_executed=True)
                raise

    def finish(self) -> None:
        if self.raw_bridge is not None and not self.raw_bridge.over:
            self.raw_bridge.finish()


# ---------------------------------------------------------------------------
# 2. MockRobotBackend (instant standalone demo without Isaac Sim)
# ---------------------------------------------------------------------------


@dataclass
class _MockObj:
    id: int
    label: str
    xyz: list[float]
    size: tuple[float, float, float]
    color: tuple[int, int, int]
    held_by: str | None = None


class MockRobotBackend(BaseRobotBackend):
    """Fast in-memory multi-embodiment simulator supporting RoboDojo, RoboTwin, LIBERO, and RoboCasa profiles."""

    kind = "mock-tabletop"
    TABLE_Z = 0.765

    def __init__(
        self,
        kill_switch: RobotKillSwitch,
        *,
        step_delay_s: float = 0.04,
        on_frame: Callable[[str, Frame], None] | None = None,
        profile: str | EmbodimentProfile | None = "robodojo",
    ) -> None:
        super().__init__(kill_switch, on_frame=on_frame, profile=profile)
        self.step_delay_s = step_delay_s
        self.step = 0
        self.step_limit = 500
        tz = self.profile.table_z if self.profile.table_z is not None else (0.90 if self.profile.name == "robocasa" else 0.765)
        self.TABLE_Z = float(tz)
        self.base: list[float] | None = [0.0, 0.0, 0.0] if self.profile.has_mobile_base else None
        if self.profile.is_single_arm:
            arm_name = self.profile.default_arm
            home_z = round(self.TABLE_Z + 0.25, 3)
            self.arms: dict[str, dict[str, Any]] = {
                arm_name: {"at": [0.32, 0.0, home_z], "angles": [90.0, 0.0, 0.0], "gripper": 1.0, "holding": False},
            }
            self._home_pose = {arm_name: [0.32, 0.0, home_z]}
            self.objects: list[_MockObj] = [
                _MockObj(1, "red block", [0.44, -0.08, self.TABLE_Z + 0.025], (0.05, 0.05, 0.05), (220, 68, 55)),
                _MockObj(2, "blue block", [0.46, 0.08, self.TABLE_Z + 0.025], (0.05, 0.05, 0.05), (66, 133, 244)),
                _MockObj(3, "green cup", [0.40, 0.14, self.TABLE_Z + 0.040], (0.06, 0.06, 0.08), (52, 168, 83)),
                _MockObj(4, "tray", [0.44, 0.0, self.TABLE_Z + 0.010], (0.16, 0.12, 0.02), (180, 150, 95)),
            ]
            if self.profile.supports_rim_pick:
                self.objects.append(
                    _MockObj(5, "ceramic bowl", [0.48, -0.14, self.TABLE_Z + 0.030], (0.14, 0.14, 0.06), (220, 220, 230))
                )
        else:
            home_z = round(self.TABLE_Z + 0.195, 3)
            self.arms = {
                "left": {"at": [-0.26, -0.26, home_z], "angles": [90.0, 0.0, 0.0], "gripper": 1.0, "holding": False},
                "right": {"at": [0.26, -0.26, home_z], "angles": [90.0, 0.0, 0.0], "gripper": 1.0, "holding": False},
            }
            self._home_pose = {"left": [-0.26, -0.26, home_z], "right": [0.26, -0.26, home_z]}
            self.objects = [
                _MockObj(1, "red block", [-0.12, -0.04, self.TABLE_Z + 0.025], (0.05, 0.05, 0.05), (220, 68, 55)),
                _MockObj(2, "blue block", [0.02, 0.06, self.TABLE_Z + 0.025], (0.05, 0.05, 0.05), (66, 133, 244)),
                _MockObj(3, "green cup", [0.16, -0.02, self.TABLE_Z + 0.040], (0.06, 0.06, 0.08), (52, 168, 83)),
                _MockObj(4, "tray", [0.02, -0.16, self.TABLE_Z + 0.010], (0.16, 0.12, 0.02), (180, 150, 95)),
            ]
        self._measured: dict[int, dict[str, Any]] = {}
        self._mask_seq = 0
        self._cached_task = {
            "instruction": f"Headless {self.profile.name} mock",
            "task_name": f"mock_{self.profile.name}",
        }
        self._sync(force=True)

    @staticmethod
    def _world_to_head_px(x: float, y: float, w: int = 640, h: int = 480) -> tuple[int, int]:
        u = int((x + 0.55) / 1.10 * w)
        v = int((0.40 - y) / 0.85 * h)
        return max(0, min(w - 1, u)), max(0, min(h - 1, v))

    def _render_cam(self, cam: str, *, highlight: set[int] | None = None, grid: bool = False) -> np.ndarray:
        w, h = 640, 480
        img = Image.new("RGB", (w, h), (22, 26, 33))
        draw = ImageDraw.Draw(img)

        if cam in self.profile.overview_cams:
            draw.rectangle([48, 36, w - 48, h - 36], fill=(42, 47, 56), outline=(92, 102, 120), width=2)
            if grid:
                for gx in range(-4, 5):
                    px, _ = self._world_to_head_px(gx * 0.1, 0.0, w, h)
                    draw.line([(px, 36), (px, h - 36)], fill=(58, 64, 76), width=1)
                for gy in range(-3, 4):
                    _, py = self._world_to_head_px(0.0, gy * 0.1, w, h)
                    draw.line([(48, py), (w - 48, py)], fill=(58, 64, 76), width=1)
            for obj in self.objects:
                u, v = self._world_to_head_px(obj.xyz[0], obj.xyz[1], w, h)
                rx = max(12, int(obj.size[0] * 320))
                ry = max(12, int(obj.size[1] * 320))
                outline = (255, 224, 102) if (highlight and obj.id in highlight) else (230, 235, 245)
                lw = 3 if (highlight and obj.id in highlight) else 1
                draw.rectangle([u - rx, v - ry, u + rx, v + ry], fill=obj.color, outline=outline, width=lw)
                draw.text((u - rx, v - ry - 14), f"T{obj.id} {obj.label}", fill=(240, 244, 248))
            bases = {"left": (-0.30, -0.40), "right": (0.30, -0.40), "arm": (0.0, 0.0)}
            colors = {"left": (110, 200, 255), "right": (255, 165, 110), "arm": (130, 225, 175)}
            for arm, st in self.arms.items():
                bu, bv = self._world_to_head_px(*bases.get(arm, (0.0, -0.35)), w, h)
                eu, ev = self._world_to_head_px(st["at"][0], st["at"][1], w, h)
                col = colors.get(arm, (180, 200, 255))
                draw.line([(bu, bv), (eu, ev)], fill=col, width=6)
                r = 11 if st["gripper"] > 0.35 else 6
                draw.ellipse([eu - r, ev - r, eu + r, ev + r], fill=col, outline=(255, 255, 255), width=2)
                draw.text((eu + 12, ev - 6), f"{arm} z={st['at'][2]:.2f}", fill=col)
        else:
            arm = self.profile.default_arm
            for a_name, w_cam in self.profile.wrist_cams.items():
                if w_cam == cam:
                    arm = a_name
                    break
            st = self.arms[arm]
            ax, ay, az = st["at"]
            scale = 1400.0 / max(0.18, az - self.TABLE_Z + 0.14)
            draw.rectangle([0, 0, w, h], fill=(34, 39, 48))
            for obj in self.objects:
                dx = obj.xyz[0] - ax
                dy = obj.xyz[1] - ay
                u = int(w / 2 + dx * scale)
                v = int(h / 2 - dy * scale)
                rx = max(14, int(obj.size[0] * scale * 0.5))
                ry = max(14, int(obj.size[1] * scale * 0.5))
                if -rx <= u <= w + rx and -ry <= v <= h + ry:
                    draw.rectangle([u - rx, v - ry, u + rx, v + ry], fill=obj.color, outline=(240, 240, 240), width=2)
                    draw.text((u - rx, v - ry - 14), obj.label, fill=(245, 245, 245))
            gap = int(18 + st["gripper"] * 48)
            draw.rectangle([w // 2 - gap - 18, h - 70, w // 2 - gap, h], fill=(180, 190, 205))
            draw.rectangle([w // 2 + gap, h - 70, w // 2 + gap + 18, h], fill=(180, 190, 205))
            draw.text(
                (12, 32),
                f"at=({ax:.3f},{ay:.3f},{az:.3f}) grip={st['gripper']:.2f} hold={st['holding']}",
                fill=(210, 220, 235),
            )

        draw.rectangle([0, 0, w, 24], fill=(12, 15, 20))
        draw.text((10, 6), f"MOCK {cam} | step {self.step}/{self.step_limit} | RUA-Flow", fill=(180, 210, 255))
        return np.asarray(img, dtype=np.uint8)

    def _sync(self, *, force: bool = False) -> None:
        for obj in self.objects:
            if obj.held_by is not None:
                st = self.arms[obj.held_by]
                obj.xyz = [st["at"][0], st["at"][1], st["at"][2]]
        with self._cache_lock:
            self._cached_state = {
                "connected": True,
                "backend": self.kind,
                "profile": self.profile.name,
                "perception": True,
                "sam3_url": "mock",
                "step": self.step,
                "step_limit": self.step_limit,
                "arms": {
                    a: {
                        "at": [round(v, 4) for v in st["at"]],
                        "angles": list(st["angles"]),
                        "gripper": round(float(st["gripper"]), 3),
                        "holding": st["holding"],
                    }
                    for a, st in self.arms.items()
                },
                **({"base": [round(self.base[0], 4), round(self.base[1], 4)], "heading": round(self.base[2], 1)} if self.base is not None else {}),
                "verdict": None,
            }
            self._cached_things = list(self._measured.values())
        t_now = self._now_t()
        for cam in self.profile.cameras:
            rgb = self._render_cam(cam)
            self._ingest_cam(cam, rgb, t_now, force=force)

    def _find_objs(self, query: str) -> list[_MockObj]:
        q = query.strip().lstrip("@").lower()
        for obj in self.objects:
            if q in (f"t{obj.id}", str(obj.id), obj.label.lower()):
                return [obj]
        tokens = [tok for tok in q.split() if tok not in ("the", "a", "an", "on", "table")]
        return [obj for obj in self.objects if any(tok in obj.label.lower() for tok in tokens)]

    def preview_rim_pick(
        self, cmd: RobotCommand, xyz: tuple[float, float, float] | None,
    ) -> tuple[float, float, float]:
        if xyz is None:
            hits = self._find_objs(str(cmd.args.get("query") or ""))
            if not hits:
                raise ValueError("rim_pick: target not found")
            xyz = tuple(hits[0].xyz)
        return xyz[0], xyz[1], xyz[2] + 0.01

    def _move_arm(self, arm: str, target: list[float]) -> ExecOutcome:
        st = self.arms[arm]
        cur = list(st["at"])
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(cur, target)))
        steps = max(1, int(math.ceil(dist / 0.025)))
        for i in range(1, steps + 1):
            if self.kill_switch.stopped:
                self._sync(force=True)
                return ExecOutcome(
                    False,
                    f"INTERRUPTED mid-move at step {i - 1}/{steps}: {self.kill_switch.reason}",
                    interrupted=True,
                    holding=st["holding"],
                )
            frac = i / steps
            st["at"] = [cur[j] + (target[j] - cur[j]) * frac for j in range(3)]
            self.step += 1
            self._sync(force=(i == steps))
            if self.step_delay_s > 0:
                time.sleep(self.step_delay_s)
        return ExecOutcome(
            True,
            f"Move {arm}: at ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}) {steps} steps",
            holding=st["holding"],
        )

    def scan_scene(
        self,
        queries: Sequence[str],
        *,
        probe_subparts: bool = True,
        max_per_query: int = 6,
        max_total: int = 10,
        render_som: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        measured_ids: list[int] = []
        clean_queries = [str(q).strip() for q in queries if str(q).strip()]
        for q in clean_queries:
            hits = self._find_objs(q)
            if not hits:
                for alt in fallback_queries(q):
                    hits = self._find_objs(alt)
                    if hits:
                        break
            for obj in hits[:max_per_query]:
                if len(measured_ids) >= max_total:
                    break
                if obj.id in measured_ids:
                    continue
                res = self.execute(RobotCommand("measure", {"target": obj.label}, f'measure "{obj.label}"'))
                if res.ok:
                    measured_ids.append(obj.id)
        if render_som and measured_ids:
            rgb = self._render_cam(self.profile.primary_cam, highlight=set(measured_ids))
            frame = _to_frame(rgb, self._now_t(), f"som:{self.step}", force=True)
            if frame is not None:
                with self._cache_lock:
                    self._overlay_caption = f"scan: {', '.join(clean_queries)} -> {len(measured_ids)}"
                    self._overlay_step = self.step
                    self._overlay_is_som = True
                self._store_frame("overlay", frame)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        by_id = {int(t["id"]): t for t in self.state_snapshot().get("things") or []}
        lines = [format_thing_compact(by_id[tid]) for tid in measured_ids if tid in by_id]
        return {
            "ok": bool(measured_ids),
            "queries": clean_queries,
            "measured_ids": measured_ids,
            "refine_ids": [],
            "elapsed_ms": elapsed_ms,
            "lines": lines,
            "summary": f"Scanned {clean_queries} in {elapsed_ms:.0f}ms -> {len(measured_ids)} measured",
        }

    def execute(
        self,
        cmd: RobotCommand,
        resolved_xyz: tuple[float, float, float] | None = None,
        auto_yaw: float | None = None,
    ) -> ExecOutcome:
        with self._exec_lock:
            if self.kill_switch.stopped:
                return ExecOutcome(False, self.kill_switch.reason or "stopped", interrupted=True)
            if cmd.verb == "look":
                cam = self.profile.primary_cam if cmd.args["cams"] == "all" else cmd.args["cams"]
                hl = set(self._measured.keys()) if cmd.args.get("masks") else None
                rgb = self._render_cam(cam, highlight=hl, grid=bool(cmd.args.get("grid")))
                frame = _to_frame(rgb, self._now_t(), f"look:{cmd.args['cams']}", force=True)
                if frame is not None:
                    with self._cache_lock:
                        self._overlay_caption = f"look: {cmd.args['cams']}"
                        self._overlay_step = self.step
                        self._overlay_is_som = False
                    self._store_frame("overlay", frame)
                    if any(cmd.args.get(k) for k in ("grid", "masks", "tile", "crop", "marks")):
                        self._push_attachment(self.step, "look", frame)
                self._sync(force=True)
                return ExecOutcome(True, f"Looked at {cmd.args['cams']}")

            if cmd.verb == "find":
                query = cmd.args.get("query") or "object"
                hits = self._find_objs(query)
                items = []
                for obj in hits:
                    self._mask_seq += 1
                    u, v = self._world_to_head_px(obj.xyz[0], obj.xyz[1])
                    items.append({"id": f"M{self._mask_seq}", "label": obj.label, "score": 0.96, "centroid": [u, v]})
                if hits:
                    rgb = self._render_cam(self.profile.primary_cam, highlight={o.id for o in hits})
                    frame = _to_frame(rgb, self._now_t(), f"find:{query}", force=True)
                    if frame is not None:
                        with self._cache_lock:
                            self._overlay_caption = f"find {self.profile.primary_cam} {query!r} -> {len(hits)}"
                        self._store_frame("overlay", frame)
                return ExecOutcome(
                    bool(items),
                    f"Found {len(items)} mask(s): {[i['label'] for i in items]}",
                    data={"masks": items},
                )

            if cmd.verb == "measure":
                target = cmd.args["target"]
                hits = self._find_objs(target)
                if not hits:
                    return ExecOutcome(False, f"NOT FOUND: {target!r}", data={"found": False})
                obj = hits[0]
                top = obj.xyz[2] + obj.size[2] / 2.0
                entry = {
                    "id": obj.id,
                    "label": obj.label,
                    "found": True,
                    "center": [round(v, 4) for v in obj.xyz],
                    "top": round(top, 4),
                    "on_z": round(self.TABLE_Z, 4),
                    "size": list(obj.size),
                    "grip_yaw": 0.0,
                    "on": f"held by {obj.held_by}" if obj.held_by else "table",
                    "views": list(self.profile.cameras[:2]),
                    "err_mm": 1.2,
                }
                self._measured[obj.id] = entry
                rgb = self._render_cam(self.profile.primary_cam, highlight={obj.id})
                frame = _to_frame(rgb, self._now_t(), f"measure:T{obj.id}", force=True)
                if frame is not None:
                    with self._cache_lock:
                        self._overlay_caption = f"Thing#T{obj.id} {obj.label!r} @ {entry['center']}"
                    self._store_frame("overlay", frame)
                self._sync(force=False)
                return ExecOutcome(
                    True,
                    f"Thing#{obj.id} {obj.label!r} center {tuple(entry['center'])} top {top:.3f} size {obj.size} 2 views ±1.2mm",
                    data={"thing_id": f"T{obj.id}", "found": True},
                )

            if cmd.verb == "to_world":
                z = float(cmd.args.get("z", self.TABLE_Z))
                return ExecOutcome(True, f"Spot (0.000, -0.200, {z:.3f}) from {cmd.args['cam']} {cmd.args['xy']} (1.2 mm/px)")

            if cmd.verb == "to_pixel":
                x, y, _ = cmd.args["xyz"]
                u, v = self._world_to_head_px(x, y)
                return ExecOutcome(True, f"{cmd.args['cam']} pixel ({u:.1f}, {v:.1f})")

            if cmd.verb == "goto":
                assert resolved_xyz is not None
                arm = cmd.args["arm"]
                if cmd.args.get("dry_run"):
                    return ExecOutcome(True, f"[DRY-RUN REACHABLE] {arm} -> {resolved_xyz}")
                for idx, k in enumerate(("pitch", "yaw", "roll")):
                    if k in cmd.args and cmd.args[k] is not None and cmd.args[k] != "auto":
                        self.arms[arm]["angles"][idx] = float(cmd.args[k])
                if "grip" in cmd.args:
                    val = cmd.args["grip"]
                    self.arms[arm]["gripper"] = 1.0 if val == "open" else 0.0 if val in ("close", "light") else float(val)
                return self._move_arm(arm, list(resolved_xyz))

            if cmd.verb == "drive":
                if self.base is None:
                    return ExecOutcome(False, "drive unsupported on fixed-base mock")
                bx, by, bhdg = self.base
                byaw = math.radians(bhdg)
                if "about" in cmd.args:
                    ax, ay = cmd.args["about"]
                    t = math.radians(cmd.args["turn"])
                    tx = ax + math.cos(t) * (bx - ax) - math.sin(t) * (by - ay)
                    ty = ay + math.sin(t) * (bx - ax) + math.cos(t) * (by - ay)
                elif "to" in cmd.args and isinstance(cmd.args["to"], (list, tuple)):
                    tx, ty = float(cmd.args["to"][0]), float(cmd.args["to"][1])
                else:
                    fwd = float(cmd.args.get("forward") or 0.0)
                    lft = float(cmd.args.get("left") or 0.0)
                    tx = bx + fwd * math.cos(byaw) - lft * math.sin(byaw)
                    ty = by + fwd * math.sin(byaw) + lft * math.cos(byaw)
                thdg = float(cmd.args["heading"]) if "heading" in cmd.args else bhdg + float(cmd.args.get("turn") or 0.0)
                if cmd.args.get("dry_run"):
                    return ExecOutcome(True, f"Drive (dry run): base would end at ({tx:.3f}, {ty:.3f}) heading {thdg:.0f}")
                dx, dy = tx - bx, ty - by
                self.base = [tx, ty, thdg]
                for st in self.arms.values():
                    st["at"] = [st["at"][0] + dx, st["at"][1] + dy, st["at"][2]]
                self.step += max(2, int(round(math.hypot(dx, dy) / 0.05)))
                self._sync(force=True)
                return ExecOutcome(True, f"Drive: base at ({tx:.3f}, {ty:.3f}) heading {thdg:.0f}")

            if cmd.verb in ("arc", "push_arc"):
                arm = cmd.args["arm"]
                ang = float(cmd.args["angle"])
                center = resolved_xyz or tuple(cmd.args.get("center") or (0.0, 0.0, self.TABLE_Z))
                if cmd.args.get("dry_run"):
                    return ExecOutcome(True, f"{cmd.verb} (dry run): reachable around {center} by {ang:.0f} deg")
                st = self.arms[arm]
                _, points = arc_extrema(st["at"], center, cmd.args.get("axis", (0, 0, 1)), ang)
                return self._move_arm(arm, points[-1])

            if cmd.verb == "rim_pick":
                arm = cmd.args["arm"]
                if cmd.args.get("dry_run"):
                    return ExecOutcome(True, f"RimPick (dry run): reachable with {arm}")
                tgt = resolved_xyz
                if tgt is None and cmd.args.get("query"):
                    hits = self._find_objs(str(cmd.args["query"]))
                    if hits:
                        tgt = tuple(hits[0].xyz)
                if tgt is None:
                    return ExecOutcome(False, "RimPick: target not found")
                x, y, z = self.preview_rim_pick(cmd, tgt)
                for height in (z + 0.10, z):
                    approach = self._move_arm(arm, [x, y, height])
                    if not approach.ok:
                        return approach
                st = self.arms[arm]
                caught = None
                for obj in self.objects:
                    if obj.held_by is None and math.hypot(obj.xyz[0] - tgt[0], obj.xyz[1] - tgt[1]) <= 0.12:
                        obj.held_by = arm
                        caught = obj
                        break
                st["gripper"] = 0.25 if caught else 0.05
                st["holding"] = caught is not None
                lift = float(cmd.args.get("lift", 0.10))
                if caught and lift > 0:
                    lifted = self._move_arm(arm, [st["at"][0], st["at"][1], st["at"][2] + lift])
                    if not lifted.ok:
                        return lifted
                self._sync(force=True)
                return ExecOutcome(
                    bool(caught),
                    f"RimPick: holding {caught.label!r} by rim" if caught else "RimPick: NOT holding",
                    holding=st["holding"],
                    data={"width_m": 0.02} if caught else {},
                )

            if cmd.verb == "grip":
                arm = cmd.args["arm"]
                opening = cmd.args["opening"]
                val = 1.0 if opening == "open" else 0.12 if opening in ("close", "light") else float(opening)
                st = self.arms[arm]
                st["gripper"] = val
                self.step += 2
                if val <= 0.25:
                    caught = None
                    for obj in self.objects:
                        if (
                            obj.held_by is None
                            and math.sqrt(sum((a - b) ** 2 for a, b in zip(obj.xyz, st["at"]))) <= 0.06
                        ):
                            obj.held_by = arm
                            caught = obj
                            break
                    st["holding"] = caught is not None
                    msg = f"Grip {arm}: closed on {caught.label!r} (holding)" if caught else f"Grip {arm}: closed empty"
                else:
                    released = None
                    for obj in self.objects:
                        if obj.held_by == arm:
                            obj.held_by = None
                            obj.xyz[2] = self.TABLE_Z + obj.size[2] / 2.0
                            released = obj
                    st["holding"] = False
                    msg = f"Grip {arm}: opened (released {released.label!r})" if released else f"Grip {arm}: opened"
                self._sync(force=True)
                return ExecOutcome(True, msg, holding=st["holding"])

            if cmd.verb == "home":
                arm = cmd.args["arm"]
                targets = self.profile.arms if arm == "both" else (arm,)
                notes = []
                for a in targets:
                    res = self._move_arm(a, list(self._home_pose[a]))
                    notes.append(res.summary)
                    if not res.ok:
                        return res
                return ExecOutcome(True, "; ".join(notes))

            if cmd.verb == "wait":
                steps = int(cmd.args["steps"])
                for _ in range(steps):
                    if self.kill_switch.stopped:
                        return ExecOutcome(False, f"INTERRUPTED during wait: {self.kill_switch.reason}", interrupted=True)
                    self.step += 1
                    if self.step_delay_s > 0:
                        time.sleep(min(0.03, self.step_delay_s))
                self._sync(force=False)
                return ExecOutcome(True, f"Waited {steps} steps")

            return ExecOutcome(False, f"unsupported command {cmd.verb!r}")
