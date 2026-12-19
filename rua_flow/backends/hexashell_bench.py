"""Multi-benchmark adapter wrapping HexaShell's BenchSession / ArmSession & Host stack.

Supports all HexaShell gripper benchmarks uniformly through `EmbodimentProfile`:
  - Dual-arm tabletop: `robotwin` (`RoboTwinSession` / `TwinHost`)
  - Single-arm tabletop: `libero` (`LiberoSession` / `LiberoHost`),
    `liberopro2` (`LiberoPro2Session` / `LiberoPro2Host`),
    `liberomax` (`MaxSession` / `LiberoHost`)
  - Single-arm mobile manipulator: `robocasa` (`CasaSession` / `CasaHost`)
"""

from __future__ import annotations

import math
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from freefall.types import Frame

from ..backend import BaseRobotBackend, ExecOutcome, _to_frame
from ..commands import RobotCommand
from ..paths import ensure_paths
from ..perception import (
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
from ..profiles import EmbodimentProfile, get_profile
from ..safety import MotionInterrupted, RobotKillSwitch

SUPPORTED_BENCHES = ("libero", "liberopro2", "liberomax", "robocasa", "robotwin")


@dataclass
class _BenchSettings:
    """Minimal Settings contract required by HexaShell BenchSession/ArmSession.open()."""

    sam3_url: str = ""
    depth: bool = True
    motion: str = "v2"
    skills: bool = False


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


class _BenchRecorder:
    """Minimal Recorder contract required by HexaShell BenchSession/ArmSession.open()."""

    def __init__(self, work_dir: Path, on_event: Callable[[dict[str, Any]], None]) -> None:
        self.dir = work_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._on_event = on_event

    def event(self, data: dict[str, Any]) -> None:
        try:
            self._on_event(_sanitize_json(dict(data)))
        except Exception:
            pass

    def state(self, data: dict[str, Any]) -> None:
        return None


class HexaShellBenchBackend(BaseRobotBackend):
    """Unified RUA-Flow backend for HexaShell's multi-benchmark simulator servers."""

    def __init__(
        self,
        kill_switch: RobotKillSwitch,
        *,
        bench: str,
        task: str,
        seed: int = 0,
        sim_python: str = "",
        env_file: str | None = None,
        egl_device: str | None = None,
        sam3_url: str = "http://127.0.0.1:18300",
        split: str | None = None,
        sim_socket: str | None = None,
        max_root: str | Path | None = None,
        max_manifest: str | Path | None = None,
        max_arm: str = "control",
        depth: bool = True,
        motion: str = "v2",
        work_dir: str | Path | None = None,
        session: Any | None = None,
        profile: str | EmbodimentProfile | None = None,
        on_frame: Callable[[str, Frame], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.bench = bench.strip().lower()
        self.kind = f"hexashell-{self.bench}"
        prof = get_profile(profile or self.bench)
        super().__init__(kill_switch, on_frame=on_frame, profile=prof)
        self.task = task
        self.seed = int(seed)
        self.sim_python = sim_python
        self.env_file = env_file
        self.egl_device = egl_device
        self.sam3_url = sam3_url
        self.split = split
        self.sim_socket = sim_socket
        self.max_root = Path(max_root).expanduser() if max_root else None
        self.max_manifest = Path(max_manifest).expanduser() if max_manifest else None
        self.max_arm = max_arm
        self.depth = bool(depth)
        self.motion = motion
        self._owns_work_dir = work_dir is None
        self.work_dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix=f"rua-flow-{self.bench}-"))
        self.on_event = on_event or (lambda ev: None)
        self._injected_session = session

        self.session: Any = None
        self.host: Any = None
        self.perception_ok: bool = False
        self.perception_error: str | None = None
        self._masks: dict[str, Any] = {}
        self._last_mask_id: str | None = None
        self._arm_picked_ids: dict[str, set[int]] = {}
        self._last_images: dict[str, np.ndarray] = {}

    @property
    def connected(self) -> bool:
        return self.session is not None and self.host is not None and not bool(getattr(self.session, "over", False))

    @property
    def _is_dual_host(self) -> bool:
        return self.profile.has_dual_arm

    def _log(self, event: dict[str, Any]) -> None:
        try:
            self.on_event(event)
        except Exception:
            pass

    def _on_attach(self, kind: str, image: np.ndarray, caption: str) -> None:
        try:
            arr = np.asarray(image, dtype=np.uint8)
            frame = _to_frame(arr, self._now_t(), caption or kind, max_edge=1280, quality=85, force=True)
            if frame is not None:
                cur_step = self._current_step()
                with self._cache_lock:
                    self._overlay_caption = caption or kind
                    self._overlay_step = cur_step
                    self._overlay_is_som = False
                self._store_frame("overlay", frame)
                self._push_attachment(cur_step, kind, frame)
        except Exception:
            pass

    def _current_step(self) -> int | None:
        if self.session is None:
            return None
        s = getattr(self.session, "step", None)
        return None if s is None else int(s)

    def open(self) -> dict[str, Any]:
        """Start the benchmark simulator server, open the episode, and populate initial observations."""
        ensure_paths()
        if self._injected_session is not None:
            sess = self._injected_session
        else:
            if not self.sim_python:
                raise ValueError(f"sim_python is required to open bench={self.bench!r}")
            if self.bench == "liberomax":
                import json as _json
                from hexashell.benches.liberomax.run import MaxSession, source_environment

                root_dir = self.max_root
                if root_dir is None:
                    raise ValueError("max_root (--max-root or $HEXASHELL_LIBEROMAX_ROOT) is required for bench='liberomax'")
                manifest_path = self.max_manifest or (root_dir / "benchmark" / "lite" / "libero_max_lite.json")
                cases = {c["case_id"]: c for c in _json.loads(manifest_path.read_text(encoding="utf-8"))["cases"]}
                if self.task not in cases:
                    raise ValueError(f"unknown liberomax case_id {self.task!r} in {manifest_path}")
                case = cases[self.task]
                self.work_dir.mkdir(parents=True, exist_ok=True)
                sim_env_file = source_environment(root_dir.resolve(), case, self.work_dir, self.env_file)
                sess = MaxSession(
                    case,
                    self.max_arm,
                    [],
                    python=self.sim_python,
                    env_file=sim_env_file,
                    egl_device=self.egl_device,
                )
            else:
                from hexashell.benches.run import make_session

                sess = make_session(
                    self.bench,
                    self.task,
                    self.seed,
                    python=self.sim_python,
                    env_file=self.env_file,
                    egl=self.egl_device,
                    split=self.split,
                )
            if self.sim_socket:
                sess.sim_socket = self.sim_socket

        settings = _BenchSettings(sam3_url=self.sam3_url, depth=self.depth, motion=self.motion, skills=False)
        rec = _BenchRecorder(self.work_dir, self._log)

        with self._exec_lock:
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
            sess.open(settings, rec, self._on_attach)
            self.session = sess
            self.host = sess.host
            self.perception_ok = bool(getattr(sess, "perception", False) or getattr(self.host, "scene", None) is not None)
            if not self.perception_ok and getattr(sess, "errors", None):
                self.perception_error = "; ".join(str(e) for e in sess.errors)

            # Refine dynamic table_z when reported by host (RoboTwin) or facts (LIBERO-Pro 2.0)
            dyn_tz = getattr(self.host, "table_z", None)
            if dyn_tz is None:
                tbl = (getattr(sess, "facts", None) or {}).get("table")
                if isinstance(tbl, dict) and tbl.get("z") is not None:
                    dyn_tz = tbl["z"]
            if dyn_tz is not None:
                self.profile = self.profile.with_table_z(float(dyn_tz))

            self._refresh_cache(force_frames=True)

        self._log(
            {
                "kind": "episode_attached",
                "bench": self.bench,
                "task_name": self.task,
                "seed": self.seed,
                "profile": self.profile.name,
                "table_z": self.profile.table_z,
                "perception": self.perception_ok,
                "perception_error": self.perception_error,
            }
        )
        return self.state_snapshot()

    def _refresh_cache(self, *, force_frames: bool = False) -> None:
        host = self.host
        sess = self.session
        if host is None or sess is None:
            return
        arms: dict[str, dict[str, Any]] = {}
        base_xy: list[float] | None = None
        heading: float | None = None
        step: int | None = self._current_step()
        step_limit: int | None = getattr(sess, "step_limit", None)
        try:
            st = host._state()
            if getattr(st, "step", None) is not None:
                step = int(st.step)
            if getattr(st, "step_limit", None) is not None:
                step_limit = int(st.step_limit)
            if hasattr(st, "arms") and isinstance(st.arms, dict):
                for a_name, ast in st.arms.items():
                    arms[str(a_name)] = {
                        "at": [round(float(v), 4) for v in ast.at],
                        "angles": [round(float(v), 1) for v in ast.angles],
                        "gripper": round(float(ast.gripper), 3),
                        "holding": ast.holding,
                    }
            else:
                a_name = self.profile.default_arm
                arms[a_name] = {
                    "at": [round(float(v), 4) for v in st.at],
                    "angles": [round(float(v), 1) for v in st.angles],
                    "gripper": round(float(st.gripper), 3),
                    "width_m": round(float(st.width_m), 4) if getattr(st, "width_m", None) is not None else None,
                    "holding": st.holding,
                }
                if getattr(st, "base", None) is not None:
                    base_xy = [round(float(v), 4) for v in st.base[:2]]
                if getattr(st, "heading", None) is not None:
                    heading = round(float(st.heading), 1)
        except Exception:
            pass

        things_out: list[dict[str, Any]] = []
        try:
            with self._cache_lock:
                meta_snap = {k: dict(v) for k, v in self._thing_meta.items()}
            for t in host._things():
                meta = meta_snap.get(int(t.id)) or {}
                warn = getattr(t, "warning", None)
                flags = list(meta.get("flags") or ())
                if not flags and warn:
                    flags = classify_mask_flags(
                        warn,
                        getattr(t, "views", None),
                        getattr(t, "err_mm", None),
                        getattr(t, "size", None),
                        t.label,
                    )
                things_out.append(
                    {
                        "id": t.id,
                        "label": t.label,
                        "found": bool(t.found),
                        "center": [round(float(v), 4) for v in t.center_xyz] if getattr(t, "center_xyz", None) is not None else None,
                        "top": float(t.top) if getattr(t, "top", None) is not None else None,
                        "size": list(t.size) if getattr(t, "size", None) is not None else None,
                        "grip_yaw": float(t.grip_yaw) if getattr(t, "grip_yaw", None) is not None else None,
                        "on": getattr(t, "on", None),
                        "on_z": float(t.on_z) if getattr(t, "on_z", None) is not None else None,
                        "round": bool(getattr(t, "round", False)),
                        "views": list(getattr(t, "views", None) or []),
                        "err_mm": float(t.err_mm) if getattr(t, "err_mm", None) is not None else None,
                        "color": meta.get("color"),
                        "flags": flags,
                        "hover": meta.get("hover") or parse_hover_hint(warn),
                        "parent_id": meta.get("parent_id"),
                        "step": getattr(t, "step", None),
                    }
                )
        except Exception:
            pass

        inst = str(getattr(sess, "instruction", None) or "")
        verdict = getattr(sess, "verdict", None)
        with self._cache_lock:
            self._cached_state = {
                "connected": not bool(getattr(sess, "over", False)),
                "backend": self.kind,
                "profile": self.profile.name,
                "bench": self.bench,
                "perception": self.perception_ok,
                "sam3_url": self.sam3_url,
                "step": step,
                "step_limit": step_limit,
                "table_z": self.profile.table_z,
                "arms": arms,
                **({"base": base_xy, "heading": heading} if base_xy is not None else {}),
                "verdict": dict(verdict) if isinstance(verdict, dict) else verdict,
            }
            self._cached_things = things_out
            self._cached_task = {
                "instruction": inst,
                "detailed_instruction": "",
                "task_name": self.task,
                "bench": self.bench,
                "seed": self.seed,
            }

        try:
            pics = sess.frames() if hasattr(sess, "frames") else host.pictures()
        except Exception:
            pics = {}
        if pics:
            t_now = self._now_t()
            for cam, img in pics.items():
                if img is None:
                    continue
                arr = np.asarray(img, dtype=np.uint8)
                self._last_images[cam] = arr
                self._ingest_cam(cam, arr, t_now, force=force_frames)

    def _goto_kwargs(
        self,
        cmd: RobotCommand,
        xyz: tuple[float, float, float],
        auto_yaw: float | None,
        dry_run: bool,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {"xyz": list(xyz), "dry_run": dry_run}
        if self._is_dual_host:
            for key in ("pitch", "roll", "grip", "path", "contact", "gentle"):
                if key in cmd.args:
                    kw[key] = cmd.args[key]
        else:
            for key in ("pitch", "roll", "grip"):
                if key in cmd.args:
                    kw[key] = cmd.args[key]
            if "speed" in cmd.args and cmd.args["speed"] is not None:
                kw["speed"] = max(0.01, min(0.25, float(cmd.args["speed"])))
            elif cmd.args.get("gentle"):
                kw["speed"] = 0.10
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
                pos = (cmd.args["arm"],) if self._is_dual_host else ()
                mv = self.session.dispatch("goto", pos, kw)
                txt = str(mv)
                return bool(getattr(mv, "reached", False)) and ("NOT executed" not in txt), txt
            except Exception as exc:
                return False, f"dry-run failed: {exc}"

    def _record_thing_meta(
        self,
        thing: Any,
        *,
        rgb: np.ndarray | None = None,
        mask: Any | None = None,
        cam: str | None = None,
        parent_id: int | None = None,
        subpart: bool | None = None,
    ) -> dict[str, Any]:
        tid = int(thing.id)
        with self._cache_lock:
            prev = dict(self._thing_meta.get(tid) or {})
        warn = getattr(thing, "warning", None) or ""
        text_hint = warn or str(thing)
        use_cam = cam or self.profile.primary_cam
        h_mask = mask
        if h_mask is None and getattr(thing, "masks", None):
            try:
                h_mask = thing.masks.get(use_cam) if hasattr(thing.masks, "get") else None
            except Exception:
                h_mask = None
        color = prev.get("color")
        box = prev.get("box")
        area = prev.get("area")
        if h_mask is not None:
            if getattr(h_mask, "box", None) is not None:
                box = [int(v) for v in h_mask.box]
            if getattr(h_mask, "area", None) is not None:
                area = int(h_mask.area)
            if rgb is not None and getattr(h_mask, "pixels", None) is not None:
                est = estimate_mask_color(rgb, h_mask.pixels)
                if est:
                    color = est
        views = list(getattr(thing, "views", None) or [])
        err_mm = getattr(thing, "err_mm", None)
        flags = classify_mask_flags(warn, views, err_mm, getattr(thing, "size", None), getattr(thing, "label", ""))
        hover = parse_hover_hint(text_hint) if (len(views) <= 1 or "rough" in flags or "occ" in flags) else None
        meta = {
            "color": color,
            "flags": flags,
            "hover": hover,
            "box": box,
            "area": area,
            "cam": use_cam,
            "parent_id": prev.get("parent_id") if parent_id is None else parent_id,
            "subpart": bool(prev.get("subpart", False)) if subpart is None else bool(subpart),
        }
        with self._cache_lock:
            self._thing_meta[tid] = meta
        return meta

    def _mark_ids_stale_locked(self, tids: Sequence[int], *, skip_containers: bool = True) -> list[int]:
        marked: list[int] = []
        id_set = {int(i) for i in tids}
        if not id_set:
            return marked
        for tid, m in list(self._thing_meta.items()):
            if m.get("parent_id") in id_set:
                id_set.add(int(tid))
        labels: dict[int, str] = {int(t["id"]): str(t.get("label") or "") for t in self._cached_things}
        for tid in sorted(id_set):
            if skip_containers and is_container_label(labels.get(tid, "")):
                continue
            m = dict(self._thing_meta.get(tid) or {})
            fl = list(m.get("flags") or ())
            if "stale" not in fl:
                fl.append("stale")
                m["flags"] = fl
                self._thing_meta[tid] = m
                marked.append(tid)
        if marked:
            marked_set = set(marked)
            for t in self._cached_things:
                if int(t["id"]) in marked_set:
                    fl = list(t.get("flags") or ())
                    if "stale" not in fl:
                        fl.append("stale")
                        t["flags"] = fl
            self._overlay_step = None
        return marked

    def _snapshot_holding(self) -> tuple[dict[str, bool | None], dict[str, list[float]]]:
        holding: dict[str, bool | None] = {}
        poses: dict[str, list[float]] = {}
        if self.host is None:
            return holding, poses
        try:
            st = self.host._state()
            if hasattr(st, "arms") and isinstance(st.arms, dict):
                for a_name, ast in st.arms.items():
                    holding[str(a_name)] = ast.holding
                    poses[str(a_name)] = [float(v) for v in ast.at]
            else:
                a_name = self.profile.default_arm
                holding[a_name] = st.holding
                poses[a_name] = [float(v) for v in st.at]
        except Exception:
            pass
        return holding, poses

    def _update_pick_release_stale(
        self,
        prev_holding: dict[str, bool | None],
        *,
        dropped: bool = False,
        empty_close_arm: str | None = None,
    ) -> list[int]:
        cur_holding, cur_poses = self._snapshot_holding()
        to_stale: set[int] = set()
        arms = set(prev_holding) | set(cur_holding)
        with self._cache_lock:
            merged = list(self._cached_things)
            for arm in arms:
                ph = prev_holding.get(arm)
                nh = cur_holding.get(arm)
                if ph is not True and nh is True and arm in cur_poses:
                    px, py, pz = cur_poses[arm]
                    best_d, best_id = 0.11, None
                    for t in merged:
                        c = t.get("center")
                        if not c or "stale" in (t.get("flags") or ()) or is_container_label(str(t.get("label") or "")):
                            continue
                        d = math.sqrt((float(c[0]) - px) ** 2 + (float(c[1]) - py) ** 2 + (float(c[2]) - pz) ** 2)
                        if d < best_d:
                            best_d, best_id = d, int(t["id"])
                    if best_id is not None:
                        self._arm_picked_ids[arm] = {best_id}
                elif (ph is True and nh is not True) or (dropped and (ph is True or self._arm_picked_ids.get(arm))):
                    to_stale.update(self._arm_picked_ids.pop(arm, set()))
            if empty_close_arm and empty_close_arm in cur_poses and cur_holding.get(empty_close_arm) is not True:
                px, py, pz = cur_poses[empty_close_arm]
                best_d, best_id = 0.10, None
                for t in merged:
                    c = t.get("center")
                    if not c or "stale" in (t.get("flags") or ()) or is_container_label(str(t.get("label") or "")):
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
        """Batch SAM3 find + measure across overview camera(s) + Set-of-Mark overlay on primary_cam."""
        t0 = time.perf_counter()
        if not self.connected:
            return {"ok": False, "measured_ids": [], "refine_ids": [], "elapsed_ms": 0.0, "summary": "robot not connected"}
        if not self.perception_ok or getattr(self.host, "scene", None) is None:
            return {"ok": False, "measured_ids": [], "refine_ids": [], "elapsed_ms": 0.0, "summary": "perception unavailable"}

        clean_queries = [str(q).strip() for q in queries if str(q).strip()]
        if not clean_queries:
            return {"ok": True, "measured_ids": [], "refine_ids": [], "elapsed_ms": 0.0, "summary": "no queries"}

        measured_ids: list[int] = []
        seen_masks: list[tuple[str, Any]] = []
        wide_parents: list[tuple[int, str, Any, dict[str, Any]]] = []
        som_items: dict[int, dict[str, Any]] = {}
        query_hits: dict[str, int] = {}

        def _is_dup(cam_name: str, m: Any) -> bool:
            mp = getattr(m, "pixels", None)
            mc = getattr(m, "centroid", None)
            ma = max(1, int(getattr(m, "area", 1)))
            for scam, s in seen_masks:
                if scam != cam_name:
                    continue
                sp = getattr(s, "pixels", None)
                if mp is not None and sp is not None and mask_iou(mp, sp) > 0.45:
                    return True
                sc = getattr(s, "centroid", None)
                sa = max(1, int(getattr(s, "area", 1)))
                if mc is not None and sc is not None:
                    d = math.hypot(float(mc[0]) - float(sc[0]), float(mc[1]) - float(sc[1]))
                    if d < 14.0 and 0.45 <= (ma / sa) <= 2.2:
                        return True
            return False

        with self._exec_lock:
            self._scan_gen += 1
            cur_step = self._current_step() or 0
            primary = self.profile.primary_cam
            overview_cams = self.profile.overview_cams or (primary,)
            primary_rgb = self._last_images.get(primary)

            for q in clean_queries:
                if len(measured_ids) >= max_total:
                    break
                masks: list[Any] = []
                used_q = q
                used_cam = primary
                for cam_cand in overview_cams:
                    for cand in (q, *fallback_queries(q)):
                        try:
                            res = list(self.session.dispatch("find", (cam_cand, cand), {}) or [])
                        except Exception:
                            continue
                        good = [
                            m for m in res
                            if float(getattr(m, "score", 0.0)) >= 0.35 and float(getattr(m, "robot_share", 0.0)) <= 0.45
                        ]
                        if good:
                            masks = good
                            used_q = cand
                            used_cam = cam_cand
                            break
                    if masks:
                        break
                masks.sort(key=lambda m: -float(getattr(m, "score", 0.0)))
                query_hits[used_q] = len(masks)
                cam_rgb = self._last_images.get(used_cam)

                kept = 0
                for m in masks:
                    if kept >= max_per_query or len(measured_ids) >= max_total:
                        break
                    self._masks[f"M{m.id}"] = m
                    self._last_mask_id = f"M{m.id}"
                    if _is_dup(used_cam, m):
                        continue
                    try:
                        thing = self.session.dispatch("measure", (m,), {})
                    except Exception:
                        continue
                    if not getattr(thing, "found", False) or getattr(thing, "center_xyz", None) is None:
                        continue
                    meta = self._record_thing_meta(thing, rgb=cam_rgb, mask=m, cam=used_cam)
                    tid = int(thing.id)
                    if tid not in measured_ids:
                        measured_ids.append(tid)
                    seen_masks.append((used_cam, m))
                    kept += 1
                    p_mask = m if used_cam == primary else (thing.masks.get(primary) if getattr(thing, "masks", None) else None)
                    if p_mask is not None and getattr(p_mask, "box", None) is not None:
                        som_items[tid] = {
                            "id": tid,
                            "box": [int(v) for v in p_mask.box],
                            "pixels": getattr(p_mask, "pixels", None),
                            "color": meta.get("color"),
                            "subpart": False,
                        }
                    if (
                        probe_subparts
                        and not self.profile.supports_rim_pick
                        and any(f.startswith("wide>") for f in meta.get("flags") or ())
                        and not is_container_label(thing.label)
                    ):
                        wide_parents.append((tid, used_cam, m, meta))

            for pid, pcam, pmask, pmeta in wide_parents:
                if len(measured_ids) >= max_total:
                    break
                pbox = pmeta.get("box") or list(getattr(pmask, "box", (0, 0, 0, 0)))
                parea = max(1, int(pmeta.get("area") or getattr(pmask, "area", 1) or 1))
                px0, py0, px1, py1 = pbox[0] - 12, pbox[1] - 12, pbox[2] + 12, pbox[3] + 12
                cands: list[tuple[float, str, Any]] = []
                for sq in GRASP_SUBPART_QUERIES:
                    try:
                        sres = list(self.session.dispatch("find", (pcam, sq), {}) or [])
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
                        if px0 <= cx <= px1 and py0 <= cy <= py1:
                            cands.append((sc, sq, sm))
                cands.sort(key=lambda x: -x[0])
                for _sc, _sq, sm in cands[:2]:
                    if len(measured_ids) >= max_total:
                        break
                    self._masks[f"M{sm.id}"] = sm
                    try:
                        sth = self.session.dispatch("measure", (sm,), {})
                    except Exception:
                        continue
                    if not getattr(sth, "found", False) or getattr(sth, "center_xyz", None) is None:
                        continue
                    smeta = self._record_thing_meta(sth, rgb=self._last_images.get(pcam), mask=sm, cam=pcam, parent_id=pid, subpart=True)
                    stid = int(sth.id)
                    if stid not in measured_ids:
                        measured_ids.append(stid)
                    if pcam == primary and getattr(sm, "box", None) is not None:
                        som_items[stid] = {
                            "id": stid,
                            "box": [int(v) for v in sm.box],
                            "pixels": getattr(sm, "pixels", None),
                            "color": smeta.get("color"),
                            "subpart": True,
                        }

            self._refresh_cache(force_frames=False)
            if render_som and som_items and primary_rgb is not None:
                som_rgb = render_som_overlay(primary_rgb, list(som_items.values()), title=f"{primary} SoM ({len(som_items)})")
                frame = _to_frame(som_rgb, self._now_t(), f"som:{cur_step}", force=True)
                if frame is not None:
                    with self._cache_lock:
                        self._overlay_caption = f"scan({primary}): {', '.join(clean_queries)} -> {len(measured_ids)}"
                        self._overlay_step = cur_step
                        self._overlay_is_som = True
                    self._store_frame("overlay", frame)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        snap = self.state_snapshot()
        by_id = {int(t["id"]): t for t in snap.get("things") or []}
        lines = [format_thing_compact(by_id[tid]) for tid in measured_ids if tid in by_id]
        refine_ids = [
            tid for tid in measured_ids
            if tid in by_id and needs_refine(by_id[tid], by_id[tid].get("views"), by_id[tid].get("err_mm"))
        ]
        return {
            "ok": bool(measured_ids),
            "queries": clean_queries,
            "query_hits": query_hits,
            "measured_ids": measured_ids,
            "refine_ids": refine_ids,
            "elapsed_ms": elapsed_ms,
            "lines": lines,
            "summary": f"Scanned {clean_queries} in {elapsed_ms:.0f}ms -> {len(measured_ids)} measured",
        }

    def render_current_som(self) -> bool:
        if not self.connected:
            return False
        primary = self.profile.primary_cam
        rgb = self._last_images.get(primary)
        if rgb is None:
            return False
        items: list[dict[str, Any]] = []
        with self._cache_lock:
            for t in self._cached_things:
                if "stale" in (t.get("flags") or ()):
                    continue
                meta = self._thing_meta.get(int(t["id"])) or {}
                if meta.get("box") is not None and meta.get("cam", primary) == primary:
                    items.append({"id": int(t["id"]), "box": meta["box"], "color": meta.get("color"), "subpart": bool(meta.get("subpart"))})
        if not items:
            return False
        som_rgb = render_som_overlay(rgb, items, title=f"{primary} SoM ({len(items)})")
        cur_step = self._current_step() or 0
        frame = _to_frame(som_rgb, self._now_t(), f"som:{cur_step}", force=True)
        if frame is not None:
            with self._cache_lock:
                self._overlay_step = cur_step
                self._overlay_is_som = True
            self._store_frame("overlay", frame)
            return True
        return False

    def _resolve_measure_target(self, raw_target: str) -> Any:
        tok = raw_target.strip()
        if tok.lower() in ("@last", "last") and self._last_mask_id and self._last_mask_id in self._masks:
            return self._masks[self._last_mask_id]
        if tok.startswith("@"):
            key = tok[1:].strip()
            if key.upper() in self._masks:
                return self._masks[key.upper()]
            if key in self._masks:
                return self._masks[key]
            for t in self.host._things():
                if key.lower() in (f"t{t.id}", f"thing#{t.id}", str(t.id)):
                    return t
        return tok.strip('"').strip("'")

    def _resolve_rim_target(self, cmd: RobotCommand, resolved_xyz: tuple[float, float, float] | None) -> Any:
        if "ref" in cmd.args:
            ref = str(cmd.args["ref"]).strip().lstrip("@")
            try:
                for t in self.host._things():
                    if ref.lower() in (f"t{t.id}", f"thing#{t.id}", str(t.id)):
                        return t
            except Exception:
                pass
        if resolved_xyz is not None:
            return list(resolved_xyz)
        if "query" in cmd.args:
            return str(cmd.args["query"])
        raise ValueError("rim_pick requires @T<id>, x y z, or object query")

    def execute(
        self,
        cmd: RobotCommand,
        resolved_xyz: tuple[float, float, float] | None = None,
        auto_yaw: float | None = None,
    ) -> ExecOutcome:
        if not self.connected:
            return ExecOutcome(False, f"{self.bench} simulator is not connected", episode_over=bool(self.session and self.session.over))

        from hexashell.kernel.host import CallFailed, Stop

        with self._exec_lock:
            prev_holding, _ = self._snapshot_holding()
            try:
                if self.kill_switch.stopped:
                    raise MotionInterrupted(self.kill_switch.reason or "stopped")

                if cmd.verb == "look":
                    kw: dict[str, Any] = {
                        "grid": bool(cmd.args.get("grid")),
                        "tile": bool(cmd.args.get("tile")),
                    }
                    if cmd.args.get("crop") is not None:
                        kw["crop"] = cmd.args["crop"]
                    if cmd.args.get("zoom") is not None:
                        kw["zoom"] = cmd.args["zoom"]
                    if cmd.args.get("note") is not None:
                        kw["note"] = cmd.args["note"]
                    if cmd.args.get("marks") is not None:
                        marks_in = []
                        for item in cmd.args["marks"]:
                            if isinstance(item, tuple) and len(item) == 3 and item[0] == "world":
                                marks_in.append((item[1], item[2]) if item[2] is not None else item[1])
                            else:
                                marks_in.append(item)
                        kw["marks"] = marks_in
                    m_arg = cmd.args.get("masks")
                    if m_arg is True:
                        kw["masks"] = list(self.host._things())
                    elif isinstance(m_arg, list):
                        ms = []
                        for ref in m_arg:
                            obj = self._resolve_measure_target(ref)
                            if not isinstance(obj, str):
                                ms.append(obj)
                        if ms:
                            kw["masks"] = ms
                    pic = self.session.dispatch("look", (cmd.args["cams"],), kw)
                    self._refresh_cache(force_frames=False)
                    return ExecOutcome(True, str(pic))

                if cmd.verb == "find":
                    cam = cmd.args["cam"]
                    fkw: dict[str, Any] = {}
                    for k in ("at", "box", "points", "labels"):
                        if k in cmd.args:
                            fkw[k] = cmd.args[k]
                    fargs = (cam, cmd.args["query"]) if "query" in cmd.args else (cam,)
                    res = list(self.session.dispatch("find", fargs, fkw) or [])
                    items = []
                    for m in res:
                        mid = f"M{m.id}"
                        self._masks[mid] = m
                        self._last_mask_id = mid
                        items.append(
                            {
                                "id": mid,
                                "label": getattr(m, "label", ""),
                                "score": round(float(getattr(m, "score", 0.0)), 3),
                                "centroid": list(getattr(m, "centroid", (0, 0))),
                            }
                        )
                    return ExecOutcome(bool(items), f"Found {len(items)} mask(s) on {cam}: {items}", data={"masks": items})

                if cmd.verb == "measure":
                    tgt = self._resolve_measure_target(str(cmd.args["target"]))
                    th = self.session.dispatch("measure", (tgt,), {})
                    if getattr(th, "found", False):
                        self._record_thing_meta(th, rgb=self._last_images.get(self.profile.primary_cam))
                    self._refresh_cache(force_frames=False)
                    return ExecOutcome(
                        bool(getattr(th, "found", False)),
                        str(th),
                        data={"thing_id": f"T{th.id}", "found": bool(getattr(th, "found", False))},
                    )

                if cmd.verb == "to_world":
                    tw_kw: dict[str, Any] = {}
                    if "z" in cmd.args:
                        tw_kw["z"] = cmd.args["z"]
                    if "pair" in cmd.args:
                        tw_kw["pair"] = cmd.args["pair"]
                    sp = self.session.dispatch("to_world", (cmd.args["cam"], cmd.args["xy"]), tw_kw)
                    return ExecOutcome(getattr(sp, "xyz", None) is not None, str(sp))

                if cmd.verb == "to_pixel":
                    px = self.session.dispatch("to_pixel", (list(cmd.args["xyz"]), cmd.args["cam"]), {})
                    if px is None:
                        return ExecOutcome(False, f"{cmd.args['xyz']} is outside {cmd.args['cam']} view")
                    return ExecOutcome(True, f"{cmd.args['cam']} pixel ({px[0]:.1f}, {px[1]:.1f})")

                if cmd.verb == "goto":
                    assert resolved_xyz is not None
                    dry = bool(cmd.args.get("dry_run"))
                    kw = self._goto_kwargs(cmd, resolved_xyz, auto_yaw, dry_run=dry)
                    pos = (cmd.args["arm"],) if self._is_dual_host else ()
                    mv = self.session.dispatch("goto", pos, kw)
                    if dry:
                        txt = str(mv)
                        ok_prev = bool(getattr(mv, "reached", False)) and ("NOT executed" not in txt)
                        tag = "REACHABLE" if ok_prev else "UNREACHABLE"
                        return ExecOutcome(ok=ok_prev, summary=f"[DRY-RUN {tag}] {txt}", not_executed=not ok_prev)
                    dropped = bool(getattr(mv, "dropped", False) or getattr(self.host, "dropped", False))
                    stale_marked = self._update_pick_release_stale(prev_holding, dropped=dropped)
                    self._refresh_cache(force_frames=True)
                    arm_st = self.state_snapshot()["arms"].get(cmd.args["arm"]) or {}
                    lag = float(getattr(mv, "lag_mm", getattr(mv, "err_mm", 0.0)) or 0.0)
                    return ExecOutcome(
                        ok=bool(getattr(mv, "ok", getattr(mv, "reached", False))),
                        summary=str(mv),
                        blocked=bool(getattr(mv, "blocked", False)),
                        dropped=dropped,
                        not_executed=not bool(getattr(mv, "moved", True)),
                        lag_mm=lag,
                        holding=arm_st.get("holding"),
                        data={"stale_marked": stale_marked} if stale_marked else {},
                    )

                if cmd.verb == "grip":
                    opening = cmd.args["opening"]
                    pos = (cmd.args["arm"], opening) if self._is_dual_host else (opening,)
                    gp = self.session.dispatch("gripper", pos, {})
                    was_close = opening in ("close", "light") or (isinstance(opening, (int, float)) and float(opening) <= 0.25)
                    empty_arm = str(cmd.args["arm"]) if (was_close and getattr(gp, "holding", None) is False) else None
                    stale_marked = self._update_pick_release_stale(prev_holding, dropped=False, empty_close_arm=empty_arm)
                    self._refresh_cache(force_frames=True)
                    gp_data: dict[str, Any] = {}
                    if stale_marked:
                        gp_data["stale_marked"] = stale_marked
                    wm = getattr(gp, "width_m", None)
                    if wm is not None:
                        gp_data["width_m"] = float(wm)
                    halt = getattr(gp, "halt", None)
                    refused = bool(getattr(gp, "refused", False))
                    return ExecOutcome(
                        ok=not bool(halt or refused),
                        summary=str(gp),
                        blocked=bool(halt == "Blocked"),
                        not_executed=refused,
                        holding=getattr(gp, "holding", None),
                        data=gp_data,
                    )

                if cmd.verb == "home":
                    pos = (cmd.args["arm"],) if self._is_dual_host else ()
                    hm = self.session.dispatch("home", pos, {})
                    dropped = bool(getattr(hm, "dropped", False) or getattr(self.host, "dropped", False))
                    self._update_pick_release_stale(prev_holding, dropped=dropped)
                    self._refresh_cache(force_frames=True)
                    return ExecOutcome(
                        ok=bool(getattr(hm, "ok", True)),
                        summary=str(hm),
                        blocked=bool(getattr(hm, "blocked", False)),
                        dropped=dropped,
                    )

                if cmd.verb == "drive":
                    dkw: dict[str, Any] = {}
                    for k in ("forward", "left", "turn", "to", "heading", "about", "dry_run"):
                        if k in cmd.args:
                            dkw[k] = cmd.args[k]
                    dr = self.session.dispatch("drive", (), dkw)
                    if dkw.get("dry_run"):
                        return ExecOutcome(True, f"[DRY-RUN] {dr}")
                    dropped = bool(getattr(self.host, "dropped", False))
                    self._update_pick_release_stale(prev_holding, dropped=dropped)
                    self._refresh_cache(force_frames=True)
                    return ExecOutcome(
                        ok=bool(getattr(dr, "reached", False) and not getattr(dr, "blocked", False)),
                        summary=str(dr),
                        blocked=bool(getattr(dr, "blocked", False)),
                        dropped=dropped,
                        lag_mm=float(getattr(dr, "err_mm", 0.0) or 0.0),
                    )

                if cmd.verb == "arc":
                    center = list(resolved_xyz or cmd.args["center"])
                    angle = float(cmd.args["angle"])
                    akw: dict[str, Any] = {}
                    for k in ("axis", "grip", "speed", "dry_run"):
                        if k in cmd.args:
                            akw[k] = cmd.args[k]
                    mv = self.session.dispatch("arc", (center, angle), akw)
                    if akw.get("dry_run"):
                        ok_prev = bool(getattr(mv, "reached", False))
                        return ExecOutcome(ok_prev, f"[DRY-RUN {'REACHABLE' if ok_prev else 'UNREACHABLE'}] {mv}", not_executed=not ok_prev)
                    dropped = bool(getattr(self.host, "dropped", False))
                    self._update_pick_release_stale(prev_holding, dropped=dropped)
                    self._refresh_cache(force_frames=True)
                    arm_st = self.state_snapshot()["arms"].get(cmd.args["arm"]) or {}
                    return ExecOutcome(
                        ok=bool(getattr(mv, "ok", getattr(mv, "reached", False))),
                        summary=str(mv),
                        blocked=bool(getattr(mv, "blocked", False)),
                        dropped=dropped,
                        not_executed=not bool(getattr(mv, "moved", True)),
                        lag_mm=float(getattr(mv, "err_mm", 0.0) or 0.0),
                        holding=arm_st.get("holding"),
                    )

                if cmd.verb == "push_arc":
                    center = list(resolved_xyz or cmd.args["center"])
                    angle = float(cmd.args["angle"])
                    pkw: dict[str, Any] = {}
                    for k in ("axis", "push", "press", "tilt", "dry_run"):
                        if k in cmd.args:
                            pkw[k] = cmd.args[k]
                    ps = self.session.dispatch("push_arc", (center, angle), pkw)
                    if pkw.get("dry_run"):
                        ok_prev = bool(getattr(ps, "reachable", False))
                        return ExecOutcome(ok_prev, f"[DRY-RUN {'REACHABLE' if ok_prev else 'UNREACHABLE'}] {ps}", not_executed=not ok_prev)
                    dropped = bool(getattr(self.host, "dropped", False))
                    self._refresh_cache(force_frames=True)
                    stop_kind = str(getattr(ps, "stop", "") or "")
                    return ExecOutcome(
                        ok=bool(getattr(ps, "ok", False)),
                        summary=str(ps),
                        blocked=stop_kind in ("stalled", "jammed", "stretched"),
                        dropped=dropped,
                        not_executed=not bool(getattr(ps, "moved", True)),
                        data={"stop": stop_kind, "turned": getattr(ps, "turned", 0.0)},
                    )

                if cmd.verb == "rim_pick":
                    tgt = self._resolve_rim_target(cmd, resolved_xyz)
                    rkw: dict[str, Any] = {}
                    for k in ("pitch", "inset", "under", "lift", "outer", "dry_run"):
                        if k in cmd.args:
                            rkw[k] = cmd.args[k]
                    rp = self.session.dispatch("rim_pick", (tgt,), rkw)
                    if rkw.get("dry_run"):
                        ok_prev = bool(getattr(rp, "executed", False))
                        return ExecOutcome(ok_prev, f"[DRY-RUN {'REACHABLE' if ok_prev else 'UNREACHABLE'}] {rp}", not_executed=not ok_prev)
                    stale_marked = self._update_pick_release_stale(prev_holding, dropped=False)
                    self._refresh_cache(force_frames=True)
                    data: dict[str, Any] = {}
                    if stale_marked:
                        data["stale_marked"] = stale_marked
                    if getattr(rp, "width_m", None) is not None:
                        data["width_m"] = float(rp.width_m)
                    if getattr(rp, "top", None) is not None and getattr(rp, "on_z", None) is not None:
                        data["hang_m"] = max(0.015, min(0.16, float(rp.top) - float(rp.on_z)))
                    return ExecOutcome(
                        ok=bool(getattr(rp, "ok", False)),
                        summary=str(rp),
                        not_executed=not bool(getattr(rp, "executed", True)),
                        holding=bool(getattr(rp, "holding", False)),
                        data=data,
                    )

                if cmd.verb == "wait":
                    steps = int(cmd.args["steps"])
                    sample = int(cmd.args["sample"]) if "sample" in cmd.args else (3 if steps >= 40 else 1)
                    sample = max(1, min(6, sample, steps))
                    if sample <= 1:
                        wt = self.session.dispatch("wait", (steps,), {})
                        self._refresh_cache(force_frames=True)
                        return ExecOutcome(True, str(wt))
                    base_chunk = steps // sample
                    rem = steps % sample
                    chunks = [base_chunk + (1 if i < rem else 0) for i in range(sample)]
                    snaps: list[tuple[int, int | None, np.ndarray]] = []
                    elapsed = 0
                    primary = self.profile.primary_cam
                    try:
                        for ch in chunks:
                            if self.kill_switch.stopped:
                                raise MotionInterrupted(self.kill_switch.reason or "stopped")
                            self.session.dispatch("wait", (ch,), {})
                            elapsed += ch
                            pics = self.session.frames() if hasattr(self.session, "frames") else {}
                            if primary in pics and pics[primary] is not None:
                                snaps.append((elapsed, self._current_step(), np.asarray(pics[primary], dtype=np.uint8).copy()))
                    finally:
                        self._refresh_cache(force_frames=True)
                        if len(snaps) >= 2:
                            tiles: list[np.ndarray] = []
                            tile_w = 320 if len(snaps) <= 4 else 256
                            for el, stp, rgb in snaps:
                                im = Image.fromarray(rgb)
                                tile_h = max(1, int(round(im.height * tile_w / max(1, im.width))))
                                im = im.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                                dr = ImageDraw.Draw(im)
                                lbl = f"+{el}/{steps}" + (f" s={stp}" if stp is not None else "")
                                dr.rectangle([0, 0, min(tile_w, len(lbl) * 7 + 8), 16], fill=(12, 16, 22))
                                dr.text((4, 2), lbl, fill=(255, 240, 120))
                                tiles.append(np.asarray(im, dtype=np.uint8))
                            th = max(t.shape[0] for t in tiles)
                            gap = np.full((th, 4, 3), 255, dtype=np.uint8)
                            parts: list[np.ndarray] = []
                            for idx, tl in enumerate(tiles):
                                if tl.shape[0] < th:
                                    tl = np.vstack([tl, np.zeros((th - tl.shape[0], tl.shape[1], 3), dtype=np.uint8)])
                                parts.append(tl)
                                if idx < len(tiles) - 1:
                                    parts.append(gap)
                            self._on_attach("wait", np.hstack(parts), f"wait: {len(snaps)} {primary} frames over {steps} steps")
                    return ExecOutcome(True, f"Waited {elapsed} steps (captured {len(snaps)} {primary} frames)")

                return ExecOutcome(False, f"unsupported command {cmd.verb!r} on {self.bench}")
            except MotionInterrupted as exc:
                self._refresh_cache(force_frames=True)
                return ExecOutcome(False, f"INTERRUPTED: {exc}", interrupted=True)
            except CallFailed as exc:
                kind = str(getattr(exc, "kind", None) or (exc.args[0] if exc.args else "RobotError"))
                msg = str(getattr(exc, "text", None) or (exc.args[1] if len(exc.args) > 1 else str(exc)))
                low_msg = msg.lower()
                is_not_exec = (kind == "NotExecuted") or ("not executed" in low_msg)
                is_dropped = (kind == "Dropped") or ("slipped out" in low_msg)
                is_blocked = (kind == "Blocked") or ("blocked" in low_msg and not is_not_exec)
                stale_marked = (
                    self._update_pick_release_stale(prev_holding, dropped=is_dropped)
                    if cmd.verb in ("goto", "grip", "home", "drive", "arc", "rim_pick")
                    else []
                )
                self._refresh_cache(force_frames=True)
                arm_name = cmd.args.get("arm")
                arm_st = (self.state_snapshot().get("arms") or {}).get(arm_name) if isinstance(arm_name, str) else None
                summary = msg if (kind == msg or kind in ("NotExecuted", "Blocked", "Dropped", "NotFound")) else f"{kind}: {msg}"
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
                verdict = getattr(self.session, "verdict", None) or {}
                self._log({"kind": "episode_ended", "verdict": dict(verdict)})
                return ExecOutcome(
                    bool(verdict.get("success")),
                    f"EpisodeOver: {exc}",
                    episode_over=True,
                    data={"verdict": dict(verdict)},
                )
            except Exception as exc:
                if type(exc).__name__ == "Refused":
                    self._refresh_cache(force_frames=False)
                    return ExecOutcome(False, f"Refused: {exc}", not_executed=True)
                raise

    def finish(self) -> dict[str, Any] | None:
        if self.session is None:
            return None
        verdict = self.session.conclude(5.0)
        with self._cache_lock:
            self._cached_state["connected"] = False
            self._cached_state["verdict"] = dict(verdict or {})
        self._log({"kind": "episode_ended", "verdict": dict(verdict or {})})
        return verdict

    def close(self) -> None:
        if self.session is not None:
            try:
                self.session.close()
            except Exception:
                pass
            self.session = None
            self.host = None
        if self._owns_work_dir and self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)
