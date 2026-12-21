"""Shared HexaShell backend utilities and mixin used by RoboDojo and multi-bench adapters."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from ..perception import (
    classify_mask_flags,
    estimate_mask_color,
    is_container_label,
    parse_hover_hint,
    query_root,
)


def host_is_over(host: Any) -> bool:
    """Safely check episode termination whether `host.over` is a method (`over()`) or bool/property."""
    if host is None:
        return True
    attr = getattr(host, "over", False)
    try:
        return bool(attr()) if callable(attr) else bool(attr)
    except Exception:
        return False


def classify_call_failed(exc: Exception) -> tuple[str, str, bool, bool, bool]:
    """Parse a HexaShell `CallFailed` into `(kind, summary, is_blocked, is_dropped, is_not_exec)`."""
    kind = str(getattr(exc, "kind", None) or (exc.args[0] if exc.args else "RobotError"))
    msg = str(getattr(exc, "text", None) or (exc.args[1] if len(exc.args) > 1 else str(exc)))
    low_msg = msg.lower()
    is_not_exec = (kind == "NotExecuted") or ("not executed" in low_msg)
    is_dropped = (kind == "Dropped") or ("slipped out" in low_msg)
    is_blocked = (kind == "Blocked") or ("blocked" in low_msg and not is_not_exec)
    summary = msg if (kind == msg or kind in ("NotExecuted", "Blocked", "Dropped", "NotFound")) else f"{kind}: {msg}"
    return kind, summary, is_blocked, is_dropped, is_not_exec


def render_wait_strip(snaps: Sequence[tuple[int, int | None, np.ndarray]], total_steps: int) -> np.ndarray:
    """Render a horizontal filmstrip of captured frames during a long `wait` command."""
    tiles: list[np.ndarray] = []
    tile_w = 320 if len(snaps) <= 4 else 256
    for el, stp, rgb in snaps:
        im = Image.fromarray(rgb)
        tile_h = max(1, int(round(im.height * tile_w / max(1, im.width))))
        im = im.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        dr = ImageDraw.Draw(im)
        lbl = f"+{el}/{total_steps}" + (f" s={stp}" if stp is not None else "")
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
    return np.hstack(parts)


class HexaShellMixin:
    """Shared scene metadata, stale-tracking, and logging helpers for HexaShell backends."""

    def _log(self, event: dict[str, Any]) -> None:
        try:
            self.on_event(event)  # type: ignore[attr-defined]
        except Exception:
            pass

    def _build_thing_dict(self, t: Any, meta_snap: dict[int, dict[str, Any]]) -> dict[str, Any]:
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
                max_span_m=self.profile.skill_max_width_m,  # type: ignore[attr-defined]
            )
        center_raw = getattr(t, "center_xyz", None)
        return {
            "id": t.id,
            "label": t.label,
            "found": bool(t.found),
            "center": [round(float(v), 4) for v in center_raw] if center_raw is not None else None,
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

    def _record_thing_meta(
        self,
        thing: Any,
        *,
        rgb: np.ndarray | None = None,
        head_rgb: np.ndarray | None = None,
        mask: Any | None = None,
        cam: str | None = None,
        parent_id: int | None = None,
        subpart: bool | None = None,
    ) -> dict[str, Any]:
        tid = int(thing.id)
        with self._cache_lock:  # type: ignore[attr-defined]
            prev = dict(self._thing_meta.get(tid) or {})  # type: ignore[attr-defined]
        warn = getattr(thing, "warning", None) or ""
        text_hint = warn or str(thing)
        use_cam = cam or self.profile.primary_cam  # type: ignore[attr-defined]
        src_rgb = rgb if rgb is not None else head_rgb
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
            if src_rgb is not None and getattr(h_mask, "pixels", None) is not None:
                est = estimate_mask_color(src_rgb, h_mask.pixels)
                if est:
                    color = est
        views = list(getattr(thing, "views", None) or [])
        err_mm = getattr(thing, "err_mm", None)
        flags = classify_mask_flags(
            warn,
            views,
            err_mm,
            getattr(thing, "size", None),
            getattr(thing, "label", ""),
            max_span_m=self.profile.skill_max_width_m,  # type: ignore[attr-defined]
        )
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
        with self._cache_lock:  # type: ignore[attr-defined]
            self._thing_meta[tid] = meta  # type: ignore[attr-defined]
        return meta

    def _mark_ids_stale_locked(self, tids: Sequence[int], *, skip_containers: bool = True) -> list[int]:
        marked: list[int] = []
        id_set = {int(i) for i in tids}
        if not id_set:
            return marked
        for tid, m in list(self._thing_meta.items()):  # type: ignore[attr-defined]
            if m.get("parent_id") in id_set:
                id_set.add(int(tid))
        labels: dict[int, str] = {int(t["id"]): str(t.get("label") or "") for t in self._cached_things}  # type: ignore[attr-defined]
        for tid in sorted(id_set):
            if skip_containers and is_container_label(labels.get(tid, "")):
                continue
            m = dict(self._thing_meta.get(tid) or {})  # type: ignore[attr-defined]
            fl = list(m.get("flags") or ())
            if "stale" not in fl:
                fl.append("stale")
                m["flags"] = fl
                self._thing_meta[tid] = m  # type: ignore[attr-defined]
                marked.append(tid)
        if marked:
            marked_set = set(marked)
            for t in self._cached_things:  # type: ignore[attr-defined]
                if int(t["id"]) in marked_set:
                    fl = list(t.get("flags") or ())
                    if "stale" not in fl:
                        fl.append("stale")
                        t["flags"] = fl
            self._overlay_step = None  # type: ignore[attr-defined]
        return marked

    def _mark_rescan_stale(
        self,
        *,
        clean_queries: Sequence[str],
        query_hits: dict[str, int],
        measured_ids: Sequence[int],
        cur_gen: int,
        occluded_roots: set[str],
        all_things: Sequence[Any],
        any_arm_holding: bool,
    ) -> list[int]:
        """Mark superseded or vanished same-category Things stale after a `scan_scene` pass."""
        scanned_roots = {query_root(q) for q in clean_queries if query_root(q)}
        scanned_roots.update(query_root(uq) for uq in query_hits if query_root(uq))
        measured_set = {int(i) for i in measured_ids}
        if not scanned_roots:
            return []
        fresh_roots: set[str] = set()
        for t in all_things:
            if int(t.id) in measured_set:
                r = query_root(getattr(t, "label", ""))
                if r:
                    fresh_roots.add(r)
        for uq, cnt in query_hits.items():
            if cnt > 0:
                r = query_root(uq)
                if r:
                    fresh_roots.add(r)
        stale_replaced: list[int] = []
        stale_missing: list[int] = []
        marked: list[int] = []
        with self._cache_lock:  # type: ignore[attr-defined]
            for tid in measured_set:
                m = dict(self._thing_meta.get(tid) or {})  # type: ignore[attr-defined]
                m["scan_gen"] = cur_gen
                m["flags"] = [f for f in (m.get("flags") or ()) if f != "stale"]
                self._thing_meta[tid] = m  # type: ignore[attr-defined]
            for t in all_things:
                tid = int(t.id)
                if tid in measured_set:
                    continue
                if str(getattr(t, "on", "")).startswith("held by"):
                    continue
                root = query_root(getattr(t, "label", ""))
                if not root or root not in scanned_roots:
                    continue
                m = self._thing_meta.get(tid) or {}  # type: ignore[attr-defined]
                if int(m.get("scan_gen") or 0) >= cur_gen:
                    continue
                if root in fresh_roots:
                    stale_replaced.append(tid)
                elif not any_arm_holding and root not in occluded_roots:
                    stale_missing.append(tid)
            if stale_replaced:
                marked.extend(self._mark_ids_stale_locked(stale_replaced, skip_containers=False))
            if stale_missing:
                marked.extend(self._mark_ids_stale_locked(stale_missing, skip_containers=True))
        return marked
