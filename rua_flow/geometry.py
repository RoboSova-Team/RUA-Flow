"""General geometric & visual-servoing primitives for RUA-Flow.

Pure NumPy + stdlib implementations with zero task-specific hardcoding:
- Outward face normal & tangent frame estimation for articulated panels/fixtures
- Multi-view / metric-depth protrusion ridge detection for handles, bars, and knobs
- Universal hinge-axis & signed sweep-angle estimation from panel + handle geometry
- Sub-millimeter wrist-camera dark-cavity / slot centroid refinement
- Compact Archimedean millimeter spiral offsets for compliant peg-in-hole search
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np


def arc_extrema(
    start: Sequence[float], center: Sequence[float], axis: Sequence[float], angle_deg: float,
) -> tuple[float, list[list[float]]]:
    """Return arc length and all coordinate extrema in travel order for a sweep of at most 180°."""
    p, c, n = (np.asarray(v, dtype=float) for v in (start, center, axis))
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (p, c, n)):
        raise ValueError("arc needs finite xyz coordinates and a 3D axis")
    norm = math.hypot(*n)
    if not math.isfinite(norm) or norm < 1e-9 or not 0 < abs(angle_deg) <= 180:
        raise ValueError("invalid arc axis or angle")
    n = n / norm
    # Rodrigues' formula gives p(t) = origin + u cos(t) + v sin(t).
    u = (p - c) - n * np.dot(p - c, n)
    v = np.cross(n, u) * math.copysign(1.0, angle_deg)
    sweep = math.radians(abs(angle_deg))
    times = {0.0, sweep}
    for x, y in zip(u, v):
        t = math.atan2(y, x) % math.pi
        if 0 < t < sweep:
            times.add(t)
    points = [(p + u * (math.cos(t) - 1) + v * math.sin(t)).tolist() for t in sorted(times)]
    return math.hypot(*u) * sweep, points


@dataclass(frozen=True)
class FixtureFrame:
    """Orthonormal right-handed frame attached to a fixture panel face."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]
    n_out: tuple[float, float, float]   # Unit horizontal normal pointing outward toward robot
    t_left: tuple[float, float, float]  # Unit horizontal tangent pointing left when facing panel
    thickness_m: float                  # Panel extent along n_out
    width_m: float                      # Panel extent along t_left
    height_m: float                     # Panel extent along +Z
    front_center: tuple[float, float, float]


@dataclass(frozen=True)
class HandleEstimate:
    """3D handle / bar / knob estimate localized on a fixture panel."""

    xyz: tuple[float, float, float]
    width_tan_m: float
    height_z_m: float
    protrusion_m: float
    orientation: str        # "horizontal" | "vertical" | "knob"
    roll_deg: float         # Recommended gripper roll (0=horizontal jaws, 90=vertical jaws)
    confidence: float
    source: str             # "depth_ridge" | "sam3_multiview" | "panel_fallback"


@dataclass(frozen=True)
class HingeEstimate:
    """Revolute hinge axis & signed swing angle derived from panel + handle geometry."""

    hinge_xyz: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius_m: float
    angle_deg: float        # Signed opening/closing angle around `axis`
    kind: str               # "side_left" | "side_right" | "bottom" | "top"


def _unit2(vx: float, vy: float) -> tuple[float, float]:
    n = math.hypot(vx, vy)
    if n < 1e-6:
        return (1.0, 0.0)
    return (vx / n, vy / n)


def estimate_fixture_frame(
    panel_center: Sequence[float],
    panel_size: Sequence[float] | None,
    *,
    panel_grip_yaw_deg: float | None = None,
    base_xy: Sequence[float] | None = None,
    base_heading_deg: float | None = None,
    pour_axis_convention: str = "arm_x_forward",
) -> FixtureFrame:
    """Estimate a fixture panel outward normal `n_out` and left tangent `t_left`.

    - When `panel_grip_yaw_deg` is provided (HexaShell PCA footprint where `panel_size = (length_major, width_minor, height_z)`),
      the exact world panel normal is derived directly from `panel_grip_yaw_deg` and `width_m = length_major`, `thickness_m = width_minor`.
      (`arm_x_forward` / Panda convention: `grip_yaw` is the long-side angle, so normal is at `grip_yaw + 90 deg`;
       `arm_y_forward` / RoboDojo convention: `grip_yaw` is the short-side angle, so normal is at `grip_yaw`.)
    - Without `panel_grip_yaw_deg` (round/square object or world-axis-aligned mock box), falls back to axis-aligned thin-axis / heading-cardinal / radial normal.
    """
    cx, cy, cz = (float(panel_center[0]), float(panel_center[1]), float(panel_center[2]))
    if panel_size is not None and len(panel_size) >= 3:
        sx, sy, sz = (max(0.01, float(panel_size[0])), max(0.01, float(panel_size[1])), max(0.01, float(panel_size[2])))
    else:
        sx, sy, sz = (0.04, 0.04, 0.04)

    if base_xy is not None and len(base_xy) >= 2:
        vx, vy = float(base_xy[0]) - cx, float(base_xy[1]) - cy
    elif base_heading_deg is not None:
        rad = math.radians(float(base_heading_deg))
        vx, vy = -math.cos(rad), -math.sin(rad)
    elif pour_axis_convention == "arm_x_forward":
        # Fixed-base Panda (LIBERO) sits at origin (0, 0): radial vector (-cx, -cy) signs Y-facing tabletop drawers outward!
        vx, vy = (-cx, -cy) if math.hypot(cx, cy) > 0.08 else (-1.0, 0.0)
    else:
        vx, vy = 0.0, -1.0
    rx, ry = _unit2(vx, vy)

    # Preferred cardinal outward normal facing the robot's current camera heading
    h_card: tuple[float, float] | None = None
    if base_heading_deg is not None:
        hrad = math.radians(float(base_heading_deg))
        hx0, hy0 = -math.cos(hrad), -math.sin(hrad)
        h_card = ((1.0 if hx0 >= 0 else -1.0), 0.0) if abs(hx0) >= abs(hy0) else (0.0, (1.0 if hy0 >= 0 else -1.0))

    len_m, wid_m = (sx, sy) if sx >= sy else (sy, sx)
    used_pca = False

    if panel_grip_yaw_deg is not None and len_m >= 1.35 * wid_m and len_m >= 0.08:
        used_pca = True
        norm_deg = float(panel_grip_yaw_deg) + (90.0 if pour_axis_convention == "arm_x_forward" else 0.0)
        nrad = math.radians(norm_deg)
        cand_x, cand_y = _unit2(math.cos(nrad), math.sin(nrad))
        d_r = cand_x * rx + cand_y * ry
        if abs(d_r) < 0.08 and h_card is not None:
            d_r = cand_x * h_card[0] + cand_y * h_card[1]
        if d_r < 0.0:
            cand_x, cand_y = -cand_x, -cand_y
        # Snap near-cardinal panels (within ~16 deg) to exact world axes so drawers/cabinets pull without lateral binding
        if abs(cand_x) >= 0.96:
            nx, ny = (1.0 if cand_x >= 0 else -1.0), 0.0
        elif abs(cand_y) >= 0.96:
            nx, ny = 0.0, (1.0 if cand_y >= 0 else -1.0)
        else:
            nx, ny = cand_x, cand_y
    elif panel_grip_yaw_deg is None and len_m >= 1.35 * wid_m and len_m >= 0.14:
        # World-axis-aligned fallback when grip_yaw is unavailable
        if sx < sy and abs(rx) >= 0.22:
            nx, ny = (1.0 if rx >= 0 else -1.0), 0.0
        elif sy < sx and abs(ry) >= 0.22:
            nx, ny = 0.0, (1.0 if ry >= 0 else -1.0)
        elif h_card is not None and (rx * h_card[0] + ry * h_card[1]) >= 0.30:
            nx, ny = h_card
        elif abs(rx) >= abs(ry):
            nx, ny = (1.0 if rx >= 0 else -1.0), 0.0
        else:
            nx, ny = 0.0, (1.0 if ry >= 0 else -1.0)
    else:
        if h_card is not None and (rx * h_card[0] + ry * h_card[1]) >= 0.35:
            nx, ny = h_card
        elif abs(rx) >= 0.88:
            nx, ny = (1.0 if rx >= 0 else -1.0), 0.0
        elif abs(ry) >= 0.88:
            nx, ny = 0.0, (1.0 if ry >= 0 else -1.0)
        else:
            nx, ny = rx, ry

    # z_up x (-n_out) = (ny, -nx, 0): robot-left when facing the panel
    tx, ty = ny, -nx
    if used_pca:
        thickness = wid_m
        width = len_m
    else:
        thickness = abs(nx) * sx + abs(ny) * sy
        width = abs(tx) * sx + abs(ty) * sy
    front = (cx + 0.5 * thickness * nx, cy + 0.5 * thickness * ny, cz)
    return FixtureFrame(
        center=(cx, cy, cz),
        size=(sx, sy, sz),
        n_out=(nx, ny, 0.0),
        t_left=(tx, ty, 0.0),
        thickness_m=thickness,
        width_m=width,
        height_m=sz,
        front_center=front,
    )


def resolve_directional_vector(
    pdir: str,
    frame: FixtureFrame,
    *,
    has_mobile_base: bool = False,
    pour_axis_convention: str = "arm_x_forward",
) -> tuple[float, float, float]:
    """Map symbolic pull/press direction (`auto|back|forward|left|right|up|down`) to a world unit vector."""
    d = (pdir or "auto").strip().lower()
    if d == "up":
        return (0.0, 0.0, 1.0)
    if d == "down":
        return (0.0, 0.0, -1.0)
    if d == "auto" or has_mobile_base:
        nx, ny, nz = frame.n_out
        tx, ty, tz = frame.t_left
        if d in ("auto", "back", "out"):
            return (nx, ny, nz)
        if d in ("forward", "in"):
            return (-nx, -ny, -nz)
        if d == "left":
            return (tx, ty, tz)
        if d == "right":
            return (-tx, -ty, -tz)
    if pour_axis_convention == "arm_x_forward":
        vecs = {"back": (-1.0, 0.0, 0.0), "forward": (1.0, 0.0, 0.0), "left": (0.0, 1.0, 0.0), "right": (0.0, -1.0, 0.0)}
    else:
        vecs = {"back": (0.0, -1.0, 0.0), "forward": (0.0, 1.0, 0.0), "left": (-1.0, 0.0, 0.0), "right": (1.0, 0.0, 0.0)}
    return vecs.get(d, frame.n_out)


def _extract_camera_params(
    cam_info: Any,
    w: int,
    h: int,
) -> tuple[np.ndarray, float, float, float, float] | None:
    """Extract (4x4 camera-to-world pose, fx, fy, cx, cy) from either a dict or HexaShell CameraInfo."""
    if cam_info is None:
        return None

    def _get(key: str, default: Any = None) -> Any:
        if isinstance(cam_info, dict):
            return cam_info.get(key, default)
        return getattr(cam_info, key, default)

    pose_raw = _get("pose")
    if pose_raw is not None:
        pose = np.asarray(pose_raw, dtype=np.float64)
        if pose.shape != (4, 4):
            return None
    else:
        pos = _get("position")
        rot = _get("rotation")
        if pos is None or rot is None:
            return None
        r_mat = np.asarray(rot, dtype=np.float64)
        t_vec = np.asarray(pos, dtype=np.float64).reshape(-1)
        if r_mat.shape != (3, 3) or t_vec.shape[0] < 3:
            return None
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = r_mat
        pose[:3, 3] = t_vec[:3]

    k_mat = _get("k")
    if k_mat is not None:
        k_arr = np.asarray(k_mat, dtype=np.float64)
        if k_arr.shape == (3, 3):
            return pose, float(k_arr[0, 0]), float(k_arr[1, 1]), float(k_arr[0, 2]), float(k_arr[1, 2])

    focal = _get("focal")
    if focal is None:
        focal = _get("focal_px")
    if focal is None:
        fx_v = _get("fx")
        fy_v = _get("fy", fx_v)
        if fx_v is None:
            return None
        fx, fy = float(fx_v), float(fy_v)
    elif isinstance(focal, (list, tuple, np.ndarray)):
        fx, fy = float(focal[0]), float(focal[1])
    else:
        fx = float(focal)
        fy_opt = _get("fy_px")
        fy = float(fy_opt) if fy_opt is not None else fx

    center_px = _get("center_px")
    if center_px is not None and len(center_px) >= 2:
        cx, cy = float(center_px[0]), float(center_px[1])
    else:
        cx = float(_get("cx", (w - 1) * 0.5))
        cy = float(_get("cy", (h - 1) * 0.5))
    return pose, fx, fy, cx, cy


def _unproject_depth_grid(
    depth_map: np.ndarray,
    cam_info: Any,
    *,
    stride: int = 2,
    verify_fn: Callable[[float, float], tuple[float, float, float] | None] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Vectorized depth-to-world unprojection with automatic OpenGL/OpenCV sign verification."""
    if depth_map is None or cam_info is None:
        return None
    dmap = np.asarray(depth_map, dtype=np.float64)
    if dmap.ndim == 3:
        dmap = dmap[:, :, 0]
    h, w = dmap.shape[:2]
    if h < 16 or w < 16:
        return None
    params = _extract_camera_params(cam_info, w, h)
    if params is None:
        return None
    pose, fx, fy, cx, cy = params

    conventions = [(1.0, -1.0, -1.0), (1.0, 1.0, 1.0)]
    chosen = conventions[0]
    if verify_fn is not None:
        best_err = 1e9
        for pu, pv in ((w * 0.5, h * 0.5), (w * 0.4, h * 0.5), (w * 0.6, h * 0.5)):
            di = float(dmap[int(pv), int(pu)])
            if not (0.05 < di < 4.5):
                continue
            ref = verify_fn(pu, pv)
            if ref is None:
                continue
            ref_v = np.asarray(ref, dtype=np.float64)
            for sx, sy, sz in conventions:
                p_c = np.array([sx * (pu - cx) / fx * di, sy * (pv - cy) / fy * di, sz * di])
                p_w = pose[:3, :3] @ p_c + pose[:3, 3]
                err = float(np.linalg.norm(p_w - ref_v))
                if err < best_err:
                    best_err = err
                    chosen = (sx, sy, sz)
            break
        if best_err > 0.04:
            return None

    sx, sy, sz = chosen
    vs = np.arange(0, h, stride, dtype=np.float64)
    us = np.arange(0, w, stride, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    dd = dmap[0:h:stride, 0:w:stride]
    valid = np.isfinite(dd) & (dd > 0.08) & (dd < 3.5)
    if int(np.count_nonzero(valid)) < 25:
        return None
    u_v = uu[valid]
    v_v = vv[valid]
    d_v = dd[valid]
    xc = sx * (u_v - cx) / fx * d_v
    yc = sy * (v_v - cy) / fy * d_v
    zc = sz * d_v
    pts_c = np.stack([xc, yc, zc], axis=1)
    pts_w = pts_c @ pose[:3, :3].T + pose[:3, 3]
    uvs = np.stack([u_v, v_v], axis=1)
    return pts_w, uvs


def detect_handle_from_depth(
    depth_map: np.ndarray,
    cam_info: Any,
    frame: FixtureFrame,
    *,
    verify_fn: Callable[[float, float], tuple[float, float, float] | None] | None = None,
    min_protrusion_m: float = 0.012,
    max_protrusion_m: float = 0.095,
) -> HandleEstimate | None:
    """Locate a protruding handle/bar/knob on a fixture panel purely from metric depth."""
    d_arr = np.asarray(depth_map)
    stride = 1 if (d_arr.ndim >= 2 and d_arr.shape[0] * d_arr.shape[1] <= 512 * 512) else 2
    unp = _unproject_depth_grid(depth_map, cam_info, stride=stride, verify_fn=verify_fn)
    if unp is None:
        return None
    pts_w, _ = unp

    c = np.asarray(frame.center, dtype=np.float64)
    n_out = np.asarray(frame.n_out, dtype=np.float64)
    t_left = np.asarray(frame.t_left, dtype=np.float64)

    rel = pts_w - c
    coord_n = rel @ n_out
    coord_t = rel @ t_left
    coord_z = rel[:, 2]

    half_w = max(0.08, 0.5 * frame.width_m)
    half_h = max(0.06, 0.5 * frame.height_m)
    half_th = max(0.04, 0.5 * frame.thickness_m)

    in_face = (
        (np.abs(coord_t) <= half_w + 0.03)
        & (np.abs(coord_z) <= half_h + 0.03)
        & (coord_n >= -half_th - 0.04)
        & (coord_n <= half_th + 0.12)
    )
    if int(np.count_nonzero(in_face)) < 40:
        return None

    fn = coord_n[in_face]
    ft = coord_t[in_face]
    fz = coord_z[in_face]
    fpts = pts_w[in_face]

    plane_n = float(np.percentile(fn, 35))
    prot = fn - plane_n

    in_inner = (
        (prot >= min_protrusion_m)
        & (prot <= max_protrusion_m)
        & (np.abs(ft) <= half_w + 0.015)
        & (np.abs(fz) <= half_h + 0.015)
    )
    if int(np.count_nonzero(in_inner)) < 5:
        return None

    h_pts = fpts[in_inner]
    h_t = ft[in_inner]
    h_z = fz[in_inner]
    h_p = prot[in_inner]

    cell = 0.015
    ti = np.floor((h_t - float(np.min(h_t))) / cell).astype(np.int32)
    zi = np.floor((h_z - float(np.min(h_z))) / cell).astype(np.int32)
    cell_map: dict[tuple[int, int], list[int]] = {}
    for idx in range(len(h_pts)):
        key = (int(ti[idx]), int(zi[idx]))
        cell_map.setdefault(key, []).append(idx)

    visited: set[tuple[int, int]] = set()
    best_cluster: list[int] | None = None
    best_score = -1.0

    for seed in cell_map:
        if seed in visited:
            continue
        stack = [seed]
        visited.add(seed)
        comp: list[int] = []
        while stack:
            ct, cz = stack.pop()
            comp.extend(cell_map[(ct, cz)])
            for dt in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nb = (ct + dt, cz + dz)
                    if nb in cell_map and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        if len(comp) < 6:
            continue
        idxs = np.asarray(comp, dtype=np.int32)
        wt = float(np.percentile(h_t[idxs], 95) - np.percentile(h_t[idxs], 5))
        wz = float(np.percentile(h_z[idxs], 95) - np.percentile(h_z[idxs], 5))
        if wt > 0.85 * frame.width_m and wz > 0.85 * frame.height_m:
            continue
        if max(wt, wz) > 0.42:
            continue
        med_p = float(np.median(h_p[idxs]))
        score = min(len(comp), 250) * (0.5 + 12.0 * min(med_p, 0.06))
        if min(wt, wz) <= 0.065:
            score *= 1.35
        if score > best_score:
            best_score = score
            best_cluster = comp

    if not best_cluster:
        return None

    idxs = np.asarray(best_cluster, dtype=np.int32)
    p_cut = float(np.percentile(h_p[idxs], 40))
    crest = idxs[h_p[idxs] >= p_cut]
    if len(crest) < 4:
        crest = idxs
    center_xyz = np.median(h_pts[crest], axis=0)
    wt = max(0.01, float(np.percentile(h_t[idxs], 95) - np.percentile(h_t[idxs], 5)))
    wz = max(0.01, float(np.percentile(h_z[idxs], 95) - np.percentile(h_z[idxs], 5)))
    med_p = float(np.median(h_p[crest]))

    if wt >= 1.35 * wz and wt >= 0.045:
        orient = "horizontal"
        roll_deg = 90.0  # Fingers open vertically (±z) to straddle a horizontal bar
    elif wz >= 1.35 * wt and wz >= 0.045:
        orient = "vertical"
        roll_deg = 0.0   # Fingers open horizontally (±y) to straddle a vertical bar
    else:
        orient = "knob"
        roll_deg = 0.0

    conf = min(0.98, 0.55 + 0.002 * min(len(best_cluster), 150) + 4.0 * min(med_p, 0.05))
    return HandleEstimate(
        xyz=(round(float(center_xyz[0]), 4), round(float(center_xyz[1]), 4), round(float(center_xyz[2]), 4)),
        width_tan_m=round(wt, 4),
        height_z_m=round(wz, 4),
        protrusion_m=round(med_p, 4),
        orientation=orient,
        roll_deg=roll_deg,
        confidence=round(conf, 3),
        source="depth_ridge",
    )


def estimate_hinge_from_panel_and_handle(
    frame: FixtureFrame,
    handle_xyz: Sequence[float],
    *,
    mode: str = "pull",
    default_angle_deg: float = 75.0,
    base_heading_deg: float | None = None,
) -> HingeEstimate:
    """Universal Hinge Law: derive hinge edge, rotation axis, radius, and signed sweep angle."""
    c = np.asarray(frame.center, dtype=np.float64)
    face = np.asarray(frame.front_center, dtype=np.float64)
    n_out = np.asarray(frame.n_out, dtype=np.float64)
    t_left = np.asarray(frame.t_left, dtype=np.float64)
    h = np.asarray(handle_xyz, dtype=np.float64)

    rel = h - c
    half_w = max(0.06, 0.5 * frame.width_m)
    half_h = max(0.06, 0.5 * frame.height_m)
    half_th = max(0.015, 0.5 * frame.thickness_m)

    u_tan = float(rel @ t_left) / half_w
    u_z = float(rel[2]) / half_h

    # Detect already-open vertical door viewed edge-on by the robot (door sticks out roughly parallel to robot heading).
    is_edge_on_open = False
    h_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if base_heading_deg is not None:
        hrad = math.radians(float(base_heading_deg))
        h_dir = np.array([math.cos(hrad), math.sin(hrad), 0.0], dtype=np.float64)
        dot_back = float(n_out[0] * (-h_dir[0]) + n_out[1] * (-h_dir[1]))
        is_edge_on_open = dot_back < 0.45

    # Anchor hinge pin on the physical door plane defined by the handle itself (2.5cm behind handle along -n_out),
    # completely immune to SAM3 bounding-box depth inflation (where front_center or center can drift 15-25cm off-plane)!
    door_plane_n = float((h - c) @ n_out) - 0.025
    hinge_plane = c + door_plane_n * n_out
    if frame.height_m >= 1.25 * frame.width_m or abs(u_tan) >= abs(u_z) * 0.9 or (abs(u_tan) < 0.15 and abs(u_z) < 0.15 and frame.height_m >= frame.width_m):
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if is_edge_on_open and abs(u_tan) < 0.20:
            # Edge-on open door without offset handle: hinge is ALWAYS at the back edge (deeper along +h_dir into appliance)!
            if float(t_left @ h_dir) >= 0.0:
                hinge = hinge_plane + half_w * t_left
                kind = "side_left"
            else:
                hinge = hinge_plane - half_w * t_left
                kind = "side_right"
        elif u_tan >= 0.0:
            hinge = hinge_plane - half_w * t_left
            kind = "side_right"
        else:
            hinge = hinge_plane + half_w * t_left
            kind = "side_left"
        hinge[2] = h[2]
    else:
        axis = t_left.copy()
        if u_z >= 0.0:
            hinge = hinge_plane.copy()
            hinge[2] = c[2] - half_h
            kind = "bottom"
        else:
            hinge = hinge_plane.copy()
            hinge[2] = c[2] + half_h
            kind = "top"
        hinge = hinge + float((h - hinge) @ t_left) * t_left

    r_vec = h - hinge
    radius = float(np.linalg.norm(r_vec))
    if radius < 0.05:
        radius = max(0.12, 0.75 * half_w)

    v_pos = np.cross(axis, r_vec)
    dot_out = float(v_pos @ n_out)
    want_out = str(mode or "pull").strip().lower() != "push"
    # For an already-open vertical door viewed edge-on, n_out points toward the robot centerline (the INNER face of the open door),
    # so closing it (mode=push) pushes FROM the outer face (-n_out) INWARD across the opening toward +n_out!
    if (not want_out) and is_edge_on_open and abs(float(axis[2])) > 0.7:
        want_out = True
    mag = abs(float(default_angle_deg))
    if abs(dot_out) < 1e-6:
        signed_angle = mag if want_out else -mag
    else:
        sign = 1.0 if ((dot_out > 0.0) == want_out) else -1.0
        signed_angle = sign * mag

    return HingeEstimate(
        hinge_xyz=(round(float(hinge[0]), 4), round(float(hinge[1]), 4), round(float(hinge[2]), 4)),
        axis=(round(float(axis[0]), 4), round(float(axis[1]), 4), round(float(axis[2]), 4)),
        radius_m=round(radius, 4),
        angle_deg=round(signed_angle, 1),
        kind=kind,
    )


def detect_dark_cavity_in_roi(
    rgb: np.ndarray,
    hint_px: tuple[float, float],
    *,
    radius_px: int = 44,
    min_contrast: float = 26.0,
) -> tuple[float, float, float] | None:
    """Locate a compact dark recessed slot/keyhole/socket near `hint_px` in a close-up wrist RGB frame."""
    if rgb is None:
        return None
    arr = np.asarray(rgb)
    if arr.ndim < 2:
        return None
    h, w = arr.shape[:2]
    gray = arr.mean(axis=2).astype(np.float64) if arr.ndim == 3 else arr.astype(np.float64)

    u0 = int(max(0, round(hint_px[0] - radius_px)))
    u1 = int(min(w, round(hint_px[0] + radius_px + 1)))
    v0 = int(max(0, round(hint_px[1] - radius_px)))
    v1 = int(min(h, round(hint_px[1] + radius_px + 1)))
    if (u1 - u0) < 12 or (v1 - v0) < 12:
        return None

    patch = gray[v0:v1, u0:u1]
    border = np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]])
    surf = float(np.median(border))
    darkness = surf - patch

    max_dark = float(np.max(darkness))
    if max_dark < min_contrast:
        return None

    thresh = max(min_contrast, 0.65 * max_dark)
    mask = darkness >= thresh
    cnt = int(np.count_nonzero(mask))
    area = patch.shape[0] * patch.shape[1]
    if cnt < 6 or cnt > int(0.28 * area):
        return None

    ys, xs = np.nonzero(mask)
    du = (xs + u0) - hint_px[0]
    dv = (ys + v0) - hint_px[1]
    sig = max(12.0, 0.55 * radius_px)
    weights = darkness[ys, xs] * np.exp(-0.5 * (du * du + dv * dv) / (sig * sig))
    wsum = float(np.sum(weights))
    if wsum <= 1e-9:
        return None
    cu = float(np.sum((xs + u0) * weights) / wsum)
    cv = float(np.sum((ys + v0) * weights) / wsum)
    return (round(cu, 1), round(cv, 1), round(max_dark, 1))


def archimedean_spiral_offsets(
    max_r_m: float = 0.012,
    step_m: float = 0.004,
) -> list[tuple[float, float]]:
    """Compact ordered millimeter XY offsets for compliant peg-in-hole search on rim contact."""
    r1 = max(0.002, min(max_r_m, step_m))
    offsets: list[tuple[float, float]] = [
        (r1, 0.0), (-r1, 0.0), (0.0, r1), (0.0, -r1),
    ]
    if max_r_m >= 1.75 * r1:
        r2 = min(max_r_m, 2.0 * r1)
        d2 = r2 * 0.7071
        offsets.extend([(d2, d2), (-d2, d2), (-d2, -d2), (d2, -d2)])
    if max_r_m >= 2.75 * r1:
        r3 = min(max_r_m, 3.0 * r1)
        offsets.extend([(r3, 0.0), (-r3, 0.0), (0.0, r3), (0.0, -r3)])
    return [(round(dx, 4), round(dy, 4)) for dx, dy in offsets]
