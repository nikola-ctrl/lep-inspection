#!/usr/bin/env python3
"""Компьютерное зрение и 3D-триангуляция опор и изоляторов ЛЭП."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from .model_builder import INSULATOR_LENGTH, INSULATOR_SLOTS_LOCAL, INSULATOR_SPECS

PYLON_HEIGHT = 1.50
BLUE_SIGN_HEIGHT = 0.60
BLUE_SIGN_FRONT_OFFSET = 0.246
BLUE_SIGN_HALF_SIZE = 0.10


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass(frozen=True)
class BearingRay2D:
    origin: np.ndarray  # shape (2,) camera (x, y) in aruco_map
    direction: np.ndarray  # shape (2,) unit vector in horizontal plane
    est_distance: float  # rough elevation-based distance estimate (m)
    weight: float = 1.0


@dataclass
class PylonEstimate:
    pylon_id: str
    xy: np.ndarray  # shape (2,) estimated base center in aruco_map
    rays: list[BearingRay2D] = field(default_factory=list)
    blue_votes: dict[int, float] = field(default_factory=lambda: {+1: 0.0, -1: 0.0})
    front_sign: int | None = None  # +1 along line_u, -1 along -line_u
    insulator_votes: dict[int, dict[str, float]] = field(
        default_factory=lambda: {
            slot: {"black": 0.0, "brown": 0.0, "red": 0.0} for slot in (1, 2, 3, 4)
        }
    )

    def best_insulator_color(self, slot: int) -> str | None:
        votes = self.insulator_votes[slot]
        best_key = max(votes, key=lambda k: votes[k])
        if votes[best_key] <= 0.0:
            return None
        return best_key


def quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert quaternion (x, y, z, w) to 3x3 rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=float)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def camera_ray_in_world(
    u: float,
    v: float,
    intr: CameraIntrinsics,
    cam_pos: np.ndarray,
    R_world_cam: np.ndarray,
) -> np.ndarray:
    """Return unit 3D ray direction in `aruco_map` for optical-frame pixel (u, v)."""
    ray_cam = np.array([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0], dtype=float)
    ray_cam /= np.linalg.norm(ray_cam)
    ray_w = R_world_cam @ ray_cam
    return ray_w / np.linalg.norm(ray_w)


def project_world_to_pixel(
    p_world: np.ndarray,
    intr: CameraIntrinsics,
    cam_pos: np.ndarray,
    R_world_cam: np.ndarray,
) -> tuple[float, float, float] | None:
    """Project 3D point in `aruco_map` to (u, v, depth_z) in optical frame; None if behind camera."""
    p_cam = R_world_cam.T @ (np.asarray(p_world, dtype=float) - np.asarray(cam_pos, dtype=float))
    z = float(p_cam[2])
    if z <= 0.15:
        return None
    u = intr.fx * float(p_cam[0]) / z + intr.cx
    v = intr.fy * float(p_cam[1]) / z + intr.cy
    return u, v, z


def detect_sky_pylon_rays(
    bgr: np.ndarray,
    intr: CameraIntrinsics,
    cam_pos: np.ndarray,
    R_world_cam: np.ndarray,
    min_rz: float = 0.008,
    sky_diff_thresh: float = 16.0,
    weight: float = 1.0,
) -> list[BearingRay2D]:
    """Detect pylon tops protruding above the horizon against uniform Gazebo sky.

    When camera is at z ~ 1.25 m, floor (z=0), wires (z<=1.05 m), and insulators (z<=1.20 m)
    are all below horizontal (r_z < 0). Only the narrow symmetric tops of the 3 pylons
    (z in [1.28, 1.50 m]) protrude into rays with r_z > min_rz!
    """
    h, w = bgr.shape[:2]
    # Mask out the drone's own upper carbon frame visible in top ~26% of front_camera
    top_crop = int(h * 0.27)
    sky_band = bgr[top_crop : min(h, top_crop + max(16, h // 15)), :, :].reshape(-1, 3)
    sky_bgr = np.median(sky_band, axis=0).astype(np.float32)

    us = (np.arange(w, dtype=np.float32) - intr.cx) / intr.fx
    vs = (np.arange(h, dtype=np.float32) - intr.cy) / intr.fy
    uu, vv = np.meshgrid(us, vs)
    inv_norm = 1.0 / np.sqrt(uu * uu + vv * vv + 1.0)
    rz = (
        R_world_cam[2, 0] * uu + R_world_cam[2, 1] * vv + R_world_cam[2, 2]
    ) * inv_norm

    row_mask = np.arange(h)[:, None] >= top_crop
    sky_mask = row_mask & (rz > min_rz)
    diff = np.max(np.abs(bgr.astype(np.float32) - sky_bgr[None, None, :]), axis=2)
    fg = sky_mask & (diff > sky_diff_thresh)

    # Column-wise count of foreground pixels above horizon
    col_counts = np.sum(fg, axis=0)
    active = col_counts >= 3

    # Merge tiny 1-3 px lattice gaps between struts of the same pylon top
    merged = active.copy()
    gap = 4
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return []
    for i in range(len(idx) - 1):
        if idx[i + 1] - idx[i] <= gap:
            merged[idx[i] : idx[i + 1] + 1] = True

    # Extract contiguous horizontal spans -> each span is one pylon top silhouette
    rays: list[BearingRay2D] = []
    in_span = False
    start_c = 0
    for c in range(w + 1):
        val = bool(merged[c]) if c < w else False
        if val and not in_span:
            in_span = True
            start_c = c
        elif not val and in_span:
            in_span = False
            end_c = c - 1
            span_w = end_c - start_c + 1
            sub = fg[:, start_c : end_c + 1]
            ys, xs = np.nonzero(sub)
            if span_w < 3 or len(ys) < 8:
                continue
            # Ignore huge border artifacts
            if span_w > w * 0.45:
                continue
            u_center = float(start_c + np.mean(xs))
            v_top = float(np.percentile(ys, 5))
            v_mid = float(np.mean(ys))

            ray_mid = camera_ray_in_world(u_center, v_mid, intr, cam_pos, R_world_cam)
            horiz = ray_mid[:2]
            hnorm = float(np.linalg.norm(horiz))
            if hnorm < 1e-6:
                continue
            dir_2d = horiz / hnorm

            ray_top = camera_ray_in_world(u_center, v_top, intr, cam_pos, R_world_cam)
            dz = PYLON_HEIGHT - float(cam_pos[2])
            if dz > 0.05 and ray_top[2] > 0.015:
                est_d = float(np.clip(dz / ray_top[2], 0.8, 13.0))
            else:
                est_d = 4.0

            rays.append(
                BearingRay2D(
                    origin=np.asarray(cam_pos[:2], dtype=float).copy(),
                    direction=dir_2d,
                    est_distance=est_d,
                    weight=weight,
                )
            )
    return rays


def solve_least_squares_point(rays: list[BearingRay2D]) -> np.ndarray:
    """Solve 2D point p minimizing sum_i w_i * ((p - o_i) . n_i)^2."""
    A = np.zeros((2, 2), dtype=float)
    b = np.zeros(2, dtype=float)
    for r in rays:
        n = np.array([-r.direction[1], r.direction[0]], dtype=float)
        w = r.weight
        A += w * np.outer(n, n)
        b += w * float(np.dot(n, r.origin)) * n
    if abs(float(np.linalg.det(A))) < 1e-8:
        # Fallback to weighted mean of elevation-based estimates
        pts = np.array([r.origin + r.est_distance * r.direction for r in rays])
        return np.mean(pts, axis=0)
    return np.linalg.solve(A, b)


def ray_point_distance(ray: BearingRay2D, point_xy: np.ndarray) -> tuple[float, float]:
    """Return (perpendicular_distance, forward_along_ray) for a 2D point."""
    delta = np.asarray(point_xy, dtype=float) - ray.origin
    along = float(np.dot(delta, ray.direction))
    perp = abs(float(delta[0] * (-ray.direction[1]) + delta[1] * ray.direction[0]))
    return perp, along


def _intersect_two_rays(
    r1: BearingRay2D, r2: BearingRay2D, min_angle_rad: float
) -> np.ndarray | None:
    cross = float(r1.direction[0] * r2.direction[1] - r1.direction[1] * r2.direction[0])
    if abs(cross) < math.sin(min_angle_rad):
        return None
    diff = r2.origin - r1.origin
    t1 = float(diff[0] * r2.direction[1] - diff[1] * r2.direction[0]) / cross
    t2 = float(diff[0] * r1.direction[1] - diff[1] * r1.direction[0]) / cross
    if t1 < 0.4 or t2 < 0.4 or t1 > 15.0 or t2 > 15.0:
        return None
    pt = r1.origin + t1 * r1.direction
    if abs(pt[0]) > 7.6 or abs(pt[1]) > 7.6:
        return None
    return pt


def triangulate_pylons_from_rays(
    rays: list[BearingRay2D],
    expected_count: int = 3,
    min_angle_deg: float = 12.0,
    cluster_radius: float = 0.65,
) -> list[PylonEstimate]:
    """Triangulate 2D base-center positions of pylons from multi-view bearing rays.

    Uses pairwise ray intersections -> density clustering -> iterative least-squares
    refinement with outlier rejection, then orders pylons along the power line axis.
    """
    min_angle_rad = math.radians(min_angle_deg)
    intersections: list[np.ndarray] = []
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            if float(np.linalg.norm(rays[i].origin - rays[j].origin)) < 0.35:
                continue
            pt = _intersect_two_rays(rays[i], rays[j], min_angle_rad)
            if pt is not None:
                intersections.append(pt)

    # Fallback: if only 1 viewpoint so far, use elevation estimates
    if not intersections and rays:
        intersections = [r.origin + r.est_distance * r.direction for r in rays]

    if not intersections:
        return []

    pts = np.asarray(intersections, dtype=float)

    def _score_candidate(p: np.ndarray, claimed_ray_ids: set[int]) -> tuple[float, list[int]]:
        inlier_ids: list[int] = []
        view_best: dict[int, float] = {}
        unclaimed_view_best: dict[int, float] = {}
        view_origins: list[np.ndarray] = []
        elev_bonus = 0.0
        for idx_r, r in enumerate(rays):
            perp, along = ray_point_distance(r, p)
            if along <= 0.35 or perp >= 0.16:
                continue
            inlier_ids.append(idx_r)
            fit = math.exp(-perp / 0.05)
            # Identify viewpoint cluster index
            v_idx = -1
            for k, vo in enumerate(view_origins):
                if float(np.linalg.norm(r.origin - vo)) <= 0.35:
                    v_idx = k
                    break
            if v_idx < 0:
                v_idx = len(view_origins)
                view_origins.append(r.origin)
            view_best[v_idx] = max(view_best.get(v_idx, 0.0), fit)
            if idx_r not in claimed_ray_ids:
                unclaimed_view_best[v_idx] = max(unclaimed_view_best.get(v_idx, 0.0), fit)
            elev_err = abs(along - r.est_distance)
            elev_bonus += fit * math.exp(-elev_err / 1.5)
        score = sum(unclaimed_view_best.values()) * 100.0 + sum(view_best.values()) * 20.0 + elev_bonus
        return score, inlier_ids

    # Iterative greedy selection with ray claiming so ghost intersections of
    # already-explained rays can never beat a real pylon.
    chosen_centers: list[np.ndarray] = []
    chosen_rays: list[list[BearingRay2D]] = []
    claimed_ids: set[int] = set()

    for _ in range(expected_count):
        best_score = -1.0
        best_pt: np.ndarray | None = None
        best_inliers: list[int] = []

        for p in pts:
            if any(float(np.linalg.norm(p - c)) < max(cluster_radius, 0.85) for c in chosen_centers):
                continue
            sc, inl = _score_candidate(p, claimed_ids)
            if sc > best_score:
                best_score = sc
                best_pt = p
                best_inliers = inl

        if best_pt is None or not best_inliers:
            break

        inlier_objs = [rays[i] for i in best_inliers]
        if len(inlier_objs) >= 2:
            refined = solve_least_squares_point(inlier_objs)
            tight_ids = [
                i for i in best_inliers
                if (lambda d: d[1] > 0.35 and d[0] < 0.18)(ray_point_distance(rays[i], refined))
            ]
            if len(tight_ids) >= 2:
                refined = solve_least_squares_point([rays[i] for i in tight_ids])
                best_inliers = tight_ids
                inlier_objs = [rays[i] for i in tight_ids]
        else:
            refined = best_pt.copy()

        if any(float(np.linalg.norm(refined - c)) < 0.80 for c in chosen_centers):
            claimed_ids.update(best_inliers)
            continue

        chosen_centers.append(refined)
        chosen_rays.append(inlier_objs)
        claimed_ids.update(best_inliers)

    # Order pylons cleanly along the power line principal axis (PCA)
    if len(chosen_centers) >= 2:
        arr = np.asarray(chosen_centers, dtype=float)
        mean = np.mean(arr, axis=0)
        _, _, vt = np.linalg.svd(arr - mean)
        axis = vt[0]
        # Deterministic sign for axis (prefer +X, then +Y)
        if axis[0] < -1e-6 or (abs(axis[0]) <= 1e-6 and axis[1] < 0.0):
            axis = -axis
        order = np.argsort([float(np.dot(c - mean, axis)) for c in chosen_centers])
        chosen_centers = [chosen_centers[int(k)] for k in order]
        chosen_rays = [chosen_rays[int(k)] for k in order]

    return [
        PylonEstimate(pylon_id=f"pylon_{i + 1}", xy=chosen_centers[i], rays=list(chosen_rays[i]))
        for i in range(len(chosen_centers))
    ]


def compute_line_frame(pylons: list[PylonEstimate]) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit line direction u (P1 -> P_last) and perpendicular normal n = (-u_y, u_x)."""
    if len(pylons) < 2:
        return np.array([1.0, 0.0]), np.array([0.0, 1.0])
    diff = pylons[-1].xy - pylons[0].xy
    norm = float(np.linalg.norm(diff))
    if norm < 1e-6:
        return np.array([1.0, 0.0]), np.array([0.0, 1.0])
    u = diff / norm
    n = np.array([-u[1], u[0]], dtype=float)
    return u, n


def measure_blue_sign_pixels(
    bgr: np.ndarray,
    intr: CameraIntrinsics,
    cam_pos: np.ndarray,
    R_world_cam: np.ndarray,
    pylon_xy: np.ndarray,
    candidate_front_dir: np.ndarray,
) -> float:
    """Measure bright-blue pixel support inside the projected 0.20x0.20 m sign ROI.

    Returns 0.0 if the camera is not looking at the candidate front face.
    """
    u_dir = np.asarray(candidate_front_dir, dtype=float)
    u_dir /= np.linalg.norm(u_dir)
    to_cam = np.asarray(cam_pos[:2], dtype=float) - np.asarray(pylon_xy, dtype=float)
    dist_xy = float(np.linalg.norm(to_cam))
    if dist_xy < 0.35:
        return 0.0
    cos_inc = float(np.dot(to_cam / dist_xy, u_dir))
    if cos_inc < 0.30:
        return 0.0

    # Sign center on candidate front face at z = 0.60 m
    sign_center = np.array(
        [
            pylon_xy[0] + BLUE_SIGN_FRONT_OFFSET * u_dir[0],
            pylon_xy[1] + BLUE_SIGN_FRONT_OFFSET * u_dir[1],
            BLUE_SIGN_HEIGHT,
        ],
        dtype=float,
    )
    lat = np.array([-u_dir[1], u_dir[0], 0.0], dtype=float)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    margin = BLUE_SIGN_HALF_SIZE + 0.06  # generous search window around 0.20x0.20 m sign

    corners_px = []
    for sl in (-margin, margin):
        for su in (-margin, margin):
            proj = project_world_to_pixel(sign_center + sl * lat + su * up, intr, cam_pos, R_world_cam)
            if proj is None:
                return 0.0
            corners_px.append(proj)

    h, w = bgr.shape[:2]
    u_min = max(0, int(math.floor(min(p[0] for p in corners_px))))
    u_max = min(w, int(math.ceil(max(p[0] for p in corners_px))))
    v_min = max(0, int(math.floor(min(p[1] for p in corners_px))))
    v_max = min(h, int(math.ceil(max(p[1] for p in corners_px))))
    if u_max - u_min < 4 or v_max - v_min < 4:
        return 0.0

    roi = bgr[v_min:v_max, u_min:u_max].astype(np.int16)
    B, G, R = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    blue_mask = (B > 110) & ((B - R) > 55) & ((B - G) > 35)
    return float(np.count_nonzero(blue_mask))


def insulator_3d_center(
    pylon_xy: np.ndarray,
    front_dir: np.ndarray,
    slot: int,
) -> np.ndarray:
    """Compute exact 3D polymer center of insulator `slot` (1..4) in `aruco_map`."""
    f = np.asarray(front_dir, dtype=float)
    f /= np.linalg.norm(f)
    # Viewer's RIGHT when looking AT front face (+f) is r = (-f_y, f_x)
    r = np.array([-f[1], f[0]], dtype=float)
    _, ly, lz = INSULATOR_SLOTS_LOCAL[slot]
    xy = np.asarray(pylon_xy, dtype=float) + ly * r
    return np.array([xy[0], xy[1], lz - 0.5 * INSULATOR_LENGTH], dtype=float)


def classify_insulator_in_roi(
    bgr: np.ndarray,
    intr: CameraIntrinsics,
    cam_pos: np.ndarray,
    R_world_cam: np.ndarray,
    ins_center_3d: np.ndarray,
) -> tuple[str | None, float]:
    """Classify insulator color ('black' | 'brown' | 'red') inside projected 3D ROI.

    Uses robust RGB/ratio color segmentation invariant to Gazebo directional shadows:
    - Red   (Дефект):   high R, R >> G and R >> B, G/R < 0.34
    - Brown (Износ):    warm orange-brown, R > G > B, R - B > 24, 0.28 <= G/R <= 0.72
    - Black (Исправен): very dark achromatic pixels (max(R,G,B) < 62, chroma < 28)
    """
    proj_c = project_world_to_pixel(ins_center_3d, intr, cam_pos, R_world_cam)
    if proj_c is None:
        return None, 0.0
    uc, vc, depth = proj_c
    if depth > 4.5:
        return None, 0.0

    # Wider search window tolerates up to ~15 cm pylon localization / yaw settle error
    half_u = intr.fx * 0.155 / depth
    half_v = intr.fy * 0.135 / depth

    h, w = bgr.shape[:2]
    u0 = max(0, int(math.floor(uc - half_u)))
    u1 = min(w, int(math.ceil(uc + half_u)))
    v0 = max(0, int(math.floor(vc - half_v)))
    v1 = min(h, int(math.ceil(vc + half_v)))
    if u1 - u0 < 5 or v1 - v0 < 5:
        return None, 0.0

    roi = bgr[v0:v1, u0:u1].astype(np.float32)
    B = roi[:, :, 0]
    G = roi[:, :, 1]
    R = roi[:, :, 2]

    max_c = np.maximum(np.maximum(R, G), B)
    min_c = np.minimum(np.minimum(R, G), B)
    chroma = max_c - min_c
    g_over_r = G / np.maximum(R, 1.0)

    red_mask = (R > 50.0) & ((R - G) > 26.0) & ((R - B) > 26.0) & (g_over_r < 0.36)
    brown_mask = (
        (R > 28.0)
        & (R > G + 7.0)
        & (G > B + 3.0)
        & ((R - B) > 12.0)
        & (g_over_r >= 0.26)
        & (g_over_r <= 0.74)
        & (~red_mask)
    )

    red_cnt = float(np.count_nonzero(red_mask))
    brown_cnt = float(np.count_nonzero(brown_mask))

    # Chromatic colors (red/brown) are unique to insulators in this scene
    if max(red_cnt, brown_cnt) >= 8.0:
        if red_cnt >= brown_cnt:
            return "red", red_cnt
        return "brown", brown_cnt

    # For black insulators, use a tighter core window to avoid distant dark floor markers
    core_u = intr.fx * 0.115 / depth
    core_v = intr.fy * 0.110 / depth
    cu0 = max(0, int(math.floor(uc - core_u)))
    cu1 = min(w, int(math.ceil(uc + core_u)))
    cv0 = max(0, int(math.floor(vc - core_v)))
    cv1 = min(h, int(math.ceil(vc + core_v)))
    if cu1 - cu0 < 4 or cv1 - cv0 < 4:
        return None, 0.0

    croi = bgr[cv0:cv1, cu0:cu1].astype(np.float32)
    cB, cG, cR = croi[:, :, 0], croi[:, :, 1], croi[:, :, 2]
    c_max = np.maximum(np.maximum(cR, cG), cB)
    c_min = np.minimum(np.minimum(cR, cG), cB)
    c_chroma = c_max - c_min
    black_mask = (c_max < 64.0) & (c_chroma < 24.0)
    black_cnt = float(np.count_nonzero(black_mask))
    if black_cnt < 8.0:
        return None, 0.0
    return "black", black_cnt


def color_key_to_ru(color_key: str) -> tuple[str, str]:
    spec = INSULATOR_SPECS[color_key]
    return str(spec["ru_color"]), str(spec["ru_state"])
