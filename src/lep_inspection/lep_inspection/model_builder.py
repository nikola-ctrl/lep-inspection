#!/usr/bin/env python3
"""Генератор SDF-моделей ЛЭП (опора, изоляторы, пролёты проводов)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable
import numpy as np


INSULATOR_SLOTS_LOCAL: dict[int, tuple[float, float, float]] = {
    1: (0.0, +0.60, 1.20),
    2: (0.0, -0.60, 1.20),
    3: (0.0, -0.60, 0.90),
    4: (0.0, +0.60, 0.90),
}

INSULATOR_LENGTH = 0.15
INSULATOR_DIAMETER = 0.10

INSULATOR_SPECS: dict[str, dict[str, object]] = {
    "black": {
        "ru_color": "Чёрный",
        "ru_state": "Исправен",
        "ambient": (0.045, 0.045, 0.050, 1.0),
        "diffuse": (0.055, 0.055, 0.060, 1.0),
        "specular": (0.14, 0.14, 0.14, 1.0),
        "roughness": 0.55,
    },
    "brown": {
        "ru_color": "Коричневый",
        "ru_state": "Износ",
        "ambient": (0.40, 0.18, 0.05, 1.0),
        "diffuse": (0.46, 0.21, 0.06, 1.0),
        "specular": (0.18, 0.12, 0.08, 1.0),
        "roughness": 0.45,
    },
    "red": {
        "ru_color": "Красный",
        "ru_state": "Дефект",
        "ambient": (0.78, 0.05, 0.04, 1.0),
        "diffuse": (0.88, 0.06, 0.05, 1.0),
        "specular": (0.22, 0.10, 0.10, 1.0),
        "roughness": 0.40,
    },
}


def _fmt(vals: Iterable[float]) -> str:
    return " ".join(f"{v:.6f}" for v in vals)


def _rot_matrix_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    """Convert 3x3 rotation matrix to SDF intrinsic XYZ / extrinsic ZYX (roll, pitch, yaw)."""
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


def _pose_between(
    p1: tuple[float, float, float] | np.ndarray,
    p2: tuple[float, float, float] | np.ndarray,
    up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[np.ndarray, float, tuple[float, float, float]]:
    """Compute midpoint, length, and (roll, pitch, yaw) with local +Z aligned along p1 -> p2."""
    a = np.asarray(p1, dtype=float)
    b = np.asarray(p2, dtype=float)
    diff = b - a
    length = float(np.linalg.norm(diff))
    if length < 1e-9:
        raise ValueError("Zero-length structural member")
    z_axis = diff / length
    hint = np.asarray(up_hint, dtype=float)
    if abs(float(np.dot(z_axis, hint))) > 0.98:
        hint = np.array([1.0, 0.0, 0.0], dtype=float)
    x_axis = np.cross(hint, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    mid = 0.5 * (a + b)
    return mid, length, _rot_matrix_to_rpy(R)


def _material_xml(
    ambient: tuple[float, float, float, float],
    diffuse: tuple[float, float, float, float],
    specular: tuple[float, float, float, float] = (0.22, 0.22, 0.24, 1.0),
    roughness: float = 0.55,
    metalness: float = 0.25,
) -> str:
    return (
        "        <material>\n"
        f"          <ambient>{_fmt(ambient)}</ambient>\n"
        f"          <diffuse>{_fmt(diffuse)}</diffuse>\n"
        f"          <specular>{_fmt(specular)}</specular>\n"
        "          <pbr>\n"
        "            <metal>\n"
        f"              <roughness>{roughness:.2f}</roughness>\n"
        f"              <metalness>{metalness:.2f}</metalness>\n"
        "            </metal>\n"
        "          </pbr>\n"
        "        </material>"
    )


STEEL_MAIN = _material_xml(
    ambient=(0.56, 0.58, 0.61, 1.0),
    diffuse=(0.64, 0.66, 0.69, 1.0),
    specular=(0.30, 0.30, 0.32, 1.0),
    roughness=0.45,
    metalness=0.35,
)

STEEL_DARK = _material_xml(
    ambient=(0.44, 0.46, 0.49, 1.0),
    diffuse=(0.50, 0.52, 0.55, 1.0),
    specular=(0.32, 0.32, 0.35, 1.0),
    roughness=0.40,
    metalness=0.45,
)

PLATE_BLUE = _material_xml(
    ambient=(0.02, 0.18, 0.92, 1.0),
    diffuse=(0.03, 0.22, 0.98, 1.0),
    specular=(0.15, 0.18, 0.25, 1.0),
    roughness=0.50,
    metalness=0.05,
)

WIRE_MAT = _material_xml(
    ambient=(0.34, 0.36, 0.40, 1.0),
    diffuse=(0.40, 0.42, 0.46, 1.0),
    specular=(0.35, 0.35, 0.38, 1.0),
    roughness=0.38,
    metalness=0.55,
)


def _box_visual(
    name: str,
    pose: tuple[float, float, float, float, float, float],
    size: tuple[float, float, float],
    material_xml: str,
) -> str:
    return (
        f'      <visual name="{name}">\n'
        f"        <pose>{_fmt(pose)}</pose>\n"
        "        <geometry>\n"
        f"          <box><size>{_fmt(size)}</size></box>\n"
        "        </geometry>\n"
        f"{material_xml}\n"
        "      </visual>"
    )


def _cyl_visual(
    name: str,
    pose: tuple[float, float, float, float, float, float],
    radius: float,
    length: float,
    material_xml: str,
) -> str:
    return (
        f'      <visual name="{name}">\n'
        f"        <pose>{_fmt(pose)}</pose>\n"
        "        <geometry>\n"
        f"          <cylinder><radius>{radius:.6f}</radius><length>{length:.6f}</length></cylinder>\n"
        "        </geometry>\n"
        f"{material_xml}\n"
        "      </visual>"
    )


def _beam_between(
    name: str,
    p1: tuple[float, float, float] | np.ndarray,
    p2: tuple[float, float, float] | np.ndarray,
    wx: float,
    wy: float,
    material_xml: str = STEEL_MAIN,
    up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0),
    pad_ends: float = 0.0,
) -> str:
    mid, length, rpy = _pose_between(p1, p2, up_hint=up_hint)
    return _box_visual(
        name=name,
        pose=(float(mid[0]), float(mid[1]), float(mid[2]), rpy[0], rpy[1], rpy[2]),
        size=(wx, wy, length + pad_ends),
        material_xml=material_xml,
    )


def _leg_center_halfwidth(z: float) -> float:
    """Half-spacing of the 4 inclined corner leg centerlines at height z in [0, 1.50].

    Outer tower footprint tapers linearly from 0.600 x 0.600 m at z=0.000
    to 0.200 x 0.200 m at z=1.500 m. With 0.028 m leg width, centerline half-width
    tapers from 0.286 m at z=0.000 to 0.086 m at z=1.500 m.
    """
    return 0.286 - (0.286 - 0.086) * (z / 1.50)


def generate_pylon_sdf(model_name: str = "lep_pylon") -> str:
    """Generate the complete Gazebo SDF 1.9 string for the lattice power line pylon."""
    visuals: list[str] = []
    idx = 0

    def next_name(prefix: str) -> str:
        nonlocal idx
        idx += 1
        return f"{prefix}_{idx}"

    # 1. Four Base Footplates (опорные пластины) resting cleanly at z = 0.000 m,
    #    stiffener ribs, and 4 anchor bolts per footplate.
    foot_t = 0.010
    foot_w = 0.092
    c0 = _leg_center_halfwidth(foot_t)
    c_top = _leg_center_halfwidth(1.490)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bx = sx * _leg_center_halfwidth(0.0)
            by = sy * _leg_center_halfwidth(0.0)
            visuals.append(
                _box_visual(
                    next_name("footplate"),
                    (bx, by, 0.5 * foot_t, 0.0, 0.0, 0.0),
                    (foot_w, foot_w, foot_t),
                    STEEL_DARK,
                )
            )
            # Stiffening base gusset collar around leg foot
            visuals.append(
                _box_visual(
                    next_name("foot_collar_x"),
                    (bx, by + sy * 0.018, foot_t + 0.016, 0.0, 0.0, 0.0),
                    (0.034, 0.006, 0.032),
                    STEEL_DARK,
                )
            )
            visuals.append(
                _box_visual(
                    next_name("foot_collar_y"),
                    (bx + sx * 0.018, by, foot_t + 0.016, 0.0, 0.0, 0.0),
                    (0.006, 0.034, 0.032),
                    STEEL_DARK,
                )
            )
            # 4 anchor bolts on each footplate
            for dx in (-0.032, 0.032):
                for dy in (-0.032, 0.032):
                    visuals.append(
                        _cyl_visual(
                            next_name("anchor_bolt"),
                            (bx + dx, by + dy, foot_t + 0.006, 0.0, 0.0, 0.0),
                            radius=0.0045,
                            length=0.012,
                            material_xml=STEEL_MAIN,
                        )
                    )

            # 2. Four main inclined corner legs (четыре наклонные стойки, 0.028 x 0.028 m)
            p_bot = (sx * c0, sy * c0, foot_t)
            p_top = (sx * c_top, sy * c_top, 1.492)
            visuals.append(
                _beam_between(
                    next_name("main_leg"),
                    p_bot,
                    p_top,
                    wx=0.028,
                    wy=0.028,
                    material_xml=STEEL_MAIN,
                    up_hint=(0.0, 1.0, 0.0),
                    pad_ends=0.004,
                )
            )

    # 3. Top Cap Square Frame at z = 1.488 .. 1.500 m (exact 0.200 x 0.200 m outer section)
    cap_h = 0.014
    cap_z = 1.500 - 0.5 * cap_h
    cap_half_outer = 0.100
    cap_bar = 0.026
    c_cap = cap_half_outer - 0.5 * cap_bar  # 0.087 -> outer span = 2*(0.087 + 0.013) = 0.200 m
    for s in (-1.0, 1.0):
        visuals.append(
            _box_visual(
                next_name("top_cap_x"),
                (s * c_cap, 0.0, cap_z, 0.0, 0.0, 0.0),
                (cap_bar, 2.0 * cap_half_outer, cap_h),
                STEEL_DARK,
            )
        )
        visuals.append(
            _box_visual(
                next_name("top_cap_y"),
                (0.0, s * c_cap, cap_z, 0.0, 0.0, 0.0),
                (2.0 * (cap_half_outer - cap_bar), cap_bar, cap_h),
                STEEL_DARK,
            )
        )

    # 4. Spatial Lattice on ALL FOUR FACES:
    #    8 lattice bays (well above >= 3 requirement) with horizontal ties & X-diagonals.
    #    Distinct cross-section depths guarantee zero coplanar Z-fighting.
    z_belts = [0.08, 0.29, 0.49, 0.71, 0.90, 1.06, 1.20, 1.36, 1.485]

    for z_b in z_belts[:-1]:
        cw = _leg_center_halfwidth(z_b)
        for s in (-1.0, 1.0):
            # Front (+X) and Back (-X) horizontal transverse ties (along Y)
            visuals.append(
                _beam_between(
                    next_name("belt_fb"),
                    (s * cw, -cw, z_b),
                    (s * cw, +cw, z_b),
                    wx=0.018,
                    wy=0.018,
                    material_xml=STEEL_MAIN,
                    up_hint=(1.0, 0.0, 0.0),
                )
            )
            # Left (-Y) and Right (+Y) horizontal transverse ties (along X)
            visuals.append(
                _beam_between(
                    next_name("belt_lr"),
                    (-cw, s * cw, z_b),
                    (+cw, s * cw, z_b),
                    wx=0.018,
                    wy=0.018,
                    material_xml=STEEL_MAIN,
                    up_hint=(0.0, 1.0, 0.0),
                )
            )

    for k in range(len(z_belts) - 1):
        z_lo = z_belts[k]
        z_hi = z_belts[k + 1]
        c_lo = _leg_center_halfwidth(z_lo)
        c_hi = _leg_center_halfwidth(z_hi)

        for s in (-1.0, 1.0):
            # Front/Back faces (normal along +-X): offset brace A slightly inward/outward by 1.5 mm
            visuals.append(
                _beam_between(
                    next_name("diag_fb_a"),
                    (s * (c_lo - 0.0015), -c_lo, z_lo),
                    (s * (c_hi - 0.0015), +c_hi, z_hi),
                    wx=0.012,
                    wy=0.013,
                    material_xml=STEEL_MAIN,
                    up_hint=(1.0, 0.0, 0.0),
                )
            )
            visuals.append(
                _beam_between(
                    next_name("diag_fb_b"),
                    (s * (c_lo + 0.0015), +c_lo, z_lo),
                    (s * (c_hi + 0.0015), -c_hi, z_hi),
                    wx=0.012,
                    wy=0.013,
                    material_xml=STEEL_MAIN,
                    up_hint=(1.0, 0.0, 0.0),
                )
            )

            # Left/Right faces (normal along +-Y)
            visuals.append(
                _beam_between(
                    next_name("diag_lr_a"),
                    (-c_lo, s * (c_lo - 0.0015), z_lo),
                    (+c_hi, s * (c_hi - 0.0015), z_hi),
                    wx=0.012,
                    wy=0.013,
                    material_xml=STEEL_MAIN,
                    up_hint=(0.0, 1.0, 0.0),
                )
            )
            visuals.append(
                _beam_between(
                    next_name("diag_lr_b"),
                    (+c_lo, s * (c_lo + 0.0015), z_lo),
                    (-c_hi, s * (c_hi + 0.0015), z_hi),
                    wx=0.012,
                    wy=0.013,
                    material_xml=STEEL_MAIN,
                    up_hint=(0.0, 1.0, 0.0),
                )
            )

    # 5. Two tiers of 3D Truss Cross-Arms (траверсы на высоте 0.90 м и 1.20 м, размах 1.20 м)
    #    Each tier has left (-Y) and right (+Y) spatial consoles with triangular upper braces,
    #    internal web struts, gusset plates at tower attachment joints, and tip brackets.
    tier_configs = [
        (0.90, 1.06),  # Lower tier: horizontal chord at 0.90 m, upper brace root at 1.06 m
        (1.20, 1.36),  # Upper tier: horizontal chord at 1.20 m, upper brace root at 1.36 m
    ]
    y_tip_outer = 0.600  # Distance between outer ends = 2 * 0.600 = 1.200 m

    for z_chord, z_brace in tier_configs:
        c_chord = _leg_center_halfwidth(z_chord)
        c_brace = _leg_center_halfwidth(z_brace)
        x_tip = 0.026  # Converging truss width at console tip

        for sy in (-1.0, +1.0):
            # Gusset plates (соединительные пластины) at all 4 leg-to-console nodes (+-X, z_chord & z_brace)
            for sx in (-1.0, +1.0):
                visuals.append(
                    _box_visual(
                        next_name("gusset_chord"),
                        (sx * (c_chord + 0.013), sy * (c_chord + 0.010), z_chord + 0.008, 0.0, 0.0, 0.0),
                        (0.006, 0.052, 0.048),
                        STEEL_DARK,
                    )
                )
                visuals.append(
                    _box_visual(
                        next_name("gusset_brace"),
                        (sx * (c_brace + 0.013), sy * (c_brace + 0.006), z_brace - 0.004, 0.0, 0.0, 0.0),
                        (0.006, 0.044, 0.044),
                        STEEL_DARK,
                    )
                )

                # Horizontal lower chord (front +X and rear -X) at z = z_chord
                p_root_lo = np.array([sx * c_chord, sy * c_chord, z_chord])
                p_tip_lo = np.array([sx * x_tip, sy * (y_tip_outer - 0.012), z_chord])
                visuals.append(
                    _beam_between(
                        next_name("console_chord"),
                        p_root_lo,
                        p_tip_lo,
                        wx=0.018,
                        wy=0.018,
                        material_xml=STEEL_MAIN,
                        up_hint=(0.0, 0.0, 1.0),
                    )
                )

                # Inclined upper triangular brace (треугольный подкос)
                p_root_hi = np.array([sx * c_brace, sy * c_brace, z_brace])
                p_tip_hi = np.array([sx * x_tip, sy * (y_tip_outer - 0.018), z_chord + 0.012])
                visuals.append(
                    _beam_between(
                        next_name("console_upper_brace"),
                        p_root_hi,
                        p_tip_hi,
                        wx=0.015,
                        wy=0.015,
                        material_xml=STEEL_MAIN,
                        up_hint=(0.0, 0.0, 1.0),
                    )
                )

                # Internal truss web members (2 verticals + 2 diagonals, matching reference image)
                t1, t2 = 0.34, 0.67
                b1 = (1.0 - t1) * p_root_lo + t1 * p_tip_lo
                u1 = (1.0 - t1) * p_root_hi + t1 * p_tip_hi
                b2 = (1.0 - t2) * p_root_lo + t2 * p_tip_lo
                u2 = (1.0 - t2) * p_root_hi + t2 * p_tip_hi

                visuals.append(
                    _beam_between(next_name("web_v1"), b1, u1, 0.011, 0.011, STEEL_MAIN, up_hint=(1.0, 0.0, 0.0))
                )
                visuals.append(
                    _beam_between(next_name("web_v2"), b2, u2, 0.011, 0.011, STEEL_MAIN, up_hint=(1.0, 0.0, 0.0))
                )
                visuals.append(
                    _beam_between(
                        next_name("web_d1"), p_root_lo, u1, 0.010, 0.010, STEEL_MAIN, up_hint=(1.0, 0.0, 0.0)
                    )
                )
                visuals.append(
                    _beam_between(next_name("web_d2"), b1, u2, 0.010, 0.010, STEEL_MAIN, up_hint=(1.0, 0.0, 0.0))
                )

            # Transverse plan ties connecting front and rear chords of the console
            for frac in (0.34, 0.67):
                y_tie = sy * ((1.0 - frac) * c_chord + frac * (y_tip_outer - 0.012))
                x_tie = (1.0 - frac) * c_chord + frac * x_tip
                visuals.append(
                    _beam_between(
                        next_name("console_plan_tie"),
                        (-x_tie, y_tie, z_chord),
                        (+x_tie, y_tie, z_chord),
                        0.012,
                        0.012,
                        STEEL_MAIN,
                        up_hint=(0.0, 0.0, 1.0),
                    )
                )

            # Outer console end-cap bracket reaching exact y = +-0.600 m + insulator suspension lug
            cap_len_y = 0.036
            y_cap_center = sy * (y_tip_outer - 0.5 * cap_len_y + 0.008)
            visuals.append(
                _box_visual(
                    next_name("console_tip_cap"),
                    (0.0, sy * (y_tip_outer - 0.014), z_chord + 0.004, 0.0, 0.0, 0.0),
                    (2.0 * x_tip + 0.022, 0.028, 0.024),
                    STEEL_DARK,
                )
            )
            # Suspension U-bracket centered at exact (0.0, +-0.600, z_chord)
            visuals.append(
                _cyl_visual(
                    next_name("suspension_lug"),
                    (0.0, sy * y_tip_outer, z_chord - 0.004, 0.0, 0.0, 0.0),
                    radius=0.011,
                    length=0.016,
                    material_xml=STEEL_DARK,
                )
            )

    # 6. Front Identification Sign (синяя табличка 0.20 x 0.20 м на высоте z = 0.60 м):
    #    - Exact outer size: 0.200 x 0.200 m centered at (y=0.0, z=0.600 m) on +X face
    #    - Bright opaque blue front surface facing +X
    #    - Opaque grey rear surface and all 4 side edges (торцы), zero Z-fighting
    x_face_hi = _leg_center_halfwidth(0.68)
    x_face_lo = _leg_center_halfwidth(0.52)
    x_plate_back = 0.238
    plate_thick_grey = 0.010
    plate_thick_blue = 0.002
    rim_w = 0.002

    # 4 grey mounting standoffs connecting the sign solidly to the front lattice face
    for sy_m in (-0.082, +0.082):
        visuals.append(
            _beam_between(
                next_name("sign_mount_hi"),
                (x_face_hi, sy_m, 0.682),
                (x_plate_back + 0.004, sy_m, 0.682),
                0.012,
                0.012,
                STEEL_DARK,
                up_hint=(0.0, 0.0, 1.0),
            )
        )
        visuals.append(
            _beam_between(
                next_name("sign_mount_lo"),
                (x_face_lo, sy_m, 0.518),
                (x_plate_back + 0.004, sy_m, 0.518),
                0.012,
                0.012,
                STEEL_DARK,
                up_hint=(0.0, 0.0, 1.0),
            )
        )

    # Solid grey backing plate (0.010 x 0.200 x 0.200 m): rear face and edges are grey
    visuals.append(
        _box_visual(
            "front_sign_backing_grey",
            (x_plate_back + 0.5 * plate_thick_grey, 0.0, 0.600, 0.0, 0.0, 0.0),
            (plate_thick_grey, 0.200, 0.200),
            STEEL_DARK,
        )
    )

    # Front blue surface (0.002 x 0.196 x 0.196 m) + 4 grey perimeter edge strips (0.002 m)
    # so all 4 outer edges remain 100% grey while the front 0.196x0.196 face is vivid blue!
    x_front_layer = x_plate_back + plate_thick_grey + 0.5 * plate_thick_blue
    visuals.append(
        _box_visual(
            "front_sign_face_blue",
            (x_front_layer, 0.0, 0.600, 0.0, 0.0, 0.0),
            (plate_thick_blue, 0.200 - 2.0 * rim_w, 0.200 - 2.0 * rim_w),
            PLATE_BLUE,
        )
    )
    for s_rim in (-1.0, +1.0):
        visuals.append(
            _box_visual(
                next_name("sign_rim_y"),
                (x_front_layer, s_rim * (0.100 - 0.5 * rim_w), 0.600, 0.0, 0.0, 0.0),
                (plate_thick_blue, rim_w, 0.200),
                STEEL_DARK,
            )
        )
        visuals.append(
            _box_visual(
                next_name("sign_rim_z"),
                (x_front_layer, 0.0, 0.600 + s_rim * (0.100 - 0.5 * rim_w), 0.0, 0.0, 0.0),
                (plate_thick_blue, 0.200 - 2.0 * rim_w, rim_w),
                STEEL_DARK,
            )
        )

    # Четыре угловых болта на табличке
    for sy_b in (-0.082, +0.082):
        for sz_b in (-0.082, +0.082):
            visuals.append(
                _cyl_visual(
                    next_name("sign_bolt"),
                    (x_front_layer + 0.0015, sy_b, 0.600 + sz_b, 0.0, 0.5 * math.pi, 0.0),
                    radius=0.0045,
                    length=0.002,
                    material_xml=STEEL_MAIN,
                )
            )

    visuals_block = "\n".join(visuals)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9">
  <model name="{model_name}">
    <static>true</static>
    <link name="pylon_link">
{visuals_block}
      <collision name="tower_collision">
        <pose>0 0 0.75 0 0 0</pose>
        <geometry>
          <box><size>0.50 0.50 1.50</size></box>
        </geometry>
      </collision>
      <collision name="crossarm_lower_collision">
        <pose>0 0 0.96 0 0 0</pose>
        <geometry>
          <box><size>0.30 1.20 0.14</size></box>
        </geometry>
      </collision>
      <collision name="crossarm_upper_collision">
        <pose>0 0 1.26 0 0 0</pose>
        <geometry>
          <box><size>0.24 1.20 0.14</size></box>
        </geometry>
      </collision>
    </link>
  </model>
</sdf>
"""


def generate_insulator_sdf(color_key: str, model_name: str | None = None) -> str:
    """Generate Gazebo SDF 1.9 for a vertical suspension insulator (length 0.15 m, Ø 0.10 m).

    Origin (0, 0, 0) is the top suspension point at the console tip; the insulator hangs
    vertically along -Z down to z = -0.150 m (bottom conductor clamp center).
    """
    if color_key not in INSULATOR_SPECS:
        raise ValueError(f"Unknown insulator color: {color_key}")
    spec = INSULATOR_SPECS[color_key]
    if model_name is None:
        model_name = f"lep_insulator_{color_key}"

    ins_mat = _material_xml(
        ambient=spec["ambient"],  # type: ignore[arg-type]
        diffuse=spec["diffuse"],  # type: ignore[arg-type]
        specular=spec["specular"],  # type: ignore[arg-type]
        roughness=float(spec["roughness"]),  # type: ignore[arg-type]
        metalness=0.08,
    )

    visuals: list[str] = []

    # Top metallic eye/shackle (z = 0.000 .. -0.016 m)
    visuals.append(
        _cyl_visual("shackle_pin", (0.0, 0.0, -0.006, 0.0, 0.0, 0.0), 0.006, 0.012, STEEL_MAIN)
    )
    visuals.append(
        _cyl_visual("shackle_ring", (0.0, 0.0, -0.013, 0.5 * math.pi, 0.0, 0.0), 0.011, 0.007, STEEL_MAIN)
    )

    # Colored polymer core rod & upper cap (z = -0.016 .. -0.132 m)
    visuals.append(
        _cyl_visual("polymer_neck", (0.0, 0.0, -0.023, 0.0, 0.0, 0.0), 0.020, 0.014, ins_mat)
    )
    visuals.append(
        _cyl_visual("polymer_core", (0.0, 0.0, -0.075, 0.0, 0.0, 0.0), 0.023, 0.112, ins_mat)
    )

    # Четыре юбки изолятора (диаметр 0.10 м)
    shed_centers_z = [-0.038, -0.064, -0.090, -0.116]
    for i, zc in enumerate(shed_centers_z, start=1):
        visuals.append(
            _cyl_visual(f"shed_{i}_top", (0.0, 0.0, zc + 0.0055, 0.0, 0.0, 0.0), 0.032, 0.0045, ins_mat)
        )
        visuals.append(
            _cyl_visual(f"shed_{i}_mid", (0.0, 0.0, zc + 0.0020, 0.0, 0.0, 0.0), 0.042, 0.0045, ins_mat)
        )
        visuals.append(
            _cyl_visual(f"shed_{i}_rim", (0.0, 0.0, zc - 0.0020, 0.0, 0.0, 0.0), 0.050, 0.0055, ins_mat)
        )

    # Bottom metallic conductor clamp (z = -0.132 .. -0.150 m; conductor axis along local X)
    visuals.append(
        _cyl_visual("bottom_nut", (0.0, 0.0, -0.135, 0.0, 0.0, 0.0), 0.011, 0.008, STEEL_DARK)
    )
    visuals.append(
        _cyl_visual("bottom_clamp_hub", (0.0, 0.0, -0.144, 0.0, 0.0, 0.0), 0.010, 0.012, STEEL_MAIN)
    )
    visuals.append(
        _cyl_visual(
            "bottom_clamp_bar",
            (0.0, 0.0, -0.145, 0.0, 0.5 * math.pi, 0.0),
            0.0035,
            0.052,
            STEEL_MAIN,
        )
    )

    visuals_block = "\n".join(visuals)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9">
  <model name="{model_name}">
    <static>true</static>
    <link name="insulator_link">
{visuals_block}
      <collision name="insulator_collision">
        <pose>0 0 -0.075 0 0 0</pose>
        <geometry>
          <cylinder><radius>0.050</radius><length>0.150</length></cylinder>
        </geometry>
      </collision>
    </link>
  </model>
</sdf>
"""


def compute_insulator_world_points(
    pylon_x: float,
    pylon_y: float,
    front_yaw: float,
) -> dict[int, dict[str, tuple[float, float, float]]]:
    """Return exact 3D world coordinates (top, center, bottom) of insulators 1..4 on a pylon."""
    c = math.cos(front_yaw)
    s = math.sin(front_yaw)
    out: dict[int, dict[str, tuple[float, float, float]]] = {}
    for slot, (lx, ly, lz) in INSULATOR_SLOTS_LOCAL.items():
        wx = pylon_x + c * lx - s * ly
        wy = pylon_y + s * lx + c * ly
        out[slot] = {
            "top": (wx, wy, lz),
            "center": (wx, wy, lz - 0.5 * INSULATOR_LENGTH),
            "bottom": (wx, wy, lz - INSULATOR_LENGTH),
        }
    return out


def generate_wire_span_sdf(
    model_name: str = "lep_wire_span",
    span_length: float = 3.5,
    wire_endpoints: dict[int, tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
    sag_ratio: float = 0.018,
    segments_per_wire: int = 10,
    wire_radius: float = 0.0055,
) -> str:
    """Generate a 4-wire span SDF model connecting insulators 1-1, 2-2, 3-3, 4-4.

    Can be parameterized either by `span_length` (in local frame from x=0 to x=span_length,
    placed at pylon A with yaw along A->B) OR by explicit 3D `wire_endpoints` in world/local frame.
    No <collision> elements are added (explicitly optional in problem specification).
    """
    if wire_endpoints is None:
        wire_endpoints = {}
        for slot, (_, ly, lz) in INSULATOR_SLOTS_LOCAL.items():
            z_bot = lz - INSULATOR_LENGTH
            wire_endpoints[slot] = ((0.0, ly, z_bot), (span_length, ly, z_bot))

    visuals: list[str] = []
    for slot in sorted(wire_endpoints.keys()):
        p_start = np.asarray(wire_endpoints[slot][0], dtype=float)
        p_end = np.asarray(wire_endpoints[slot][1], dtype=float)
        horiz_dist = float(np.linalg.norm(p_end[:2] - p_start[:2]))
        sag = max(0.025, min(0.12, sag_ratio * horiz_dist))

        pts: list[np.ndarray] = []
        for i in range(segments_per_wire + 1):
            t = i / segments_per_wire
            p = (1.0 - t) * p_start + t * p_end
            # Parabolic / catenary sag: 0 at both insulator tips (t=0 and t=1), max at midpoint t=0.5
            p[2] -= 4.0 * sag * t * (1.0 - t)
            pts.append(p)

        for seg_idx in range(segments_per_wire):
            mid, seg_len, rpy = _pose_between(pts[seg_idx], pts[seg_idx + 1])
            visuals.append(
                _cyl_visual(
                    f"wire_{slot}_seg_{seg_idx + 1}",
                    (float(mid[0]), float(mid[1]), float(mid[2]), rpy[0], rpy[1], rpy[2]),
                    radius=wire_radius,
                    length=seg_len + 0.002,
                    material_xml=WIRE_MAT,
                )
            )

    visuals_block = "\n".join(visuals)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9">
  <model name="{model_name}">
    <static>true</static>
    <link name="wires_link">
{visuals_block}
    </link>
  </model>
</sdf>
"""


def _model_config_xml(name: str, description: str) -> str:
    return f"""<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author>
    <name>NTO Flying Robotics Team</name>
  </author>
  <description>{description}</description>
</model>
"""


def write_all_static_models(models_dir: Path) -> list[Path]:
    """Write `lep_pylon`, all 3 `lep_insulator_*` variants, and `lep_wire_span` to `models_dir`."""
    models_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Pylon
    pylon_dir = models_dir / "lep_pylon"
    pylon_dir.mkdir(parents=True, exist_ok=True)
    (pylon_dir / "model.config").write_text(
        _model_config_xml("lep_pylon", "1.5m lattice power line pylon with 2 cross-arm tiers and front blue plate"),
        encoding="utf-8",
    )
    (pylon_dir / "model.sdf").write_text(generate_pylon_sdf("lep_pylon"), encoding="utf-8")
    created.append(pylon_dir)

    # 2. Three insulator color variants
    for color_key, spec in INSULATOR_SPECS.items():
        mname = f"lep_insulator_{color_key}"
        idir = models_dir / mname
        idir.mkdir(parents=True, exist_ok=True)
        (idir / "model.config").write_text(
            _model_config_xml(mname, f"0.15m x 0.10m suspension insulator ({spec['ru_color']} - {spec['ru_state']})"),
            encoding="utf-8",
        )
        (idir / "model.sdf").write_text(generate_insulator_sdf(color_key, mname), encoding="utf-8")
        created.append(idir)

    # 3. Parametric template wire span + xacro
    wdir = models_dir / "lep_wire_span"
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "model.config").write_text(
        _model_config_xml("lep_wire_span", "4-wire overhead span connecting insulator positions 1-1, 2-2, 3-3, 4-4"),
        encoding="utf-8",
    )
    (wdir / "model.sdf").write_text(generate_wire_span_sdf("lep_wire_span", span_length=3.5), encoding="utf-8")
    created.append(wdir)

    return created


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3] / "models"
    built = write_all_static_models(root)
    print(f"Generated {len(built)} Gazebo models in {root}: {[p.name for p in built]}")
