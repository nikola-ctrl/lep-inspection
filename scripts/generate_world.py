#!/usr/bin/env python3
"""Генератор случайного мира Gazebo с макетом ЛЭП и эталонного описания."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "lep_inspection"))

from lep_inspection.model_builder import (  # noqa: E402
    INSULATOR_SPECS,
    compute_insulator_world_points,
    generate_wire_span_sdf,
    write_all_static_models,
)

SAFE_MAP_LIMIT = 6.2  # Pylon centers stay within [-6.2, +6.2] so cross-arms (+0.6m) & corridor (+1.4m) stay inside [-8, +8]
MIN_START_CLEARANCE = 1.6  # Minimum distance from drone spawn (0, 0) to any point on the power line segment


def _point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy)


def _sample_pylon_layout(rng: random.Random) -> tuple[list[tuple[float, float]], float, float]:
    """Sample valid (P1, P2, P3), line_yaw, front_yaw satisfying all task constraints."""
    for _ in range(5000):
        line_yaw = rng.uniform(0.0, 2.0 * math.pi)
        ux, uy = math.cos(line_yaw), math.sin(line_yaw)
        nx, ny = -uy, ux

        total_len = rng.uniform(5.2, 9.8)
        d12 = rng.uniform(1.3, total_len - 1.3)
        d23 = total_len - d12

        # Random center of line shifted away from (0, 0)
        mid_x = rng.uniform(-3.0, 3.0)
        mid_y = rng.uniform(-3.0, 3.0)

        p1 = (mid_x - 0.5 * total_len * ux, mid_y - 0.5 * total_len * uy)
        p2 = (p1[0] + d12 * ux, p1[1] + d12 * uy)
        p3 = (p1[0] + (d12 + d23) * ux, p1[1] + (d12 + d23) * uy)

        # Check all pylons and their +-0.6m crossarm tips stay comfortably inside aruco_map
        ok = True
        for px, py in (p1, p2, p3):
            if abs(px) > SAFE_MAP_LIMIT or abs(py) > SAFE_MAP_LIMIT:
                ok = False
                break
            for sy in (-0.65, 0.65):
                tx = px + sy * nx
                ty = py + sy * ny
                if abs(tx) > SAFE_MAP_LIMIT + 0.5 or abs(ty) > SAFE_MAP_LIMIT + 0.5:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue

        # Ensure drone takeoff/landing point (0, 0) has safe clearance from pylons and wires
        if _point_to_segment_distance(0.0, 0.0, p1[0], p1[1], p3[0], p3[1]) < MIN_START_CLEARANCE:
            continue

        # Randomly orient front face (with blue sign) either along +line or -line
        front_yaw = line_yaw if rng.choice([True, False]) else (line_yaw + math.pi)
        front_yaw = math.atan2(math.sin(front_yaw), math.cos(front_yaw))
        return [p1, p2, p3], line_yaw, front_yaw

    raise RuntimeError("Failed to sample valid power line layout within map bounds")


def _sample_12_colors(rng: random.Random) -> list[str]:
    """Sample 12 insulator colors randomly while guaranteeing all 3 colors are present."""
    palette = ["black", "brown", "red"]
    while True:
        colors = [rng.choice(palette) for _ in range(12)]
        if len(set(colors)) == 3:
            return colors


def _render_world_sdf(
    pylons_data: list[dict[str, object]],
    span_models: list[str],
    world_name: str = "clover2_aruco",
) -> str:
    includes: list[str] = []

    # Extended 17x17 m ArUco map plane with yaw=pi so Gazebo (X, Y) == aruco_map (x, y) identically!
    includes.append(
        """    <include>
      <uri>model://lep_aruco_plane</uri>
      <name>lep_aruco_plane</name>
      <pose>0.0 0.0 -0.0245 0 0 3.141592653589793</pose>
    </include>"""
    )

    for p in pylons_data:
        pid = p["id"]
        cx = float(p["base_center"]["x"])  # type: ignore[index]
        cy = float(p["base_center"]["y"])  # type: ignore[index]
        fyaw = float(p["front_yaw_rad"])  # type: ignore[arg-type]
        includes.append(
            f"""    <include>
      <uri>model://lep_pylon</uri>
      <name>{pid}</name>
      <pose>{cx:.6f} {cy:.6f} 0.0005 0 0 {fyaw:.6f}</pose>
    </include>"""
        )

        pts = compute_insulator_world_points(cx, cy, fyaw)
        for ins in p["insulators"]:  # type: ignore[union-attr]
            num = int(ins["number"])
            ckey = str(ins["color_key"])
            tx, ty, tz = pts[num]["top"]
            includes.append(
                f"""    <include>
      <uri>model://lep_insulator_{ckey}</uri>
      <name>{pid}_insulator_{num}</name>
      <pose>{tx:.6f} {ty:.6f} {tz:.6f} 0 0 {fyaw:.6f}</pose>
    </include>"""
            )

    for span_name in span_models:
        includes.append(
            f"""    <include>
      <uri>model://{span_name}</uri>
      <name>{span_name}</name>
      <pose>0 0 0 0 0 0</pose>
    </include>"""
        )

    includes_block = "\n".join(includes)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9">
  <world name="{world_name}">

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics" />
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands" />
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster" />
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact" />
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu" />
    <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure" />
    <plugin filename="gz-sim-air-speed-system" name="gz::sim::systems::AirSpeed" />
    <plugin filename="gz-sim-apply-link-wrench-system" name="gz::sim::systems::ApplyLinkWrench" />
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat" />
    <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer" />
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <physics type="ignored">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
      <dart>
        <collision_detector>bullet</collision_detector>
      </dart>
    </physics>

    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic" />

    <scene>
      <grid>false</grid>
      <ambient>0.45 0.45 0.45 1</ambient>
      <background>0.72 0.72 0.74 1</background>
      <shadows>true</shadows>
    </scene>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <pose>0 0 -0.05 0 0 0</pose>
          <geometry>
            <box><size>100 100 0.1</size></box>
          </geometry>
          <surface><friction /><bounce /><contact /></surface>
        </collision>
      </link>
      <pose>0 0 0 0 0 0</pose>
      <self_collide>false</self_collide>
    </model>

    <light name="sunUTC" type="directional">
      <pose>0 0 500 0 0 0</pose>
      <cast_shadows>true</cast_shadows>
      <intensity>1.0</intensity>
      <direction>0.001 0.625 -0.78</direction>
      <diffuse>0.904 0.904 0.904 1</diffuse>
      <specular>0.271 0.271 0.271 1</specular>
      <attenuation>
        <range>2000</range>
        <linear>0</linear>
        <constant>1</constant>
        <quadratic>0</quadratic>
      </attenuation>
    </light>

    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg>
      <longitude_deg>8.546163739800146</longitude_deg>
      <elevation>0</elevation>
    </spherical_coordinates>

{includes_block}
  </world>
</sdf>
"""


def _write_ground_truth_yaml(path: Path, gt: dict[str, object]) -> None:
    """Write human-readable YAML ground truth without requiring PyYAML."""
    lines = [
        f"frame_id: {gt['frame_id']}",
        f"seed: {gt['seed']}",
        f"line_yaw_rad: {gt['line_yaw_rad']:.6f}",
        f"total_length_m: {gt['total_length_m']:.4f}",
        "pylons:",
    ]
    for p in gt["pylons"]:  # type: ignore[union-attr]
        bc = p["base_center"]
        fd = p["front_direction"]
        lines.extend(
            [
                f"  - id: {p['id']}",
                "    base_center:",
                f"      x: {bc['x']:.4f}",
                f"      y: {bc['y']:.4f}",
                f"      z: {bc['z']:.4f}",
                f"    front_yaw_rad: {p['front_yaw_rad']:.6f}",
                "    front_direction:",
                f"      dx: {fd['dx']:.6f}",
                f"      dy: {fd['dy']:.6f}",
                "    insulators:",
            ]
        )
        for ins in p["insulators"]:
            lines.extend(
                [
                    f"      - number: {ins['number']}",
                    f"        color: {ins['color']}",
                    f"        state: {ins['state']}",
                ]
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_random_world(
    seed: int | None = None,
    models_dir: Path | None = None,
    world_out: Path | None = None,
    gt_dir: Path | None = None,
    clover2_gz_sim_dir: Path | None = None,
) -> dict[str, object]:
    if seed is None:
        seed = random.SystemRandom().randint(1, 2_147_483_647)
    rng = random.Random(seed)

    models_dir = models_dir or (REPO_ROOT / "models")
    world_out = world_out or (REPO_ROOT / "worlds" / "lep_world.sdf")
    gt_dir = gt_dir or (REPO_ROOT / "config")
    world_out.parent.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Ensure base static models exist
    if not (models_dir / "lep_pylon" / "model.sdf").exists():
        write_all_static_models(models_dir)

    positions, line_yaw, front_yaw = _sample_pylon_layout(rng)
    colors_12 = _sample_12_colors(rng)

    pylons_data: list[dict[str, object]] = []
    for idx, (px, py) in enumerate(positions):
        pid = f"pylon_{idx + 1}"
        ins_list = []
        for slot in range(1, 5):
            ckey = colors_12[idx * 4 + (slot - 1)]
            spec = INSULATOR_SPECS[ckey]
            ins_list.append(
                {
                    "number": slot,
                    "color_key": ckey,
                    "color": spec["ru_color"],
                    "state": spec["ru_state"],
                }
            )
        pylons_data.append(
            {
                "id": pid,
                "base_center": {"x": round(px, 4), "y": round(py, 4), "z": 0.0},
                "front_yaw_rad": round(front_yaw, 6),
                "front_direction": {
                    "dx": round(math.cos(front_yaw), 6),
                    "dy": round(math.sin(front_yaw), 6),
                },
                "insulators": ins_list,
            }
        )

    # Generate 2 exact 4-wire span models connecting insulator bottom tips (1-1, 2-2, 3-3, 4-4)
    span_models: list[str] = []
    wire_spans_gt: list[dict[str, object]] = []
    for s_idx in range(2):
        pa = pylons_data[s_idx]
        pb = pylons_data[s_idx + 1]
        pts_a = compute_insulator_world_points(
            float(pa["base_center"]["x"]),  # type: ignore[index]
            float(pa["base_center"]["y"]),  # type: ignore[index]
            float(pa["front_yaw_rad"]),  # type: ignore[arg-type]
        )
        pts_b = compute_insulator_world_points(
            float(pb["base_center"]["x"]),  # type: ignore[index]
            float(pb["base_center"]["y"]),  # type: ignore[index]
            float(pb["front_yaw_rad"]),  # type: ignore[arg-type]
        )
        endpoints = {slot: (pts_a[slot]["bottom"], pts_b[slot]["bottom"]) for slot in range(1, 5)}
        span_name = f"lep_wire_span_{s_idx + 1}"
        span_dir = models_dir / span_name
        span_dir.mkdir(parents=True, exist_ok=True)
        (span_dir / "model.config").write_text(
            f"""<?xml version="1.0"?>
<model>
  <name>{span_name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Generated 4-wire span from {pa['id']} to {pb['id']}</description>
</model>
""",
            encoding="utf-8",
        )
        (span_dir / "model.sdf").write_text(
            generate_wire_span_sdf(model_name=span_name, wire_endpoints=endpoints),
            encoding="utf-8",
        )
        span_models.append(span_name)
        wire_spans_gt.append(
            {
                "from_pylon": pa["id"],
                "to_pylon": pb["id"],
                "wires": [
                    {
                        "insulator_number": slot,
                        "start": [round(v, 4) for v in pts_a[slot]["bottom"]],
                        "end": [round(v, 4) for v in pts_b[slot]["bottom"]],
                    }
                    for slot in range(1, 5)
                ],
            }
        )

    total_len = math.hypot(positions[2][0] - positions[0][0], positions[2][1] - positions[0][1])
    gt = {
        "frame_id": "aruco_map",
        "seed": seed,
        "line_yaw_rad": round(line_yaw, 6),
        "total_length_m": round(total_len, 4),
        "pylons": pylons_data,
        "wire_spans": wire_spans_gt,
    }

    sdf_text = _render_world_sdf(pylons_data, span_models)
    world_out.write_text(sdf_text, encoding="utf-8")

    gt_json = gt_dir / "world_ground_truth.json"
    gt_yaml = gt_dir / "world_ground_truth.yaml"
    gt_json.write_text(json.dumps(gt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_ground_truth_yaml(gt_yaml, gt)

    # Sync world & generated span models into clover2_gz_sim if found on the system
    if clover2_gz_sim_dir and clover2_gz_sim_dir.is_dir():
        dst_worlds = clover2_gz_sim_dir / "worlds"
        dst_worlds.mkdir(parents=True, exist_ok=True)
        shutil.copy2(world_out, dst_worlds / "lep_world.sdf")
        # Also update clover2_aruco.sdf (with one-time backup) so world name matches gz_common_bridge & camera.launch.xml
        aruco_world = dst_worlds / "clover2_aruco.sdf"
        aruco_bak = dst_worlds / "clover2_aruco.sdf.bak"
        if aruco_world.exists() and not aruco_bak.exists():
            shutil.copy2(aruco_world, aruco_bak)
        shutil.copy2(world_out, aruco_world)
        dst_models = clover2_gz_sim_dir / "models"
        dst_models.mkdir(parents=True, exist_ok=True)
        for span_name in span_models:
            dst = dst_models / span_name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(models_dir / span_name, dst)

    return gt


def _find_clover2_gz_sim() -> Path | None:
    candidates = [
        Path.home() / "clover2-dev" / "src" / "clover2-sim" / "clover2_gz_sim",
        Path("/workspaces/clover2-dev/src/clover2-sim/clover2_gz_sim"),
        REPO_ROOT.parent / "clover2-sim" / "clover2_gz_sim",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate random Gazebo LEP world and ground truth.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducibility")
    parser.add_argument("--world-out", type=Path, default=REPO_ROOT / "worlds" / "lep_world.sdf")
    args = parser.parse_args()

    gz_sim_dir = _find_clover2_gz_sim()
    gt = generate_random_world(seed=args.seed, world_out=args.world_out, clover2_gz_sim_dir=gz_sim_dir)
    print(f"Generated random world (seed={gt['seed']}, L={gt['total_length_m']} m) -> {args.world_out}")
    for p in gt["pylons"]:  # type: ignore[union-attr]
        bc = p["base_center"]
        ins_str = ", ".join(f"#{i['number']}:{i['color']}({i['state']})" for i in p["insulators"])
        print(f"  {p['id']}: ({bc['x']:+.2f}, {bc['y']:+.2f}), front_yaw={p['front_yaw_rad']:+.2f} rad | {ins_str}")


if __name__ == "__main__":
    main()
