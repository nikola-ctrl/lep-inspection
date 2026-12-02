#!/usr/bin/env python3
"""Скрипт настройки симулятора Клевер 5: карта ArUco, модели ЛЭП, фронтальная камера."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "lep_inspection"))

from lep_inspection.aruco_map_builder import write_aruco_plane_model  # noqa: E402
from lep_inspection.model_builder import write_all_static_models  # noqa: E402
from generate_world import generate_random_world  # noqa: E402


def _detect_clover2_ws(explicit: Path | None) -> Path | None:
    if explicit and explicit.is_dir():
        return explicit
    env_ws = os.environ.get("CLOVER2_WS")
    candidates = [
        Path(env_ws) if env_ws else Path("/nonexistent"),
        Path.home() / "clover2-dev",
        Path("/workspaces/clover2-dev"),
        REPO_ROOT.parent.parent,
    ]
    for c in candidates:
        if (c / "src" / "clover2-sim").is_dir() or (c / "src" / "clover2").is_dir():
            return c
    return None


def _copy_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _enable_front_camera_in_launch(launch_path: Path) -> bool:
    """Patch default `enable_front_camera` to `true` in clover2_sim launch file if needed."""
    if not launch_path.is_file():
        return False
    text = launch_path.read_text(encoding="utf-8")
    target = '"enable_front_camera",\n            default_value="false",'
    replacement = '"enable_front_camera",\n            default_value="true",'
    if target in text:
        backup = launch_path.with_suffix(launch_path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(launch_path, backup)
        launch_path.write_text(text.replace(target, replacement), encoding="utf-8")
        return True
    return False


def _align_drone_spawn_yaw(spawn_launch_path: Path) -> bool:
    """Set initial drone spawn yaw to 0.0 so drone nose points along +X of aruco_map at takeoff."""
    if not spawn_launch_path.is_file():
        return False
    text = spawn_launch_path.read_text(encoding="utf-8")
    target = '"Y": 3.141592653589793,'
    replacement = '"Y": 0.0,'
    if target in text:
        backup = spawn_launch_path.with_suffix(spawn_launch_path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(spawn_launch_path, backup)
        spawn_launch_path.write_text(text.replace(target, replacement), encoding="utf-8")
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Configure Klever 5 simulator for LEP inspection.")
    parser.add_argument("--clover2-ws", type=Path, default=None, help="Path to clover2-dev workspace")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for initial world")
    args = parser.parse_args()

    models_dir = REPO_ROOT / "models"
    config_dir = REPO_ROOT / "config"
    config_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Building 3D Gazebo models (pylon, 3 insulators, wire span)...")
    write_all_static_models(models_dir)

    print("[2/4] Building extended 17x17 m ArUco map (289 markers, DICT_4X4_1000)...")
    aruco_yaml = config_dir / "lep_aruco_map.yaml"
    write_aruco_plane_model(models_dir / "lep_aruco_plane", aruco_yaml)

    ws = _detect_clover2_ws(args.clover2_ws)
    gz_sim_dir: Path | None = None

    if ws is not None:
        print(f"[3/4] Detected Klever 5 workspace at: {ws}")
        gz_sim_dir = ws / "src" / "clover2-sim" / "clover2_gz_sim"
        clover2_sim_dir = ws / "src" / "clover2-sim" / "clover2_sim"
        clover2_map_dir = ws / "src" / "clover2" / "clover2_loc" / "clover2_map" / "map"

        # Install all Gazebo models into clover2_gz_sim/models
        if gz_sim_dir.is_dir():
            dst_models = gz_sim_dir / "models"
            dst_models.mkdir(parents=True, exist_ok=True)
            for mdir in models_dir.iterdir():
                if mdir.is_dir():
                    _copy_dir(mdir, dst_models / mdir.name)
            print(f"      Installed models into {dst_models}")

            if _align_drone_spawn_yaw(gz_sim_dir / "launch" / "spawn.launch.py"):
                print("      Aligned drone initial spawn yaw with aruco_map (+X)")

        # Enable second (front) camera in clover2_sim launch defaults
        if clover2_sim_dir.is_dir():
            for lf in ("gz_simple.launch.py", "spawn.launch.py"):
                if _enable_front_camera_in_launch(clover2_sim_dir / "launch" / lf):
                    print(f"      Enabled front_camera by default in clover2_sim/launch/{lf}")

        # Install extended ArUco map YAML into clover2_map and /opt/clover2/map
        if clover2_map_dir.is_dir():
            shutil.copy2(aruco_yaml, clover2_map_dir / "lep_aruco_map.yaml")
            sim_yaml = clover2_map_dir / "simulation.yaml"
            bak_yaml = clover2_map_dir / "simulation.yaml.bak"
            if sim_yaml.exists() and not bak_yaml.exists():
                shutil.copy2(sim_yaml, bak_yaml)
            shutil.copy2(aruco_yaml, sim_yaml)
            print(f"      Updated ArUco map in {clover2_map_dir}")

        opt_map_dir = Path("/opt/clover2/map")
        if opt_map_dir.is_dir() and os.access(opt_map_dir, os.W_OK):
            shutil.copy2(aruco_yaml, opt_map_dir / "lep_aruco_map.yaml")
            shutil.copy2(aruco_yaml, opt_map_dir / "simulation.yaml")
            print(f"      Updated ArUco map in {opt_map_dir}")

        # Symlink ROS 2 packages into clover2-dev/src if repo was cloned outside clover2-dev/src
        for pkg in ("lep_interfaces", "lep_inspection"):
            src_pkg = REPO_ROOT / "src" / pkg
            dst_pkg = ws / "src" / pkg
            if src_pkg.resolve() != dst_pkg.resolve() and not dst_pkg.exists():
                dst_pkg.symlink_to(src_pkg.resolve())
                print(f"      Symlinked {dst_pkg} -> {src_pkg.resolve()}")
    else:
        print("[3/4] Klever 5 workspace (~/clover2-dev) not found locally; generated local artifacts only.")

    print("[4/4] Generating initial random power line world...")
    gt = generate_random_world(seed=args.seed, clover2_gz_sim_dir=gz_sim_dir)
    print(f"Setup complete! Initial world seed={gt['seed']}, span={gt['total_length_m']} m.")


if __name__ == "__main__":
    main()
