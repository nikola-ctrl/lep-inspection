"""Launch Klever 5 simulator with LEP world, extended ArUco map, and dual cameras."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    EnvironmentVariable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node


def generate_launch_description():
    pkg_clover2_sim = get_package_share_directory("clover2_sim")
    pkg_lep = get_package_share_directory("lep_inspection")

    # Resolve models directory (either installed in share/lep_inspection/models or repo root)
    models_share = os.path.join(pkg_lep, "models")
    repo_models = str(Path(__file__).resolve().parents[4] / "models")
    extra_models = os.pathsep.join(p for p in (models_share, repo_models) if os.path.isdir(p))

    world = LaunchConfiguration("world")
    use_sim_time = LaunchConfiguration("use_sim_time")
    log_level = LaunchConfiguration("log_level")

    gz_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=[
            extra_models,
            os.pathsep,
            EnvironmentVariable("GZ_SIM_RESOURCE_PATH", default_value=""),
        ],
    )

    # Identity static TF: aruco_map -> map so both frame names resolve identically in TF2
    aruco_map_alias_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="aruco_map_frame_alias",
        arguments=[
            "--x", "0", "--y", "0", "--z", "0",
            "--roll", "0", "--pitch", "0", "--yaw", "0",
            "--frame-id", "aruco_map",
            "--child-frame-id", "map",
        ],
        parameters=[{"use_sim_time": use_sim_time}],
    )

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([pkg_clover2_sim, "launch", "gz_simple.launch.py"])
        ),
        launch_arguments={
            "use_sim_time": use_sim_time,
            "log_level": log_level,
            "world": world,
            "enable_main_camera": "true",
            "enable_front_camera": "true",
            "enable_led_strip": "false",
        }.items(),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("world", default_value="clover2_aruco"),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("log_level", default_value="info"),
            gz_resource_path,
            aruco_map_alias_tf,
            sim_launch,
        ]
    )
