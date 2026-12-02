#!/usr/bin/env python3
"""Веб-сервер управления миссией и отображения 2D-карты ЛЭП."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from .aruco_map_builder import build_marker_entries

try:
    import rclpy
    from clover2_nav_msgs.srv import ArmDisarm, Land
    from lep_interfaces.msg import InsulatorReport
    from mavros_msgs.srv import CommandLong
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener

    HAS_ROS2 = True
except ImportError:
    HAS_ROS2 = False


def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "world_ground_truth.json").is_file() or (parent / "scripts" / "generate_world.py").is_file():
            return parent
    return here.parents[3] if len(here.parents) > 3 else here.parent


def _resolve_web_dir() -> Path:
    pkg_dir = Path(__file__).resolve().parent.parent / "web"
    if pkg_dir.is_dir():
        return pkg_dir
    try:
        from ament_index_python.packages import get_package_share_directory

        share_web = Path(get_package_share_directory("lep_inspection")) / "web"
        if share_web.is_dir():
            return share_web
    except Exception:
        pass
    return pkg_dir


def _load_wire_schematic(repo_root: Path) -> list[dict[str, Any]]:
    gt_path = repo_root / "config" / "world_ground_truth.json"
    if not gt_path.is_file():
        return []
    try:
        data = json.loads(gt_path.read_text(encoding="utf-8"))
        spans = []
        for span in data.get("wire_spans", []):
            wires_2d = []
            for w in span.get("wires", []):
                wires_2d.append(
                    {
                        "start": [w["start"][0], w["start"][1]],
                        "end": [w["end"][0], w["end"][1]],
                    }
                )
            spans.append({"wires": wires_2d})
        return spans
    except Exception:
        return []


class MissionBackend:
    """Thread-safe ROS 2 bridge + mission process manager for the web server."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.lock = threading.Lock()
        self.insulators: list[dict[str, Any]] = []
        self.last_insulators_stamp: float = 0.0
        self.mission_status: dict[str, Any] = {
            "state": "idle",
            "phase": "idle",
            "detail": "Готов к запуску обследования ЛЭП",
        }
        self.drone_pose: Optional[dict[str, float]] = None
        self.mission_proc: Optional[subprocess.Popen[bytes]] = None
        self.aruco_markers = [
            {"id": int(m["id"]), "x": float(m["x"]), "y": float(m["y"]), "size": float(m["size"])}
            for m in build_marker_entries()
        ]

        self._node: Any = None
        self._tf_buffer: Any = None
        self._tf_listener: Any = None
        self._ctrl_pub: Any = None
        self._land_client: Any = None
        self._arm_client: Any = None
        self._cmd_long_client: Any = None

        if HAS_ROS2:
            self._init_ros2()

    def _init_ros2(self) -> None:
        if not rclpy.ok():
            rclpy.init()
        self._node = Node("lep_web_app")

        ins_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._node.create_subscription(InsulatorReport, "/insulators", self._on_insulators, ins_qos)
        self._node.create_subscription(String, "/lep_mission/status", self._on_status, ins_qos)
        self._ctrl_pub = self._node.create_publisher(String, "/lep_mission/control", 10)

        self._land_client = self._node.create_client(Land, "/fcu_bridge/land")
        self._arm_client = self._node.create_client(ArmDisarm, "/fcu_bridge/arm_disarm")
        self._cmd_long_client = self._node.create_client(CommandLong, "/mavros/cmd/command")

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self._node)
        self._node.create_timer(0.15, self._poll_tf)

        spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        spin_thread.start()

    def _spin_loop(self) -> None:
        while rclpy.ok():
            try:
                rclpy.spin_once(self._node, timeout_sec=0.1)
            except Exception:
                time.sleep(0.1)

    def _poll_tf(self) -> None:
        if self._tf_buffer is None:
            return
        for frame in ("aruco_map", "map"):
            try:
                tf = self._tf_buffer.lookup_transform(frame, "base_link", Time())
                t = tf.transform.translation
                q = tf.transform.rotation
                siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
                cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
                yaw = math.atan2(siny_cosp, cosy_cosp)
                with self.lock:
                    self.drone_pose = {
                        "x": round(float(t.x), 3),
                        "y": round(float(t.y), 3),
                        "z": round(float(t.z), 3),
                        "yaw": round(float(yaw), 3),
                    }
                return
            except Exception:
                continue

    def _on_insulators(self, msg: Any) -> None:
        items = [
            {
                "pylon_id": str(rec.pylon_id),
                "pylon_x": round(float(rec.pylon_x), 4),
                "pylon_y": round(float(rec.pylon_y), 4),
                "insulator_number": int(rec.insulator_number),
                "color": str(rec.color),
                "state": str(rec.state),
            }
            for rec in msg.insulators
        ]
        with self.lock:
            self.insulators = items
            self.last_insulators_stamp = time.time()

    def _on_status(self, msg: Any) -> None:
        try:
            data = json.loads(msg.data)
            with self.lock:
                self.mission_status = data
        except Exception:
            pass

    def is_mission_running(self) -> bool:
        with self.lock:
            if self.mission_proc is None:
                return False
            if self.mission_proc.poll() is not None:
                self.mission_proc = None
                return False
            return True

    def start_mission(self) -> tuple[bool, str]:
        if self.is_mission_running():
            return False, "Миссия уже выполняется"
        with self.lock:
            self.insulators = []
            self.mission_status = {
                "state": "running",
                "phase": "starting",
                "detail": "Запуск ROS-ноды обследования ЛЭП...",
            }
            cmd = ["ros2", "run", "lep_inspection", "inspect_lep"] if HAS_ROS2 else [
                sys.executable,
                "-c",
                "import time; time.sleep(2)",
            ]
            self.mission_proc = subprocess.Popen(cmd, env=os.environ.copy())
        return True, "Миссия запущена"

    def stop_mission(self) -> tuple[bool, str]:
        if HAS_ROS2 and self._ctrl_pub is not None:
            m = String()
            m.data = "stop"
            self._ctrl_pub.publish(m)
            if self._land_client is not None and self._land_client.service_is_ready():
                self._land_client.call_async(Land.Request())
        with self.lock:
            self.mission_status = {
                "state": "stopped",
                "phase": "landing",
                "detail": "Команда СТОП: прерывание обследования и посадка",
            }
        return True, "Команда остановки и посадки отправлена"

    def kill_switch(self) -> tuple[bool, str]:
        if HAS_ROS2 and self._ctrl_pub is not None:
            m = String()
            m.data = "kill"
            self._ctrl_pub.publish(m)
            if self._cmd_long_client is not None and self._cmd_long_client.service_is_ready():
                req = CommandLong.Request()
                req.broadcast = False
                req.command = 400
                req.confirmation = 0
                req.param1 = 0.0
                req.param2 = 21196.0
                self._cmd_long_client.call_async(req)
            if self._arm_client is not None and self._arm_client.service_is_ready():
                req_a = ArmDisarm.Request()
                req_a.arm = False
                self._arm_client.call_async(req_a)

        with self.lock:
            proc = self.mission_proc
            self.mission_proc = None
            self.mission_status = {
                "state": "killed",
                "phase": "kill_switch",
                "detail": "KILL SWITCH: миссия прервана, дрон дизармлен",
            }
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        return True, "Kill switch активирован: дрон дизармлен"

    def get_state_snapshot(self) -> dict[str, Any]:
        running = self.is_mission_running()
        with self.lock:
            return {
                "ros2_connected": HAS_ROS2,
                "mission_running": running,
                "mission_status": dict(self.mission_status),
                "drone_pose": dict(self.drone_pose) if self.drone_pose else None,
                "insulators": list(self.insulators),
                "last_insulators_stamp": self.last_insulators_stamp,
                "aruco_map": self.aruco_markers,
                "wire_spans": _load_wire_schematic(self.repo_root),
            }


def make_handler(backend: MissionBackend, web_dir: Path):
    mime_types = {
        ".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/state":
                self._send_json(backend.get_state_snapshot())
                return

            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            file_path = (web_dir / rel).resolve()
            if not str(file_path).startswith(str(web_dir.resolve())) or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return

            content = file_path.read_bytes()
            ctype = mime_types.get(file_path.suffix.lower(), "application/octet-stream")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/start":
                ok, msg = backend.start_mission()
                self._send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)
            elif path == "/api/stop":
                ok, msg = backend.stop_mission()
                self._send_json({"ok": ok, "message": msg})
            elif path == "/api/kill":
                ok, msg = backend.kill_switch()
                self._send_json({"ok": ok, "message": msg})
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "Unknown API endpoint")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="LEP Inspection Web Application")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    args, _ = parser.parse_known_args()

    repo_root = _resolve_repo_root()
    web_dir = _resolve_web_dir()
    backend = MissionBackend(repo_root)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend, web_dir))
    print(f"LEP Inspection Web GUI running at http://localhost:{args.port} (web_dir={web_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
