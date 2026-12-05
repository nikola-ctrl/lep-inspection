#!/usr/bin/env python3
"""ROS 2 нода автономного полёта и обследования ЛЭП."""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Optional

import numpy as np
import rclpy
from clover2 import Clover2
from clover2.clients import (
    NavigationAbortedError,
    NavigationCanceledError,
    NavigationTimeoutError,
)
from mavros_msgs.srv import CommandLong
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from lep_interfaces.msg import InsulatorRecord, InsulatorReport

from .vision_geometry import (
    CameraIntrinsics,
    PylonEstimate,
    classify_insulator_in_roi,
    color_key_to_ru,
    compute_line_frame,
    detect_sky_pylon_rays,
    insulator_3d_center,
    measure_blue_sign_pixels,
    quat_to_rot_matrix,
    ray_point_distance,
    solve_least_squares_point,
    triangulate_pylons_from_rays,
)

NAN = float("nan")
SAFE_TRANSIT_Z = 2.08  # Strictly above 1.50 m pylon height -> zero collision risk
SCAN_Z = 1.26          # Below pylon tops (1.50 m) and above wires (1.05 m) & insulators (1.20 m)
INSPECT_Z = 0.94       # Clear oblique view of blue sign (0.60 m) and both insulator tiers against sky/horizon
MAP_SAFE_BOUND = 7.4   # Stay strictly within [-8, +8] ArUco map coverage


class LepInspector:
    """Autonomous mission controller built on Klever 5 `Clover2` ROS 2 node."""

    def __init__(self) -> None:
        self.drone = Clover2("lep_inspector")
        self.logger = self.drone.get_logger()

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self.drone)

        ins_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._insulators_pub = self.drone.create_publisher(InsulatorReport, "/insulators", ins_qos)
        self._status_pub = self.drone.create_publisher(String, "/lep_mission/status", ins_qos)

        self._cmd_lock = threading.Lock()
        self._abort_mode: Optional[str] = None  # None | "stop" | "kill"
        self._active_nav_task = None
        self._drone.create_subscription(String, "/lep_mission/control", self._on_control_msg, 10)

        self._cmd_long_client = self.drone.create_client(CommandLong, "/mavros/cmd/command")

        self._front_cam = self.drone.camera("front_camera")
        self._intrinsics: Optional[CameraIntrinsics] = None
        self._pylons: list[PylonEstimate] = []
        self._records: dict[tuple[str, int], InsulatorRecord] = {}
        self._frame_id = "aruco_map"

    @property
    def _drone(self) -> Clover2:
        return self.drone

    def _on_control_msg(self, msg: String) -> None:
        cmd = msg.data.strip().lower()
        if cmd in ("stop", "kill"):
            with self._cmd_lock:
                self._abort_mode = cmd
                task = self._active_nav_task
            self.logger.warn(f"Received mission control command: {cmd.upper()}")
            if task is not None:
                try:
                    task.cancel()
                except Exception:
                    pass
            if cmd == "kill":
                self._force_disarm()

    def _check_abort(self) -> Optional[str]:
        with self._cmd_lock:
            return self._abort_mode

    def _force_disarm(self) -> None:
        """Immediate emergency motor cutoff in mid-air via MAVLink force-disarm (param2=21196)."""
        try:
            if self._cmd_long_client.wait_for_service(timeout_sec=1.0):
                req = CommandLong.Request()
                req.broadcast = False
                req.command = 400  # MAV_CMD_COMPONENT_ARM_DISARM
                req.confirmation = 0
                req.param1 = 0.0       # disarm
                req.param2 = 21196.0   # PX4 force-disarm magic number
                self._cmd_long_client.call_async(req)
        except Exception as exc:
            self.logger.error(f"Force-disarm MAVLink call failed: {exc}")
        try:
            self.drone.disarm()
        except Exception:
            pass

    def _publish_status(self, state: str, phase: str, detail: str = "") -> None:
        pos = self._get_drone_xy_z()
        payload = {
            "state": state,
            "phase": phase,
            "detail": detail,
            "drone": {"x": round(pos[0], 3), "y": round(pos[1], 3), "z": round(pos[2], 3)}
            if pos is not None
            else None,
            "pylons_found": len(self._pylons),
            "insulators_found": len(self._records),
        }
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self._status_pub.publish(msg)

    def _publish_insulators(self) -> None:
        """Publish deduplicated, coordinate-consistent InsulatorReport to /insulators."""
        # Synchronize every record's pylon_x / pylon_y with the latest refined pylon center
        pylon_xy_map = {p.pylon_id: p.xy for p in self._pylons}
        for (pid, _slot), rec in self._records.items():
            if pid in pylon_xy_map:
                rec.pylon_x = round(float(pylon_xy_map[pid][0]), 4)
                rec.pylon_y = round(float(pylon_xy_map[pid][1]), 4)

        report = InsulatorReport()
        report.header.stamp = self.drone.get_clock().now().to_msg()
        report.header.frame_id = self._frame_id
        report.insulators = [
            self._records[k] for k in sorted(self._records.keys(), key=lambda x: (x[0], x[1]))
        ]
        self._insulators_pub.publish(report)

    def _get_drone_xy_z(self) -> Optional[tuple[float, float, float]]:
        for frame in ("aruco_map", "map"):
            try:
                p = self.drone.get_position(frame)
                if math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z):
                    return float(p.x), float(p.y), float(p.z)
            except Exception:
                continue
        return None

    def _resolve_nav_frame(self) -> str:
        for frame in ("aruco_map", "map"):
            try:
                self._tf_buffer.lookup_transform(frame, "base_link", Time())
                return frame
            except Exception:
                continue
        return "map"

    def _get_front_camera_pose(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Lookup (cam_pos, R_world_cam) for `front_camera_link` in `aruco_map`."""
        for target_frame in ("aruco_map", "map"):
            try:
                tf = self._tf_buffer.lookup_transform(target_frame, "front_camera_link", Time())
                t = tf.transform.translation
                q = tf.transform.rotation
                pos = np.array([t.x, t.y, t.z], dtype=float)
                R = quat_to_rot_matrix(q.x, q.y, q.z, q.w)
                return pos, R
            except Exception:
                continue
        return None

    def _ensure_intrinsics(self) -> CameraIntrinsics:
        if self._intrinsics is not None:
            return self._intrinsics
        assert self._front_cam is not None, "front_camera client is unavailable"
        info = self._front_cam.get_camera_info(timeout=10.0)
        self._intrinsics = CameraIntrinsics(
            fx=float(info.k[0]),
            fy=float(info.k[4]),
            cx=float(info.k[2]),
            cy=float(info.k[5]),
            width=int(info.width),
            height=int(info.height),
        )
        self.logger.info(
            f"Front camera intrinsics: {self._intrinsics.width}x{self._intrinsics.height}, "
            f"fx={self._intrinsics.fx:.1f}, fy={self._intrinsics.fy:.1f}"
        )
        return self._intrinsics

    def _capture_front_frame(self) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self._front_cam is None:
            return None
        try:
            bgr = self._front_cam.get_image("bgr8", timeout=2.0)
            pose = self._get_front_camera_pose()
            if pose is None:
                return None
            return bgr, pose[0], pose[1]
        except Exception as exc:
            self.logger.warn(f"Front camera capture warning: {exc}")
            return None

    def _fly_to(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float = NAN,
        speed: float = 0.9,
        frame_id: Optional[str] = None,
        settle_sec: float = 0.35,
    ) -> bool:
        """Navigate cleanly with abort support and boundary clamping."""
        if self._check_abort() is not None:
            return False

        frame = frame_id or self._resolve_nav_frame()
        if frame in ("aruco_map", "map"):
            x = float(np.clip(x, -MAP_SAFE_BOUND, MAP_SAFE_BOUND))
            y = float(np.clip(y, -MAP_SAFE_BOUND, MAP_SAFE_BOUND))

        try:
            task = self.drone.navigate(frame_id=frame, x=x, y=y, z=z, yaw=yaw, speed=speed)
            with self._cmd_lock:
                self._active_nav_task = task
            task.wait(timeout=45.0)
        except (NavigationCanceledError, NavigationAbortedError, NavigationTimeoutError) as exc:
            self.logger.warn(f"Navigation interrupted: {exc}")
            return False
        finally:
            with self._cmd_lock:
                self._active_nav_task = None

        if self._check_abort() is not None:
            return False
        if settle_sec > 0.0:
            time.sleep(settle_sec)
        return self._check_abort() is None

    def _panoramic_sky_scan(self, x: float, y: float, z: float, n_headings: int = 8) -> list:
        """Rotate 360 deg at (x, y, z) and collect sky-silhouette bearing rays to pylon tops."""
        intr = self._ensure_intrinsics()
        rays = []
        for i in range(n_headings):
            if self._check_abort() is not None:
                break
            yaw = -math.pi + (2.0 * math.pi * i) / n_headings
            if not self._fly_to(x, y, z, yaw=yaw, speed=0.8, settle_sec=0.45):
                break
            for _ in range(2):
                cap = self._capture_front_frame()
                if cap is None:
                    continue
                bgr, cam_pos, R_wc = cap
                detected = detect_sky_pylon_rays(bgr, intr, cam_pos, R_wc, weight=1.0)
                rays.extend(detected)
                time.sleep(0.12)
        return rays

    def _choose_next_baseline_point(
        self,
        origin_xy: np.ndarray,
        existing_rays: list,
        step_dist: float = 3.8,
        side: float = 1.0,
    ) -> tuple[float, float]:
        """Pick a safe secondary vantage point orthogonal to dominant detected ray direction."""
        if existing_rays:
            mean_dir = np.mean([r.direction for r in existing_rays], axis=0)
            norm = float(np.linalg.norm(mean_dir))
            if norm > 1e-4:
                mean_dir /= norm
            else:
                mean_dir = np.array([1.0, 0.0])
        else:
            mean_dir = np.array([1.0, 0.0])

        perp = np.array([-mean_dir[1], mean_dir[0]]) * side
        cand = origin_xy + step_dist * perp
        # Keep strictly inside safe ArUco map bounds
        cand[0] = float(np.clip(cand[0], -5.8, 5.8))
        cand[1] = float(np.clip(cand[1], -5.8, 5.8))
        return float(cand[0]), float(cand[1])

    def _discover_pylons(self, start_xy: np.ndarray) -> list[PylonEstimate]:
        """Autonomously locate all 3 pylons via multi-view sky-silhouette triangulation."""
        self._publish_status("running", "discovery", "Сканирование пространства с точки взлёта")
        all_rays = self._panoramic_sky_scan(float(start_xy[0]), float(start_xy[1]), SCAN_Z, n_headings=8)
        if self._check_abort() is not None:
            return []

        # Visit baseline viewpoint #2 and #3 (at safe obstacle-free transit altitude z=2.08 m)
        for side_idx, side in enumerate((+1.0, -1.0), start=2):
            bx, by = self._choose_next_baseline_point(start_xy, all_rays, step_dist=3.8, side=side)
            self._publish_status(
                "running",
                "discovery",
                f"Перелёт к обзорной точке #{side_idx} ({bx:+.1f}, {by:+.1f}) на безопасной высоте",
            )
            if not self._fly_to(float(start_xy[0]), float(start_xy[1]), SAFE_TRANSIT_Z, speed=1.0, settle_sec=0.2):
                return []
            if not self._fly_to(bx, by, SAFE_TRANSIT_Z, speed=1.1, settle_sec=0.25):
                return []

            # Verify no detected ray passes directly beneath (bx, by) before descending
            if any(ray_point_distance(r, np.array([bx, by]))[0] < 0.75 for r in all_rays):
                bx = float(np.clip(bx + 1.2 * side, -6.2, 6.2))
                if not self._fly_to(bx, by, SAFE_TRANSIT_Z, speed=0.9, settle_sec=0.2):
                    return []

            if not self._fly_to(bx, by, SCAN_Z, speed=0.8, settle_sec=0.35):
                return []

            rays_v = self._panoramic_sky_scan(bx, by, SCAN_Z, n_headings=8)
            all_rays.extend(rays_v)
            pylons = triangulate_pylons_from_rays(all_rays, expected_count=3)
            self.logger.info(
                f"After scan #{side_idx}: collected {len(all_rays)} rays -> triangulated {len(pylons)} pylons"
            )
            if len(pylons) >= 3 and all(len(p.rays) >= 3 for p in pylons):
                # Verify the 3 triangulated pylons are collinear (distance of P2 to line P1-P3 < 0.25 m)
                v13 = pylons[2].xy - pylons[0].xy
                l13 = float(np.linalg.norm(v13))
                if l13 >= 4.5:
                    u13 = v13 / l13
                    v12 = pylons[1].xy - pylons[0].xy
                    collin_err = abs(float(v12[0] * (-u13[1]) + v12[1] * u13[0]))
                    if collin_err < 0.25:
                        return pylons

            # Climb back to safe altitude before moving again
            if not self._fly_to(bx, by, SAFE_TRANSIT_Z, speed=0.9, settle_sec=0.2):
                return []

        pylons = triangulate_pylons_from_rays(all_rays, expected_count=3)
        if len(pylons) < 3 and self._check_abort() is None:
            if all_rays:
                mean_dir = np.mean([r.direction for r in all_rays], axis=0)
                nrm = float(np.linalg.norm(mean_dir))
                mean_dir = mean_dir / nrm if nrm > 1e-4 else np.array([1.0, 0.0])
            else:
                mean_dir = np.array([1.0, 0.0])
            cand = np.clip(start_xy - 3.2 * mean_dir, -5.8, 5.8)
            bx, by = float(cand[0]), float(cand[1])
            self._publish_status("running", "discovery", f"Доп. обзорная точка ({bx:+.1f}, {by:+.1f})")
            if self._fly_to(bx, by, SAFE_TRANSIT_Z, speed=1.0, settle_sec=0.2):
                if self._fly_to(bx, by, SCAN_Z, speed=0.8, settle_sec=0.35):
                    all_rays.extend(self._panoramic_sky_scan(bx, by, SCAN_Z, n_headings=8))
                    self._fly_to(bx, by, SAFE_TRANSIT_Z, speed=0.9, settle_sec=0.2)
            pylons = triangulate_pylons_from_rays(all_rays, expected_count=3)
        return pylons

    def _observe_pylon_at_viewpoint(
        self,
        pylon: PylonEstimate,
        line_u: np.ndarray,
        line_n: np.ndarray,
        vp_xy: np.ndarray,
        side_n: int,
    ) -> None:
        """Hover facing `pylon` from `vp_xy`, detect blue sign, and classify near-side insulators."""
        intr = self._ensure_intrinsics()
        vp_clipped = np.array(
            [
                float(np.clip(vp_xy[0], -MAP_SAFE_BOUND, MAP_SAFE_BOUND)),
                float(np.clip(vp_xy[1], -MAP_SAFE_BOUND, MAP_SAFE_BOUND)),
            ],
            dtype=float,
        )
        yaw_to_pylon = math.atan2(
            float(pylon.xy[1] - vp_clipped[1]),
            float(pylon.xy[0] - vp_clipped[0]),
        )
        if not self._fly_to(
            float(vp_clipped[0]),
            float(vp_clipped[1]),
            INSPECT_Z,
            yaw=yaw_to_pylon,
            speed=0.95,
            settle_sec=0.55,
        ):
            return

        if not hasattr(pylon, "_phys_votes"):
            pylon._phys_votes = {  # type: ignore[attr-defined]
                (+1, "upper"): {"black": 0.0, "brown": 0.0, "red": 0.0},
                (+1, "lower"): {"black": 0.0, "brown": 0.0, "red": 0.0},
                (-1, "upper"): {"black": 0.0, "brown": 0.0, "red": 0.0},
                (-1, "lower"): {"black": 0.0, "brown": 0.0, "red": 0.0},
            }

        for _ in range(4):
            if self._check_abort() is not None:
                return
            cap = self._capture_front_frame()
            if cap is None:
                time.sleep(0.10)
                continue
            bgr, cam_pos, R_wc = cap

            # Accumulate blue sign evidence for both candidate front orientations (+line_u and -line_u)
            for sign in (+1, -1):
                score = measure_blue_sign_pixels(bgr, intr, cam_pos, R_wc, pylon.xy, sign * line_u)
                pylon.blue_votes[sign] += score

            if pylon.blue_votes[+1] > pylon.blue_votes[-1] + 25.0:
                pylon.front_sign = +1
            elif pylon.blue_votes[-1] > pylon.blue_votes[+1] + 25.0:
                pylon.front_sign = -1

            # Classify the two unobstructed near-side insulators regardless of whether front_sign is known yet
            for tier, z_mid in (("upper", 1.125), ("lower", 0.825)):
                ins_xy = pylon.xy + (0.60 * side_n) * line_n
                ins_3d = np.array([ins_xy[0], ins_xy[1], z_mid], dtype=float)
                ckey, conf = classify_insulator_in_roi(bgr, intr, cam_pos, R_wc, ins_3d)
                if ckey is not None:
                    pylon._phys_votes[(side_n, tier)][ckey] += conf  # type: ignore[attr-defined]

            time.sleep(0.10)

        self._sync_phys_votes_to_slots(pylon)
        self._update_pylon_records(pylon)

    def _side_has_missing_insulator(self, pylon: PylonEstimate, side_n: int) -> bool:
        if not hasattr(pylon, "_phys_votes"):
            return True
        pv = pylon._phys_votes  # type: ignore[attr-defined]
        return any(max(pv[(side_n, tier)].values()) <= 0.0 for tier in ("upper", "lower"))

    def _sync_phys_votes_to_slots(self, pylon: PylonEstimate) -> None:
        if pylon.front_sign is None or not hasattr(pylon, "_phys_votes"):
            return
        pv = pylon._phys_votes  # type: ignore[attr-defined]
        # When front_sign == +1: front is +line_u, viewer's right is +line_n (slots 1 & 4)
        # When front_sign == -1: front is -line_u, viewer's right is -line_n (slots 1 & 4)
        r_side = pylon.front_sign
        l_side = -pylon.front_sign
        mapping = {
            1: (r_side, "upper"),
            2: (l_side, "upper"),
            3: (l_side, "lower"),
            4: (r_side, "lower"),
        }
        for slot, key in mapping.items():
            pylon.insulator_votes[slot] = dict(pv[key])

    def _update_pylon_records(self, pylon: PylonEstimate) -> None:
        if pylon.front_sign is None:
            return
        updated = False
        for slot in (1, 2, 3, 4):
            best_ckey = pylon.best_insulator_color(slot)
            if best_ckey is None:
                continue
            ru_color, ru_state = color_key_to_ru(best_ckey)
            rec = InsulatorRecord()
            rec.pylon_id = pylon.pylon_id
            rec.pylon_x = round(float(pylon.xy[0]), 4)
            rec.pylon_y = round(float(pylon.xy[1]), 4)
            rec.insulator_number = int(slot)
            rec.color = ru_color
            rec.state = ru_state
            self._records[(pylon.pylon_id, slot)] = rec
            updated = True
        if updated:
            self._publish_insulators()

    def _inspect_power_line(self) -> None:
        """Fly along both safe lateral corridors of the entire power line P1 -> P2 -> P3 -> P2 -> P1."""
        line_u, line_n = compute_line_frame(self._pylons)
        corridor_lat = 1.35   # 0.75 m clear of 0.60 m cross-arms and wires
        oblique_along = 1.05  # ~52 deg viewing angle onto +-u front/back faces

        # Climb to safe transit altitude and move to entry of Right Corridor (+line_n)
        entry_xy = self._pylons[0].xy - oblique_along * line_u + corridor_lat * line_n
        self._publish_status("running", "corridor_entry", "Выход на трассу вдоль ЛЭП (правая сторона)")
        pos = self._get_drone_xy_z()
        if pos is not None and pos[2] < SAFE_TRANSIT_Z - 0.2:
            if not self._fly_to(pos[0], pos[1], SAFE_TRANSIT_Z, speed=0.9, settle_sec=0.15):
                return
        if not self._fly_to(float(entry_xy[0]), float(entry_xy[1]), SAFE_TRANSIT_Z, speed=1.1, settle_sec=0.2):
            return
        if not self._fly_to(float(entry_xy[0]), float(entry_xy[1]), INSPECT_Z, speed=0.8, settle_sec=0.25):
            return

        # Pass 1: Fly from pylon_1 to pylon_3 along +line_n corridor
        for pylon in self._pylons:
            if self._check_abort() is not None:
                return
            self._publish_status("running", "inspect_pass_1", f"Осмотр {pylon.pylon_id} (проход 1: P1 -> P3)")
            vp_before = pylon.xy - oblique_along * line_u + corridor_lat * line_n
            vp_after = pylon.xy + oblique_along * line_u + corridor_lat * line_n
            self._observe_pylon_at_viewpoint(pylon, line_u, line_n, vp_before, side_n=+1)
            self._observe_pylon_at_viewpoint(pylon, line_u, line_n, vp_after, side_n=+1)
            if self._side_has_missing_insulator(pylon, +1) and self._check_abort() is None:
                vp_mid = pylon.xy + 1.25 * line_n
                self._observe_pylon_at_viewpoint(pylon, line_u, line_n, vp_mid, side_n=+1)

        # Safe turnaround over pylon_3 at SAFE_TRANSIT_Z (strictly above 1.50 m pylons & inside map!)
        if self._check_abort() is not None:
            return
        self._publish_status("running", "turnaround", "Переход на обратную сторону ЛЭП на безопасной высоте")
        p_last_right = self._pylons[-1].xy + oblique_along * line_u + corridor_lat * line_n
        p_last_left = self._pylons[-1].xy + oblique_along * line_u - corridor_lat * line_n
        if not self._fly_to(float(p_last_right[0]), float(p_last_right[1]), SAFE_TRANSIT_Z, speed=0.95, settle_sec=0.2):
            return
        if not self._fly_to(float(p_last_left[0]), float(p_last_left[1]), SAFE_TRANSIT_Z, speed=1.0, settle_sec=0.2):
            return
        if not self._fly_to(float(p_last_left[0]), float(p_last_left[1]), INSPECT_Z, speed=0.8, settle_sec=0.25):
            return

        # Pass 2: Fly from pylon_3 back to pylon_1 along -line_n corridor
        for pylon in reversed(self._pylons):
            if self._check_abort() is not None:
                return
            self._publish_status("running", "inspect_pass_2", f"Осмотр {pylon.pylon_id} (проход 2: P3 -> P1)")
            vp_after = pylon.xy + oblique_along * line_u - corridor_lat * line_n
            vp_before = pylon.xy - oblique_along * line_u - corridor_lat * line_n
            self._observe_pylon_at_viewpoint(pylon, line_u, line_n, vp_after, side_n=-1)
            self._observe_pylon_at_viewpoint(pylon, line_u, line_n, vp_before, side_n=-1)
            if self._side_has_missing_insulator(pylon, -1) and self._check_abort() is None:
                vp_mid = pylon.xy - 1.25 * line_n
                self._observe_pylon_at_viewpoint(pylon, line_u, line_n, vp_mid, side_n=-1)

        # Propagate consensus front_sign if any pylon had ambiguous blue score, then publish all 12 records
        known_signs = [p.front_sign for p in self._pylons if p.front_sign is not None]
        consensus = (+1 if sum(known_signs) >= 0 else -1) if known_signs else +1
        for pylon in self._pylons:
            if pylon.front_sign is None:
                pylon.front_sign = consensus
            self._sync_phys_votes_to_slots(pylon)
            self._update_pylon_records(pylon)

        self._publish_insulators()

    def run(self) -> int:
        """Execute full mission: 1 takeoff -> discover -> inspect -> return -> 1 landing."""
        self.logger.info("LEP Inspector starting...")
        self._publish_status("running", "init", "Проверка фронтальной камеры перед взлётом")

        try:
            self._ensure_intrinsics()
        except Exception as exc:
            self.logger.error(f"Front camera unavailable: {exc}")
            self._publish_status("error", "init", f"Нет фронтальной камеры: {exc}")
            return 1

        # 1. Single Takeoff first in base_link: on the ground (z~0.08m) the 0.36m ArUco marker
        #    is larger than the downward camera FOV, so aruco_map TF initializes once airborne!
        self._publish_status("running", "takeoff", "Взлёт на высоту обзора (1.26 м)")
        if not self._fly_to(0.0, 0.0, SCAN_Z, frame_id="base_link", speed=0.65, settle_sec=1.2):
            return self._handle_abort()

        # Now airborne at z~1.26 m -> wait for aruco_map -> base_link TF from downward ArUco markers
        self._publish_status("running", "localize", "Ожидание локализации по ArUco-карте")
        start_pos = None
        t0 = time.time()
        while time.time() - t0 < 20.0:
            if self._check_abort() is not None:
                return self._handle_abort()
            start_pos = self._get_drone_xy_z()
            if start_pos is not None:
                break
            time.sleep(0.2)

        if start_pos is None:
            self.logger.error("Could not get drone pose in aruco_map/map frame after takeoff!")
            self._publish_status("error", "localize", "Нет локализации по ArUco-карте — посадка")
            self.drone.land()
            time.sleep(3.0)
            return 1

        start_xy = np.array([start_pos[0], start_pos[1]], dtype=float)
        self.logger.info(f"Start point recorded in aruco_map: ({start_xy[0]:+.2f}, {start_xy[1]:+.2f})")

        # Stabilize in aruco_map above start point
        if not self._fly_to(float(start_xy[0]), float(start_xy[1]), SCAN_Z, speed=0.6, settle_sec=0.4):
            return self._handle_abort()

        # 2. Autonomous Pylon Discovery
        self._pylons = self._discover_pylons(start_xy)
        if self._check_abort() is not None:
            return self._handle_abort()

        if not self._pylons:
            self.logger.error("No pylons detected during scan!")
            self._publish_status("error", "discovery", "Опоры ЛЭП не обнаружены")
        else:
            for p in self._pylons:
                self.logger.info(f"Discovered {p.pylon_id} at ({p.xy[0]:+.2f}, {p.xy[1]:+.2f})")
            # 3. Close-up Inspection along the entire power line
            self._inspect_power_line()

        if self._check_abort() is not None:
            return self._handle_abort()

        # 4. Safe Return to Start & Single Landing
        self._publish_status("running", "return_home", "Возврат в точку старта")
        cur = self._get_drone_xy_z()
        if cur is not None:
            self._fly_to(cur[0], cur[1], SAFE_TRANSIT_Z, speed=0.95, settle_sec=0.2)
        if self._check_abort() is not None:
            return self._handle_abort()

        self._fly_to(float(start_xy[0]), float(start_xy[1]), SAFE_TRANSIT_Z, speed=1.1, settle_sec=0.3)
        if self._check_abort() is not None:
            return self._handle_abort()

        self._fly_to(float(start_xy[0]), float(start_xy[1]), 0.65, speed=0.6, settle_sec=0.4)
        if self._check_abort() is not None:
            return self._handle_abort()

        self._publish_status("running", "landing", "Выполнение посадки в точке старта")
        self.logger.info("Landing at start point...")
        self.drone.land()
        time.sleep(3.5)

        self._publish_insulators()
        self._publish_status("finished", "done", f"Миссия завершена: {len(self._records)}/12 изоляторов")
        self.logger.info(f"Mission completed successfully! Published {len(self._records)} insulators.")
        return 0

    def _handle_abort(self) -> int:
        mode = self._check_abort()
        if mode == "kill":
            self.logger.warn("Mission aborted by KILL SWITCH — motors disarmed!")
            self._force_disarm()
            self._publish_status("killed", "kill_switch", "Аварийный дизарм (Kill switch)")
            return 2
        self.logger.warn("Mission aborted by STOP — landing immediately!")
        self._publish_status("stopped", "stopping", "Остановка миссии и посадка")
        self.drone.land()
        time.sleep(3.0)
        self._publish_status("stopped", "landed", "Миссия прервана, дрон посажен")
        return 1


def main() -> None:
    inspector = LepInspector()
    rc = inspector.run()
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
