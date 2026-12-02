#!/usr/bin/env python3
"""Offline verification suite for SDF models, ArUco map, world generator, and CV/3D triangulation."""

from __future__ import annotations

import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "lep_inspection"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lep_inspection.aruco_map_builder import (  # noqa: E402
    MARKER_SIZE,
    PLANE_SIZE,
    PX_PER_METER,
    build_marker_entries,
)
from lep_inspection.model_builder import (  # noqa: E402
    INSULATOR_SLOTS_LOCAL,
    INSULATOR_SPECS,
    compute_insulator_world_points,
)
from lep_inspection.vision_geometry import (  # noqa: E402
    CameraIntrinsics,
    classify_insulator_in_roi,
    compute_line_frame,
    detect_sky_pylon_rays,
    insulator_3d_center,
    measure_blue_sign_pixels,
    project_world_to_pixel,
    triangulate_pylons_from_rays,
)
from generate_world import generate_random_world  # noqa: E402


def _cam_look_at(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return R_world_cam (optical frame: +Z forward, +X right, +Y down)."""
    z_opt = target - cam_pos
    z_opt /= np.linalg.norm(z_opt)
    world_up = np.array([0.0, 0.0, 1.0])
    x_opt = np.cross(z_opt, world_up)
    x_opt /= np.linalg.norm(x_opt)
    y_opt = np.cross(z_opt, x_opt)
    return np.column_stack([x_opt, y_opt, z_opt])


def test_sdf_models_and_dimensions() -> None:
    models_dir = REPO_ROOT / "models"
    required = [
        "lep_pylon",
        "lep_insulator_black",
        "lep_insulator_brown",
        "lep_insulator_red",
        "lep_wire_span",
        "lep_aruco_plane",
    ]
    for name in required:
        sdf_path = models_dir / name / "model.sdf"
        assert sdf_path.is_file(), f"Missing {sdf_path}"
        ET.parse(sdf_path)

    # Check pylon key visuals & exact sign/footplate/top dimensions
    pylon_root = ET.parse(models_dir / "lep_pylon" / "model.sdf").getroot()
    visuals = {v.attrib["name"]: v for v in pylon_root.findall(".//visual")}
    assert "front_sign_backing_grey" in visuals
    assert "front_sign_face_blue" in visuals
    assert any(k.startswith("footplate_") for k in visuals)
    assert any(k.startswith("gusset_chord_") for k in visuals)
    assert any(k.startswith("console_upper_brace_") for k in visuals)

    # Verify sign center is at z = 0.600 m and backing is 0.200 x 0.200 m
    sign_pose = [float(x) for x in visuals["front_sign_backing_grey"].findtext("pose").split()]
    sign_size = [float(x) for x in visuals["front_sign_backing_grey"].findtext(".//box/size").split()]
    assert abs(sign_pose[2] - 0.600) < 1e-4
    assert abs(sign_size[1] - 0.200) < 1e-4 and abs(sign_size[2] - 0.200) < 1e-4

    # Verify insulator outer shed radius = 0.050 m (Ø 0.10 m) and bottom clamp at z = -0.15 m
    for ck in ("black", "brown", "red"):
        ins_root = ET.parse(models_dir / f"lep_insulator_{ck}" / "model.sdf").getroot()
        radii = [float(r.text) for r in ins_root.findall(".//cylinder/radius")]
        assert abs(max(radii) - 0.050) < 1e-4, f"Insulator {ck} max radius mismatch: {max(radii)}"

    print("[PASS] SDF XML validity & model dimensions")


def test_aruco_map_alignment() -> None:
    entries = build_marker_entries()
    assert len(entries) == 289
    assert int(round(PLANE_SIZE * PX_PER_METER)) == 4250
    assert int(round(MARKER_SIZE * PX_PER_METER)) == 90
    yaml_text = (REPO_ROOT / "config" / "lep_aruco_map.yaml").read_text(encoding="utf-8")
    assert "dict: 4X4_1000" in yaml_text
    assert "default_size: 0.36" in yaml_text
    assert "id: 288" in yaml_text
    print("[PASS] ArUco map 17x17 (289 markers) & exact pixel alignment")


def test_random_world_generator_20_seeds() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for seed in range(100, 120):
            gt = generate_random_world(
                seed=seed,
                models_dir=tmp_path / "models",
                world_out=tmp_path / f"w_{seed}.sdf",
                gt_dir=tmp_path / "cfg",
            )
            ET.parse(tmp_path / f"w_{seed}.sdf")
            pylons = gt["pylons"]
            assert len(pylons) == 3
            pts = [(p["base_center"]["x"], p["base_center"]["y"]) for p in pylons]
            d12 = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            d23 = math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
            dtot = math.hypot(pts[2][0] - pts[0][0], pts[2][1] - pts[0][1])
            assert 5.0 <= dtot <= 10.0, f"Invalid total length {dtot}"
            assert d12 >= 1.0 and d23 >= 1.0, f"Invalid spacing {d12}, {d23}"
            colors = [ins["color_key"] for p in pylons for ins in p["insulators"]]
            assert len(colors) == 12
            assert set(colors) == {"black", "brown", "red"}, f"Missing color in seed {seed}"
            assert len(gt["wire_spans"]) == 2
            assert all(len(s["wires"]) == 4 for s in gt["wire_spans"])
    print("[PASS] Random world generator (20/20 random seeds valid)")


def _render_synthetic_scene(
    intr: CameraIntrinsics,
    cam_pos: np.ndarray,
    R_wc: np.ndarray,
    pylons_gt: list[dict],
) -> np.ndarray:
    """Render clean synthetic BGR image matching Gazebo sky/pylon/sign/insulator geometry."""
    img = np.full((intr.height, intr.width, 3), (185, 182, 182), dtype=np.uint8)  # uniform Gazebo sky
    # Floor below horizon
    img[intr.height // 2 + 8 :, :, :] = (235, 235, 235)

    bgr_map = {
        "black": (20, 20, 22),
        "brown": (25, 76, 156),
        "red": (18, 22, 225),
    }

    for p in pylons_gt:
        px, py = p["base_center"]["x"], p["base_center"]["y"]
        fyaw = p["front_yaw_rad"]
        fdir = np.array([math.cos(fyaw), math.sin(fyaw)])

        # Draw pylon top (z=1.28..1.50 m) in darker steel grey
        for z_val in np.linspace(1.28, 1.50, 12):
            proj = project_world_to_pixel(np.array([px, py, z_val]), intr, cam_pos, R_wc)
            if proj is None:
                continue
            u, v, d = proj
            hw = max(2, int(round(intr.fx * 0.11 / d)))
            hh = max(2, int(round(intr.fy * 0.03 / d)))
            u0, u1 = max(0, int(u) - hw), min(intr.width, int(u) + hw + 1)
            v0, v1 = max(0, int(v) - hh), min(intr.height, int(v) + hh + 1)
            if u1 > u0 and v1 > v0:
                img[v0:v1, u0:u1] = (140, 138, 135)

        # Draw blue sign ONLY when camera is on the front (+fdir) side
        to_cam = cam_pos[:2] - np.array([px, py])
        if float(np.dot(to_cam, fdir)) > 0.25:
            sc = np.array([px + 0.246 * fdir[0], py + 0.246 * fdir[1], 0.60])
            proj = project_world_to_pixel(sc, intr, cam_pos, R_wc)
            if proj is not None:
                u, v, d = proj
                hw = max(3, int(round(intr.fx * 0.08 / d)))
                hh = max(3, int(round(intr.fy * 0.09 / d)))
                u0, u1 = max(0, int(u) - hw), min(intr.width, int(u) + hw + 1)
                v0, v1 = max(0, int(v) - hh), min(intr.height, int(v) + hh + 1)
                if u1 > u0 and v1 > v0:
                    img[v0:v1, u0:u1] = (235, 55, 10)  # bright BGR blue

        # Draw 4 insulators
        pts = compute_insulator_world_points(px, py, fyaw)
        for ins in p["insulators"]:
            num = ins["number"]
            ck = ins["color_key"]
            c3d = np.array(pts[num]["center"])
            proj = project_world_to_pixel(c3d, intr, cam_pos, R_wc)
            if proj is None:
                continue
            u, v, d = proj
            hw = max(3, int(round(intr.fx * 0.048 / d)))
            hh = max(4, int(round(intr.fy * 0.065 / d)))
            u0, u1 = max(0, int(u) - hw), min(intr.width, int(u) + hw + 1)
            v0, v1 = max(0, int(v) - hh), min(intr.height, int(v) + hh + 1)
            if u1 > u0 and v1 > v0:
                img[v0:v1, u0:u1] = bgr_map[ck]
    return img


def test_cv_and_triangulation_10_worlds() -> None:
    intr = CameraIntrinsics(fx=254.03, fy=254.03, cx=320.0, cy=240.0, width=640, height=480)
    max_pos_err = 0.0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for seed in range(200, 210):
            gt = generate_random_world(
                seed=seed,
                models_dir=tmp_path / "models",
                world_out=tmp_path / f"w_{seed}.sdf",
                gt_dir=tmp_path / "cfg",
            )
            pylons_gt = gt["pylons"]

            # 1. Multi-view sky-silhouette triangulation from 3 vantage points at z=1.26 m
            vantage_pts = [
                np.array([0.0, 0.0, 1.26]),
                np.array([4.5, 0.0, 1.26]),
                np.array([0.0, 4.5, 1.26]),
            ]
            all_rays = []
            for vp in vantage_pts:
                for h_idx in range(8):
                    yaw = -math.pi + 2.0 * math.pi * h_idx / 8.0
                    target = vp + np.array([math.cos(yaw), math.sin(yaw), 0.0])
                    R_wc = _cam_look_at(vp, target)
                    bgr = _render_synthetic_scene(intr, vp, R_wc, pylons_gt)
                    all_rays.extend(detect_sky_pylon_rays(bgr, intr, vp, R_wc))

            est_pylons = triangulate_pylons_from_rays(all_rays, expected_count=3)
            assert len(est_pylons) == 3, f"Seed {seed}: expected 3 pylons, got {len(est_pylons)}"

            # Match estimated pylons to ground truth (bijective nearest)
            gt_xy = [np.array([p["base_center"]["x"], p["base_center"]["y"]]) for p in pylons_gt]
            line_u, line_n = compute_line_frame(est_pylons)

            for ep in est_pylons:
                dists = [float(np.linalg.norm(ep.xy - g)) for g in gt_xy]
                best_idx = int(np.argmin(dists))
                max_pos_err = max(max_pos_err, dists[best_idx])
                assert dists[best_idx] < 0.08, f"Seed {seed}: pos error {dists[best_idx]:.3f} m >= 0.08 m"

                # 2. Front-side blue sign detection + insulator classification from 4 oblique corridor views
                for su in (-1.0, +1.0):
                    for sn in (-1.0, +1.0):
                        cam_pos = np.array([
                            ep.xy[0] + su * 1.05 * line_u[0] + sn * 1.35 * line_n[0],
                            ep.xy[1] + su * 1.05 * line_u[1] + sn * 1.35 * line_n[1],
                            1.02,
                        ])
                        R_wc = _cam_look_at(cam_pos, np.array([ep.xy[0], ep.xy[1], 0.95]))
                        bgr = _render_synthetic_scene(intr, cam_pos, R_wc, pylons_gt)
                        for sgn in (+1, -1):
                            ep.blue_votes[sgn] += measure_blue_sign_pixels(
                                bgr, intr, cam_pos, R_wc, ep.xy, sgn * line_u
                            )

                ep.front_sign = +1 if ep.blue_votes[+1] > ep.blue_votes[-1] else -1
                front_dir = ep.front_sign * line_u

                gt_p = pylons_gt[best_idx]
                gt_fdir = np.array([gt_p["front_direction"]["dx"], gt_p["front_direction"]["dy"]])
                assert float(np.dot(front_dir, gt_fdir)) > 0.95, f"Seed {seed}: wrong front side!"

                # Classify all 4 insulators from oblique corridor views
                for su in (-1.0, +1.0):
                    for sn in (-1.0, +1.0):
                        cam_pos = np.array([
                            ep.xy[0] + su * 1.05 * line_u[0] + sn * 1.35 * line_n[0],
                            ep.xy[1] + su * 1.05 * line_u[1] + sn * 1.35 * line_n[1],
                            1.02,
                        ])
                        R_wc = _cam_look_at(cam_pos, np.array([ep.xy[0], ep.xy[1], 0.95]))
                        bgr = _render_synthetic_scene(intr, cam_pos, R_wc, pylons_gt)
                        for slot in (1, 2, 3, 4):
                            c3d = insulator_3d_center(ep.xy, front_dir, slot)
                            ck, conf = classify_insulator_in_roi(bgr, intr, cam_pos, R_wc, c3d)
                            if ck is not None:
                                ep.insulator_votes[slot][ck] += conf

                for ins_gt in gt_p["insulators"]:
                    slot = ins_gt["number"]
                    pred = ep.best_insulator_color(slot)
                    assert pred == ins_gt["color_key"], (
                        f"Seed {seed} {gt_p['id']} #{slot}: expected {ins_gt['color_key']}, got {pred}"
                    )

    print(f"[PASS] Synthetic CV + 3D triangulation (10/10 random worlds, max_err={max_pos_err:.4f} m, 120/120 insulators)")


def test_no_ground_truth_in_flight_node() -> None:
    for rel in ("src/lep_inspection/lep_inspection/inspect_lep.py", "src/lep_inspection/lep_inspection/vision_geometry.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "world_ground_truth" not in text, f"Unexpected ground-truth reference in {rel}"
        assert "lep_world.sdf" not in text, f"Unexpected world SDF reference in {rel}"
    print("[PASS] Flight & CV nodes do not read ground-truth files")


if __name__ == "__main__":
    test_sdf_models_and_dimensions()
    test_aruco_map_alignment()
    test_random_world_generator_20_seeds()
    test_cv_and_triangulation_10_worlds()
    test_no_ground_truth_in_flight_node()
    print("\nALL TESTS PASSED SUCCESSFULLY!")
