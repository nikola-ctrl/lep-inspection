#!/usr/bin/env python3
"""Генерация расширенной карты ArUco (17x17, DICT_4X4_1000) для Gazebo и clover2_map."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
import numpy as np

_DICT_4X4_1000_HEX = (
    "b5320f9a332d9946549e79cd9e2ec4f2fedacf56f99111a70eb72a0f24b1263e"
    "466566006c5e76af868bb02bccd5dd82fe479471ace4a5542123346f441557b2"
    "9ecff0cb08ae0929187504ff0df61c5a17182a28328c38b224e82eeb2d3f4b64"
    "502e5013519455685d415f9768016867612461e96b126fe567df7e1b80a08344"
    "8ba2937a846c852a859c9c899fa1bb7cbc04b65bbfc8b7abca1fc962d958d3d5"
    "cc98c7a0c537e95df925fbbbee2af74d35758aad76170acf064b2dc149d843f4"
    "4f364fd369e470c77a6eb4eaed4ffce7fea6002500430a880a86026f001c0097"
    "08370a3109c60b0109fb0b581082182d10781073127412b11af913060c0e0cf1"
    "04330c9f0ef20efd074c0fa4072f05b50f9107db1ee414391d8015c81f8b15ba"
    "1db1208028e922a228532af022f72940214629b92b9c2bb238ca382e300738e7"
    "3a493a65325d3b88391d3bd3264727802faa2d1425de25532f7734483ca83c41"
    "340d34fb369a3de0356a3d093ded3fc43f6c37ce3d5c3d7637b03f173fff48e5"
    "42684a2d4160495141dd4bdf584f5a485816505d5afa5ab551235b8a59195135"
    "4c6946c14e0b445f4e594d834d7d47d847735c855e44562b5cbb55c35f6e5feb"
    "5d12555e6270621561c26b2063456b5c6b5b780c7acf787f798071e5717479b6"
    "71d37b33646a66a86ea76e9165226dcb678d6d317e807ee27e8d74d27c327e35"
    "75ab77057f2b7dda7f92807580f381a689ed81fc98a69a20914399f991939bd4"
    "8409846b86c48e64861a854e8dcb856785af85d787b39ce19cf29417950095a2"
    "9d239f629d5295daa0c5aacda2d8a257a93da957ab52a336"
)
_DICT_BYTES = bytes.fromhex(_DICT_4X4_1000_HEX)

# Grid geometry constants (all exact at 250 px/m)
GRID_MIN = -8          # -8.0 m
GRID_MAX = 8           # +8.0 m
GRID_STEP = 1.0        # 1.0 m spacing between adjacent markers
MARKER_SIZE = 0.36     # 0.36 m black square side (matches clover2 default)
PLANE_SIZE = 17.0      # 17.0 m x 17.0 m (covers [-8.5, +8.5] in both X and Y)
PX_PER_METER = 250     # 17.0 * 250 = 4250 px; 0.36 * 250 = 90 px = 6 * 15 px exact!


def _marker_grid_6x6(marker_id: int) -> np.ndarray:
    """Return 6x6 uint8 array (0=black, 255=white) for DICT_4X4_1000 marker `marker_id`."""
    if not (0 <= marker_id < len(_DICT_BYTES) // 2):
        raise ValueError(f"Marker ID {marker_id} out of embedded table range")
    b0 = _DICT_BYTES[2 * marker_id]
    b1 = _DICT_BYTES[2 * marker_id + 1]
    bits16 = (b0 << 8) | b1
    grid = np.zeros((6, 6), dtype=np.uint8)  # 1-bit black border
    for idx in range(16):
        bit = (bits16 >> (15 - idx)) & 1
        r = idx // 4
        c = idx % 4
        grid[r + 1, c + 1] = 255 if bit else 0
    return grid


def _write_grayscale_png(path: Path, img: np.ndarray) -> None:
    """Write an 8-bit grayscale NumPy array to a valid PNG file using pure stdlib zlib."""
    assert img.ndim == 2 and img.dtype == np.uint8
    h, w = img.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    # Filter byte 0 (None) at start of each scanline
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), img], axis=1).tobytes()
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)  # 8-bit grayscale
    compressed = zlib.compress(raw, level=6)

    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def build_marker_entries() -> list[dict[str, float | int]]:
    """Return the exact list of 289 marker entries (id, x, y, size, yaw)."""
    entries: list[dict[str, float | int]] = []
    mid = 0
    for x in range(GRID_MIN, GRID_MAX + 1):
        for y in range(GRID_MIN, GRID_MAX + 1):
            entries.append(
                {
                    "id": mid,
                    "x": float(x),
                    "y": float(y),
                    "size": MARKER_SIZE,
                    "yaw": 0.5 * math.pi,
                }
            )
            mid += 1
    return entries


def generate_aruco_plane_texture(png_path: Path) -> list[dict[str, float | int]]:
    """Generate the 4250x4250 px crisp ArUco grid PNG aligned with Gazebo box yaw=pi."""
    img_size = int(round(PLANE_SIZE * PX_PER_METER))  # 4250
    marker_px = int(round(MARKER_SIZE * PX_PER_METER))  # 90
    cell_px = marker_px // 6  # 15 exact
    half_px = marker_px // 2  # 45 exact
    assert cell_px * 6 == marker_px and half_px * 2 == marker_px

    # Pure white background (light grey border around markers ensures high contrast for ArUco)
    img = np.full((img_size, img_size), 255, dtype=np.uint8)
    entries = build_marker_entries()

    # With Gazebo <box> pose (0, 0, -0.024, 0, 0, pi):
    #   v (row, 0..img_size) maps linearly to X_gz in [-8.5, +8.5]
    #   u (col, 0..img_size) maps linearly to Y_gz in [-8.5, +8.5]
    # Verified directly from gz-common MeshManager::CreateBox + clover2_aruco global_pnp.cpp.
    origin_offset = -0.5 * PLANE_SIZE  # -8.5 m
    for m in entries:
        mid = int(m["id"])
        xm = float(m["x"])
        ym = float(m["y"])
        v_center = int(round((xm - origin_offset) * PX_PER_METER))
        u_center = int(round((ym - origin_offset) * PX_PER_METER))
        pat = _marker_grid_6x6(mid)
        stamp = np.repeat(np.repeat(pat, cell_px, axis=0), cell_px, axis=1)
        img[v_center - half_px : v_center + half_px, u_center - half_px : u_center + half_px] = stamp

    png_path.parent.mkdir(parents=True, exist_ok=True)
    _write_grayscale_png(png_path, img)
    return entries


def generate_aruco_map_yaml(yaml_path: Path, entries: list[dict[str, float | int]], map_name: str = "lep_aruco_map") -> None:
    """Write clover2_map-compatible YAML map file."""
    lines = [
        f"name: {map_name}",
        "frame_id: map",
        "dict: 4X4_1000",
        f"default_size: {MARKER_SIZE}",
        "markers:",
    ]
    for m in entries:
        mid = int(m["id"])
        xm = float(m["x"])
        ym = float(m["y"])
        yaw = float(m["yaw"])
        lines.extend(
            [
                f"  - id: {mid}",
                "    pose:",
                f"      x: {xm:.1f}",
                f"      y: {ym:.1f}",
                "      rot:",
                f"        yaw: {yaw:.16f}",
                f"    frame_id: map_aruco_{mid}",
            ]
        )
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_aruco_plane_model(model_dir: Path, yaml_path: Path) -> list[dict[str, float | int]]:
    """Build complete `lep_aruco_plane` Gazebo model + matching `lep_aruco_map.yaml`."""
    model_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = model_dir / "materials" / "textures"
    scr_dir = model_dir / "materials" / "scripts"
    tex_dir.mkdir(parents=True, exist_ok=True)
    scr_dir.mkdir(parents=True, exist_ok=True)

    # Write PNG both at model root (for PBR albedo_map) and materials/textures (for Ogre1 script)
    png_root = model_dir / "aruco_grid.png"
    entries = generate_aruco_plane_texture(png_root)
    (tex_dir / "aruco_grid.png").write_bytes(png_root.read_bytes())

    # Ogre1 material script fallback (used when GUI runs with render_engine=ogre in VMware/UTM)
    (scr_dir / "lep_aruco_plane.material").write_text(
        """material LepAruco/Grid
{
  technique
  {
    pass
    {
      lighting off
      texture_unit
      {
        texture aruco_grid.png
        filtering none
      }
    }
  }
}
""",
        encoding="utf-8",
    )

    (model_dir / "model.config").write_text(
        """<?xml version="1.0"?>
<model>
  <name>lep_aruco_plane</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author>
    <name>NTO Flying Robotics Team</name>
  </author>
  <description>Extended 17x17 m (289 markers, DICT_4X4_1000) ArUco navigation plane</description>
</model>
""",
        encoding="utf-8",
    )

    # Box size 17.0 x 17.0 x 0.05; when placed at z = -0.0245, top surface sits at z = +0.0005 m
    (model_dir / "model.sdf").write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9">
  <model name="lep_aruco_plane">
    <static>true</static>
    <link name="link">
      <visual name="aruco_box">
        <geometry>
          <box>
            <size>{PLANE_SIZE:.1f} {PLANE_SIZE:.1f} 0.05</size>
          </box>
        </geometry>
        <material>
          <ambient>1 1 1 1</ambient>
          <diffuse>1 1 1 1</diffuse>
          <specular>0 0 0 1</specular>
          <script>
            <uri>model://lep_aruco_plane/materials/scripts</uri>
            <uri>model://lep_aruco_plane/materials/textures</uri>
            <name>LepAruco/Grid</name>
          </script>
          <pbr>
            <metal>
              <albedo_map>model://lep_aruco_plane/aruco_grid.png</albedo_map>
              <metalness>0</metalness>
              <roughness>1</roughness>
            </metal>
          </pbr>
        </material>
      </visual>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )

    generate_aruco_map_yaml(yaml_path, entries, map_name="lep_aruco_map")
    return entries


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[3]
    entries = write_aruco_plane_model(
        model_dir=repo_root / "models" / "lep_aruco_plane",
        yaml_path=repo_root / "config" / "lep_aruco_map.yaml",
    )
    print(f"Generated lep_aruco_plane ({len(entries)} markers) and config/lep_aruco_map.yaml")
