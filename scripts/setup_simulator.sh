#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== [LEP Inspection] Setting up Klever 5 simulator ==="
python3 "${SCRIPT_DIR}/setup_simulator.py" "$@"

CLOVER2_WS="${CLOVER2_WS:-$HOME/clover2-dev}"
if [ ! -d "${CLOVER2_WS}/src" ] && [ -d "/workspaces/clover2-dev/src" ]; then
  CLOVER2_WS="/workspaces/clover2-dev"
fi

if [ -d "${CLOVER2_WS}/src" ] && [ -f "/opt/ros/jazzy/setup.bash" ]; then
  echo "=== Building ROS 2 packages in ${CLOVER2_WS} ==="
  set +u
  source /opt/ros/jazzy/setup.bash
  set -u
  cd "${CLOVER2_WS}"
  colcon build --symlink-install --packages-select lep_interfaces lep_inspection clover2_gz_sim clover2_map clover2_sim
  echo "=== Build complete! Source with: source ${CLOVER2_WS}/install/setup.bash ==="
else
  echo "=== ROS 2 Jazzy workspace not detected here; run this script inside VMware/UTM or DevContainer ==="
fi
