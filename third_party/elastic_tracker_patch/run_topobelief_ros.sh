#!/usr/bin/env bash
# Launches the Python TopoBelief 20-30 Hz ROS1 strategic node alongside Elastic-Tracker.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

exec python3 -m topobelief.ros_bridge.ros_node --config-dir "${REPO_ROOT}/configs" "$@"
