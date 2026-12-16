#!/usr/bin/env bash
# EN: Launch the 20-30 Hz TopoBelief ROS1 online strategic planner node.
# 中文：启动 20-30 Hz TopoBelief ROS1 在线策略规划节点（需先 source ROS1 工作空间）。
# Launches the Python TopoBelief 20-30 Hz ROS1 strategic node alongside Elastic-Tracker.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

exec python3 -m topobelief.ros_bridge.ros_node --config-dir "${REPO_ROOT}/configs" "$@"
