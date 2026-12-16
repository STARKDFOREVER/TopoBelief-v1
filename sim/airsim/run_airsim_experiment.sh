#!/usr/bin/env bash
# ==============================================================================
# TopoBelief AirSim Experiment Launcher (EN / 中文)
# EN: One-click script to verify AirSim connectivity, run closed-loop evaluation,
#     and export JSON traces + MATLAB .mat bundles (supports MODE=mock or live).
# 中文：一键启动 AirSim 连通性检查、闭环主动跟踪评测与 MATLAB .mat 数据导出
#       （支持 MODE=mock 离线验证 或 MODE=live 连接本机 UE4/AirSim）。
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

MODE="${MODE:-mock}"               # mock | live
DEVICE="${DEVICE:-cpu}"            # cpu | cuda
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-41451}"
EPISODES="${EPISODES:-4}"
STEPS="${STEPS:-40}"
OBSTACLE_MAP="${OBSTACLE_MAP:-sim/airsim/obstacle_map_example.json}"

echo "========================================================================"
echo " TopoBelief AirSim Experiment | MODE=${MODE} | DEVICE=${DEVICE}"
echo " Host: ${HOST}:${PORT} | Episodes: ${EPISODES} x ${STEPS} steps"
echo "========================================================================"

if [[ "${MODE}" == "mock" ]]; then
  python3 sim/airsim/check_airsim_connection.py --mock --obstacle-map "${OBSTACLE_MAP}"
  python3 scripts/eval_closed_loop.py \
    eval=airsim_bifurcation \
    eval.airsim.mock_mode=true \
    eval.airsim.obstacle_map_path="${OBSTACLE_MAP}" \
    eval.num_episodes="${EPISODES}" \
    eval.episode_steps="${STEPS}" \
    device="${DEVICE}" \
    eval.output_json=outputs/eval_airsim_mock.json \
    eval.output_mat=outputs/eval_airsim_mock.mat
else
  python3 sim/airsim/check_airsim_connection.py \
    --host "${HOST}" --port "${PORT}" --obstacle-map "${OBSTACLE_MAP}"
  python3 scripts/eval_closed_loop.py \
    eval=airsim_bifurcation \
    eval.airsim.mock_mode=false \
    eval.airsim.host="${HOST}" \
    eval.airsim.port="${PORT}" \
    eval.airsim.obstacle_map_path="${OBSTACLE_MAP}" \
    eval.num_episodes="${EPISODES}" \
    eval.episode_steps="${STEPS}" \
    device="${DEVICE}" \
    eval.output_json=outputs/eval_airsim_live.json \
    eval.output_mat=outputs/eval_airsim_live.mat
fi
