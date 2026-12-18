#!/usr/bin/env bash
# Clone and prepare official upstream baseline prototypes into third_party/
# Usage: bash third_party/setup_official_baselines.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP_DIR="${ROOT_DIR}/third_party"
mkdir -p "${TP_DIR}"

clone_if_missing() {
  local name="$1"
  local url="$2"
  local dest="${TP_DIR}/${name}"
  if [ -d "${dest}/.git" ]; then
    echo "[third_party] ${name} already exists at ${dest}"
  else
    echo "[third_party] Cloning official ${name} from ${url} ..."
    git clone --depth 1 "${url}" "${dest}"
  fi
}

# 1. Official TD-MPC2 (Hansen et al., ICLR 2024)
clone_if_missing "tdmpc2" "https://github.com/nicklashansen/tdmpc2.git"

# 2. Official V-JEPA 2 (Meta AI)
clone_if_missing "vjepa2" "https://github.com/facebookresearch/vjepa2.git"

# 3. Official Elastic-Tracker (ZJU-FAST-Lab, ROS1 C++ visibility corridor planner)
clone_if_missing "Elastic-Tracker" "https://github.com/ZJU-FAST-Lab/Elastic-Tracker.git"

# 4. Install Python dependencies for official RL/VLM baselines
echo "[third_party] Installing official baseline Python dependencies (gymnasium, stable-baselines3, timm, peft)..."
pip install -U gymnasium stable-baselines3 timm peft modelscope

echo ""
echo "[third_party] Setup complete!"
echo "  - TD-MPC2:          python3 scripts/run_official_tdmpc2.py --env-type airsim --steps 200000"
echo "  - PPO / GC-VAT:     python3 scripts/run_official_ppo_baselines.py --algo ppo_rgb --env-type airsim --total-timesteps 500000"
echo "  - TrackVLA++:       Clone official TrackVLA++ repo into third_party/TrackVLA and run scripts/run_official_trackvla.py"
echo "  - Elastic-Tracker:  Build third_party/Elastic-Tracker in ROS1 and launch third_party/elastic_tracker_patch/run_topobelief_ros.sh"
