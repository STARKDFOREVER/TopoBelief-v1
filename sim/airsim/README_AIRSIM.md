# AirSim Integration & Experiment Guide / AirSim 接入与实验指南

This directory contains the simulator-side assets for running **TopoBelief** in **Microsoft AirSim (UE4/UE5)** or in offline mock mode.

本目录提供在 **Microsoft AirSim（UE4/UE5）** 或离线 Mock 模式下运行 **TopoBelief** 所需的全部仿真配置与实验脚本。

## Files / 文件说明

| File | Description / 说明 |
| :--- | :--- |
| `settings.json` | Standard AirSim multirotor config (`Drone1`, `front_center` 90° RGB/Depth/Seg camera, RPC port `41451`). |
| `obstacle_map_example.json` | Example ENU 3D obstacle map (`boxes` & `cylinders`) loaded by `AirSimTrackingEnv`. |
| `check_airsim_connection.py` | Pre-flight connectivity & tensor-contract check (`--mock` supported). |
| `run_airsim_experiment.sh` | One-click experiment runner exporting JSON traces + MATLAB `.mat`. |

## Quick Start / 快速开始

### 1. Offline Mock Check (No UE4 Required / 无需启动 UE4)
```bash
MODE=mock DEVICE=cpu bash sim/airsim/run_airsim_experiment.sh
```

### 2. Live UE4 / AirSim Setup (实机连接 UE4 / AirSim)
1. Install Python client / 安装客户端：`pip install msgpack-rpc-python airsim`
2. Copy `sim/airsim/settings.json` to `~/Documents/AirSim/settings.json` (Linux/macOS) or `C:\Users\<User>\Documents\AirSim\settings.json` (Windows).
3. Launch your AirSim UE4 environment (with an optional actor named `TargetAgent`, and optional obstacle actors prefixed `ObsBox*` / `ObsCyl*`, or supply `--obstacle-map sim/airsim/obstacle_map_example.json`).
4. Verify connectivity & run evaluation / 验证连通性并运行闭环评测与 MATLAB 导出：
```bash
MODE=live DEVICE=cuda HOST=127.0.0.1 PORT=41451 bash sim/airsim/run_airsim_experiment.sh
```

### 3. Benchmark Suite & Data Collection / 批量基准与数据采集
```bash
# Collect offline episodes directly from AirSim / 直接从 AirSim 采集离线训练数据
python3 scripts/collect_data.py +collect_env=airsim eval=airsim_bifurcation

# Run full Table 2 + Table 3 benchmark suite on AirSim / 在 AirSim 上运行完整基准套件
python3 scripts/run_benchmark_suite.py --env-type airsim --export-mat --device cuda
```
