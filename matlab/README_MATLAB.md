# TopoBelief v2 — AirSim, Webots DAT & MATLAB 实验指南

## 1. AirSim 环境运行与数据采集
1. 启动 Unreal Engine / AirSim（默认 RPC 端口 `127.0.0.1:41451`，配置文件 `configs/eval/airsim_bifurcation.yaml`）。
2. Stage 0 采集训练数据（自动保存为 `.npz`）：
   ```bash
   PYTHONPATH=. python3 scripts/collect_data.py \
     collect_env=airsim data.dir=data/airsim_episodes num_collect_episodes=120
   ```
3. 闭环评测并自动导出 MATLAB `.mat` 文件：
   ```bash
   PYTHONPATH=. python3 scripts/eval_closed_loop.py \
     eval=airsim_bifurcation model/planner=topo_unique
   ```
   > 离线无 Unreal 调试可附加 `eval.airsim.mock_mode=true`。

## 2. DAT 风格 Webots 仿真器运行
1. 在 Webots 中打开 `sim/webots/worlds/topobelief_dat_urban.wbt` 并点击运行。
   - `DEF TRACKER_UAV` 会自动加载 `topobelief_dat_supervisor` 控制器并在 `127.0.0.1:5556` 启动 TCP 服务。
   - 支持动态重建 4 类遮挡拓扑场景 + 自主规避目标 + DAT 风格移动干扰体 (`DISTRACTOR_0/1`)。
2. 在 Python 终端运行 Stage 0 数据采集或闭环评测：
   ```bash
   # 数据采集
   PYTHONPATH=. python3 scripts/collect_data.py \
     collect_env=webots_dat data.dir=data/webots_dat_episodes num_collect_episodes=120

   # 闭环评测 + 自动导出 MATLAB .mat
   PYTHONPATH=. python3 scripts/eval_closed_loop.py \
     eval=dat_bench model/planner=topo_unique
   ```
   > 离线无 Webots 调试可附加 `eval.webots_dat.mode=mock`。

## 3. MATLAB 实验数据收集与可视化分析
在 MATLAB 中切换到 `matlab/` 目录：
```matlab
% 1. 直接从 MATLAB 驱动 Python 在 Webots DAT / AirSim 上运行实验并导出 .mat
res = collect_experiment_data('run_python', 'webots_dat', 'model/planner=topo_unique');

% 2. 或批量聚合 outputs/ 下的多个实验结果，生成 benchmark_summary.csv 与 topobelief_benchmark_data.mat
agg = collect_experiment_data('aggregate');

% 3. 生成 4 张论文级矢量 PDF + 300-DPI PNG 分析图（保存于 matlab/figures/）
visualize_topobelief_analysis('../outputs/eval_dat_bench.mat', 1);
```
