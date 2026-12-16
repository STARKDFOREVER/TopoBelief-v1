# 模块 06：仿真环境、ROS 桥接与 MATLAB 工具链 (`envs/`, `sim/`, `ros_bridge/`, `matlab/`)

## 1. 四类标准评测场景原语 (`topobelief/envs/scenarios.py`)

所有环境共享统一拓扑场景原语定义（可在 `SyntheticBifurcationEnv` 与仿真器中复用）：
1. `t_junction_bifurcation`：T 型路口分叉遮挡（双分支意图歧义）。
2. `pillar_forest`：密集立柱林（高频局部视线遮断与窄缝穿越）。
3. `corner_l_occlusion`：L 型拐角盲区（长时完全遮挡与突然折返）。
4. `vertical_overpass`：立体高架桥/垂直遮挡（考验 3D 6-DoF 上下绕飞能力）。

## 2. 四类环境后端 (`topobelief/envs/`)

| 环境类 | 文件 | 通信/依赖方式 | 关键注意点 |
| :--- | :--- | :--- | :--- |
| `SyntheticBifurcationEnv` | `synthetic_bifurcation.py` | 纯 NumPy/PyTorch（零外部依赖） | 默认 CI 与基准评测环境；解析渲染深度与遮挡 |
| `AirSimTrackingEnv` | `airsim_env.py` + `sim/airsim/` | `airsim` RPC (`127.0.0.1:41451`) | 需将 `sim/airsim/settings.json` 复制到 `~/Documents/AirSim/`；支持 `check_airsim_connection.py` 预检 |
| `WebotsDATTrackingEnv` | `webots_dat_env.py` + `sim/webots/` | TCP Socket（默认端口 `5556`） | **惰性连接设计**：`__init__` 不建立 TCP 连接，首次 `reset()` 时才连接 Supervisor，便于离线单测 |
| `ElasticTrackerROSEnv` | `elastic_ros_env.py` + `ros_bridge/` | ROS1 (`rospy`) / 离线 Mock 模式 | 桥接 `Elastic-Tracker`（补丁见 `third_party/elastic_tracker_patch/`） |

## 3. 配套脚本与外部数据工具

- **AirSim 实验套件 (`sim/airsim/`)**：
  - `settings.json`：双无人机（`Drone1` 追踪者 + `TargetDrone` 目标）RGB-D 相机配置。
  - `obstacle_map_example.json`：自定义场景静态障碍物标注模板。
  - `check_airsim_connection.py`：RPC 连接、双机状态与 RGB-D 采集探活脚本。
  - `run_airsim_experiment.sh`：一键执行采集 / 评测 / 联调。
- **TartanAir / TartanAir-V2 数据集转换 (`scripts/convert_tartanair.py`)**：
  - 自动处理 NED → ENU 坐标转换、深度图解析及合成遮挡目标轨迹注入，直接输出兼容 `TopoBeliefDataset` 的 `.npz` 文件。
- **ROS 桥接 (`topobelief/ros_bridge/`)**：
  - `msg_converter.py`：ROS `Image / Odometry / PoseStamped` 与 `ObservationHistory` / `StrategicDecision` 互转。
  - `ros_node.py`：闭环推理 ROS 节点入口。
- **MATLAB 与论文制表 (`matlab/` & `scripts/`)**：
  - `scripts/export_matlab_dataset.py`：将评测轨迹与统计导出为 `.mat` 文件，供 `matlab/visualize_topobelief_analysis.m` 绘制作文级 3D 轨迹与指标图。
  - `scripts/export_paper_tables.py`：汇总基准测试 JSON 并导出 LaTeX 表格。

## 4. 二次开发指南：接入新仿真器（如 Isaac Sim / Gazebo）

1. 继承 `topobelief/envs/base.py` 中的 `BaseTrackingEnv`，实现 `reset()`, `step(action)`, `get_obstacles()`。
2. 确保 `reset()` 与 `step()` 返回符合 `ObservationHistory` 契约的观测字典（统一为右手世界坐标系，深度单位为米）。
3. 参照 `WebotsDATTrackingEnv` 采用惰性连接（`__init__` 不强依赖仿真器进程在线），并在 `tests/test_sim_and_matlab.py` 中补充无仿真器 Mock 单测。
4. **必跑测试**：`pytest -q tests/test_sim_and_matlab.py tests/test_airsim_and_tartanair.py`。
