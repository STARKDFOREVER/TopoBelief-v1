---
name: topobelief-dev-guide
description: TopoBelief (Topo-UNIQUE v2) 二次开发与 AI Coding Agent 协作指南。提供全仓库架构地图、核心数据结构契约、Hydra 注册表扩展范式、三阶段冻结训练约束及各模块深度参考文档索引。
---

# TopoBelief (Topo-UNIQUE v2) 开发指南

本目录是面向二次开发者与 AI Coding Agent 的模块化开发知识库。任何针对本仓库的新增模块、算法消融、仿真器接入或 Bug 修复，请先阅读本入口文件，再按需查阅 `references/` 下对应子模块文档。

## 1. 仓库全局地图

```text
TopoBelief-v1/
├── topobelief/
│   ├── core/          # 数据结构契约 (types.py)、几何原语 (geometry.py)、组件注册表 (registry.py)
│   ├── data/          # 轨迹采集 (collector.py)、数据集与 batch 整理 (dataset.py)、曲线采样 (query_sampler.py)
│   ├── models/
│   │   ├── world_model.py  # 顶层 TopoBeliefWorldModel 装配器
│   │   ├── jepa/           # 场景编码器 (DenseRGBDJEPA / LoRA / SIGReg)
│   │   ├── flow/           # 耦合流匹配预测器 (STC-Flow / PrivilegedSceneTeacher / OT-CFM)
│   │   ├── probe/          # 1-Lipschitz 拓扑探针与三态证据聚合器 (Proposition 2-3)
│   │   └── planner/        # 非预期分支评估 (Proposition 4)、动作专家、时间级联 MPC、14 个基线规划器
│   ├── engine/        # 三阶段训练器 (trainer_stage1/2/3.py) 与在线闭环管线 (online_pipeline.py)
│   ├── envs/          # 4 类仿真/真机环境 (Synthetic / AirSim / Webots DAT / ROS Elastic-Tracker)
│   ├── ros_bridge/    # ROS 话题桥接与消息转换
│   └── utils/         # Checkpoint、诊断指标、日志、随机种子
├── configs/           # Hydra 组合式配置 (config.yaml + model/{jepa,flow,probe,planner} + train + eval)
├── scripts/           # 数据采集、TartanAir 转换、三阶段训练、闭环评测、基准测试、论文制表
├── sim/               # AirSim 与 Webots 仿真配置文件与启动脚本
├── matlab/            # MATLAB 数据采集与可视化脚本
└── tests/             # 36 项单元测试与回归测试 (pytest)
```

## 2. 按需查阅子模块开发文档

修改或扩展特定模块前，请阅读对应的详细文档：

| 开发任务 / 涉及目录 | 参考文档 |
| :--- | :--- |
| 数据契约、几何计算、注册表、`.npz` 格式、TartanAir 转换 | `references/01_core_and_data.md` |
| RGB-D / V-JEPA2 / DINOv3 视觉编码器、LoRA 微调、高斯正则损失 | `references/02_jepa_scene_encoder.md` |
| 特权教师模型 (Stage 1)、STC-Flow 耦合流匹配、OT-CFM 采样 (Stage 2) | `references/03_stc_flow_and_teacher.md` |
| 三态证据聚合器、1-Lipschitz 拓扑探针、锚点选择器、体素解码基线 (Stage 3) | `references/04_lipschitz_probe_and_evidence.md` |
| 候选轨迹生成、非预期分支评估、时间级联 MPC、14 个 SOTA 基线规划器 | `references/05_planner_mpc_and_baselines.md` |
| 4 类分叉场景、AirSim、Webots DAT、ROS 桥接、MATLAB 导出与制表 | `references/06_envs_ros_and_matlab.md` |

## 3. 核心工程不变量（修改代码时不可违背）

1. **三阶段解耦与冻结原则**：
   - **Stage 1 (`trainer_stage1.py`)**：仅训练 `PrivilegedSceneTeacher`（离线特权真值场景编码器，推理期不加载）。
   - **Stage 2 (`trainer_stage2.py`)**：冻结 Teacher，联合训练 `DenseRGBDJEPA`（可选 LoRA）与 `OTCFMCoupledFlow`（STC-Flow）。
   - **Stage 3 (`trainer_stage3.py`)**：冻结 JEPA 与 Flow，仅训练 `LipschitzCurveProbe` 与 `TriStateEvidenceAggregator`。
2. **1-Lipschitz 理论约束（Proposition 2 & 3）**：
   - 任何替代或修改 `LipschitzCurveProbe` 的网络层，必须保持每层谱范数 $\le 1$ 且使用保范数激活函数（如 `GroupSort-2`），否则 `min_clearance - L * cover_radius` 的安全下界证书将失效。
3. **非预期因果约束（Proposition 4）**：
   - 在 `NonAnticipativeBranchEvaluator` 中，禁止按各场景样本 $s$ 单独挑选不同动作分支（那是 `clairvoyant` 上界基线的行为）；必须先在所有未来场景样本上求期望/CVaR，再对单一控制序列取 $\arg\max$。
4. **纯 RGB / 视场外零泄漏原则**：
   - `TriStateEvidenceAggregator` 默认 `use_depth=false`，视场外（Out-of-FoV）特征门控必须严格归零，确保纯 RGB 降级模式与未观测区域安全保守。
5. **Hydra 配置与注册表同步**：
   - 仓库所有核心组件通过 `topobelief/core/registry.py` 的 11 个注册表解耦。新增组件必须：
     1. 用对应 `@*_REGISTRY.register("name")` 装饰类；
     2. 在所属子包 `__init__.py` 中显式导入（触发注册）；
     3. 在 `configs/model/<category>/<name>.yaml` 添加对应 Hydra 配置文件。
6. **提交卫生**：
   - 不要提交任何 `__pycache__/*.pyc` 文件（提交前可执行 `git checkout -- '*__pycache__*'`）。
   - 所有新增/修改的 Python 类与函数需保持结构化中英文 docstring（说明 `作用 / 输入 / 输出 / 计算方法`）。

## 4. 必跑验证命令

每次修改代码后，在仓库根目录运行以下命令验证：

```bash
# 1. 全量单元测试与回归测试（预期 36 passed）
pytest -q tests/

# 2. 单模块参数量与延迟基准（预期 8/8 PASS）
python3 scripts/benchmark_modules.py

# 3. 端到端离线管线快速冒烟（Synthetic 环境）
python3 scripts/debug_pipeline.py
```
