# 模块 03：特权教师与时空耦合流匹配 (`models/flow/` & `engine/trainer_stage1,2.py`)

## 1. 模块文件清单

| 文件 | 核心类 | 作用 |
| :--- | :--- | :--- |
| `topobelief/models/flow/base.py` | `BasePrivilegedTeacher`, `BaseVelocityField`, `BaseFlowModel` | 抽象接口定义 |
| `topobelief/models/flow/privileged_teacher.py` | `PrivilegedSceneTeacher` | Stage 1 离线特权编码器（吃解析障碍物几何真值，输出目标场景潜码 $z_{scene}^*$，约 521K 参数） |
| `topobelief/models/flow/coupled_transformer.py` | `CoupledFlowTransformer` | STC-Flow 核心速度场网络（联合建模遮挡场景潜码与目标未来轨迹的耦合演化，使用 PyTorch SDPA） |
| `topobelief/models/flow/factorized_baseline.py` | `FactorizedFlowBaseline` | 消融基线（将场景预测与目标轨迹预测解耦，验证联合耦合增益） |
| `topobelief/models/flow/ot_cfm_wrapper.py` | `OTCFMCoupledFlow` | Optimal-Transport Conditional Flow Matching 包装器，封装训练损失与少步 ODE 采样器（约 3.16M 参数） |

## 2. 数学机制与平移不变性

- **联合生成目标**：给定历史条件 `LatentContext` 与当前目标观测，在连续时间 $t \in [0, 1]$ 上用 OT-CFM 将高斯噪声 $(x_0^{scene}, x_0^{traj})$ 映射为耦合未来假设 $(z_{scene}, \tau_{target})$：
  $$x_t = (1 - t) x_0 + t x_1, \quad u_t(x_t | x_1) = x_1 - x_0$$
- **平移不变锚点表达**：所有目标轨迹均转换到以当前观测/目标为原点的局部相对坐标系下建模，提升对全局大范围飞行坐标漂移的泛化能力。
- **实时采样预算**：默认 `S=6` 组并行未来假设 + `ODE=2` 步 Euler/Heun 积分（CPU 约 43ms，GPU < 3ms），输出 `CoupledScenarios(scene_codes, target_trajs)`。

## 3. Stage 1 → Stage 2 训练协议

1. **Stage 1 (`scripts/train_stage1.py` / `trainer_stage1.py`)**：
   - 输入：`ObstaclePrimitives` + 曲线几何查询真值。
   - 目标：训练 `PrivilegedSceneTeacher` 将真实 3D 障碍物几何压缩为可被拓扑探针精准还原的潜码 $z_{scene}^*$。
   - 产物：`stage1_teacher.pt` checkpoint。
2. **Stage 2 (`scripts/train_stage2.py` / `trainer_stage2.py`)**：
   - **必须冻结** `PrivilegedSceneTeacher`（`requires_grad=False`, `eval()`）。
   - 联合优化 `DenseRGBDJEPA`（`DenseJEPALoss`）与 `OTCFMCoupledFlow`（OT-CFM 速度场回归损失，监督信号来自 Teacher 产出的 $z_{scene}^*$ 与真值未来轨迹 `gt_target_trajs`）。
   - 产物：`stage2_world_flow.pt` checkpoint。

## 4. 二次开发指南：替换速度场或 ODE 求解器

- **新增速度场**：继承 `BaseVelocityField`，注册到 `VELOCITY_FIELD_REGISTRY`，在 `configs/model/flow/` 添加 YAML 指定 `velocity_field.name`。
- **调整采样步数 / 假设数**：直接通过 Hydra 覆盖 `model.flow.num_scenarios=8 model.flow.ode_steps=4`（无需改代码），并用 `scripts/benchmark_modules.py` 检查端到端实时性预算。
- **相关测试**：`pytest -q tests/test_world_model_e2e.py tests/test_module_benchmarks.py`。
