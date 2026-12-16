# 模块 05：规划器、时间级联 MPC 与 14 个基线 (`models/planner/` & `engine/online_pipeline.py`)

## 1. 模块文件清单

| 文件 | 核心类 | 作用 |
| :--- | :--- | :--- |
| `topobelief/models/planner/base.py` | `BasePlanner`, `BaseExecutor` | 战略规划器与底层执行器统一接口 |
| `topobelief/models/planner/candidate_gen.py` | `CandidateGenerator` | 生成多拓扑同伦类候选轨迹与偏航角序列 (`CandidateManeuverSet`) |
| `topobelief/models/planner/action_expert.py` | `FlowActionExpert` | 基于流匹配的轻量先验动作提议网络（`ACTION_EXPERT_REGISTRY`） |
| `topobelief/models/planner/branch_evaluator.py` | `NonAnticipativeBranchEvaluator` | **核心规划器**（Proposition 4 非预期信念期望/CVaR 分支评估，支持 `los_eval_stride` 加速） |
| `topobelief/models/planner/temporal_cascaded_mpc.py` | `TemporalCascadedMPCExecutor` | 高频实时跟踪 MPC 执行器（支持 RGB-D 与纯 RGB RTI 降级，~31–37ms） |
| `topobelief/models/planner/ablations.py` | 消融变体 | `open_loop`, `clairvoyant`, `pure_action_expert` 等消融策略 |
| `topobelief/models/planner/baselines.py` | 经典跟踪基线 | `myopic_pursuit`, `visibility_greedy`, `elastic_tracker_corridor`, `belta_belief_mpc` |
| `topobelief/models/planner/sota_baselines.py` | 近期 SOTA 基线 | `eva_tracker`, `peekaboo_wm`, `trackvla_pp`, `gc_vat` |
| `topobelief/models/planner/sota_baselines_extra.py` | 扩展 RL / WM 基线 | `occlusion_aware_rl`, `tdmpc2_world_model` |
| `topobelief/engine/online_pipeline.py` | `OnlineClosedLoopPipeline` | 串联 `WorldModel` + `Planner` + `Executor` 的在线闭环控制器 |

## 2. 全部 14 个已注册规划器 (`PLANNER_REGISTRY`)

Hydra 配置文件均位于 `configs/model/planner/<name>.yaml`：
- **本方法与消融**：`non_anticipative`（主方法 / `topo_unique.yaml`）、`open_loop`、`clairvoyant`（全知上界）、`pure_action_expert`
- **几何与经典基线**：`myopic_pursuit`、`visibility_greedy`、`elastic_tracker_corridor`、`belta_belief_mpc`
- **学习与世界模型 SOTA**：`eva_tracker`、`peekaboo_wm`、`trackvla_pp`、`gc_vat`、`occlusion_aware_rl`、`tdmpc2_world_model`

## 3. 关键工程机制

1. **Proposition 4 非预期因果评估 (`branch_evaluator.py`)**：
   - 对每条候选轨迹 $k \in \{1..K\}$，在全部 $S$ 个耦合未来场景上并行查询碰撞安全间隙与目标视线（LOS）可见性；
   - 通过 `los_eval_stride` 参数可控制沿时域采样步幅（默认 `1`，调大如 `2` 可按比例降低探针前向次数）；
   - 先跨场景 $s=1..S$ 计算风险敏感期望（CVaR / 加权均值），再选择最优候选索引 `best_idx`。
2. **时间级联双层控制 (`temporal_cascaded_mpc.py`)**：
   - 上层战略规划器输出最优拓扑走廊与参考轨迹 `StrategicDecision`；
   - 下层 `TemporalCascadedMPCExecutor` 在局部走廊约束内高频求解平滑控制指令；当深度丢失时自动切换至纯 RGB RTI 降级模式。

## 4. 二次开发指南：新增自定义规划器或基线

1. 在 `topobelief/models/planner/` 中继承 `BasePlanner`，使用 `@PLANNER_REGISTRY.register("my_planner")` 注册。
2. 实现 `plan(history, world_model, ...) -> StrategicDecision`，返回有效的 `best_idx`, `scores`, `best_trajectory`, `best_yaw`, `diagnostics`。
3. 在 `topobelief/models/planner/__init__.py` 导入该类，并在 `configs/model/planner/my_planner.yaml` 新增 Hydra 配置。
4. 运行 `pytest -q tests/test_proposition4.py tests/test_topo_unique.py tests/test_audit_fixes.py`，并通过 `python3 scripts/run_benchmark_suite.py` 一键纳入基准对比。
