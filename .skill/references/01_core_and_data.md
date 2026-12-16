# 模块 01：核心数据结构、几何工具与数据管线 (`core/` & `data/`)

## 1. 核心数据结构契约 (`topobelief/core/types.py`)

所有跨模块张量传递均使用 dataclass 强类型封装（约定 `B`=batch size, `T`=历史帧数, `H, W`=图像高宽, `S`=耦合流采样数, `H_p`=预测时域步数, `K`=候选机动数）：

| 数据类 | 关键字段 | 典型用途 |
| :--- | :--- | :--- |
| `ObservationHistory` | `rgb`, `depth`, `cam_poses`, `cam_intrinsics`, `observer_state`, `target_hist`, `target_valid`, `dynamic_mask` | 环境观测 → JEPA 场景编码器与证据聚合器 |
| `LatentContext` | `tokens`, `spatial_coords`, `feature_map`, `static_token_mask` | JEPA 编码器输出 → STC-Flow 条件输入 |
| `CoupledScenarios` | `scene_codes`, `target_trajs` | STC-Flow 联合采样输出 → 规划器分支评估 |
| `CurveQuery` | `ctrl_points`, `curve_type` | 轨迹/视线曲线查询 → 拓扑探针 |
| `ClearanceOutput` | `min_clearance`, `anchor_s`, `anchor_pts`, `cover_radius`, `anchor_clearances`, `confidence` | 拓扑探针输出（含认证安全下界与覆盖半径） |
| `CandidateManeuverSet` | `trajectories`, `velocities`, `yaws`, `effort_costs`, `corridor_ctrl`, `transition_cost` | 候选轨迹生成器输出 → 分支评估器 |
| `StrategicDecision` | `best_idx`, `scores`, `best_trajectory`, `best_yaw`, `diagnostics` | 顶层规划器输出 → 时间级联 MPC 执行器 |
| `ObstaclePrimitives` | `boxes`, `box_valid`, `cylinders`, `cyl_valid` | 解析几何障碍物（Box `(N,7)`, Cylinder `(N,5)`） |

## 2. 注册表机制 (`topobelief/core/registry.py`)

系统共维护 11 个全局注册表，Hydra 通过 `name` 字段动态实例化：

- `SCENE_ENCODER_REGISTRY`: `['rgb_scene_encoder', 'rgbd_scene_encoder']`
- `LATENT_PREDICTOR_REGISTRY`: `['view_conditioned_predictor']`
- `JEPA_LOSS_REGISTRY`: `['dense_jepa_loss']`
- `PRIVILEGED_TEACHER_REGISTRY`: `['privileged_scene_teacher']`
- `VELOCITY_FIELD_REGISTRY`: `['coupled_flow_transformer', 'factorized_flow_baseline']`
- `FLOW_MODEL_REGISTRY`: `['ot_cfm_coupled_flow']`
- `ANCHOR_SELECTOR_REGISTRY`: `['learned_anchor_selector', 'uniform_anchor_selector']`
- `CLEARANCE_PROBE_REGISTRY`: `['dense_voxel_decoder', 'lipschitz_curve_probe']`
- `ACTION_EXPERT_REGISTRY`: `['flow_action_expert']`
- `PLANNER_REGISTRY`: 14 个规划器（详见 `05_planner_mpc_and_baselines.md`）
- `EXECUTOR_REGISTRY`: `['decoupled_passthrough', 'temporal_cascaded_mpc']`

## 3. 几何原语 (`topobelief/core/geometry.py`)

- 提供 `SE(3)` 变换、像素反投影/投影、世界坐标系与局部锚点坐标系转换、Box/Cylinder 解析有符号距离场（SDF）及线段-障碍物最小间隙计算（用于 Stage 1 Teacher 与 Stage 3 Probe 真值监督）。
- **注意坐标系约定**：内部统一采用右手坐标系（ENU/世界系）；接入 AirSim（NED）等外部数据时，必须在适配器（如 `scripts/convert_tartanair.py` 或 `envs/airsim_env.py`）内完成坐标轴翻转，切勿污染 `geometry.py`。

## 4. 数据采集、存储与加载 (`topobelief/data/`)

### `.npz` 单条轨迹文件格式 (`collector.py` & `scripts/convert_tartanair.py`)
每条 episode 保存为独立 `.npz`，必须包含以下键名与形状：
- `cam_intrinsics`: `(3, 3)` 相机内参矩阵 $K$
- `boxes`: `(N_b, 7)` 盒状障碍物 `[cx, cy, cz, lx, ly, lz, yaw]`
- `cylinders`: `(N_c, 5)` 柱状障碍物 `[cx, cy, z_min, z_max, radius]`
- `rgb`: `(T, 3, H, W)` 归一化 RGB 图像
- `depth`: `(T, 1, H, W)` 深度图（米）
- `cam_poses`: `(T, 4, 4)` 相机到世界系位姿矩阵 $T_{WC}$
- `observer_states`: `(T, 9)` 观测无人机状态 `[x, y, z, vx, vy, vz, yaw, pitch, roll]`
- `target_states`: `(T, 7)` 目标状态 `[x, y, z, vx, vy, vz, yaw]`
- `target_valid`: `(T,)` 目标可见/有效掩码
- `dynamic_masks`: `(T, 1, H, W)` 动态目标掩码

### 数据集与采样器
- `TopoBeliefDataset` & `collate_topobelief_batch` (`dataset.py`)：从 `.npz` 切片滑窗样本，返回字典键 `history_ctx`, `history_fut`, `obstacles`, `delta_pose`, `delta_t`, `gt_target_trajs`。
- `QuerySampler` (`query_sampler.py`)：为 Stage 3 拓扑探针在线采样安全/碰撞混合曲线查询，并结合 `geometry.py` 生成解析间隙真值。

## 5. 二次开发示例：接入新外部数据集

1. 参照 `scripts/convert_tartanair.py` 编写转换脚本，将源数据的 RGB-D、相机位姿、内参转换到上述 `.npz` 键契约。
2. 若源数据不含真实动态目标，可通过 `convert_tartanair.py` 中的合成目标轨迹生成器在可行自由空间中注入分叉目标运动。
3. 使用 `tests/test_airsim_and_tartanair.py` 中的 `TopoBeliefDataset` 加载测试验证生成的 `.npz` 可被 `collate_topobelief_batch` 正常批处理。
