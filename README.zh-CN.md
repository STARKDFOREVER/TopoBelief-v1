<div align="center">

<h1>TopoBelief</h1>
<h3>面向未知三维环境中策略性主动空中跟踪的预测式拓扑世界模型</h3>

<p>
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md"><b>中文文档</b></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.2+"/>
  <img src="https://img.shields.io/badge/Config-Hydra-89B8CD?style=flat-square" alt="Hydra"/>
  <img src="https://img.shields.io/badge/在线参数量-5.8M-0284C7?style=flat-square" alt="5.8M Online Params"/>
  <img src="https://img.shields.io/badge/控制频率-20--30%20Hz-0D9488?style=flat-square" alt="20-30 Hz"/>
  <img src="https://img.shields.io/badge/测试通过-47%2F47-16A34A?style=flat-square" alt="47 Tests Passing"/>
</p>

<p>
  <a href="#1-项目结构与开发导航">系统架构</a> &nbsp;·&nbsp;
  <a href="#3-快速开始与调试流程">快速开始</a> &nbsp;·&nbsp;
  <a href="#5-流水线总览">三阶段训练</a> &nbsp;·&nbsp;
  <a href="#9-基准套件table-2--table-3">基准评测</a> &nbsp;·&nbsp;
  <a href="#14-仿真后端与-ros-集成">仿真与 ROS1</a> &nbsp;·&nbsp;
  <a href="#15-matlab-导出与分析">MATLAB 导出</a>
</p>

<img src="assets/hero_banner.jpg" alt="TopoBelief 概念横幅" width="100%" />

</div>

> [!TIP]
> **TopoBelief** 是一套模块化、自包含的**世界-动作模型（WAM）**研究代码库，面向未知三维复杂环境中的 6-DoF 主动空中目标跟踪。从四类场景离线数据采集、解耦三阶段训练、20–30 Hz 有状态在线规划器（Algorithm 1），到 Table 2/3 基线与消融矩阵、Webots DAT / AirSim / ROS1 仿真后端以及 MATLAB `.mat` 数据导出，全部可通过一个 `Makefile` 零外部日志依赖运行。

## 初步实验效果（严格无泄漏 CPU 基准）

> 以下结果基于当前 `main` 分支在**严格无泄漏协议**下实测：按完整 Episode 划分训练/验证集（51 条训练 / 9 条完全未见验证，64×64，`stc_shortcut_flow`，$S=4$，$M_{\mathrm{ode}}=2$，纯 CPU）、**12 组完全未见过的闭环测试场景**（`eval.seed_offset=10000`，4 类遮挡拓扑 × 3 组随机种子 × 55 步 = 660 步）、**遮挡态严格零泄漏**（遮挡时相机仅按指令/上一可见偏航朝向且 `target_hist` 置零），并**关闭环境特权安全滤波器**（`use_privileged_safety_filter=false`）以真实暴露各规划器的碰撞率。完整数据见 [`doc/experiment_results_v1.md`](doc/experiment_results_v1.md)。

| 规划策略 | TSR (%) ↑ | 总体 VR (%) ↑ | CR（碰撞率 %）↓ | ART (s) ↓ | CPU 延迟 (ms) ↓ | 在线 MAE (m) ↓ | 在线 ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TopoBelief (Ours, 双频 `stride=4`)** | **100.00** | 90.45 | **0.00** | 0.36 | `59.15` | **0.2838** | **0.0373** |
| Open-Loop 消融（双频 `stride=4`） | **100.00** | 91.97 | **0.00** | 0.36 | `44.75` | 0.2842 | 0.0419 |
| BelTA-Belief-MPC（双频 `stride=4`） | 91.67 | 94.39 | 8.33 | **0.24** | `54.82` | 0.3438 | 0.0383 |
| EVA-Tracker | 91.67 | **95.45** | 8.33 | 0.40 | `155.51` | 0.4033 | 0.0409 |
| Myopic Pursuit | 66.67 | 80.45 | 33.33 | 0.35 | **`27.35`** | 0.3854 | 0.1641 |
| Visibility Greedy | 50.00 | 70.00 | 25.00 | 1.36 | `42.20` | 0.4707 | 0.2465 |
| Elastic-Tracker | 33.33 | 82.88 | 50.00 | 0.40 | `99.54` | 0.3781 | 0.1544 |

- **无特权安全兜底下的零碰撞优势**：关闭特权安全滤波后，所有外部基线均发生碰撞（CR `8.33%–50.00%`），**仅 TopoBelief 实现 100.0% TSR 与 0.0% 碰撞率**，同时纯 CPU 延迟仅 `59.15 ms`（比 EVA-Tracker 快 2.6 倍）。
- **离线验证与在线未见场景零泛化落差**：Stage 3 未见验证集 `los_mae = 0.2978 m`、`ECE = 0.0371`，与 12 组未见闭环场景的在线 `MAE = 0.2838 m`、`ECE = 0.0373`（7 种规划器双项最优）高度一致，证明无过拟合与数据泄漏。
- **数学不变量与双频滚动提速**：单模块基准 8/8 通过（`prop2_max_lip_norm = 0.0469 <= 1`、`out_of_fov_ctx_leak = 0.0`、JEPA `cos_sim = 0.9987`）；双频事件触发滚动规划（`replan_stride=4`，阈值 `1.50 m`）将 CPU 平均单步延迟从 `180.62 ms` 降至 **`42.50 ms`（~23.5 Hz，提速 4.25×）**。

## 1. 项目结构与开发导航

<p align="center">
  <img src="assets/architecture_overview.png" alt="TopoBelief 系统架构总览" width="100%" />
</p>

- **默认架构（约 5.8M 在线参数）**：纯 RGB + SE(3) Plücker 三维射线 JEPA（`rgb_scene_encoder`，
  `embed_dim=128`，可直接对接标准 ViT / V-JEPA 2 / DINOv2），配合
  `TriStateEvidenceAggregator(use_depth=false)`。
- **解耦的深度先验消融**：切换到 `model/probe=lipschitz_depth_prior`（或 `model.probe.evidence.use_depth=true`），
  即可在保持 JEPA 纯 RGB 的前提下，定量测量引入机载度量深度先验（`Free/Surface/Unknown`）带来的增益。
  `make debug` 会打印精确的在线参数量（默认配置为 `5,800,527`，不含特权教师）。

```text
TopoBelief/
├── Makefile                          # 一条命令完成 test / debug / smoke / train-all / benchmark / clean
├── pyproject.toml                    # 包元信息 + torch/torchcfm/POT/Hydra 依赖
├── configs/                          # Hydra 配置，把论文 Table 1-3 映射到具体组件
│   ├── config.yaml                   # 根配置：seed、device、data、checkpoints、online、log_dir
│   ├── model/{jepa,flow,probe,planner}/
│   ├── train/{stage1_teacher,stage2_world_flow,stage3_probe}.yaml
│   └── eval/{dat_bench,airsim_bifurcation}.yaml
├── topobelief/
│   ├── core/                         # 张量契约（types.py）、组件注册表、解析式 SDF 与几何工具
│   │   ├── types.py                  # ObservationHistory / LatentContext / CoupledScenarios / CurveQuery ...
│   │   ├── geometry.py               # SE(3) 工具、Plücker 反投影、曲线求值、box/cylinder SDF
│   │   └── registry.py               # 11 个 name->class 注册表，由 Hydra DictConfig 解析构建
│   ├── models/
│   │   ├── world_model.py            # 统一的 TopoBeliefWorldModel 主干（Stage 1-3 + 在线）
│   │   ├── jepa/                     # [4.1] 纯 RGB + Plücker 射线 JEPA（V-JEPA 2 / DINOv2/3 适配 + LoRA）
│   │   ├── flow/                     # [4.2] 目标条件化 STC-Flow（torchcfm OT/SB/I-CFM）
│   │   ├── probe/                    # [4.3] 可学习锚点 + RGB/深度解耦证据 + 1-Lipschitz 探针
│   │   └── planner/                  # [4.4] 非预知分支规划器、Action Expert、UNIQUE 执行器、
│   │                                 #       Table 2 SOTA 基线 & Table 3 消融
│   ├── envs/                         # 统一 BaseTrackingEnv：4 类三维场景、AirSim、
│   │                                 #   Webots DAT、Elastic-Tracker ROS
│   ├── data/                         # 离线 .npz episode 采集器、临界相切查询采样器、Dataset
│   ├── engine/                       # BaseStageTrainer（JSONL 日志、NaN 守卫、验证循环）+ Stage 1-3 + OnlinePipeline
│   ├── ros_bridge/                   # 20-30 Hz ROS1 节点与消息转换
│   └── utils/                        # seed_everything、ExperimentLogger、原子化 checkpoint、诊断
├── third_party/
│   ├── README.md                     # 上游仓库放置说明（Elastic-Tracker / V-JEPA 2 / Eva-Tracker）
│   └── elastic_tracker_patch/        # 最小侵入的 C++ 安全桥接 + ROS1 launch + 启动脚本
├── sim/
│   ├── airsim/                       # AirSim settings.json、示例障碍物图、连通性自检与实验启动脚本
│   └── webots/                       # Webots DAT 世界（.wbt）+ supervisor 控制器（TCP 服务，端口 5556）
├── matlab/                           # MATLAB 实验驱动 + 论文级绘图与分析脚本
├── scripts/
│   ├── debug_pipeline.py             # 一条命令完成张量契约、阶段冻结、Lipschitz 与延迟审计
│   ├── collect_data.py               # Stage 0：4 类场景离线 episode 采集
│   ├── train_stage{1,2,3}.py         # 解耦三阶段训练，含 train/val 划分与 JSONL 日志
│   ├── eval_closed_loop.py           # 闭环评测（分场景指标 + 可选轨迹 trace 导出）
│   ├── run_benchmark_suite.py        # 自动化的 Table 2 + Table 3 实验矩阵（JSON/CSV/Markdown）
│   ├── benchmark_modules.py          # 逐模块延迟/数值有限性/参数量基准（8 个模块）
│   ├── train_sota_baselines.py       # 训练可学习基线（TD-MPC2 / PPO-RL / GC-VAT / TrackVLA++）
│   ├── export_paper_tables.py        # 多种子聚合 -> summary.csv/md + LaTeX 表格
│   ├── convert_tartanair.py          # TartanAir/V2 RGB-D + NED 位姿 -> TopoBelief .npz 离线数据
│   └── export_matlab_dataset.py      # 评测 JSON + traces -> 结构化 .mat
├── logs/                             # 各阶段 JSONL 指标流（训练时生成）
└── tests/                            # 单元测试与端到端集成测试（pytest）
```

### 方法总览

| 论文章节 | 模块 | 配置组 | 注册表键名 |
| :--- | :--- | :--- | :--- |
| §4.1 场景编码器 | `DenseRGBDJEPA`（抗坍缩、视角条件化） | `model/jepa` | `rgb_scene_encoder`、`view_conditioned_predictor`、`dense_jepa_loss` |
| §4.2 未来推演 | `OTCFMCoupledFlow`（场景-轨迹耦合流匹配） | `model/flow` | `ot_cfm_coupled_flow`、`coupled_flow_transformer` |
| §4.3 拓扑探针 | `LipschitzCurveProbe` + `LearnedAnchorSelector` | `model/probe` | `lipschitz_curve_probe`、`learned_anchor_selector` |
| §4.4 策略规划器 | `NonAnticipativeBranchEvaluator` + 可选 Action Expert + 执行器 | `model/planner` | `non_anticipative`、`flow_action_expert`、`temporal_cascaded_mpc` |
| Algorithm 1 | `TopoBeliefOnlinePipeline`（有状态滚动时域） | `online.*` | — |

## 2. 安装

环境要求：**Python >= 3.10**，PyTorch >= 2.2。强烈建议使用 CUDA GPU 训练；当
`torch.cuda.is_available()` 为 False 时，所有脚本会自动回退到 CPU。

```bash
# 基础安装（可编辑模式）
pip install -e .

# 可选：上游主干适配（基于 timm 的 V-JEPA 2 / DINOv2/3 加载）
pip install -e ".[vision]"

# 可选：测试与 lint 工具
pip install -e ".[dev]"
```

声明的运行时依赖：`torch`、`torchvision`、`torchcfm`、`POT`、`hydra-core`、`omegaconf`、`numpy`、
`scipy`、`einops`、`tqdm`。除此之外无需其他依赖 —— 日志基于 JSONL（不依赖 wandb/TensorBoard）。

所有命令请**在仓库根目录执行**（Hydra 以各脚本为基准解析 `config_path="../configs"`，而
`data.dir`、`checkpoints.*`、`log_dir`、`outputs/*` 等路径均相对于当前工作目录）。

`scripts/` 下全部 CLI 脚本均已内置仓库根目录 `sys.path` 保护（`Makefile` 亦自动导出 `PYTHONPATH`），在仓库根目录直接运行即可，无需手动添加 `PYTHONPATH=.`。

## 3. 快速开始与调试流程

```bash
# 1. 运行单元测试与端到端集成测试（形状、纯 RGB 不变性、1-Lipschitz 命题 2、命题 4、
#    阶段冻结、AirSim/Webots mock、MATLAB 导出、逐模块基准）
make test

# 2. 一条命令运行开发者诊断审计（各阶段可训练参数、延迟分解、||grad F||）
make debug DEVICE=cpu

# 3. 运行完整端到端冒烟测试（Stage 0 -> 1 -> 2 -> 3 -> 完整基准表）
#    默认在 synthetic 后端运行（可通过 ENV_TYPE=webots_dat 切换）
make smoke DEVICE=cpu
```

`make smoke` 会刻意覆盖为极小/极快配置：`img_height=img_width=64`、`train.epochs=3`、
`batch_size=4`、`num_workers=0`、`collect_steps=20`、`num_collect_episodes=8`、
`--episodes 4 --steps 25 --ode-steps 2`，输出到 `data/smoke_episodes/`、`checkpoints/smoke_*.pt`
与 `results/smoke_suite/`。

> 冒烟测试最后一步调用 `run_benchmark_suite.py`，它既需要 `PYTHONPATH=.`，其默认的
> `eval=dat_bench` 又会选中 `env_type=webots_dat`。若没有运行中的 Webots 世界，请手动执行该步：
> `PYTHONPATH=. python3 scripts/run_benchmark_suite.py ... --extra-override eval.env_type=synthetic`
> （见 §14）；`PYTHONPATH=. make smoke` 只能解决导入问题这一半。

## 4. 完整训练与论文基准矩阵（GPU）

```bash
# 顺序训练三个阶段（日志写入 logs/stage*_metrics.jsonl）
make train-all

# 运行 Table 2 基线 + Table 3 完整消融矩阵（导出 summary.json、summary.csv、summary.md）
PYTHONPATH=. make benchmark DEVICE=cuda
```

`make train-all` 使用 `configs/config.yaml` 的默认值（`data/episodes`、`checkpoints/*.pt`）。
如需控制数据集位置、图像尺寸或 epoch 数，请改用 §6 与 §7 中的显式命令。

## 5. 流水线总览

<p align="center">
  <img src="assets/training_pipeline.png" alt="解耦三阶段训练与部署流水线" width="100%" />
</p>

```text
Stage 0  Synthetic / AirSim / Webots DAT 采集  ->  data/episodes/episode_000XX.npz
   |
Stage 1  特权教师 T_eta + 基础探针 F_psi（oracle 几何监督）        -> stage1_teacher.pt
   |
Stage 2  冻结 T_eta；训练 JEPA + 耦合 STC-Flow（可选 Action Expert） -> stage2_world_flow.pt
   |
Stage 3  移除 T_eta；在 flow 采样上微调探针；标定 (T_temp, rho_det)  -> stage3_probe.pt
   |
Online   TopoBeliefOnlinePipeline.step(history) -> StrategicDecision + 分阶段耗时（20-30 Hz）
```

各阶段的冻结/移除规则由 `TopoBeliefWorldModel.configure_stage(stage)` 强制实施
（`topobelief/models/world_model.py`）：

| 阶段 | Teacher | JEPA | STC-Flow | Probe | Action Expert | 说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `1` | 训练 | 冻结 | 冻结 | 训练 | 冻结 | `include_teacher=True, include_evidence=False` |
| `2` | 冻结 | 训练 | 训练 | 冻结 | 训练（若已配置） | 教师权重从 `checkpoints.stage1` 载入 |
| `3` | **移除** | 冻结 | 冻结 | 训练 | 冻结 | 从 Stage 1 探针热启动（`strict=False`） |
| `online` | **移除** | eval | eval | eval | eval | 所有参数 `requires_grad=False` |

## 6. Stage 0 —— 离线数据采集

<p align="center">
  <img src="assets/archetypes_scenarios.png" alt="四类三维主动跟踪与遮挡基准场景" width="100%" />
</p>

`scripts/collect_data.py` 驱动一个“抢占有利视角”的专家探索策略，在四类拓扑遮挡场景
（`t_junction_bifurcation`、`pillar_forest`、`corner_l_occlusion`、`vertical_overpass`）中同时产生被遮挡与
清晰可见的视角；场景按 episode 序号轮转。

```bash
# 内置球面追踪仿真器（默认，无需任何外部依赖）
python3 scripts/collect_data.py data.dir=data/episodes num_collect_episodes=60 collect_steps=40

# AirSim / Unreal（需要运行中的 RPC 服务；离线调试可加 eval.airsim.mock_mode=true）
python3 scripts/collect_data.py collect_env=airsim eval=airsim_bifurcation \
    data.dir=data/airsim_episodes num_collect_episodes=120

# Webots DAT 世界（先打开 sim/webots/worlds/topobelief_dat_urban.wbt；socket 127.0.0.1:5556）
python3 scripts/collect_data.py collect_env=webots_dat eval=dat_bench \
    data.dir=data/webots_dat_episodes num_collect_episodes=120
```

仅用于采集的键（不在 `configs/config.yaml` 中，通过 `cfg.get` 读取）：

| 键 | 默认值 | 含义 |
| :--- | :---: | :--- |
| `collect_env` | `synthetic` | `synthetic` \| `airsim` \| `webots_dat` |
| `num_collect_episodes` | `60` | 写入的 episode 数 |
| `collect_steps` | `40` | 每个 episode 的步数 |
| `collect_dt` | `0.15` | 采集时间步长（秒） |

### Episode 归档结构（`episode_000XX.npz`）

| 数组 | 形状 | 说明 |
| :--- | :--- | :--- |
| `rgb` | `[T, 3, H, W]` | Float32 RGB，取值 `[0, 1]` |
| `depth` | `[T, 1, H, W]` | 度量深度（米） |
| `cam_poses` | `[T, 4, 4]` | 相机到世界的外参 `T_WC` |
| `cam_intrinsics` | `[3, 3]` | 针孔相机内参 `K` |
| `observer_states` | `[T, 9]` | `(p^O, v^O, euler)` |
| `target_states` | `[T, 7]` | `(p^T, v^T, yaw)` |
| `target_valid` | `[T]` | 可见性掩码（`y_t != empty`） |
| `dynamic_masks` | `[T, 1, H, W]` | 动态目标掩码 `M` |
| `boxes` | `[M_b, 7]` | `(cx, cy, cz, hx, hy, hz, yaw)` |
| `cylinders` | `[M_c, 5]` | `(cx, cy, cz, radius, half_height)` |

`TopoBeliefDataset` 以 `history_len` 帧历史窗口加上 `jepa_stride` 步的未来帧滑动取样，每个样本返回
`{history_ctx, history_fut, obstacles, delta_pose, delta_t, gt_target_trajs[H,6]}`
（`gt_target_trajs` 为从 `t+1` 开始、长度为 `future_horizon` 的未来目标状态序列）。

## 7. Stage 1–3 —— 训练

```bash
# Stage 1：特权教师 + 探针（通过临界相切 LOS/corridor 查询做 oracle SDF 监督）
python3 scripts/train_stage1.py train=stage1_teacher device=cuda data.dir=data/episodes

# Stage 2：JEPA + STC-Flow（教师冻结，并从 checkpoints.stage1 载入）
python3 scripts/train_stage2.py train=stage2_world_flow device=cuda data.dir=data/episodes

# Stage 3：在推演场景上微调探针 + 温度/检测标定
python3 scripts/train_stage3.py train=stage3_probe device=cuda data.dir=data/episodes
```

三个阶段共同点：15% 验证集划分（`random_split`，带随机种子）、AdamW + 余弦退火
（`CosineAnnealingLR(T_max=epochs)`）、通过 `assert_finite` 做 NaN 守卫，以及按验证集 `loss_total`
选择最佳 checkpoint。

### 训练超参数

| 键 | Stage 1 | Stage 2 | Stage 3 |
| :--- | :---: | :---: | :---: |
| `train.epochs` | 50 | 100 | 50 |
| `train.lr` | `3.0e-4` | `2.0e-4` | `1.0e-4` |
| `train.weight_decay` | `1.0e-4` | `1.0e-4` | `1.0e-4` |
| `train.alpha_geo` | 0.5 | — | 0.5 |
| `train.alpha_event` | 0.0 | — | 0.5 |
| `train.huber_delta` | 0.2 | — | 0.2 |
| `train.w_crit` / `train.w_cover` | 0.2 / 0.05 | — | 0.2 / 0.05 |
| `train.num_los_queries` / `num_corridor_queries` | 16 / 8 | — | — |
| `train.lambda_fm` | — | 1.0 | — |
| `train.num_scenarios` / `ode_steps` | — | — | 8 / 4 |
| `train.calibration_steps` | — | — | 50 |

损失组成（`topobelief/models/probe/topo_losses.py`）：`TopoLoss` 组合了 `ClearanceCoverLoss`
（`w_cover` / `w_crit`）、`GeometricConsistencyLoss`（`alpha_geo`、`huber_delta`）与
`RightCensoredHazardLoss`（`alpha_event`）；Stage 2 额外加入流匹配损失权重 `lambda_fm`。

### Checkpoint 内容

| 文件 | 键 |
| :--- | :--- |
| `checkpoints/stage1_teacher.pt` | `teacher`、`probe`，以及 `epoch`、`metrics` |
| `checkpoints/stage2_world_flow.pt` | `jepa`、`flow`、（配置时）`action_expert`，以及 `epoch`、`metrics` |
| `checkpoints/stage3_probe.pt` | `probe`、`calibration{T_temp, rho_det}`，以及 `epoch`、`metrics` |

保存过程是原子的（先写 `*.tmp` 再 `replace`），实现在 `topobelief/utils/checkpoint.py`。

### JSONL 指标流

`logs/<stage>_metrics.jsonl`，每个 epoch/split 一行：

```json
{"stage": "stage1_teacher", "split": "train", "step": 128, "elapsed_s": 12.4,
 "epoch": 3, "topo/l_huber": 0.2111, "topo/l_crit": 0.0342, "topo/l_cover": 0.8810,
 "topo/l_conf": 0.1023, "topo/total": 0.4021, "loss_total": 0.4123,
 "loss_corridor": 0.1902, "los_mae": 0.1735, "lr": 0.000291}
```

损失项带命名空间（`topo/*`），各训练器再附加自己的聚合量（`loss_total`、`loss_corridor`、`los_mae` 等）。
控制台输出做了节流（首个/最后 epoch 以及每 `epochs // 5`），但 JSONL 文件始终记录全部内容 —— 可直接用
`pandas.read_json(..., lines=True)` 绘图。

## 8. 闭环评测

<p align="center">
  <img src="assets/closed_loop_rollout.png" alt="闭环主动跟踪轨迹与视线裕度曲线" width="100%" />
</p>

```bash
# 内置仿真器（默认 eval 配置为 dat_bench，因此需覆盖 env_type）
PYTHONPATH=. python3 scripts/eval_closed_loop.py eval.env_type=synthetic eval.num_episodes=20 eval.episode_steps=80

# Webots DAT / AirSim（mock 模式可在无仿真器时离线调试）
PYTHONPATH=. python3 scripts/eval_closed_loop.py eval=dat_bench model/planner=topo_unique
PYTHONPATH=. python3 scripts/eval_closed_loop.py eval=airsim_bifurcation eval.airsim.mock_mode=true

# 导出逐步 trace 用于失败案例分析
PYTHONPATH=. python3 scripts/eval_closed_loop.py eval.save_traces=true
```

输出：`eval.output_json`（汇总，含 `per_scenario` 分场景结果）、`eval.save_traces=true` 时的
`<stem>_traces.json`，以及设置了 `eval.output_mat` 时的 `.mat` 文件。

### 指标定义

| 指标 | 定义（实现于 `scripts/eval_closed_loop.py`） |
| :--- | :--- |
| **TSR** ↑ | 无碰撞**且**可见步数 ≥ `eval.tsr_vis_ratio`（默认 0.6）× `episode_steps` 的 episode 比例 |
| **VR** ↑ | 可见步数 / 总步数 |
| **ART**（秒）↓ | 平均重捕延迟：每次恢复可见时记录的 `lost_steps × dt` |
| **CR** ↓ | 发生碰撞的 episode 数 / `eval.num_episodes` |
| **Latency（ms）** ↓ | `pipeline.step(...)` 的实际耗时 `total_ms` 均值 |
| **MAE（米）** ↓ | 预测 LOS 间隙与真值 LOS 间隙的平均绝对误差 |
| **ECE** ↓ | 可见性概率 `sigmoid(6 · m̂)` 与 `is_visible` 的 10-bin 期望校准误差 |
| **Mean_DAT_Reward** | DAT 风格跟踪奖励均值（仅 Webots DAT 环境） |

逐步的流水线耗时（`jepa_ms`、`flow_ms`、`cand_ms`、`plan_ms`、`exec_ms`、`total_ms`、
`occluded_steps`、`effective_hysteresis_weight`）也会写入每条 trace 记录。

### 单变体 Hydra 覆盖

```bash
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/probe=lipschitz_depth_prior   # 消融：+ 机载深度先验
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/planner=myopic_pursuit
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/flow=factorized_flow
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/probe=uniform_anchor
PYTHONPATH=. python3 scripts/eval_closed_loop.py model.probe.use_spectral_norm=false train.alpha_geo=0.0
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/planner=topo_unique           # 流式 Action Expert + 级联 MPC
```

## 9. 基准套件（Table 2 + Table 3）

```bash
PYTHONPATH=. python3 scripts/run_benchmark_suite.py --device cuda --episodes 20 --steps 80 \
    --num-scenarios 16 --ode-steps 4 --out-dir results/benchmark_suite
```

| 参数 | 默认值 | 含义 |
| :--- | :---: | :--- |
| `--episodes` / `--steps` | 8 / 40 | 每个变体的 episode 数与每 episode 步数 |
| `--device` | `cpu` | `cpu` 或 `cuda` |
| `--num-scenarios` / `--ode-steps` | 8 / 2 | 在线 STC-Flow 采样预算 |
| `--env-type` | `synthetic` | `synthetic` \| `airsim` \| `webots_dat` \| `elastic_ros` |
| `--export-mat` | 关闭 | 额外导出每个变体的 `.mat` 与 `benchmark_suite_all.mat` |
| `--extra-override` | — | 可重复的原始 Hydra 覆盖，追加到每个变体 |

套件用 Hydra 的 `compose()` 逐个组合变体，复用与单次评测相同的 `evaluate_config()`，并写出
`summary.json`、`summary.csv`、`summary.md`（Markdown 表格），以及每个变体一份 `<variant>.json`。
覆盖的变体（`BENCHMARK_MATRIX`）：

| 分组 | 变体 |
| :--- | :--- |
| 本文方法 | `TopoBelief v1 (Discrete Primitives)`、`Topo-UNIQUE v2`（`model/planner=topo_unique`） |
| 弱基线 | `myopic_pursuit`、`visibility_greedy` |
| SOTA（Table 2） | `elastic_tracker`、`tdmpc2_world_model`、`occlusion_aware_rl`、`eva_tracker`、`belta_belief_mpc`、`gc_vat`、`trackvla_pp`、`peekaboo_wm` |
| 消融（Table 3） | `factorized_flow`、`uniform_anchor`、去 1-Lipschitz/`alpha_geo`、`clairvoyant`、`open_loop`、`no_gauss_reg`、`lipschitz_depth_prior`、`pure_action_expert`、`dense_voxel_decoder` |

### 多种子 LaTeX 表格

```bash
python3 scripts/export_paper_tables.py --eval-dir results/benchmark_suite --out-dir results/tables
# 可选：--show-std 在 LaTeX 中输出 ±std（需要每个变体的多次随机种子运行）
```

写出 `summary.json`、`summary.csv`、`summary.md`、`table1_main.tex`、`table2_scenarios.tex`、
`table3_ablation.tex`。

## 10. 逐模块基准

<p align="center">
  <img src="assets/benchmark_dashboard.png" alt="TopoBelief 逐模块参数分布与 CPU 延迟基准" width="100%" />
</p>

```bash
python3 scripts/benchmark_modules.py --device cpu --planner topo_unique \
    --modules all --num-scenarios 6 --ode-steps 2 --runs 3 --output-json results/modules.json
```

对 `jepa, teacher, flow, evidence, probe, candidates, planner, executor` 八个模块分别报告：状态
（`PASS`/`WARN`）、参数量、中位延迟（`warmup`/`runs` 重复测量）、数值有限性、Lipschitz 界健壮性，
以及执行器在 RGB-D 与纯 RGB 两种输入下的加速度/角速率平滑性约束。可选 `--stage{1,2,3}-ckpt` 加载训练
权重；不提供时基于随机初始化运行。

## 11. 训练可学习的 SOTA 基线

```bash
python3 scripts/train_sota_baselines.py --algo tdmpc2 --out checkpoints/tdmpc2.pt --device cuda
python3 scripts/train_sota_baselines.py --algo ppo_rl --out checkpoints/ppo_rl.pt --device cuda
python3 scripts/train_sota_baselines.py --algo gc_vat --out checkpoints/gc_vat.pt --device cuda
python3 scripts/train_sota_baselines.py --algo trackvla_pp --out checkpoints/trackvla_pp.pt --device cuda
```

通用参数：`--episodes`、`--episode-steps`、`--batch-size`、`--updates-per-ep`、`--lr`、`--dt`、`--seed`、
`--env-type {synthetic,airsim,webots_dat}`，以及 `--airsim-*` / `--webots-*` 连接参数。随后把对应规划器
配置指向该 checkpoint：

```bash
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/planner=tdmpc2_world_model \
    model.planner.checkpoint_path=checkpoints/tdmpc2.pt
```

## 12. 配置参考

根配置（`configs/config.yaml`）为每个组选择一个文件；任意叶子节点都可在命令行覆盖
（`group=name` 替换整个文件，`a.b.c=value` 修改单个叶子）。

| 键 | 默认值 | 含义 |
| :--- | :---: | :--- |
| `seed` | 42 | 全局随机种子（`seed_everything`） |
| `device` | `cuda` | 请求的设备；不可用时自动回退 CPU |
| `data.dir` | `data/episodes` | Episode 目录 |
| `data.history_len` | 4 | 历史帧数 `T` |
| `data.future_horizon` | 12 | 预测时域 `H` |
| `data.img_height` / `img_width` | 128 / 128 | 观测分辨率 |
| `data.max_boxes` / `max_cylinders` | 16 / 8 | 几何基元 padding 上限 |
| `data.batch_size` / `num_workers` | 8 / 4 | DataLoader 设置 |
| `checkpoints.stage1/2/3` | `checkpoints/*.pt` | Checkpoint 路径 |
| `online.num_scenarios` | 16 | 联合采样场景数 `S` |
| `online.ode_steps` | 4 | 流 ODE 积分步数 |
| `online.rate_hz` | 25.0 | ROS 发布/推进频率目标 |
| `log_dir` | `logs` | JSONL 指标目录 |

评测键（`configs/eval/*.yaml` 加上 `.get` 默认值）：

| 键 | `dat_bench` | `airsim_bifurcation` | 含义 |
| :--- | :---: | :---: | :--- |
| `env_type` | `webots_dat` | `airsim` | `synthetic` \| `airsim` \| `webots_dat` \| `elastic_ros` |
| `num_episodes` / `episode_steps` | 50 / 100 | 30 / 120 | 评测预算 |
| `dt` | 0.08 | 0.1 | 控制时间步长 |
| `occluded_threshold`（米） | 0.05 | 0.05 | LOS 间隙低于该值即视为被遮挡 |
| `collision_radius`（米） | 0.35 | 0.35 | 碰撞球半径（同时决定安全裕度） |
| `save_traces` | true | true | 是否导出逐步 trace |
| `output_json` / `output_mat` | `outputs/*` | `outputs/*` | 结果输出路径 |
| `tsr_vis_ratio` | 0.6（隐式） | 0.6（隐式） | TSR 判定所需的可见比例 |
| `scenario_types` | 全部 4 类（隐式） | 全部 4 类（隐式） | 场景子集 |

### 模型配置组

| 组 | 文件 | 关键选项 |
| :--- | :--- | :--- |
| `model/jepa` | `dense_rgbd_jepa`（默认）、`no_gauss_reg`、`vjepa2_lora`、`dinov3_lora` | `encoder.backbone`（`builtin_vit`\|`vjepa2`\|`dinov3`\|`dino_wm`）、`backbone_variant`、`embed_dim=128`、`patch_size=16`、`freeze_backbone`、`finetune_mode`（`freeze`\|`lora`\|`last_k`\|`full`）、`lora_rank`/`lora_alpha`、`loss.beta_reg`、`ema_decay=0.996` |
| `model/flow` | `stc_flow`（默认）、`stc_flow_large_teacher`、`factorized_flow` | `velocity_field`（`coupled_flow_transformer` \| `factorized_flow_baseline`）、`ot_cfm.solver`（`heun`）、`sigma`、`scene_loss_weight`、`traj_loss_weight`、`horizon=12` |
| `model/probe` | `lipschitz_learned_anchor`（默认）、`lipschitz_depth_prior`、`uniform_anchor`、`dense_voxel_decoder` | `anchor_selector`（`learned_anchor_selector` \| `uniform_anchor_selector`）、`evidence.use_depth`、`evidence.surface_tol`、`evidence.max_depth`、`use_spectral_norm`、`softmin_beta`（训练期 soft-min 温度；推理期使用硬最小值） |
| `model/planner` | `non_anticipative`（默认）、`topo_unique`、`myopic_pursuit`、`visibility_greedy`、`elastic_tracker`、`eva_tracker`、`belta_belief_mpc`、`gc_vat`、`trackvla_pp`、`tdmpc2_world_model`、`occlusion_aware_rl`、`peekaboo_wm`、`clairvoyant`、`open_loop`、`pure_action_expert` | `num_obs_branches`、`split_step`、`delta_safe`、`obs_temp`、`rho_det`、`visibility_temp`、`corridor_weight`、`effort_weight`、`switch_weight`、`discount_gamma`；神经网络基线额外有 `checkpoint_path` |
| `train` | `stage1_teacher`、`stage2_world_flow`、`stage3_probe` | 见 §7 |
| `eval` | `dat_bench`、`airsim_bifurcation` | 见上表 |

`model/planner=topo_unique` 在默认规划器之上嵌套了 `action_expert`（`flow_action_expert`，8 个提案，
`ode_steps=2`）与 `executor: temporal_cascaded_mpc`
（`n_hf=3, dt_hf=0.05, n_lf=3, dt_lf=0.25, a_max=6.0, omega_max=3.0, embed_topo_tail=true`）。

### 组件注册表

| 注册表 | 已注册名称 |
| :--- | :--- |
| `SCENE_ENCODER_REGISTRY` | `rgb_scene_encoder`、`rgbd_scene_encoder` |
| `LATENT_PREDICTOR_REGISTRY` | `view_conditioned_predictor` |
| `JEPA_LOSS_REGISTRY` | `dense_jepa_loss` |
| `PRIVILEGED_TEACHER_REGISTRY` | `privileged_scene_teacher` |
| `VELOCITY_FIELD_REGISTRY` | `coupled_flow_transformer`、`factorized_flow_baseline` |
| `FLOW_MODEL_REGISTRY` | `ot_cfm_coupled_flow` |
| `ANCHOR_SELECTOR_REGISTRY` | `learned_anchor_selector`、`uniform_anchor_selector` |
| `CLEARANCE_PROBE_REGISTRY` | `lipschitz_curve_probe`、`dense_voxel_decoder` |
| `PLANNER_REGISTRY` | `non_anticipative`、`clairvoyant`、`open_loop`、`myopic_pursuit`、`visibility_greedy`、`elastic_tracker_corridor`、`tdmpc2_world_model`、`occlusion_aware_rl`、`eva_tracker`、`belta_belief_mpc`、`gc_vat`、`trackvla_pp`、`peekaboo_wm`、`pure_action_expert` |
| `ACTION_EXPERT_REGISTRY` | `flow_action_expert` |
| `EXECUTOR_REGISTRY` | `decoupled_passthrough`、`temporal_cascaded_mpc` |

新增组件的流程：在 `models/<group>/base.py` 中实现抽象基类，用
`@<name>_REGISTRY.register("<key>")` 注册，并把配置里的 `name` 指向 `<key>`；同时从包的
`__init__.py` 导入它，确保在 `TopoBeliefWorldModel.from_config` 执行前注册表已填充。

## 13. 张量契约

<p align="center">
  <img src="assets/topological_probe_theory.png" alt="理论保障：1-Lipschitz 曲线证书与非预知分支规划" width="100%" />
</p>

`topobelief/core/types.py` 是唯一事实来源（`B` 批量、`T` 历史、`S` 场景、`K` 候选、`H` 时域、
`N` 锚点、`Q` 查询、`P` 控制点）：

| 数据类 | 字段 |
| :--- | :--- |
| `ObservationHistory` | `rgb[B,T,3,H,W]`、`depth[B,T,1,H,W]`、`cam_poses[B,T,4,4]`、`cam_intrinsics[B,3,3]`、`observer_state[B,9]`、`target_hist[B,T,7]`、`target_valid[B,T]`、`dynamic_mask[B,T,1,H,W]` |
| `LatentContext` | `tokens[B,N_tok,d]`、`spatial_coords[B,N_tok,3]`、`feature_map[B,T,d,Hp,Wp]`、`static_token_mask[B,N_tok]` |
| `CoupledScenarios` | `scene_codes[B,S,N_g,d_g]`、`target_trajs[B,S,H,d_x]` |
| `CurveQuery` | `ctrl_points[B,Q,P,3]`、`curve_type`（`"los"` 时 `P=2`，`"corridor"` 时 `P>=3`） |
| `ClearanceOutput` | `min_clearance[B,S,Q]`、`anchor_s[B,S,Q,N]`、`anchor_pts[B,S,Q,N,3]`、`cover_radius[B,S,Q]`、`anchor_clearances`、`confidence` |
| `ObstaclePrimitives` | `boxes[B,M_box,7]`、`box_valid[B,M_box]`、`cylinders[B,M_cyl,5]`、`cyl_valid[B,M_cyl]` |
| `CandidateManeuverSet` | `trajectories[B,K,H,3]`、`velocities[B,K,H,3]`、`yaws[B,K,H]`、`effort_costs[B,K]`、`corridor_ctrl`、`transition_cost[B,K,K]` |
| `StrategicDecision` | `best_idx[B]`、`scores[B,K]`、`best_trajectory[B,H,3]`、`best_yaw[B,H]`、`diagnostics` |

所有模块只通过 `TopoBeliefWorldModel.from_config(cfg, include_teacher=..., include_evidence=...)` 构建，
从而保证训练、评测与在线执行使用完全一致的坐标系与接线。解析式 box/cylinder SDF、Plücker 反投影、
曲线求值与覆盖半径界均位于 `topobelief/core/geometry.py`。

## 14. 仿真后端与 ROS 集成

<p align="center">
  <img src="assets/sim_ros_matlab_stack.png" alt="统一仿真后端、ROS1 桥接与 MATLAB 分析栈" width="100%" />
</p>

| 后端 | 入口 | 说明 |
| :--- | :--- | :--- |
| 内置仿真器 | `SyntheticBifurcationEnv` | 对 4 类场景做球面追踪 RGB-D 渲染 + `DeterministicSafetyExecutor`；无外部进程，CPU 友好 |
| AirSim | `AirSimTrackingEnv`（`eval=airsim_bifurcation`） | NED↔ENU 转换，`mock_mode=true` 可离线运行，障碍物来自 Unreal actor 或 JSON |
| Webots DAT | `WebotsDATTrackingEnv`（`eval=dat_bench`）+ `sim/webots/worlds/topobelief_dat_urban.wbt` | TCP `127.0.0.1:5556`，DAT 奖励 + `DISTRACTOR_0/1`；`mode=mock` 可离线运行。**在 `__init__` 中即建立连接**，因此世界必须已启动 |
| Elastic-Tracker ROS1 | `ElasticTrackerROSEnv`（`eval.env_type=elastic_ros`）+ `topobelief/ros_bridge/ros_node.py` | 把 Python 规划器接入 C++ 确定性安全执行器 |

四个后端共享 `topobelief/envs/scenarios.py`（几何、可见性与碰撞定义完全一致）以及同一套
`BaseTrackingEnv.reset/step` 契约，因此策略可先在内置仿真器上评测，再部署到 AirSim / Webots / 实机，
而无需改动规划器。

可选上游代码（`Elastic-Tracker`、`vjepa2`、`Eva-Tracker`）克隆到 `third_party/`，仅硬件在环路径需要，
详见 [third_party/README.md](third_party/README.md)。

### ROS1 节点

补丁文件需放入 Elastic-Tracker 的 `planning` catkin 包中
（`topobelief_safety_bridge.cpp`、`run_topobelief_ros.sh`、`topobelief_elastic_sim.launch`）。

```bash
# 独立运行（需已 source ROS1 工作空间，且有传感器/里程计发布者）
bash third_party/elastic_tracker_patch/run_topobelief_ros.sh     # -> python3 -m topobelief.ros_bridge.ros_node

# 补丁放入 planning 包后，运行完整双进程仿真
roslaunch planning topobelief_elastic_sim.launch rate_hz:=25.0
```

节点默认订阅：`/camera/rgb/image_raw`、`/camera/depth/image_rect_raw`、`/camera/depth/camera_info`、
`/drone/odom`、`/target/odom_or_det`；默认发布 `/topobelief/strategic_goal`
（`geometry_msgs/PoseStamped`）与 `/topobelief/strategic_traj`（`nav_msgs/Path`）。launch 文件会把这些
重映射到 Elastic-Tracker 的话题（`/drone_0_pcl_render_node/{rgb,depth,camera_info}`、
`/drone_0_visual_slam/odom`、`/target/odom`），并设置 `~stage2_ckpt` / `~stage3_ckpt`。

所有话题均可通过私有参数 `~rgb_topic`、`~depth_topic`、`~camera_info_topic`、`~odom_topic`、
`~target_topic`、`~goal_topic`、`~traj_topic` 重映射；`rospy.Rate(cfg.online.rate_hz)` 驱动 20–30 Hz
循环。RGB/深度解码支持 BGR8/RGB8 与 32FC1/16UC1，并对 NaN/Inf 做净化处理。

## 15. MATLAB 导出与分析

每次评测都可产出结构化 `.mat` 包（`eval.output_mat=...`，或在基准套件中用 `--export-mat`）；
`scripts/export_matlab_dataset.py` 可把已有的 summary + traces JSON 转换过去：

```bash
python3 scripts/export_matlab_dataset.py --summary-json outputs/eval_dat_bench.json \
    --output-mat outputs/eval_dat_bench.mat --method-name TopoBelief_v2 --env-type webots_dat
```

随后在 MATLAB（`matlab/` 目录）中参考 [README_MATLAB.md](matlab/README_MATLAB.md)，使用
`collect_experiment_data` 驱动实验、聚合结果，并用 `visualize_topobelief_analysis` 生成图表。

## 16. 调试技巧

- **训练曲线**：每个阶段都会把逐 epoch 的 train/val 指标与梯度范数写入 `logs/<stage>_metrics.jsonl`。
- **阶段/参数审计**：`make debug` 会打印各阶段的可训练/总参数量、分场景延迟（`jepa_ms`、`flow_ms`、
  `plan_ms`）以及探针的经验 `||grad F||` —— 该值保持 `<= 1`，因为 1-Lipschitz 性质是结构性保证的
  （GroupSort-2 激活、可选谱归一化，以及 `LipschitzCurveProbe.predict_point_clearance` 中的凸残差组合）。
- **失败案例排查**：`PYTHONPATH=. python3 scripts/eval_closed_loop.py eval.save_traces=true` 会导出
  逐步的观测者/目标位置、真值与预测 LOS 间隙、所选机动索引、迟滞权重与各阶段耗时到 `*_traces.json`。
- **NaN/inf 定位**：`assert_finite` 作用于观测张量与决策，训练会带着出问题的张量名提前中止，而不是静默发散。
- **快速迭代**：改接线时优先使用 `device=cpu data.img_height=64 data.img_width=64 train.epochs=1
  data.num_workers=0`，而不是完整跑一遍。
- **控制频率预算**：实测 `total_ms` 随 `online.num_scenarios × online.ode_steps` 增长（默认 16 × 4 在参考
  GPU 上约 100–150 ms/步，高于 20–30 Hz 设计目标对应的 33–50 ms/步预算）。需要更高频率时可下调两者，
  例如 `online.num_scenarios=8 online.ode_steps=2`。

## 17. 故障排查 / 已知问题

| 现象 | 原因与处理 |
| :--- | :--- |
| 评测/套件启动时 `ConnectionRefusedError` | 默认 `eval=dat_bench` 会选中 `env_type=webots_dat`，而 `WebotsDATTrackingEnv` 在 `__init__` 中连接。请先启动 Webots 世界，或加 `eval.env_type=synthetic`，或使用 `eval.webots_dat.mode=mock` |
| `ModuleNotFoundError: No module named 'scripts'` | `scripts/run_benchmark_suite.py` 与（设置 `eval.output_mat` 时的）`eval_closed_loop.py` 会导入同级 `scripts` 包；在命令前加 `PYTHONPATH=.` |
| `FileNotFoundError: No episode_*.npz files` | 先运行 Stage 0，或把 `data.dir` 指向已采集的数据集 |
| `RuntimeError: Episodes ... shorter than history_len+future_horizon` | 增大 `collect_steps`（需 `>= history_len + future_horizon`，默认配置为 16） |
| `ModuleNotFoundError: torchcfm` / `POT` | 执行 `pip install -e .`（两者均为声明的依赖） |
| 请求 CUDA 但无 GPU | 无影响：流水线与诊断会自动回退 CPU |
| `rospy` 导入错误 | 在非 ROS1 环境中是预期行为；所有非 ROS 路径均可正常使用 |
| 目录中出现 Windows 的 `*:Zone.Identifier` 文件 | 跨 NTFS 复制时带入的下载标记，无害，可用 `find . -name "*:Zone.Identifier" -delete` 清理 |
| Hydra 生成了 `outputs/2026-.../` 目录 | Hydra 默认运行目录；用 `hydra.run.dir=...` 指定 |
| 冒烟/基准在 CPU 上耗时过长 | 减小 `--episodes`、`--steps`、`--ode-steps`、`online.num_scenarios` 与图像尺寸 |

## 18. 测试套件

```bash
make test    # pytest -v tests/
```

| 文件 | 覆盖内容 |
| :--- | :--- |
| `test_probe.py` | 探针输出形状与锚点单调性、1-Lipschitz 梯度范数校验（命题 2）、三态证据 RGB/深度切换、纯 RGB 编码器深度不变性、Stage-1 教师+探针冒烟 |
| `test_proposition4.py` | 在合成的双分支分岔上验证 `V_cont(A) <= V_clair(A)`，并在短视位置验证严格不等号 |
| `test_topo_unique.py` | Action Expert OT-CFM 损失与混合提案、级联 MPC 精修边界、体素解码消融 + 纯 Action Expert 端到端、SOTA 基线端到端、JEPA 拓扑融合、有状态在线流水线、预测器 EMA/特征图/置信度损失 |
| `test_world_model_e2e.py` | `TopoBeliefWorldModel` 阶段冻结协议、4 类场景 × 各规划器变体的在线流水线 |
| `test_audit_fixes.py` | 审计修复项：分支评估器相机坐标系 SE(3)/`dt`、STC-Flow 平移不变性与最后有效锚点、曲面走廊覆盖半径界、MPC 纯 RGB RTI 回退、SDPA 前反向、三态证据出视野上下文泄漏 |
| `test_sim_and_matlab.py` | AirSim NED↔ENU 与 mock rollout、Webots DAT mock/奖励 + TCP 往返、`.mat` 导出往返、放大教师与视觉融合、DINOv3 LoRA/`last_k`、SOTA 基线环境构建器、仅 RGB-D 与显存安全的 EMA |
| `test_module_benchmarks.py` | `scripts/benchmark_modules.py` 的 8 个模块在 CPU 上全部通过 |

测试在 CPU 上半分钟内即可完成，无需仿真器、GPU 或 checkpoint（参考环境
`conda activate topobelief` 下实测 30 项测试约 46 秒全部通过）。
