<div align="center">

<h1>TopoBelief</h1>
<h3>Predictive Topological World Models for Strategic Active Aerial Tracking in Unknown 3D Environments</h3>

<p>
  <a href="README.md"><b>English</b></a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">中文文档</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.2+"/>
  <img src="https://img.shields.io/badge/Config-Hydra-89B8CD?style=flat-square" alt="Hydra"/>
  <img src="https://img.shields.io/badge/Online%20Params-5.8M-0284C7?style=flat-square" alt="5.8M Online Params"/>
  <img src="https://img.shields.io/badge/Control%20Loop-20--30%20Hz-0D9488?style=flat-square" alt="20-30 Hz"/>
  <img src="https://img.shields.io/badge/Tests-47%20Passed-16A34A?style=flat-square" alt="47 Tests Passing"/>
</p>

<p>
  <a href="#1-project-architecture--developer-map">Architecture</a> &nbsp;·&nbsp;
  <a href="#3-quickstart--debug-workflow">Quick Start</a> &nbsp;·&nbsp;
  <a href="#5-pipeline-overview">3-Stage Training</a> &nbsp;·&nbsp;
  <a href="#9-benchmark-suite-table-2--table-3">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#14-simulation-backends--ros-integration">Simulators & ROS1</a> &nbsp;·&nbsp;
  <a href="#15-matlab-export--analysis">MATLAB Export</a>
</p>

<img src="assets/hero_banner.jpg" alt="TopoBelief Concept Banner" width="100%" />

</div>

> [!TIP]
> **TopoBelief** is a modular, self-contained World-Action Model (WAM) stack for 6-DoF active aerial target tracking in unknown 3D cluttered environments. The entire workflow — 4-archetype offline data collection, decoupled 3-stage training, a 20–30 Hz stateful online planner (Algorithm 1), Table 2/3 benchmark matrices, Webots DAT / AirSim / ROS1 backends, and MATLAB `.mat` export — runs directly from a single `Makefile` with zero external logging dependencies.

## Preliminary Results (Strict Leak-Free CPU Benchmark)

> Evaluated on the current `main` codebase under a **strict leak-free protocol**: episode-level train/val split (51 train / 9 unseen val episodes, 64×64, `stc_shortcut_flow`, $S=4$, $M_{\mathrm{ode}}=2$, CPU only), **12 completely unseen closed-loop test episodes** (`eval.seed_offset=10000`, 4 occlusion archetypes × 3 seeds × 55 steps = 660 steps), **strict occlusion zero-leakage** (commanded/last-visible camera yaw & zeroed occluded `target_hist`), and **privileged safety filter disabled** (`use_privileged_safety_filter=false`) to expose true collision rates. Full breakdown in [`doc/experiment_results_v1.md`](doc/experiment_results_v1.md).

| Method | TSR (%) ↑ | VR (%) ↑ | CR (%) ↓ | ART (s) ↓ | CPU Latency (ms) ↓ | Online MAE (m) ↓ | Online ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TopoBelief (Ours, Dual-Rate `stride=4`)** | **100.00** | 90.45 | **0.00** | 0.36 | `59.15` | **0.2838** | **0.0373** |
| Open-Loop Ablation (`stride=4`) | **100.00** | 91.97 | **0.00** | 0.36 | `44.75` | 0.2842 | 0.0419 |
| BelTA-Belief-MPC (`stride=4`) | 91.67 | 94.39 | 8.33 | **0.24** | `54.82` | 0.3438 | 0.0383 |
| EVA-Tracker | 91.67 | **95.45** | 8.33 | 0.40 | `155.51` | 0.4033 | 0.0409 |
| Myopic Pursuit | 66.67 | 80.45 | 33.33 | 0.35 | **`27.35`** | 0.3854 | 0.1641 |
| Visibility Greedy | 50.00 | 70.00 | 25.00 | 1.36 | `42.20` | 0.4707 | 0.2465 |
| Elastic-Tracker | 33.33 | 82.88 | 50.00 | 0.40 | `99.54` | 0.3781 | 0.1544 |

- **Zero-collision safety without privileged filtering**: Every external baseline collided when the oracle safety filter was turned off (`8.33%–50.00%` CR), whereas **TopoBelief** achieved **100.0% TSR and 0.0% CR** at `59.15 ms` on pure CPU (~2.6× faster than EVA-Tracker).
- **Zero train/test generalization gap**: Stage 3 unseen-episode validation achieved `los_mae = 0.2978 m` and `ECE = 0.0371`, matching online closed-loop `MAE = 0.2838 m` and `ECE = 0.0373` (best among all 7 planners).
- **Verified invariants & dual-rate acceleration**: 8/8 per-module benchmarks pass (`prop2_max_lip_norm = 0.0469 <= 1`, `out_of_fov_ctx_leak = 0.0`, JEPA `cos_sim = 0.9987`); dual-rate event-triggered receding-horizon planning (`replan_stride=4`, `thresh=1.50 m`) accelerates CPU control latency **4.25×** (`180.62 ms → 42.50 ms`, ~23.5 Hz).

## 1. Project Architecture & Developer Map

<p align="center">
  <img src="assets/architecture_overview.png" alt="TopoBelief System Architecture" width="100%" />
</p>

- **Default Architecture (~5.8M online params)**: Pure-RGB + SE(3) Plücker 3D ray JEPA (`rgb_scene_encoder`,
  `embed_dim=128`, native to standard ViT / V-JEPA 2 / DINOv2) paired with
  `TriStateEvidenceAggregator(use_depth=false)`. `make debug` reports the exact online count
  (`5,800,527` params with the default config, privileged teacher excluded).
- **Decoupled Depth-Prior Ablation**: Switch `model/probe=lipschitz_depth_prior`
  (or `model.probe.evidence.use_depth=true`) to quantitatively measure the gain of adding an explicit onboard
  metric `Free/Surface/Unknown` depth prior while keeping the JEPA pure-RGB.

```text
TopoBelief/
├── Makefile                          # 1-command test / debug / smoke / train-all / benchmark / clean
├── pyproject.toml                    # Package metadata + torch/torchcfm/POT/Hydra dependency set
├── configs/                          # Hydra configs mapping paper Table 1-3 to concrete components
│   ├── config.yaml                   # Root defaults: seed, device, data, checkpoints, online, log_dir
│   ├── model/{jepa,flow,probe,planner}/
│   ├── train/{stage1_teacher,stage2_world_flow,stage3_probe}.yaml
│   └── eval/{dat_bench,airsim_bifurcation}.yaml
├── topobelief/
│   ├── core/                         # Tensor contracts (types.py), registries, analytical SDF & geometry
│   │   ├── types.py                  # ObservationHistory / LatentContext / CoupledScenarios / CurveQuery ...
│   │   ├── geometry.py               # SE(3) utils, Plücker unprojection, curve eval, box/cylinder SDF
│   │   └── registry.py               # 11 name->class registries resolved from Hydra DictConfig
│   ├── models/
│   │   ├── world_model.py            # Unified TopoBeliefWorldModel spine (Stages 1-3 + online)
│   │   ├── jepa/                     # [4.1] Pure-RGB + Plücker-ray JEPA (V-JEPA 2 / DINOv2/3 adapters + LoRA)
│   │   ├── flow/                     # [4.2] Target-conditioned STC-Flow (torchcfm OT/SB/I-CFM)
│   │   ├── probe/                    # [4.3] Learned anchors + decoupled RGB/depth evidence + 1-Lipschitz probe
│   │   └── planner/                  # [4.4] Non-anticipative branch planner, Action Expert, UNIQUE executor,
│   │                                 #       Table 2 SOTA baselines & Table 3 ablations
│   ├── envs/                         # Unified BaseTrackingEnv: 4-archetype 3D scenarios, AirSim,
│   │                                 #   Webots DAT, Elastic-Tracker ROS
│   ├── data/                         # Offline .npz episode collector, critical-tangency query sampler, Dataset
│   ├── engine/                       # BaseStageTrainer (JSONL logs, NaN guard, val loop) + Stages 1-3 + OnlinePipeline
│   ├── ros_bridge/                   # 20-30 Hz ROS1 node & message converters
│   └── utils/                        # seed_everything, ExperimentLogger, atomic checkpoints, diagnostics
├── third_party/
│   ├── README.md                     # Upstream repo layout (Elastic-Tracker / V-JEPA 2 / Eva-Tracker)
│   └── elastic_tracker_patch/        # Minimal-invasive C++ safety bridge + ROS1 launch + run script
├── sim/
│   ├── airsim/                       # AirSim settings.json, obstacle map, pre-flight check & launcher
│   └── webots/                       # Webots DAT world (.wbt) + supervisor controller (TCP server, port 5556)
├── matlab/                           # MATLAB experiment driver + paper-grade figure/analysis scripts
├── scripts/
│   ├── debug_pipeline.py             # 1-command tensor contract, stage-freeze, Lipschitz & latency audit
│   ├── collect_data.py               # Stage 0: 4-archetype offline episode collection
│   ├── train_stage{1,2,3}.py         # Decoupled 3-stage training with train/val splits & JSONL logs
│   ├── eval_closed_loop.py           # Closed-loop evaluator (per-scenario metrics + optional trace dumps)
│   ├── run_benchmark_suite.py        # Automated Table 2 + Table 3 experiment matrix (JSON/CSV/Markdown)
│   ├── benchmark_modules.py          # Per-module latency/finiteness/param-count benchmark (8 modules)
│   ├── train_sota_baselines.py       # Train learnable baselines (TD-MPC2 / PPO-RL / GC-VAT / TrackVLA++)
│   ├── export_paper_tables.py        # Multi-seed aggregation -> summary.csv/md + LaTeX tables
│   ├── convert_tartanair.py          # TartanAir/V2 RGB-D + NED poses -> TopoBelief .npz episodes
│   └── export_matlab_dataset.py      # Eval JSON + traces -> structured .mat bundle
├── logs/                             # Per-stage JSONL metric streams (created by training)
└── tests/                            # Unit & end-to-end integration tests (pytest)
```

### Method at a glance

| Paper section | Module | Config group | Registry key |
| :--- | :--- | :--- | :--- |
| §4.1 Scene encoder | `DenseRGBDJEPA` (anti-collapse, view-conditioned) | `model/jepa` | `rgb_scene_encoder`, `view_conditioned_predictor`, `dense_jepa_loss` |
| §4.2 Future imagination | `OTCFMCoupledFlow` (scene-trajectory coupled flow matching) | `model/flow` | `ot_cfm_coupled_flow`, `coupled_flow_transformer` |
| §4.3 Topological probe | `LipschitzCurveProbe` + `LearnedAnchorSelector` | `model/probe` | `lipschitz_curve_probe`, `learned_anchor_selector` |
| §4.4 Strategic planner | `NonAnticipativeBranchEvaluator` + optional Action Expert + executor | `model/planner` | `non_anticipative`, `flow_action_expert`, `temporal_cascaded_mpc` |
| Algorithm 1 | `TopoBeliefOnlinePipeline` (stateful receding horizon) | `online.*` | — |

## 2. Installation

Requirements: **Python >= 3.10**, PyTorch >= 2.2. A CUDA GPU is strongly recommended for training; all
scripts fall back to CPU automatically when `torch.cuda.is_available()` is false.

```bash
# Core install (editable)
pip install -e .

# Optional: upstream backbone adapters (timm-based V-JEPA 2 / DINOv2/3 loading)
pip install -e ".[vision]"

# Optional: test + lint tooling
pip install -e ".[dev]"
```

Declared runtime dependencies: `torch`, `torchvision`, `torchcfm`, `POT`, `hydra-core`, `omegaconf`,
`numpy`, `scipy`, `einops`, `tqdm`. Nothing else is required — logging is JSONL-based (no wandb/TensorBoard).

Run every command **from the repository root** (Hydra resolves `config_path="../configs"` relative to each
script, while all `data.dir`, `checkpoints.*`, `log_dir` and `outputs/*` paths are relative to the CWD).

All CLI scripts in `scripts/` automatically register the repository root on `sys.path` (and `Makefile` exports `PYTHONPATH`), so commands run directly from the repo root without manually prefixing `PYTHONPATH=.`.

## 3. Quickstart & Debug Workflow

```bash
# 1. Run unit & end-to-end integration tests (shapes, pure-RGB invariance, 1-Lipschitz Prop. 2, Prop. 4,
#    stage freezes, AirSim/Webots mock, MATLAB exporter, per-module benchmarks)
make test

# 2. Run 1-command developer diagnostic audit (trainable params per stage, latency breakdown, ||grad F||)
make debug DEVICE=cpu

# 3. Run full end-to-end smoke test (Stage 0 -> 1 -> 2 -> 3 -> full benchmark table)
#    Runs on synthetic backend by default (override with ENV_TYPE=webots_dat)
make smoke DEVICE=cpu
```

`make smoke` deliberately overrides to a tiny/fast configuration:
`img_height=img_width=64`, `train.epochs=3`, `batch_size=4`, `num_workers=0`,
`collect_steps=20`, `num_collect_episodes=8`, `--episodes 4 --steps 25 --ode-steps 2`,
writing to `data/smoke_episodes/`, `checkpoints/smoke_*.pt` and `results/smoke_suite/`.

> The final smoke step calls `run_benchmark_suite.py`, which needs `PYTHONPATH=.` and whose default
> `eval=dat_bench` selects `env_type=webots_dat`. Without a running Webots world run that step manually:
> `PYTHONPATH=. python3 scripts/run_benchmark_suite.py ... --extra-override eval.env_type=synthetic`
> (see §14); `PYTHONPATH=. make smoke` covers the import half of the problem.

## 4. Full Training & Paper Benchmark Matrix (GPU)

```bash
# Stage 0 -> 1 -> 2 -> 3 sequentially (logs written to logs/stage*_metrics.jsonl)
make train-all

# Table 2 Baselines + Table 3 Full Ablation Matrix (exports summary.json, summary.csv, summary.md)
PYTHONPATH=. make benchmark DEVICE=cuda
```

`make train-all` uses the defaults in `configs/config.yaml` (`data/episodes`, `checkpoints/*.pt`), so replace
it with the explicit commands in §6 and §7 when you need dataset location, image size or epoch control.

## 5. Pipeline Overview

<p align="center">
  <img src="assets/training_pipeline.png" alt="Decoupled 3-Stage Training Pipeline" width="100%" />
</p>

```text
Stage 0  Synthetic / AirSim / Webots DAT episodes  ->  data/episodes/episode_000XX.npz
   |
Stage 1  Privileged teacher T_eta + base probe F_psi (oracle geometry supervision)  -> stage1_teacher.pt
   |
Stage 2  Freeze T_eta; train JEPA + coupled STC-Flow (+ optional Action Expert)     -> stage2_world_flow.pt
   |
Stage 3  Drop T_eta; fine-tune probe on flow samples; calibrate (T_temp, rho_det)   -> stage3_probe.pt
   |
Online   TopoBeliefOnlinePipeline.step(history) -> StrategicDecision + per-stage timings (20-30 Hz)
```

Stage freeze/remove protocol enforced by `TopoBeliefWorldModel.configure_stage(stage)`
(`topobelief/models/world_model.py`):

| Stage | Teacher | JEPA | STC-Flow | Probe | Action Expert | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `1` | train | frozen | frozen | train | frozen | `include_teacher=True, include_evidence=False` |
| `2` | frozen | train | train | frozen | train (if configured) | teacher weights loaded from `checkpoints.stage1` |
| `3` | **removed** | frozen | frozen | train | frozen | warm-started from stage 1 probe (`strict=False`) |
| `online` | **removed** | eval | eval | eval | eval | every parameter gets `requires_grad=False` |

## 6. Stage 0 — Offline Data Collection

<p align="center">
  <img src="assets/archetypes_scenarios.png" alt="Four-Archetype 3D Tracking Scenarios" width="100%" />
</p>

`scripts/collect_data.py` drives an expert "vantage-seeking" exploration policy that produces both occluded
and clear viewpoints across the four topological archetypes (`t_junction_bifurcation`, `pillar_forest`,
`corner_l_occlusion`, `vertical_overpass`), cycling scenarios round-robin by episode id.

```bash
# Built-in sphere-traced simulator (default, no external dependency)
python3 scripts/collect_data.py data.dir=data/episodes num_collect_episodes=60 collect_steps=40

# AirSim / Unreal (needs a running RPC server; add eval.airsim.mock_mode=true for offline debugging)
python3 scripts/collect_data.py collect_env=airsim eval=airsim_bifurcation \
    data.dir=data/airsim_episodes num_collect_episodes=120

# Webots DAT world (open sim/webots/worlds/topobelief_dat_urban.wbt first; socket 127.0.0.1:5556)
python3 scripts/collect_data.py collect_env=webots_dat eval=dat_bench \
    data.dir=data/webots_dat_episodes num_collect_episodes=120
```

Collection-only keys (not present in `configs/config.yaml`, read via `cfg.get`):

| Key | Default | Meaning |
| :--- | :---: | :--- |
| `collect_env` | `synthetic` | `synthetic` \| `airsim` \| `webots_dat` |
| `num_collect_episodes` | `60` | Episodes to write |
| `collect_steps` | `40` | Steps per episode |
| `collect_dt` | `0.15` | Collection timestep (s) |

### Episode archive schema (`episode_000XX.npz`)

| Array | Shape | Description |
| :--- | :--- | :--- |
| `rgb` | `[T, 3, H, W]` | Float32 RGB in `[0, 1]` |
| `depth` | `[T, 1, H, W]` | Metric depth (m) |
| `cam_poses` | `[T, 4, 4]` | Camera-to-world extrinsics `T_WC` |
| `cam_intrinsics` | `[3, 3]` | Pinhole intrinsics `K` |
| `observer_states` | `[T, 9]` | `(p^O, v^O, euler)` |
| `target_states` | `[T, 7]` | `(p^T, v^T, yaw)` |
| `target_valid` | `[T]` | Visibility mask (`y_t != empty`) |
| `dynamic_masks` | `[T, 1, H, W]` | Dynamic target mask `M` |
| `boxes` | `[M_b, 7]` | `(cx, cy, cz, hx, hy, hz, yaw)` |
| `cylinders` | `[M_c, 5]` | `(cx, cy, cz, radius, half_height)` |

`TopoBeliefDataset` windows each episode with `history_len` context frames and a `jepa_stride` future frame,
and yields `{history_ctx, history_fut, obstacles, delta_pose, delta_t, gt_target_trajs[H,6]}` per sample
(`gt_target_trajs` is the `future_horizon` future target state sequence starting at `t+1`).

## 7. Stages 1–3 — Training

```bash
# Stage 1: privileged teacher + probe (oracle SDF supervision through critical-tangency LOS/corridor queries)
python3 scripts/train_stage1.py train=stage1_teacher device=cuda data.dir=data/episodes

# Stage 2: JEPA + STC-Flow (teacher frozen and loaded from checkpoints.stage1)
python3 scripts/train_stage2.py train=stage2_world_flow device=cuda data.dir=data/episodes

# Stage 3: probe fine-tune on imagined scenarios + temperature/detection calibration
python3 scripts/train_stage3.py train=stage3_probe device=cuda data.dir=data/episodes
```

All three share: 15 % validation split (`random_split`, seeded), AdamW + cosine annealing
(`CosineAnnealingLR(T_max=epochs)`), a NaN guard through `assert_finite`, and best-checkpoint selection on
validation `loss_total`.

### Training hyper-parameters

| Key | Stage 1 | Stage 2 | Stage 3 |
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

Loss composition (`topobelief/models/probe/topo_losses.py`): `TopoLoss` combines
`ClearanceCoverLoss` (w_cover / w_crit), `GeometricConsistencyLoss` (`alpha_geo`, `huber_delta`) and
`RightCensoredHazardLoss` (`alpha_event`); Stage 2 adds flow-matching loss weight `lambda_fm`.

### Checkpoint payloads

| File | Keys |
| :--- | :--- |
| `checkpoints/stage1_teacher.pt` | `teacher`, `probe`, plus `epoch`, `metrics` |
| `checkpoints/stage2_world_flow.pt` | `jepa`, `flow`, (`action_expert` when configured), plus `epoch`, `metrics` |
| `checkpoints/stage3_probe.pt` | `probe`, `calibration{T_temp, rho_det}`, plus `epoch`, `metrics` |

Saving is atomic (`*.tmp` then `replace`) via `topobelief/utils/checkpoint.py`.

### JSONL metric stream

`logs/<stage>_metrics.jsonl`, one object per epoch/split:

```json
{"stage": "stage1_teacher", "split": "train", "step": 128, "elapsed_s": 12.4,
 "epoch": 3, "topo/l_huber": 0.2111, "topo/l_crit": 0.0342, "topo/l_cover": 0.8810,
 "topo/l_conf": 0.1023, "topo/total": 0.4021, "loss_total": 0.4123,
 "loss_corridor": 0.1902, "los_mae": 0.1735, "lr": 0.000291}
```

Loss terms are namespaced (`topo/*`); each trainer then adds its own aggregates (`loss_total`,
`loss_corridor`, `los_mae`, ...). Console output is throttled (first/last epoch and every `epochs // 5`), the
JSONL file always receives every record — plot it directly with `pandas.read_json(..., lines=True)`.

## 8. Closed-Loop Evaluation

<p align="center">
  <img src="assets/closed_loop_rollout.png" alt="Closed-Loop Active Tracking Rollout and LOS Clearance" width="100%" />
</p>

```bash
# Built-in simulator (default eval config is dat_bench -> override env_type for the built-in one)
PYTHONPATH=. python3 scripts/eval_closed_loop.py eval.env_type=synthetic eval.num_episodes=20 eval.episode_steps=80

# Webots DAT / AirSim (mock modes allow offline debugging without a simulator)
PYTHONPATH=. python3 scripts/eval_closed_loop.py eval=dat_bench model/planner=topo_unique
PYTHONPATH=. python3 scripts/eval_closed_loop.py eval=airsim_bifurcation eval.airsim.mock_mode=true

# Dump per-step traces for failure-case analysis
PYTHONPATH=. python3 scripts/eval_closed_loop.py eval.save_traces=true
```

Outputs: `eval.output_json` (summary, including `per_scenario` breakdown), `<stem>_traces.json` when
`eval.save_traces=true`, and `eval.output_mat` when set.

### Reported metrics

| Metric | Definition (implemented in `scripts/eval_closed_loop.py`) |
| :--- | :--- |
| **TSR** ↑ | Fraction of episodes with no collision **and** visible steps ≥ `eval.tsr_vis_ratio` (default 0.6) × `episode_steps` |
| **VR** ↑ | Visible steps / total steps |
| **ART** (s) ↓ | Mean re-acquisition latency: `lost_steps × dt` measured at each visibility recovery |
| **CR** ↓ | Collided episodes / `eval.num_episodes` |
| **Latency (ms)** ↓ | Mean `pipeline.step(...)` wall-clock `total_ms` |
| **MAE (m)** ↓ | Mean absolute error between predicted and ground-truth LOS clearance |
| **ECE** ↓ | 10-bin expected calibration error of visibility probability `sigmoid(6 · m̂)` vs. `is_visible` |
| **Mean_DAT_Reward** | Mean DAT-style tracking reward (Webots DAT env only) |

Per-step pipeline timings (`jepa_ms`, `flow_ms`, `cand_ms`, `plan_ms`, `exec_ms`, `total_ms`,
`occluded_steps`, `effective_hysteresis_weight`) are also recorded in each trace record.

### Single-variant Hydra overrides

```bash
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/probe=lipschitz_depth_prior   # Ablation: + onboard depth prior
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/planner=myopic_pursuit
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/flow=factorized_flow
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/probe=uniform_anchor
PYTHONPATH=. python3 scripts/eval_closed_loop.py model.probe.use_spectral_norm=false train.alpha_geo=0.0
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/planner=topo_unique           # flow action expert + cascaded MPC
```

## 9. Benchmark Suite (Table 2 + Table 3)

```bash
PYTHONPATH=. python3 scripts/run_benchmark_suite.py --device cuda --episodes 20 --steps 80 \
    --num-scenarios 16 --ode-steps 4 --out-dir results/benchmark_suite
```

| Flag | Default | Meaning |
| :--- | :---: | :--- |
| `--episodes` / `--steps` | 8 / 40 | Episodes and steps per variant |
| `--device` | `cpu` | `cpu` or `cuda` |
| `--num-scenarios` / `--ode-steps` | 8 / 2 | Online STC-Flow sampling budget |
| `--env-type` | `synthetic` | `synthetic` \| `airsim` \| `webots_dat` \| `elastic_ros` |
| `--export-mat` | off | Extra per-variant `.mat` + `benchmark_suite_all.mat` |
| `--extra-override` | — | Repeatable raw Hydra override appended to every variant |

The suite composes each variant with Hydra (`compose()`), calls the same `evaluate_config()` used by the
single-run evaluator, and writes `summary.json`, `summary.csv`, `summary.md` (Markdown table) plus one
`<variant>.json` per run. Variants covered (`BENCHMARK_MATRIX`):

| Group | Variants |
| :--- | :--- |
| Ours | `TopoBelief v1 (Discrete Primitives)`, `Topo-UNIQUE v2` (`model/planner=topo_unique`) |
| Weak baselines | `myopic_pursuit`, `visibility_greedy` |
| SOTA (Table 2) | `elastic_tracker`, `tdmpc2_world_model`, `occlusion_aware_rl`, `eva_tracker`, `belta_belief_mpc`, `gc_vat`, `trackvla_pp`, `peekaboo_wm` |
| Ablations (Table 3) | `factorized_flow`, `uniform_anchor`, no 1-Lipschitz/`alpha_geo`, `clairvoyant`, `open_loop`, `no_gauss_reg`, `lipschitz_depth_prior`, `pure_action_expert`, `dense_voxel_decoder` |

### Multi-seed LaTeX tables

```bash
python3 scripts/export_paper_tables.py --eval-dir results/benchmark_suite --out-dir results/tables
# optional: --show-std for ±std in LaTeX (requires multiple seeded runs per variant)
```

Writes `summary.json`, `summary.csv`, `summary.md`, `table1_main.tex`, `table2_scenarios.tex`,
`table3_ablation.tex`.

## 10. Per-Module Benchmark

<p align="center">
  <img src="assets/benchmark_dashboard.png" alt="TopoBelief Per-Module Footprint and CPU Latency" width="100%" />
</p>

```bash
python3 scripts/benchmark_modules.py --device cpu --planner topo_unique \
    --modules all --num-scenarios 6 --ode-steps 2 --runs 3 --output-json results/modules.json
```

Reports, for each of `jepa, teacher, flow, evidence, probe, candidates, planner, executor`: status
(`PASS`/`WARN`), parameter counts, median latency (with `warmup`/`runs` repetitions), finiteness, Lipschitz
bound sanity and, for the executor, acceleration/rate flatness bounds under both RGB-D and pure-RGB inputs.
Optional `--stage{1,2,3}-ckpt` loads trained weights; without them the benchmark runs on random init.

## 11. Training Learnable SOTA Baselines

```bash
python3 scripts/train_sota_baselines.py --algo tdmpc2 --out checkpoints/tdmpc2.pt --device cuda
python3 scripts/train_sota_baselines.py --algo ppo_rl --out checkpoints/ppo_rl.pt --device cuda
python3 scripts/train_sota_baselines.py --algo gc_vat --out checkpoints/gc_vat.pt --device cuda
python3 scripts/train_sota_baselines.py --algo trackvla_pp --out checkpoints/trackvla_pp.pt --device cuda
```

Common flags: `--episodes`, `--episode-steps`, `--batch-size`, `--updates-per-ep`, `--lr`, `--dt`, `--seed`,
`--env-type {synthetic,airsim,webots_dat}` and the `--airsim-*` / `--webots-*` connection flags. Point the
corresponding planner config at the checkpoint via `model.planner.checkpoint_path=...`:

```bash
PYTHONPATH=. python3 scripts/eval_closed_loop.py model/planner=tdmpc2_world_model \
    model.planner.checkpoint_path=checkpoints/tdmpc2.pt
```

## 12. Configuration Reference

Root config (`configs/config.yaml`) selects one file per group; any leaf can be overridden on the CLI
(`group=name` replaces the file, `a.b.c=value` edits a leaf).

| Key | Default | Meaning |
| :--- | :---: | :--- |
| `seed` | 42 | Global seed (`seed_everything`) |
| `device` | `cuda` | Requested device; falls back to CPU automatically |
| `data.dir` | `data/episodes` | Episode directory |
| `data.history_len` | 4 | Context frames `T` |
| `data.future_horizon` | 12 | Prediction horizon `H` |
| `data.img_height` / `img_width` | 128 / 128 | Observation resolution |
| `data.max_boxes` / `max_cylinders` | 16 / 8 | Primitive padding caps |
| `data.batch_size` / `num_workers` | 8 / 4 | DataLoader settings |
| `checkpoints.stage1/2/3` | `checkpoints/*.pt` | Checkpoint paths |
| `online.num_scenarios` | 16 | `S` jointly sampled scenarios |
| `online.ode_steps` | 4 | Flow ODE integration steps |
| `online.rate_hz` | 25.0 | ROS publish/step rate target |
| `log_dir` | `logs` | JSONL metric directory |

Eval keys (`configs/eval/*.yaml` plus `.get` defaults):

| Key | `dat_bench` | `airsim_bifurcation` | Meaning |
| :--- | :---: | :---: | :--- |
| `env_type` | `webots_dat` | `airsim` | `synthetic` \| `airsim` \| `webots_dat` \| `elastic_ros` |
| `num_episodes` / `episode_steps` | 50 / 100 | 30 / 120 | Rollout budget |
| `dt` | 0.08 | 0.1 | Control timestep |
| `occluded_threshold` (m) | 0.05 | 0.05 | LOS clearance below which target counts as occluded |
| `collision_radius` (m) | 0.35 | 0.35 | Collision sphere radius (also drives safety margin) |
| `save_traces` | true | true | Dump per-step traces |
| `output_json` / `output_mat` | `outputs/*` | `outputs/*` | Result destinations |
| `tsr_vis_ratio` | 0.6 (implicit) | 0.6 (implicit) | Visibility fraction required for TSR success |
| `scenario_types` | all 4 (implicit) | all 4 (implicit) | Archetype subset |

### Model groups

| Group | Files | Key options |
| :--- | :--- | :--- |
| `model/jepa` | `dense_rgbd_jepa` (default), `no_gauss_reg`, `vjepa2_lora`, `dinov3_lora` | `encoder.backbone` (`builtin_vit`\|`vjepa2`\|`dinov3`\|`dino_wm`), `backbone_variant`, `embed_dim=128`, `patch_size=16`, `freeze_backbone`, `finetune_mode` (`freeze`\|`lora`\|`last_k`\|`full`), `lora_rank`/`lora_alpha`, `loss.beta_reg`, `ema_decay=0.996` |
| `model/flow` | `stc_flow` (default), `stc_flow_large_teacher`, `factorized_flow` | `velocity_field` (`coupled_flow_transformer` \| `factorized_flow_baseline`), `ot_cfm.solver` (`heun`), `sigma`, `scene_loss_weight`, `traj_loss_weight`, `horizon=12` |
| `model/probe` | `lipschitz_learned_anchor` (default), `lipschitz_depth_prior`, `uniform_anchor`, `dense_voxel_decoder` | `anchor_selector` (`learned_anchor_selector` \| `uniform_anchor_selector`), `evidence.use_depth`, `evidence.surface_tol`, `evidence.max_depth`, `use_spectral_norm`, `softmin_beta` (training-time soft-min temperature; inference uses the hard anchor minimum) |
| `model/planner` | `non_anticipative` (default), `topo_unique`, `myopic_pursuit`, `visibility_greedy`, `elastic_tracker`, `eva_tracker`, `belta_belief_mpc`, `gc_vat`, `trackvla_pp`, `tdmpc2_world_model`, `occlusion_aware_rl`, `peekaboo_wm`, `clairvoyant`, `open_loop`, `pure_action_expert` | `num_obs_branches`, `split_step`, `delta_safe`, `obs_temp`, `rho_det`, `visibility_temp`, `corridor_weight`, `effort_weight`, `switch_weight`, `discount_gamma`; neural baselines add `checkpoint_path` |
| `train` | `stage1_teacher`, `stage2_world_flow`, `stage3_probe` | See §7 |
| `eval` | `dat_bench`, `airsim_bifurcation` | See above |

`model/planner=topo_unique` extends the default planner with a nested `action_expert`
(`flow_action_expert`, 8 proposals, `ode_steps=2`) and `executor: temporal_cascaded_mpc`
(`n_hf=3, dt_hf=0.05, n_lf=3, dt_lf=0.25, a_max=6.0, omega_max=3.0, embed_topo_tail=true`).

### Component registry

| Registry | Registered names |
| :--- | :--- |
| `SCENE_ENCODER_REGISTRY` | `rgb_scene_encoder`, `rgbd_scene_encoder` |
| `LATENT_PREDICTOR_REGISTRY` | `view_conditioned_predictor` |
| `JEPA_LOSS_REGISTRY` | `dense_jepa_loss` |
| `PRIVILEGED_TEACHER_REGISTRY` | `privileged_scene_teacher` |
| `VELOCITY_FIELD_REGISTRY` | `coupled_flow_transformer`, `factorized_flow_baseline` |
| `FLOW_MODEL_REGISTRY` | `ot_cfm_coupled_flow` |
| `ANCHOR_SELECTOR_REGISTRY` | `learned_anchor_selector`, `uniform_anchor_selector` |
| `CLEARANCE_PROBE_REGISTRY` | `lipschitz_curve_probe`, `dense_voxel_decoder` |
| `PLANNER_REGISTRY` | `non_anticipative`, `clairvoyant`, `open_loop`, `myopic_pursuit`, `visibility_greedy`, `elastic_tracker_corridor`, `tdmpc2_world_model`, `occlusion_aware_rl`, `eva_tracker`, `belta_belief_mpc`, `gc_vat`, `trackvla_pp`, `peekaboo_wm`, `pure_action_expert` |
| `ACTION_EXPERT_REGISTRY` | `flow_action_expert` |
| `EXECUTOR_REGISTRY` | `decoupled_passthrough`, `temporal_cascaded_mpc` |

Adding a component = implement the abstract base in `models/<group>/base.py`, decorate with
`@<name>_REGISTRY.register("<key>")`, and point the config's `name` field at `<key>`. Import it from the
package `__init__.py` so the registry is populated before `TopoBeliefWorldModel.from_config` runs.

## 13. Tensor Contracts

<p align="center">
  <img src="assets/topological_probe_theory.png" alt="Theoretical Guarantees: Propositions 2, 3 and 4" width="100%" />
</p>

`topobelief/core/types.py` is the single source of truth (`B` batch, `T` history, `S` scenarios,
`K` candidates, `H` horizon, `N` anchors, `Q` queries, `P` control points):

| Dataclass | Fields |
| :--- | :--- |
| `ObservationHistory` | `rgb[B,T,3,H,W]`, `depth[B,T,1,H,W]`, `cam_poses[B,T,4,4]`, `cam_intrinsics[B,3,3]`, `observer_state[B,9]`, `target_hist[B,T,7]`, `target_valid[B,T]`, `dynamic_mask[B,T,1,H,W]` |
| `LatentContext` | `tokens[B,N_tok,d]`, `spatial_coords[B,N_tok,3]`, `feature_map[B,T,d,Hp,Wp]`, `static_token_mask[B,N_tok]` |
| `CoupledScenarios` | `scene_codes[B,S,N_g,d_g]`, `target_trajs[B,S,H,d_x]` |
| `CurveQuery` | `ctrl_points[B,Q,P,3]`, `curve_type` (`"los"` with `P=2`, `"corridor"` with `P>=3`) |
| `ClearanceOutput` | `min_clearance[B,S,Q]`, `anchor_s[B,S,Q,N]`, `anchor_pts[B,S,Q,N,3]`, `cover_radius[B,S,Q]`, `anchor_clearances`, `confidence` |
| `ObstaclePrimitives` | `boxes[B,M_box,7]`, `box_valid[B,M_box]`, `cylinders[B,M_cyl,5]`, `cyl_valid[B,M_cyl]` |
| `CandidateManeuverSet` | `trajectories[B,K,H,3]`, `velocities[B,K,H,3]`, `yaws[B,K,H]`, `effort_costs[B,K]`, `corridor_ctrl`, `transition_cost[B,K,K]` |
| `StrategicDecision` | `best_idx[B]`, `scores[B,K]`, `best_trajectory[B,H,3]`, `best_yaw[B,H]`, `diagnostics` |

All modules are constructed only through `TopoBeliefWorldModel.from_config(cfg, include_teacher=...,
include_evidence=...)`, which guarantees identical frames/wiring in training, evaluation and online
execution. Analytical box/cylinder SDFs, Plücker unprojection, curve evaluation and cover-radius bounds live
in `topobelief/core/geometry.py`.

## 14. Simulation Backends & ROS Integration

<p align="center">
  <img src="assets/sim_ros_matlab_stack.png" alt="Unified Simulation, ROS1 and MATLAB Stack" width="100%" />
</p>

| Backend | Entry | Notes |
| :--- | :--- | :--- |
| Built-in | `SyntheticBifurcationEnv` | Sphere-traced RGB-D of the 4 archetypes + `DeterministicSafetyExecutor`; no external process, CPU friendly |
| AirSim | `AirSimTrackingEnv` (`eval=airsim_bifurcation`) | NED↔ENU conversion, `mock_mode=true` for offline runs, obstacle map from Unreal actors or JSON |
| Webots DAT | `WebotsDATTrackingEnv` (`eval=dat_bench`) + `sim/webots/worlds/topobelief_dat_urban.wbt` | TCP on `127.0.0.1:5556`, DAT reward + `DISTRACTOR_0/1`; `mode=mock` for offline runs. Connects lazily on first `reset()` with actionable error messages if the Webots world is not running |
| Elastic-Tracker ROS1 | `ElasticTrackerROSEnv` (`eval.env_type=elastic_ros`) + `topobelief/ros_bridge/ros_node.py` | Hooks the Python planner into the C++ deterministic safety executor |

All four backends share `topobelief/envs/scenarios.py` (identical geometry, visibility and collision
definitions) and the same `BaseTrackingEnv.reset/step` contract, so a policy can be evaluated on the built-in
simulator and then deployed to AirSim / Webots / hardware without touching the planner.

Optional upstream code (`Elastic-Tracker`, `vjepa2`, `Eva-Tracker`) is cloned into `third_party/` and is only
required for the hardware-in-the-loop path — see [third_party/README.md](third_party/README.md).

### ROS1 node

The patch files are meant to be dropped into Elastic-Tracker's `planning` catkin package
(`topobelief_safety_bridge.cpp`, `run_topobelief_ros.sh`, `topobelief_elastic_sim.launch`).

```bash
# Standalone (needs a sourced ROS1 workspace and running sensor/odom publishers)
bash third_party/elastic_tracker_patch/run_topobelief_ros.sh     # -> python3 -m topobelief.ros_bridge.ros_node

# Full dual-process sim, once the patch lives in the planning package
roslaunch planning topobelief_elastic_sim.launch rate_hz:=25.0
```

Node defaults: subscribes `/camera/rgb/image_raw`, `/camera/depth/image_rect_raw`,
`/camera/depth/camera_info`, `/drone/odom`, `/target/odom_or_det`; publishes
`/topobelief/strategic_goal` (`geometry_msgs/PoseStamped`) and `/topobelief/strategic_traj`
(`nav_msgs/Path`). The launch file remaps these to the Elastic-Tracker topics
(`/drone_0_pcl_render_node/{rgb,depth,camera_info}`, `/drone_0_visual_slam/odom`, `/target/odom`) and also
sets `~stage2_ckpt` / `~stage3_ckpt`.

All topics are remappable via private params `~rgb_topic`, `~depth_topic`, `~camera_info_topic`,
`~odom_topic`, `~target_topic`, `~goal_topic`, `~traj_topic`; `rospy.Rate(cfg.online.rate_hz)` drives the
20–30 Hz loop. RGB/depth decoding supports BGR8/RGB8 and 32FC1/16UC1 with NaN/Inf sanitization.

## 15. MATLAB Export & Analysis

Every evaluation can emit a structured `.mat` bundle (`eval.output_mat=...` or `--export-mat` in the
benchmark suite); `scripts/export_matlab_dataset.py` converts an existing summary + traces JSON:

```bash
python3 scripts/export_matlab_dataset.py --summary-json outputs/eval_dat_bench.json \
    --output-mat outputs/eval_dat_bench.mat --method-name TopoBelief_v2 --env-type webots_dat
```

Then in MATLAB (`matlab/`), see [README_MATLAB.md](matlab/README_MATLAB.md) for the driver
(`collect_experiment_data`), aggregation and figure generation (`visualize_topobelief_analysis`).

## 16. Debugging Tips

- **Training curves**: every stage writes structured per-epoch train/val metrics and gradient norms to
  `logs/<stage>_metrics.jsonl`.
- **Stage/param audit**: `make debug` prints trainable-vs-total parameters per stage, per-archetype latency
  (`jepa_ms`, `flow_ms`, `plan_ms`) and the empirical `||grad F||` of the probe — it stays `<= 1` because the
  1-Lipschitz property is enforced structurally (GroupSort-2 activations, optional spectral normalization and
  convex residual combinations in `LipschitzCurveProbe.predict_point_clearance`).
- **Failure-case inspection**: `PYTHONPATH=. python3 scripts/eval_closed_loop.py eval.save_traces=true` exports per-step
  observer/target positions, ground-truth vs. predicted LOS clearance, chosen maneuver index, hysteresis
  weight and per-stage latencies into `*_traces.json`.
- **NaN/inf hunting**: `assert_finite` is applied to observation tensors and decisions; training aborts early
  with the offending tensor name instead of silently diverging.
- **Fast iteration**: always prefer `device=cpu data.img_height=64 data.img_width=64 train.epochs=1
  data.num_workers=0` over a full run when changing wiring.
- **Control-rate budget**: measured `total_ms` scales with `online.num_scenarios × online.ode_steps`
  (default 16 × 4 measured ≈100–150 ms/step on the reference GPU, i.e. above the 33–50 ms/step budget implied
  by the 20–30 Hz design target). Lower both — e.g. `online.num_scenarios=8 online.ode_steps=2` — and/or increase `model.planner.evaluator.los_eval_stride=2` (which preserves exact `split_step-1` and `H-1` horizon checks while halving LOS probe queries) when you need a higher rate.

## 17. Troubleshooting / Known Caveats

| Symptom | Cause & fix |
| :--- | :--- |
| `ConnectionError` on `webots_dat` TCP `reset()` | Start `sim/webots/worlds/topobelief_dat_urban.wbt`, or pass `eval.env_type=synthetic` / `eval.webots_dat.mode=mock` (`make smoke` & `run_benchmark_suite.py` already default to `synthetic`) |
| `ModuleNotFoundError: No module named 'scripts'` | Fixed automatically via repo-root `sys.path` guard in all `scripts/*.py` and `Makefile`; ensure you run from the repo root |
| `FileNotFoundError: No episode_*.npz files` | Run Stage 0 first, or point `data.dir` at a collected dataset |
| `RuntimeError: Episodes ... shorter than history_len+future_horizon` | Increase `collect_steps` (needs `>= history_len + future_horizon`, i.e. 16 with defaults) |
| `ModuleNotFoundError: torchcfm` / `POT` | `pip install -e .` (both are declared dependencies) |
| CUDA requested but no GPU | Harmless: pipelines and diagnostics fall back to CPU |
| `rospy` import error | Expected outside a ROS1 environment; all non-ROS paths work |
| Windows `*:Zone.Identifier` files appearing in the tree | NTFS download markers copied over; harmless, delete with `find . -name "*:Zone.Identifier" -delete` |
| Hydra timestamp folders (`outputs/2026-.../`) | Disabled by default in `configs/config.yaml` (`hydra.output_subdir: null`, `hydra.run.dir: .`) |
| Smoke/benchmark run taking long on CPU | Reduce `--episodes`, `--steps`, `--ode-steps`, `online.num_scenarios`, and image size |

## 18. Test Suite

```bash
make test    # pytest -v tests/
```

| File | Covers |
| :--- | :--- |
| `test_probe.py` | Probe output shapes & monotonic anchors, 1-Lipschitz gradient-norm check (Prop. 2), tri-state evidence RGB/depth switch, pure-RGB encoder depth invariance, Stage-1 teacher+probe smoke |
| `test_proposition4.py` | `V_cont(A) <= V_clair(A)` on a synthetic two-branch bifurcation, strict inequality at myopic positions |
| `test_topo_unique.py` | Action Expert OT-CFM loss & hybrid proposals, cascaded-MPC refinement bounds, voxel-decoder ablation + pure-action-expert E2E, SOTA baselines E2E, JEPA topology fusion, stateful online pipeline, predictor EMA/feature-map/confidence loss |
| `test_world_model_e2e.py` | `TopoBeliefWorldModel` stage-freeze protocol, all 4 archetypes × planner variants through the online pipeline |
| `test_audit_fixes.py` | Audited fixes: branch-evaluator camera-frame SE(3)/`dt`, STC-Flow translation invariance & last-valid anchor, curved-corridor cover-radius bound, MPC pure-RGB RTI fallback, SDPA forward/backward, tri-state out-of-FoV context leak |
| `test_sim_and_matlab.py` | AirSim NED↔ENU + mock rollout, Webots DAT mock/reward + TCP round-trip, `.mat` exporter round-trip, scaled teacher & visual fusion, DINOv3 LoRA/`last_k`, SOTA-baseline env builder, RGB-D-only + VRAM-safe EMA |
| `test_module_benchmarks.py` | `scripts/benchmark_modules.py` passes all 8 modules on CPU |

Tests run on CPU in seconds-to-minutes; no simulator, GPU or checkpoint is required.
