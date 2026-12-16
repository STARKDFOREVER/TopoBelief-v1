# 模块 04：1-Lipschitz 拓扑探针与三态证据聚合 (`models/probe/` & `engine/trainer_stage3.py`)

## 1. 模块文件清单

| 文件 | 核心类 / 函数 | 作用 |
| :--- | :--- | :--- |
| `topobelief/models/probe/base.py` | `BaseAnchorSelector`, `BaseClearanceProbe` | 锚点选择器与间隙探针抽象基类 |
| `topobelief/models/probe/tristate_evidence.py` | `TriStateEvidenceAggregator` | 三态（可见自由 / 遮挡未知 / 视场外）观测证据聚合器（约 8.8K 参数，0.44ms） |
| `topobelief/models/probe/anchor_selector.py` | `LearnedAnchorSelector`, `UniformAnchorSelector` | 沿查询曲线自适应或均匀选取 $M$ 个锚点（用于覆盖半径界定） |
| `topobelief/models/probe/lipschitz_probe.py` | `LipschitzCurveProbe`, `GroupSort2` | 1-Lipschitz 约束曲线间隙探针（约 726K 参数，16 条视线批量查询 ~4.46ms） |
| `topobelief/models/probe/voxel_decoder_baseline.py` | `DenseVoxelDecoder` | 传统稠密体素解码基线（对比显存/耗时与无网格拓扑探针优势） |
| `topobelief/models/probe/topo_losses.py` | `TopoProbeLoss` | 非对称安全间隙回归损失 + 锚点覆盖正则 + 置信度校准损失 |

## 2. 理论不变量（Proposition 2 & 3）

修改本模块时必须严格保留以下数学性质：

1. **1-Lipschitz 连续性（$\|\nabla_x F_\theta(x, z)\|_2 \le 1$）**：
   - `LipschitzCurveProbe` 的所有线性层均施加 `spectral_norm`，激活函数使用保 2-范数的 `GroupSort2`（将相邻通道两两排序，Jacobian 为置换矩阵，奇异值恒为 1）。
   - 给定曲线上的 $M$ 个采样锚点 $\{p_m\}$ 及其最大覆盖半径 $r_{\text{cover}}$（曲线上任意点到最近锚点的欧氏距离上界），整条连续曲线的安全间隙下界被严格认证为：
     $$d_{\text{cert}}(\gamma) = \min_{m=1,\dots,M} \hat{d}(p_m) - r_{\text{cover}}$$
   - **禁止**在探针主干中引入无谱范数约束的 `BatchNorm`、`LayerNorm` 或未缩放残差连接，否则 `tests/test_probe.py` 中的经验 Lipschitz 常数校验将失败。
2. **视场外零泄漏门控 (`TriStateEvidenceAggregator`)**：
   - 默认 `use_depth=false`；对于投影落在图像视场外的查询点，观测证据权重严格门控为 0，仅依赖场景潜码先验，防止虚假的高置信度穿透。

## 3. Stage 3 训练协议 (`scripts/train_stage3.py` / `trainer_stage3.py`)

- 加载 Stage 2 产物，**冻结** `DenseRGBDJEPA` 与 `OTCFMCoupledFlow`。
- 由 `QuerySampler` 构造飞行轨迹段与视线（LOS）曲线查询，结合解析障碍物真值间隙优化 `LipschitzCurveProbe`、`LearnedAnchorSelector` 与 `TriStateEvidenceAggregator`。

## 4. 二次开发指南与验证

- 切换探针/锚点消融配置（位于 `configs/model/probe/`）：
  - `lipschitz_learned_anchor.yaml`（默认完整版）
  - `uniform_anchor.yaml`（等距均匀锚点消融）
  - `lipschitz_depth_prior.yaml`（开启深度先验消融）
  - `dense_voxel_decoder.yaml`（稠密体素基线）
- **必跑测试**：`pytest -q tests/test_probe.py`（验证 1-Lipschitz 梯度上界、覆盖半径单调性、视场外零泄漏门控）。
