# 模块 02：JEPA 场景编码器与表征正则 (`models/jepa/`)

## 1. 模块文件清单

| 文件 | 核心类 / 函数 | 作用 |
| :--- | :--- | :--- |
| `topobelief/models/jepa/base.py` | `BaseSceneEncoder`, `BaseLatentPredictor`, `BaseJEPALoss` | 抽象基类接口 |
| `topobelief/models/jepa/rgbd_jepa.py` | `DenseRGBDJEPA`, `RGBSceneEncoder`, `ViewConditionedPredictor` | 主干 RGB-D / 纯 RGB 空间编码器与视角条件潜变量预测器 |
| `topobelief/models/jepa/lora.py` | `LoRALinear`, `inject_lora_modules`, `mark_only_lora_as_trainable` | 为冻结大模型（V-JEPA 2 / DINOv3）注入低秩适配器 |
| `topobelief/models/jepa/losses.py` | `DenseJEPALoss` | 视角预测一致损失 + SIGReg 高斯各向同性正则（防表征坍缩） |

## 2. 配置与架构规格

对应 Hydra 配置位于 `configs/model/jepa/`：
- `dense_rgbd_jepa.yaml`：默认轻量内置 ViT（`builtin_vit`，约 1.92M 参数，CPU 单次编码 ~4.8ms）。
- `vjepa2_lora.yaml`：接入 V-JEPA 2 预训练视觉基础模型 + LoRA 微调。
- `dinov3_lora.yaml`：接入 DINOv3 预训练视觉基础模型 + LoRA 微调。
- `no_gauss_reg.yaml`：消融配置（关闭 SIGReg 高斯正则项）。

### 输入 / 输出契约
- **输入**：`ObservationHistory`（使用 `rgb`, `depth`, `cam_poses`, `cam_intrinsics`, `dynamic_mask`）。
- **输出**：`LatentContext(tokens, spatial_coords, feature_map, static_token_mask)`：
  - `tokens`: `(B, N_tok, D)` 空间潜变量 token 序列；
  - `spatial_coords`: `(B, N_tok, 3)` 各 token 对应的 3D 锚点坐标；
  - `feature_map`: `(B, D, H_f, W_f)` 稠密空间特征图；
  - `static_token_mask`: `(B, N_tok)` 静态场景掩码（剔除动态目标 token，防止场景编码混入移动目标伪影）。

## 3. 关键设计细节

1. **纯 RGB 降级兼容**：当 `depth=None` 或切换至 `rgb_scene_encoder` 时，编码器自动走无深度投影分支，保证与 `TemporalCascadedMPCExecutor` 的纯 RGB 降级模式无缝衔接。
2. **动态目标屏蔽**：利用 `dynamic_mask` 抑制目标区域的场景 token，使场景潜变量专注于静态遮挡物拓扑。
3. **防坍缩正则 (`DenseJEPALoss`)**：结合 `ViewConditionedPredictor` 对跨帧相对位姿 `delta_pose` 的潜变量预测误差与特征协方差/均值高斯正则（SIGReg），避免 EMA 目标编码器坍缩。

## 4. 二次开发指南：接入新的视觉主干网络

1. 在 `topobelief/models/jepa/` 新建编码器类，继承 `BaseSceneEncoder`，并用 `@SCENE_ENCODER_REGISTRY.register("my_backbone_encoder")` 注册。
2. 实现 `forward(history: ObservationHistory) -> LatentContext`，确保输出维度 `D` 与下游 `STC-Flow` 的 `cond_dim` 一致（通过线性投影层对齐）。
3. 若主干参数量大，调用 `lora.py` 中的 `inject_lora_modules(backbone, r=8, alpha=16)` 并在训练器中冻结非 LoRA 权重。
4. 在 `topobelief/models/jepa/__init__.py` 导入新类，并在 `configs/model/jepa/my_backbone.yaml` 新建配置。
5. 运行 `pytest -q tests/test_world_model_e2e.py tests/test_module_benchmarks.py` 验证形状与前向耗时。
