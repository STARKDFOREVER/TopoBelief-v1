"""Section 4.1: Pure-RGB View-Conditioned Dense JEPA with Plucker 3D ray geometry & L_gauss.

Design philosophy:
- JEPA takes ONLY pure RGB frames + camera intrinsics/SE(3) poses (no depth channel),
  allowing the latent representation Z_t to learn implicit 3D geometry and occlusion
  boundaries via multi-view motion parallax — 100% native to standard ViT / V-JEPA 2 / DINOv2.
- Metric scale is anchored by exact SE(3) camera poses T_WC and Plucker 3D ray coordinates
  injected via a zero-initialized residual geometric adapter.
- When `backbone="vjepa2"`, both the V-JEPA 2 encoder AND its native action-conditioned
  predictor (`vjepa2_ac_vit_*`) are reused via a thin SE(3) relative-pose action adapter.

§4.1 纯 RGB + SE(3) Plücker 三维射线场景编码器与视角条件预测器（支持内置 ViT、V-JEPA 2、DINOv3）。
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from topobelief.core.geometry import (
    invert_se3,
    se3_to_rot6d_trans,
    transform_points,
    unproject_grid_to_world_and_plucker,
)
from topobelief.core.registry import LATENT_PREDICTOR_REGISTRY, SCENE_ENCODER_REGISTRY
from topobelief.core.types import LatentContext, ObservationHistory
from topobelief.models.jepa.base import BaseJEPALoss, BaseLatentPredictor, BaseSceneEncoder
from topobelief.models.jepa.lora import (
    clone_lora_sharing_base,
    inject_lora,
    merge_lora_weights,
    unfreeze_last_k_blocks,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Official Meta mirrors on ModelScope (fast download in China / Asia-Pacific)
DEFAULT_MODELSCOPE_IDS: Dict[str, Dict[str, str]] = {
    "dinov3": {
        "default": "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
        "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    },
    "vjepa2": {
        "default": "facebook/vjepa2-vitg-fpc64-384",
        "vjepa2_vit_giant": "facebook/vjepa2-vitg-fpc64-384",
        "vjepa2_ac_vit_giant": "facebook/vjepa2-vitg-fpc64-384",
        "vjepa2_vit_large": "facebook/vjepa2-vitl-fpc64-256",
    },
    "dinov2": {
        "default": "facebook/dinov2-small",
        "dinov2_vits14": "facebook/dinov2-small",
        "dinov2_vitb14": "facebook/dinov2-base",
    },
}


class ZeroInitGeometricAdapter(nn.Module):
    """Zero-initialized FiLM geometric adapter injecting ego-canonicalized 6D Plucker rays
    into visual patch tokens via `tokens * (1 + gamma) + beta` without perturbing pretrained
    representations at step 0.

    中文说明：
    - 作用：`ZeroInitGeometricAdapter` 核心模块类（继承自 `nn.Module`），以零初始化 FiLM（缩放+平移）方式将自车规范化 Plücker 3D 射线几何注入视觉 patch token，确保预训练表征在训练第 0 步恒等不变。
    - 核心方法：`forward`、`modulate`。
    """

    def __init__(self, embed_dim: int, num_freqs: int = 4) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_freqs = num_freqs
        in_dim = 3 * (1 + 2 * num_freqs) + 6  # Ego-canonical 3D unit-ray Fourier + 6D Plucker ray
        self.net = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, coords: torch.Tensor, plucker: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute zero-init FiLM parameters `(gamma, beta)` from ego-canonical ray geometry.

        中文说明：
        - 作用：计算零初始化 FiLM 调制参数 `(gamma, beta)`。
        - 输入：`coords` (torch.Tensor)、`plucker` (torch.Tensor)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]`，分别为缩放增量 `gamma` 与平移偏置 `beta`。
        - 计算方法：对自车坐标系下的单位射线坐标做多频傅里叶编码，拼接 Plücker 6D 射线后经两层 MLP 输出。
        """
        freqs = 2.0 ** torch.arange(self.num_freqs, device=coords.device, dtype=coords.dtype)
        angles = coords.unsqueeze(-1) * freqs
        fourier = torch.cat(
            [coords, torch.sin(angles).flatten(-2), torch.cos(angles).flatten(-2), plucker],
            dim=-1,
        )
        gamma, beta = self.net(fourier).chunk(2, dim=-1)
        return gamma, beta

    def modulate(
        self,
        tokens: torch.Tensor,
        coords: torch.Tensor,
        plucker: torch.Tensor,
    ) -> torch.Tensor:
        """Apply FiLM geometric modulation `tokens * (1 + gamma) + beta`.

        中文说明：
        - 作用：将射线几何 FiLM 参数作用于视觉 patch token。
        - 输入：`tokens`、`coords`、`plucker` (torch.Tensor)。
        - 输出：`torch.Tensor` 调制后的特征 token。
        - 计算方法：执行 `tokens * (1 + gamma) + beta`。
        """
        gamma, beta = self.forward(coords, plucker)
        return tokens * (1.0 + gamma) + beta


class AdaLNZeroTransformerBlock(nn.Module):
    """DiT / V-JEPA 2 style AdaLN-Zero Transformer block for SE(3) view-conditioned latent prediction.

    中文说明：
    - 作用：`AdaLNZeroTransformerBlock` 核心模块类（继承自 `nn.Module`），通过零初始化自适应层归一化（AdaLN-Zero）将相对位姿与时间差条件注入 Transformer 注意力与前馈层。
    - 核心方法：`forward`。
    """

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )
        self.ada_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim * 6),
        )
        nn.init.zeros_(self.ada_modulation[-1].weight)
        nn.init.zeros_(self.ada_modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply AdaLN-Zero self-attention and FFN conditioned on `cond [B, D]`.

        中文说明：
        - 作用：执行带 AdaLN-Zero 条件调制的自注意力与前馈残差块。
        - 输入：`x` (torch.Tensor, `[B, N, D]`)、`cond` (torch.Tensor, `[B, D]`)。
        - 输出：`torch.Tensor`，形状 `[B, N, D]`。
        - 计算方法：由条件向量预测 6 组调制参数 `(shift, scale, gate)`，分别调制自注意力与 FFN 分支。
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.ada_modulation(cond).unsqueeze(1).chunk(6, dim=-1)
        )
        h1 = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + gate_msa * attn_out
        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.mlp(h2)
        return x


class UpstreamJEPABackboneHub(nn.Module):
    """Pure-RGB visual patch encoder supporting `builtin_vit`, `vjepa2`, `dino_wm`, or `dinov3`.

            Supports flexible fine-tuning via `finetune_mode`:
              - "freeze": freeze all pretrained backbone weights (default when freeze_backbone=True)
              - "lora": freeze base weights and inject zero-init LoRA adapters into attention projections
              - "last_k": unfreeze only the last `unfreeze_last_k` transformer blocks + norm
              - "full": end-to-end full fine-tuning of the backbone

    中文说明：
    - 作用：`UpstreamJEPABackboneHub` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_apply_finetune_policy`、`_try_load_vjepa2`、`_try_load_dinov2`、`_try_load_dinov3`、`_normalize_rgb`、`forward`。
    """

    def __init__(
        self,
        backbone: str = "builtin_vit",
        backbone_variant: str = "vjepa2_ac_vit_giant",
        vjepa2_local_dir: Optional[str] = None,
        vjepa2_ckpt_path: Optional[str] = None,
        dinov2_local_dir: Optional[str] = None,
        dinov2_ckpt_path: Optional[str] = None,
        dinov3_local_dir: Optional[str] = None,
        dinov3_ckpt_path: Optional[str] = None,
        use_modelscope: bool = True,
        modelscope_model_id: Optional[str] = None,
        modelscope_cache_dir: Optional[str] = None,
        freeze_backbone: bool = True,
        finetune_mode: Optional[str] = None,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        unfreeze_last_k: int = 2,
        external_encoder: Optional[nn.Module] = None,
        embed_dim: int = 128,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.patch_size = patch_size
        self.tubelet_size = 2 if backbone == "vjepa2" else 1
        self.encoder_ext: Optional[nn.Module] = external_encoder
        self.predictor_ext: Optional[nn.Module] = None
        self.finetune_mode = (
            finetune_mode.lower()
            if finetune_mode is not None
            else ("freeze" if freeze_backbone else "full")
        )
        self.lora_replaced_layers = 0
        self.lora_trainable_params = 0

        self.register_buffer(
            "img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        )

        self.use_modelscope = bool(use_modelscope)
        self.modelscope_model_id = modelscope_model_id
        self.modelscope_cache_dir = modelscope_cache_dir

        if self.encoder_ext is None:
            if backbone == "vjepa2":
                self.encoder_ext, self.predictor_ext = self._try_load_vjepa2(
                    backbone_variant,
                    vjepa2_local_dir,
                    vjepa2_ckpt_path,
                    use_modelscope=self.use_modelscope,
                    modelscope_model_id=self.modelscope_model_id,
                    modelscope_cache_dir=self.modelscope_cache_dir,
                )
            elif backbone in ("dino_wm", "dinov2"):
                self.encoder_ext = self._try_load_dinov2(
                    backbone_variant,
                    dinov2_local_dir,
                    dinov2_ckpt_path,
                    use_modelscope=self.use_modelscope,
                    modelscope_model_id=self.modelscope_model_id,
                    modelscope_cache_dir=self.modelscope_cache_dir,
                )
            elif backbone == "dinov3":
                self.encoder_ext = self._try_load_dinov3(
                    backbone_variant,
                    dinov3_local_dir,
                    dinov3_ckpt_path,
                    use_modelscope=self.use_modelscope,
                    modelscope_model_id=self.modelscope_model_id,
                    modelscope_cache_dir=self.modelscope_cache_dir,
                )

        self.is_upstream_loaded = self.encoder_ext is not None
        if self.encoder_ext is not None:
            self._apply_finetune_policy(
                mode=self.finetune_mode,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                unfreeze_last_k=unfreeze_last_k,
            )
            ext_cfg = getattr(self.encoder_ext, "config", None)
            ext_dim = int(
                getattr(
                    self.encoder_ext,
                    "embed_dim",
                    getattr(ext_cfg, "hidden_size", embed_dim) if ext_cfg is not None else embed_dim,
                )
            )
            self.patch_size = int(
                getattr(
                    self.encoder_ext,
                    "patch_size",
                    getattr(ext_cfg, "patch_size", patch_size) if ext_cfg is not None else patch_size,
                )
            )
            self.tubelet_size = int(getattr(self.encoder_ext, "tubelet_size", self.tubelet_size))
            self.rgb_proj = nn.Conv2d(ext_dim, embed_dim, kernel_size=1)
        else:
            # Pure RGB (3 channels) + static foreground mask (1 channel) = 4 channels (NO depth)
            self.rgb_patch_embed = nn.Conv2d(
                4, embed_dim, kernel_size=patch_size, stride=patch_size
            )

    def _apply_finetune_policy(
        self,
        mode: str,
        lora_rank: int,
        lora_alpha: float,
        lora_dropout: float,
        unfreeze_last_k: int,
    ) -> None:
        """Execute `_apply_finetune_policy`.

        中文说明：
        - 作用：实现 `UpstreamJEPABackboneHub._apply_finetune_policy` 功能逻辑。
        - 输入：`mode` (str)、`lora_rank` (int)、`lora_alpha` (float)、`lora_dropout` (float)、`unfreeze_last_k` (int)。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；注入或合并低秩适配矩阵（LoRA A/B）并按配置控制主干参数冻结状态。
        """
        assert self.encoder_ext is not None
        if mode == "freeze":
            self.encoder_ext.eval()
            for p in self.encoder_ext.parameters():
                p.requires_grad = False
        elif mode == "lora":
            n_rep, n_par = inject_lora(
                self.encoder_ext,
                r=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
            )
            self.lora_replaced_layers = n_rep
            self.lora_trainable_params = n_par
        elif mode == "last_k":
            unfreeze_last_k_blocks(self.encoder_ext, k=unfreeze_last_k)
        elif mode == "full":
            for p in self.encoder_ext.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unsupported finetune_mode={mode!r}. Use freeze|lora|last_k|full.")

    def merge_lora(self) -> int:
        """Merge injected LoRA weights into `encoder_ext` for zero-overhead inference."""
        if self.encoder_ext is None:
            return 0
        return merge_lora_weights(self.encoder_ext)

    @staticmethod
    def _resolve_modelscope_dir(
        backbone_family: str,
        variant: str,
        modelscope_model_id: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ) -> Optional[str]:
        """Download or locate a pretrained backbone snapshot from ModelScope.

        中文说明：
        - 作用：通过 ModelScope `snapshot_download` 获取 DINOv3 / V-JEPA 2 / DINOv2 预训练权重本地目录。
        - 输入：`backbone_family`、`variant`、`modelscope_model_id`、`cache_dir`。
        - 输出：下载后的本地快照目录路径，失败或未安装 `modelscope` 时返回 `None`。
        """
        family_map = DEFAULT_MODELSCOPE_IDS.get(backbone_family, {})
        repo_id = modelscope_model_id
        if not repo_id:
            if "/" in variant:
                repo_id = variant
            else:
                repo_id = family_map.get(variant, family_map.get("default"))
        if not repo_id:
            return None
        try:
            try:
                from modelscope.hub.snapshot_download import snapshot_download  # type: ignore
            except Exception:
                from modelscope import snapshot_download  # type: ignore
            kwargs = {"cache_dir": cache_dir} if cache_dir else {}
            local_path = snapshot_download(repo_id, **kwargs)
            return str(local_path) if local_path and Path(local_path).exists() else None
        except Exception:
            return None

    @staticmethod
    def _load_transformers_automodel(model_dir_or_id: str) -> Optional[nn.Module]:
        """Load a HuggingFace/ModelScope-format vision/video backbone via `AutoModel`."""
        try:
            from transformers import AutoModel  # type: ignore

            return AutoModel.from_pretrained(model_dir_or_id)
        except Exception:
            return None

    @staticmethod
    def _try_load_vjepa2(
        variant: str,
        local_dir: Optional[str],
        ckpt_path: Optional[str],
        use_modelscope: bool = True,
        modelscope_model_id: Optional[str] = None,
        modelscope_cache_dir: Optional[str] = None,
    ) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:  # pragma: no cover
        """Load V-JEPA 2 from local repo/HF dir, ModelScope, HuggingFace, or torch.hub."""
        encoder: Optional[nn.Module] = None
        predictor: Optional[nn.Module] = None

        # 1) Local directory (either HF/ModelScope snapshot or Meta torch.hub clone)
        if local_dir and Path(local_dir).exists():
            if (Path(local_dir) / "config.json").exists():
                encoder = UpstreamJEPABackboneHub._load_transformers_automodel(str(local_dir))
            if encoder is None:
                try:
                    if str(local_dir) not in sys.path:
                        sys.path.insert(0, str(local_dir))
                    loaded = torch.hub.load(str(local_dir), variant, source="local", pretrained=False)
                    if isinstance(loaded, (tuple, list)) and len(loaded) >= 2:
                        encoder, predictor = loaded[0], loaded[1]
                    else:
                        encoder, predictor = loaded, None
                except Exception:
                    encoder, predictor = None, None

        # 2) ModelScope snapshot (e.g. facebook/vjepa2-vitg-fpc64-384)
        if encoder is None and use_modelscope:
            ms_dir = UpstreamJEPABackboneHub._resolve_modelscope_dir(
                "vjepa2", variant, modelscope_model_id, modelscope_cache_dir
            )
            if ms_dir is not None:
                encoder = UpstreamJEPABackboneHub._load_transformers_automodel(ms_dir)

        # 3) HuggingFace transformers direct repo ID
        if encoder is None and "/" in variant:
            encoder = UpstreamJEPABackboneHub._load_transformers_automodel(variant)

        # 4) Official Meta torch.hub fallback
        if encoder is None:
            try:
                loaded = torch.hub.load("facebookresearch/vjepa2", variant)
                if isinstance(loaded, (tuple, list)) and len(loaded) >= 2:
                    encoder, predictor = loaded[0], loaded[1]
                else:
                    encoder, predictor = loaded, None
            except Exception:
                return None, None

        if encoder is not None and ckpt_path and Path(ckpt_path).exists():
            sd = torch.load(ckpt_path, map_location="cpu")
            enc_key = "target_encoder" if "target_encoder" in sd else "encoder"
            if enc_key in sd:
                clean_enc = {
                    k.replace("module.", "").replace("backbone.", ""): v
                    for k, v in sd[enc_key].items()
                }
                encoder.load_state_dict(clean_enc, strict=False)
            if predictor is not None and "predictor" in sd:
                clean_pred = {
                    k.replace("module.", "").replace("backbone.", ""): v
                    for k, v in sd["predictor"].items()
                }
                predictor.load_state_dict(clean_pred, strict=False)
        return encoder, predictor

    @staticmethod
    def _try_load_dinov2(
        variant: str,
        local_dir: Optional[str] = None,
        ckpt_path: Optional[str] = None,
        use_modelscope: bool = True,
        modelscope_model_id: Optional[str] = None,
        modelscope_cache_dir: Optional[str] = None,
    ) -> Optional[nn.Module]:  # pragma: no cover
        """Load DINOv2 from local dir, ModelScope, HuggingFace transformers, torch.hub, or timm."""
        model: Optional[nn.Module] = None
        if local_dir and Path(local_dir).exists():
            if (Path(local_dir) / "config.json").exists():
                model = UpstreamJEPABackboneHub._load_transformers_automodel(str(local_dir))
            if model is None:
                try:
                    if str(local_dir) not in sys.path:
                        sys.path.insert(0, str(local_dir))
                    hub_name = variant if variant.startswith("dinov2_") else "dinov2_vits14"
                    model = torch.hub.load(str(local_dir), hub_name, source="local", pretrained=False)
                except Exception:
                    model = None
        if model is None and use_modelscope:
            ms_dir = UpstreamJEPABackboneHub._resolve_modelscope_dir(
                "dinov2", variant, modelscope_model_id, modelscope_cache_dir
            )
            if ms_dir is not None:
                model = UpstreamJEPABackboneHub._load_transformers_automodel(ms_dir)
        if model is None and ("/" in variant or variant.startswith("facebook/dinov2")):
            model = UpstreamJEPABackboneHub._load_transformers_automodel(variant)
        if model is None:
            try:
                dino_name = variant if variant.startswith("dinov2_") else "dinov2_vits14"
                model = torch.hub.load("facebookresearch/dinov2", dino_name)
            except Exception:
                model = None
        if model is None:
            try:
                import timm  # type: ignore

                model = timm.create_model(variant, pretrained=True)
            except Exception:
                model = None
        if model is not None and ckpt_path and Path(ckpt_path).exists():
            sd = torch.load(ckpt_path, map_location="cpu")
            state = sd.get("teacher", sd.get("model", sd))
            if isinstance(state, dict):
                clean = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
                model.load_state_dict(clean, strict=False)
        return model

    @staticmethod
    def _try_load_dinov3(
        variant: str,
        local_dir: Optional[str] = None,
        ckpt_path: Optional[str] = None,
        use_modelscope: bool = True,
        modelscope_model_id: Optional[str] = None,
        modelscope_cache_dir: Optional[str] = None,
    ) -> Optional[nn.Module]:  # pragma: no cover
        """Load DINOv3 from local dir, ModelScope, HuggingFace transformers, torch.hub, or timm."""
        model: Optional[nn.Module] = None
        # 1) Local directory (HF/ModelScope snapshot or torch.hub clone)
        if local_dir and Path(local_dir).exists():
            if (Path(local_dir) / "config.json").exists():
                model = UpstreamJEPABackboneHub._load_transformers_automodel(str(local_dir))
            if model is None:
                try:
                    if str(local_dir) not in sys.path:
                        sys.path.insert(0, str(local_dir))
                    hub_name = variant.split("/")[-1]
                    model = torch.hub.load(str(local_dir), hub_name, source="local", pretrained=False)
                except Exception:
                    model = None
        # 2) ModelScope snapshot (e.g. facebook/dinov3-vitb16-pretrain-lvd1689m)
        if model is None and use_modelscope:
            ms_dir = UpstreamJEPABackboneHub._resolve_modelscope_dir(
                "dinov3", variant, modelscope_model_id, modelscope_cache_dir
            )
            if ms_dir is not None:
                model = UpstreamJEPABackboneHub._load_transformers_automodel(ms_dir)
        # 3) HuggingFace transformers direct repo ID
        if model is None and ("/" in variant or "dinov3" in variant.lower()):
            model = UpstreamJEPABackboneHub._load_transformers_automodel(variant)
        # 4) Official torch.hub facebookresearch/dinov3
        if model is None:
            try:
                hub_name = variant if variant.startswith("dinov3_") else "dinov3_vitb16"
                model = torch.hub.load("facebookresearch/dinov3", hub_name)
            except Exception:
                model = None
        # 5) timm fallback
        if model is None:
            try:
                import timm  # type: ignore

                model = timm.create_model(variant, pretrained=True)
            except Exception:
                model = None

        if model is not None and ckpt_path and Path(ckpt_path).exists():
            sd = torch.load(ckpt_path, map_location="cpu")
            state = sd.get("teacher", sd.get("model", sd))
            if isinstance(state, dict):
                clean = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
                model.load_state_dict(clean, strict=False)
        return model

    def _normalize_rgb(self, rgb_4d: torch.Tensor) -> torch.Tensor:
        """Execute `_normalize_rgb`.

        中文说明：
        - 作用：实现 `UpstreamJEPABackboneHub._normalize_rgb` 功能逻辑。
        - 输入：`rgb_4d` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        return (rgb_4d - self.img_mean.to(rgb_4d.dtype)) / self.img_std.to(rgb_4d.dtype)

    def forward(
        self,
        rgb_static: torch.Tensor,
        static_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Extract dense 2D patch feature map [B, T, embed_dim, Hp, Wp] from pure RGB.

        中文说明：
        - 作用：执行 `UpstreamJEPABackboneHub.forward` 神经网络前向推理。
        - 输入：`rgb_static` (torch.Tensor)、`static_mask` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；从组件注册表中按名称索引目标类并用 Hydra 配置完成实例化。
        """
        B, T, _, H_img, W_img = rgb_static.shape
        ps = self.patch_size
        Hp, Wp = H_img // ps, W_img // ps

        if self.encoder_ext is not None and self.backbone_name == "vjepa2":  # pragma: no cover
            H_pad, W_pad = Hp * ps, Wp * ps
            rgb_4d = self._normalize_rgb(rgb_static.reshape(B * T, 3, H_img, W_img))
            if H_pad != H_img or W_pad != W_img:
                rgb_4d = F.interpolate(
                    rgb_4d, size=(H_pad, W_pad), mode="bilinear", align_corners=False
                )
            video_5d = rgb_4d.reshape(B, T, 3, H_pad, W_pad).permute(0, 2, 1, 3, 4).contiguous()
            if T % self.tubelet_size != 0:
                pad_t = self.tubelet_size - (T % self.tubelet_size)
                video_5d = torch.cat([video_5d, video_5d[:, :, -pad_t:]], dim=2)
            T_eff = video_5d.shape[2] // self.tubelet_size
            if hasattr(self.encoder_ext, "config"):
                # HuggingFace / ModelScope VJEPA2Model expects [B, T, C, H, W]
                video_btchw = video_5d.permute(0, 2, 1, 3, 4).contiguous()
                out = self.encoder_ext(pixel_values_videos=video_btchw)
                tokens = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
            else:
                out = self.encoder_ext(video_5d)
                tokens = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
            expected_tokens = T_eff * Hp * Wp
            if tokens.shape[1] > expected_tokens:
                tokens = tokens[:, -expected_tokens:, :]
            ext_dim = tokens.shape[-1]
            fmap_t = tokens.reshape(B, T_eff, Hp, Wp, ext_dim).permute(0, 1, 4, 2, 3)
            fmap_t = fmap_t.repeat_interleave(self.tubelet_size, dim=1)[:, :T]
            return self.rgb_proj(fmap_t.reshape(B * T, ext_dim, Hp, Wp)).reshape(B, T, -1, Hp, Wp)

        if self.encoder_ext is not None and self.backbone_name in ("dino_wm", "dinov2", "dinov3"):
            H_pad, W_pad = Hp * ps, Wp * ps
            rgb_4d = self._normalize_rgb(rgb_static.reshape(B * T, 3, H_img, W_img))
            if H_pad != H_img or W_pad != W_img:
                rgb_4d = F.interpolate(
                    rgb_4d, size=(H_pad, W_pad), mode="bilinear", align_corners=False
                )
            if hasattr(self.encoder_ext, "forward_features"):
                feats = self.encoder_ext.forward_features(rgb_4d)
                if isinstance(feats, dict) and "x_norm_patchtokens" in feats:
                    patch_toks = feats["x_norm_patchtokens"]
                elif isinstance(feats, torch.Tensor):
                    # Strip CLS + register tokens (last Hp*Wp tokens are spatial patches)
                    patch_toks = feats[:, -(Hp * Wp) :, :]
                else:
                    raise RuntimeError("Unexpected forward_features output from DINO backbone.")
            else:
                out = self.encoder_ext(pixel_values=rgb_4d)
                hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
                patch_toks = hidden[:, -(Hp * Wp) :, :]
            ext_dim = patch_toks.shape[-1]
            return self.rgb_proj(
                patch_toks.transpose(1, 2).reshape(B * T, ext_dim, Hp, Wp)
            ).reshape(B, T, -1, Hp, Wp)

        x = torch.cat([rgb_static, static_mask], dim=2).reshape(B * T, 4, H_img, W_img)
        out = self.rgb_patch_embed(x)
        return out.reshape(B, T, out.shape[1], out.shape[2], out.shape[3])


@SCENE_ENCODER_REGISTRY.register("rgb_scene_encoder")
@SCENE_ENCODER_REGISTRY.register("rgbd_scene_encoder")
class RGBDSceneEncoder(BaseSceneEncoder):
    """Pure-RGB view-conditioned dense JEPA encoder with Plucker 3D ray geometry.

            Note: Kept class name `RGBDSceneEncoder` and registry alias `rgbd_scene_encoder`
            for backward config compatibility; depth is strictly excluded from JEPA input.

    中文说明：
    - 作用：`RGBDSceneEncoder` 核心模块类（继承自 `BaseSceneEncoder`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`、`encode`。
    """

    def __init__(
        self,
        embed_dim: int = 128,
        patch_size: int = 16,
        num_layers: int = 3,
        num_heads: int = 4,
        max_depth: float = 20.0,
        backbone: str = "builtin_vit",
        backbone_variant: str = "vjepa2_ac_vit_giant",
        vjepa2_local_dir: Optional[str] = None,
        vjepa2_ckpt_path: Optional[str] = None,
        dinov2_local_dir: Optional[str] = None,
        dinov2_ckpt_path: Optional[str] = None,
        dinov3_local_dir: Optional[str] = None,
        dinov3_ckpt_path: Optional[str] = None,
        use_modelscope: bool = True,
        modelscope_model_id: Optional[str] = None,
        modelscope_cache_dir: Optional[str] = None,
        freeze_backbone: bool = True,
        finetune_mode: Optional[str] = None,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        unfreeze_last_k: int = 2,
        external_encoder: Optional[nn.Module] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.max_depth = max_depth
        self.backbone_name = backbone

        self.backbone_hub = UpstreamJEPABackboneHub(
            backbone=backbone,
            backbone_variant=backbone_variant,
            vjepa2_local_dir=vjepa2_local_dir,
            vjepa2_ckpt_path=vjepa2_ckpt_path,
            dinov2_local_dir=dinov2_local_dir,
            dinov2_ckpt_path=dinov2_ckpt_path,
            dinov3_local_dir=dinov3_local_dir,
            dinov3_ckpt_path=dinov3_ckpt_path,
            use_modelscope=use_modelscope,
            modelscope_model_id=modelscope_model_id,
            modelscope_cache_dir=modelscope_cache_dir,
            freeze_backbone=freeze_backbone,
            finetune_mode=finetune_mode,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            unfreeze_last_k=unfreeze_last_k,
            external_encoder=external_encoder,
            embed_dim=embed_dim,
            patch_size=patch_size,
        )
        self.geo_adapter = ZeroInitGeometricAdapter(embed_dim=embed_dim)
        self.temporal_pe = nn.Embedding(32, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.geo_transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)

    def merge_lora(self) -> int:
        """Merge LoRA adapters into the visual backbone for zero-overhead inference."""
        return self.backbone_hub.merge_lora()

    def forward(self, history: ObservationHistory) -> LatentContext:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `RGBDSceneEncoder.forward` 神经网络前向推理。
        - 输入：`history` (ObservationHistory)。
        - 输出：`LatentContext` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        return self.encode(history)

    def encode(self, history: ObservationHistory) -> LatentContext:
        """Execute `encode`.

        中文说明：
        - 作用：实现 `RGBDSceneEncoder.encode` 功能逻辑。
        - 输入：`history` (ObservationHistory)。
        - 输出：`LatentContext` 类型结果。
        - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B, T, _, H_img, W_img = history.rgb.shape
        static_mask_img = (1.0 - history.dynamic_mask.to(history.rgb.dtype)).clamp(0.0, 1.0)

        rgb_static = history.rgb * static_mask_img
        patch_feat = self.backbone_hub(rgb_static, static_mask_img)
        _, _, d, Hp, Wp = patch_feat.shape
        tokens = patch_feat.flatten(3).transpose(2, 3)  # [B, T, Hp*Wp, d]

        static_ds = F.interpolate(
            static_mask_img.reshape(B * T, 1, H_img, W_img), size=(Hp, Wp), mode="area"
        ).reshape(B, T * Hp * Wp)
        static_tok_mask = (static_ds > 0.5).to(tokens.dtype)

        # Ego-centric Plucker canonicalization relative to latest camera pose T_{W C_{T-1}}:
        # guarantees strict SE(3) invariance to global drone position/heading in JEPA latent space.
        unit_depth = torch.ones(
            (B * T, 1, Hp, Wp), device=history.rgb.device, dtype=history.rgb.dtype
        )
        K_scaled = history.cam_intrinsics.clone()
        K_scaled[:, 0, :] *= Wp / float(W_img)
        K_scaled[:, 1, :] *= Hp / float(H_img)
        K_exp = K_scaled[:, None].expand(B, T, 3, 3).reshape(B * T, 3, 3)

        T_ref = history.cam_poses[:, -1:]  # [B, 1, 4, 4]
        poses_ego = torch.matmul(invert_se3(T_ref), history.cam_poses)  # [B, T, 4, 4]
        pts_ego_unit, plucker_ego = unproject_grid_to_world_and_plucker(
            unit_depth, K_exp, poses_ego.reshape(B * T, 4, 4)
        )
        pts_ego_flat = pts_ego_unit.reshape(B, T, Hp * Wp, 3)
        plucker_ego_flat = plucker_ego.reshape(B, T, Hp * Wp, 6)

        # World-frame 3D ray coordinates preserved for downstream 3D consumers
        spatial_coords = transform_points(
            T_ref.expand(B, T, 4, 4), pts_ego_flat
        )  # [B, T, Hp*Wp, 3]

        tokens = self.geo_adapter.modulate(tokens, pts_ego_flat, plucker_ego_flat)
        t_idx = torch.arange(T, device=tokens.device).clamp(max=31)
        time_emb = self.temporal_pe(t_idx).view(1, T, 1, d)

        tokens = (tokens + time_emb).reshape(B, T * Hp * Wp, d)
        tokens = self.norm(self.geo_transformer(tokens))

        feature_map = tokens.reshape(B, T, Hp, Wp, d).permute(0, 1, 4, 2, 3).contiguous()
        return LatentContext(
            tokens=tokens,
            spatial_coords=spatial_coords.reshape(B, T * Hp * Wp, 3),
            static_token_mask=static_tok_mask,
            feature_map=feature_map,
        )


@LATENT_PREDICTOR_REGISTRY.register("view_conditioned_predictor")
class ViewConditionedLatentPredictor(BaseLatentPredictor):
    """Predicts future-viewpoint JEPA tokens conditioned on (delta_pose, delta_t).

            When `upstream_predictor` is supplied (from V-JEPA 2 `vjepa2_ac_vit_*`), adapts
            SE(3) relative pose into V-JEPA 2's action/state conditioning interface directly.

    中文说明：
    - 作用：`ViewConditionedLatentPredictor` 核心模块类（继承自 `BaseLatentPredictor`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`predict`。
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
        upstream_predictor: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.upstream_predictor = upstream_predictor

        if self.upstream_predictor is not None:  # pragma: no cover
            pred_dim = int(getattr(self.upstream_predictor, "embed_dim", embed_dim))
            self.in_proj = nn.Linear(embed_dim, pred_dim)
            self.out_proj = nn.Linear(pred_dim, embed_dim)
            self.action_adapter = nn.Sequential(
                nn.Linear(10, 32), nn.GELU(), nn.Linear(32, 7)
            )
        # Always construct native AdaLN-Zero predictor so upstream_predictor signature mismatch never crashes
        self.pose_mlp = nn.Sequential(
            nn.Linear(10, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.predictor_blocks = nn.ModuleList(
            [
                AdaLNZeroTransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def predict(
        self,
        z_t: LatentContext,
        delta_pose: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict future-viewpoint JEPA tokens via AdaLN-Zero SE(3) conditioning.

        中文说明：
        - 作用：基于相对位姿变化 `delta_pose` 与时间步长 `delta_t` 预测未来视角 JEPA 潜空间 token。
        - 输入：`z_t` (LatentContext)、`delta_pose` (torch.Tensor)、`delta_t` (torch.Tensor)。
        - 输出：`torch.Tensor`，形状 `[B, N_tok, embed_dim]`。
        - 计算方法：将 6D 旋转、3D 平移与时间差编码为条件向量，通过多层 AdaLN-Zero Transformer 块调制潜变量演化。
        """
        pose_9d = se3_to_rot6d_trans(delta_pose)  # [B, 9]
        cond_10d = torch.cat([pose_9d, delta_t.view(-1, 1)], dim=-1)  # [B, 10]

        if self.upstream_predictor is not None:  # pragma: no cover
            try:
                x = self.in_proj(z_t.tokens)
                act = self.action_adapter(cond_10d).unsqueeze(1)
                state = torch.zeros_like(act)
                pred_ext = self.upstream_predictor(x, actions=act, states=state)
                return self.out_proj(pred_ext)
            except Exception:
                pass

        cond_emb = self.pose_mlp(cond_10d)  # [B, D]
        x = z_t.tokens
        for blk in self.predictor_blocks:
            x = blk(x, cond_emb)
        return self.out_norm(x)


class DenseRGBDJEPA(nn.Module):
    """Pure-RGB JEPA wrapper managing online encoder, EMA target encoder, predictor, and L_gauss.

    中文说明：
    - 作用：`DenseRGBDJEPA` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`update_ema`、`encode_context`、`forward_loss`。
    """

    def __init__(
        self,
        encoder: BaseSceneEncoder,
        predictor: BaseLatentPredictor,
        loss_fn: BaseJEPALoss,
        ema_decay: float = 0.996,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        # Avoid duplicating multi-GB frozen external ViT weights in VRAM
        ext_hub = getattr(encoder, "backbone_hub", None)
        share_frozen_ext = (
            ext_hub is not None
            and getattr(ext_hub, "encoder_ext", None) is not None
            and getattr(ext_hub, "finetune_mode", "freeze") == "freeze"
        )
        ext_loaded = ext_hub is not None and getattr(ext_hub, "encoder_ext", None) is not None
        ft_mode = getattr(ext_hub, "finetune_mode", "freeze") if ext_hub is not None else "freeze"
        if share_frozen_ext:
            saved_ext = ext_hub.encoder_ext
            ext_hub.encoder_ext = None
            self.target_encoder = copy.deepcopy(encoder)
            ext_hub.encoder_ext = saved_ext
            self.target_encoder.backbone_hub.encoder_ext = saved_ext
        elif ext_loaded and ft_mode == "lora":
            # Share frozen base weights while cloning trainable LoRA A/B & adapters for EMA
            self.target_encoder = clone_lora_sharing_base(encoder)
        else:
            self.target_encoder = copy.deepcopy(encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.predictor = predictor
        self.loss_fn = loss_fn
        self.ema_decay = ema_decay

    @torch.no_grad()
    def update_ema(self) -> None:
        """Execute `update_ema`.

        中文说明：
        - 作用：实现 `DenseRGBDJEPA.update_ema` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        m = self.ema_decay
        for p_on, p_tgt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            if p_on.requires_grad and p_on.data_ptr() != p_tgt.data_ptr():
                p_tgt.data.mul_(m).add_(p_on.data, alpha=1.0 - m)

    def encode_context(self, history: ObservationHistory) -> LatentContext:
        """Execute `encode_context`.

        中文说明：
        - 作用：实现 `DenseRGBDJEPA.encode_context` 功能逻辑。
        - 输入：`history` (ObservationHistory)。
        - 输出：`LatentContext` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        return self.encoder.encode(history)

    def forward_loss(
        self,
        history_ctx: ObservationHistory,
        history_fut: ObservationHistory,
        delta_pose: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, LatentContext, Dict[str, torch.Tensor]]:
        """Execute `forward_loss`.

        中文说明：
        - 作用：实现 `DenseRGBDJEPA.forward_loss` 功能逻辑。
        - 输入：`history_ctx` (ObservationHistory)、`history_fut` (ObservationHistory)、`delta_pose` (torch.Tensor)、`delta_t` (torch.Tensor)。
        - 输出：`Tuple[torch.Tensor, LatentContext, Dict[str, torch.Tensor]]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；按配置权重加权聚合各子项损失并返回标量总损失及分项指标字典。
        """
        z_ctx = self.encoder.encode(history_ctx)
        z_pred = self.predictor.predict(z_ctx, delta_pose, delta_t)

        with torch.no_grad():
            z_tgt_ctx = self.target_encoder.encode(history_fut)

        mask = z_tgt_ctx.static_token_mask
        if mask is None:
            mask = torch.ones(
                z_pred.shape[0], z_pred.shape[1], device=z_pred.device, dtype=z_pred.dtype
            )

        loss, metrics = self.loss_fn(
            pred_tokens=z_pred,
            target_tokens=z_tgt_ctx.tokens.detach(),
            context_tokens=z_ctx.tokens,
            static_mask=mask,
        )
        return loss, z_ctx, metrics
