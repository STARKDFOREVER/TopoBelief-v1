"""Section 4.1 JEPA loss: masked L1 + cosine latent prediction + isotropic Gaussian anti-collapse L_gauss (Eq. 9).

抗表征坍缩的 Dense JEPA 损失（方差/协方差正则、9 点高斯切片 Epps-Pulley 分布对齐与 L1+余弦潜空间预测损失）。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from topobelief.core.registry import JEPA_LOSS_REGISTRY
from topobelief.models.jepa.base import BaseJEPALoss


@JEPA_LOSS_REGISTRY.register("dense_jepa_loss")
class JEPALoss(BaseJEPALoss):
    """Target-masked L1 + cosine latent prediction loss + isotropic Gaussian anti-collapse regularization.

    Combines moment matching (mean=0, variance=1, off-diagonal covariance=0) with a
    9-point sliced 1D Epps-Pulley characteristic-function test for isotropic Gaussianity.
    Setting `beta_reg = 0.0` reproduces Table 3 ablation `w/o JEPA Gaussian Reg`.

    中文说明：
    - 作用：`JEPALoss` 核心模块类（继承自 `BaseJEPALoss`），负责联合优化视角条件潜空间预测精度（L1 + 余弦方向对齐）与各向同性高斯防坍缩正则（SIGReg）。
    - 核心方法：`_epps_pulley_1d`、`isotropic_gaussian_reg`、`forward`。
    """

    def __init__(
        self,
        beta_reg: float = 0.1,
        cov_weight: float = 1.0,
        var_weight: float = 1.0,
        mean_weight: float = 0.5,
        epps_pulley_weight: float = 0.25,
        cosine_weight: float = 0.2,
        num_slices: int = 16,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.beta_reg = float(beta_reg)
        self.cov_weight = float(cov_weight)
        self.var_weight = float(var_weight)
        self.mean_weight = float(mean_weight)
        self.epps_pulley_weight = float(epps_pulley_weight)
        self.cosine_weight = float(cosine_weight)
        self.num_slices = int(num_slices)
        self.eps = float(eps)

    def _epps_pulley_1d(self, proj: torch.Tensor) -> torch.Tensor:
        """Sliced characteristic-function Gaussianity test against N(0, 1) on a 9-point grid.

        Args:
            proj: [M, K_slices] standardized 1D projections.

        中文说明：
        - 作用：在 9 点频率网格上计算随机 1D 投影特征函数与标准正态分布 N(0, 1) 的 Epps-Pulley 距离。
        - 输入：`proj` (torch.Tensor)。
        - 输出：`torch.Tensor` 标量损失。
        - 计算方法：比较经验特征函数实部/虚部与 `exp(-0.5 * t^2)` 的加权均方误差。
        """
        t_grid = torch.linspace(0.25, 3.0, 9, device=proj.device, dtype=proj.dtype)  # [G]
        angles = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)  # [M, K_slices, G]
        emp_cos = torch.cos(angles).mean(dim=0)  # [K_slices, G]
        emp_sin = torch.sin(angles).mean(dim=0)
        target_cf = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
        weights = torch.exp(-0.25 * (t_grid ** 2)).view(1, -1)
        return (((emp_cos - target_cf) ** 2 + emp_sin ** 2) * weights).mean()

    def isotropic_gaussian_reg(
        self,
        tokens: torch.Tensor,
        static_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute L_gauss(Z_t) on static tokens encouraging Z_t ~ N(0, I).

        中文说明：
        - 作用：对静态场景潜变量施加均值、方差、非对角协方差与切片 Epps-Pulley 各向同性高斯正则。
        - 输入：`tokens` (torch.Tensor)、`static_mask` (Optional[torch.Tensor])。
        - 输出：`torch.Tensor` 标量正则损失。
        - 计算方法：基于静态掩码过滤动态目标后计算批内样本统计量与随机投影特征函数偏差。
        """
        flat = tokens.reshape(-1, tokens.shape[-1])
        if static_mask is not None:
            valid = static_mask.reshape(-1) > 0.5
            if valid.sum() >= 4:
                flat = flat[valid]

        M, d = flat.shape
        if M < 4:
            return flat.new_zeros(())

        mean = flat.mean(dim=0)
        centered = flat - mean
        cov = (centered.T @ centered) / (M - 1)

        diag = torch.diagonal(cov)
        off_diag = cov - torch.diag(diag)

        mean_loss = (mean ** 2).mean()
        var_loss = F.relu(1.0 - torch.sqrt(diag.clamp(min=self.eps))).mean() + (
            (diag - 1.0) ** 2
        ).mean()
        cov_loss = (off_diag ** 2).sum() / max(d * (d - 1), 1)

        loss = (
            self.mean_weight * mean_loss
            + self.var_weight * var_loss
            + self.cov_weight * cov_loss
        )
        if self.epps_pulley_weight > 0.0 and self.num_slices > 0:
            dirs = torch.randn(d, self.num_slices, device=flat.device, dtype=flat.dtype)
            dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=self.eps)
            proj = flat @ dirs  # [M, num_slices]
            loss = loss + self.epps_pulley_weight * self._epps_pulley_1d(proj)

        return loss

    def forward(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        context_tokens: torch.Tensor,
        static_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute L_JEPA = L_masked_(L1 + cos) + beta_reg * L_gauss.

        中文说明：
        - 作用：执行 `JEPALoss.forward` 计算总 JEPA 损失及分项日志。
        - 输入：`pred_tokens`、`target_tokens`、`context_tokens`、`static_mask`。
        - 输出：`Tuple[torch.Tensor, Dict[str, torch.Tensor]]`。
        - 计算方法：在 LayerNorm 规范化潜空间上计算静态区域掩码 L1 与余弦对齐损失，并叠加 SIGReg 防坍缩正则。
        """
        target_norm = F.layer_norm(target_tokens.detach(), (target_tokens.shape[-1],))
        pred_norm = F.layer_norm(pred_tokens, (pred_tokens.shape[-1],))
        l1_per_tok = F.l1_loss(pred_norm, target_norm, reduction="none").mean(dim=-1)
        cos_per_tok = 1.0 - F.cosine_similarity(pred_norm, target_norm, dim=-1, eps=self.eps)
        pred_per_tok = l1_per_tok + self.cosine_weight * cos_per_tok

        if static_mask is not None:
            mask = static_mask.to(pred_per_tok.dtype)
            l_pred = (pred_per_tok * mask).sum() / mask.sum().clamp(min=1.0)
        else:
            l_pred = pred_per_tok.mean()

        if self.beta_reg > 0.0:
            l_gauss = self.isotropic_gaussian_reg(context_tokens, static_mask=static_mask)
        else:
            l_gauss = context_tokens.new_zeros(())

        total = l_pred + self.beta_reg * l_gauss
        return total, {
            "jepa/l1_pred": l_pred.detach(),
            "jepa/l_gauss": l_gauss.detach(),
            "jepa/total": total.detach(),
        }
