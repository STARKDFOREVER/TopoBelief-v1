"""Section 4.3 three-pillar topological losses: L_clear, L_geo, L_event (Eqs. 17-19).

拓扑探针训练损失函数集合：SDF Huber 回归、临界点加权、覆盖半径正则与置信度校准损失。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from topobelief.core.types import ClearanceOutput


class ClearanceCoverLoss(nn.Module):
    """Pillar 1 (L_clear): Huber min-clearance + critical-point concentration + cover radius E[h_gamma].

    中文说明：
    - 作用：`ClearanceCoverLoss` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """

    def __init__(
        self,
        huber_delta: float = 0.2,
        w_crit: float = 0.2,
        w_cover: float = 0.05,
        w_conf: float = 0.15,
        conf_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.w_crit = w_crit
        self.w_cover = w_cover
        self.w_conf = w_conf
        self.conf_scale = conf_scale

    def forward(
        self,
        pred: ClearanceOutput,
        gt_min_clearance: torch.Tensor,
        gt_crit_s: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `ClearanceCoverLoss.forward` 神经网络前向推理。
        - 输入：`pred` (ClearanceOutput)、`gt_min_clearance` (torch.Tensor)、`gt_crit_s` (Optional[torch.Tensor])。
        - 输出：`Tuple[torch.Tensor, Dict[str, torch.Tensor]]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；按配置权重加权聚合各子项损失并返回标量总损失及分项指标字典。
        """
        if gt_min_clearance.ndim == 2:
            gt_min = gt_min_clearance[:, None, :].expand_as(pred.min_clearance)
        else:
            gt_min = gt_min_clearance

        l_huber = F.huber_loss(pred.min_clearance, gt_min, delta=self.huber_delta)
        l_cover = pred.cover_radius.mean()

        if gt_crit_s is not None:
            if gt_crit_s.ndim == 2:
                crit = gt_crit_s[:, None, :, None].expand_as(pred.anchor_s)
            else:
                crit = gt_crit_s.unsqueeze(-1).expand_as(pred.anchor_s)
            l_crit = (pred.anchor_s - crit).abs().min(dim=-1).values.mean()
        else:
            l_crit = l_huber.new_zeros(())

        if pred.confidence is not None and self.w_conf > 0.0:
            err = (pred.min_clearance.detach() - gt_min).abs()
            conf_target = torch.exp(-err / max(self.conf_scale, 1e-3)).clamp(0.0, 1.0)
            l_conf = F.binary_cross_entropy(pred.confidence.clamp(1e-5, 1.0 - 1e-5), conf_target)
        else:
            l_conf = l_huber.new_zeros(())

        total = l_huber + self.w_crit * l_crit + self.w_cover * l_cover + self.w_conf * l_conf
        return total, {
            "topo/l_huber": l_huber.detach(),
            "topo/l_crit": l_crit.detach(),
            "topo/l_cover": l_cover.detach(),
            "topo/l_conf": l_conf.detach(),
        }


class GeometricConsistencyLoss(nn.Module):
    """Pillar 2 (L_geo):
            1. Concatenation: m(gamma_1 (+) gamma_2) == min(m(gamma_1), m(gamma_2))
            2. Reversal:      m(gamma) == m(gamma^{-1})
            3. Shared-intersection: for curves gamma_a, gamma_b intersecting at p*,
               both curve minimums must satisfy m(gamma_a) <= F(p*) and m(gamma_b) <= F(p*).

    中文说明：
    - 作用：`GeometricConsistencyLoss` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """

    def __init__(
        self,
        w_concat: float = 1.0,
        w_reverse: float = 1.0,
        w_shared: float = 0.5,
    ) -> None:
        super().__init__()
        self.w_concat = w_concat
        self.w_reverse = w_reverse
        self.w_shared = w_shared

    def forward(
        self,
        m_concat: Optional[torch.Tensor] = None,
        m_part1: Optional[torch.Tensor] = None,
        m_part2: Optional[torch.Tensor] = None,
        m_fwd: Optional[torch.Tensor] = None,
        m_rev: Optional[torch.Tensor] = None,
        m_shared_a: Optional[torch.Tensor] = None,
        m_shared_b: Optional[torch.Tensor] = None,
        f_shared_pt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `GeometricConsistencyLoss.forward` 神经网络前向推理。
        - 输入：`m_concat` (Optional[torch.Tensor])、`m_part1` (Optional[torch.Tensor])、`m_part2` (Optional[torch.Tensor])、`m_fwd` (Optional[torch.Tensor])、`m_rev` (Optional[torch.Tensor])、`m_shared_a` (Optional[torch.Tensor]) 等共 8 个参数。
        - 输出：`Tuple[torch.Tensor, Dict[str, torch.Tensor]]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        ref = next(
            (x for x in (m_concat, m_fwd, m_shared_a) if x is not None),
            None,
        )
        if ref is None:
            zero = torch.tensor(0.0)
            return zero, {"topo/l_geo": zero}

        zero = ref.new_zeros(())
        l_concat = (
            F.l1_loss(m_concat, torch.minimum(m_part1, m_part2))
            if (m_concat is not None and m_part1 is not None and m_part2 is not None)
            else zero
        )
        l_reverse = (
            F.l1_loss(m_fwd, m_rev)
            if (m_fwd is not None and m_rev is not None)
            else zero
        )

        # Shared-intersection inequality consistency: m(gamma_a) <= F(p*) and m(gamma_b) <= F(p*)
        if m_shared_a is not None and m_shared_b is not None and f_shared_pt is not None:
            l_shared = (
                F.relu(m_shared_a - f_shared_pt).mean()
                + F.relu(m_shared_b - f_shared_pt).mean()
            )
        else:
            l_shared = zero

        total = self.w_concat * l_concat + self.w_reverse * l_reverse + self.w_shared * l_shared
        return total, {
            "topo/l_geo": total.detach(),
            "topo/l_concat": l_concat.detach(),
            "topo/l_reverse": l_reverse.detach(),
            "topo/l_shared": l_shared.detach(),
        }


class RightCensoredHazardLoss(nn.Module):
    """Pillar 3 (L_event): Smooth discrete hazard rate h_k & right-censored NLL (Eq. 19).

            Supports both first-occlusion (`event_type="occlusion"`, h_k = sigmoid(-kappa * m_k))
            and reappearance (`event_type="reappearance"`, h_k = sigmoid(+kappa * m_k)) events.

    中文说明：
    - 作用：`RightCensoredHazardLoss` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """

    def __init__(self, sharpness: float = 8.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.sharpness = sharpness
        self.eps = eps

    def forward(
        self,
        los_clearance_seq: torch.Tensor,
        event_step: torch.Tensor,
        censored: torch.Tensor,
        event_type: str = "occlusion",
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `RightCensoredHazardLoss.forward` 神经网络前向推理。
        - 输入：`los_clearance_seq` (torch.Tensor)、`event_step` (torch.Tensor)、`censored` (torch.Tensor)、`event_type` (str)。
        - 输出：`Tuple[torch.Tensor, Dict[str, torch.Tensor]]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        sign = -1.0 if event_type == "occlusion" else 1.0
        hazard = torch.sigmoid(sign * self.sharpness * los_clearance_seq).clamp(
            self.eps, 1.0 - self.eps
        )
        log_surv = torch.log(1.0 - hazard)
        log_haz = torch.log(hazard)

        B, H = hazard.shape
        cum_log_surv = torch.cumsum(log_surv, dim=-1)
        prior_surv = torch.cat(
            [torch.zeros(B, 1, device=hazard.device, dtype=hazard.dtype), cum_log_surv[:, :-1]],
            dim=-1,
        )

        idx = event_step.clamp(0, H - 1).unsqueeze(-1)
        nll_uncensored = -(prior_surv.gather(-1, idx) + log_haz.gather(-1, idx)).squeeze(-1)
        nll_censored = -cum_log_surv[:, -1]

        nll = torch.where(censored, nll_censored, nll_uncensored).mean()
        return nll, {f"topo/l_event_{event_type}": nll.detach()}


class TopoLoss(nn.Module):
    """Composite Section 4.3 loss: L_topo = L_clear + alpha_geo * L_geo + alpha_event * L_event.

    中文说明：
    - 作用：`TopoLoss` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """

    def __init__(
        self,
        alpha_geo: float = 0.5,
        alpha_event: float = 0.5,
        huber_delta: float = 0.2,
        w_crit: float = 0.2,
        w_cover: float = 0.05,
        hazard_sharpness: float = 8.0,
    ) -> None:
        super().__init__()
        self.alpha_geo = alpha_geo
        self.alpha_event = alpha_event
        self.clear_loss = ClearanceCoverLoss(huber_delta=huber_delta, w_crit=w_crit, w_cover=w_cover)
        self.geo_loss = GeometricConsistencyLoss()
        self.event_loss = RightCensoredHazardLoss(sharpness=hazard_sharpness)

    def forward(
        self,
        pred: ClearanceOutput,
        gt_min_clearance: torch.Tensor,
        gt_crit_s: Optional[torch.Tensor] = None,
        geo_kwargs: Optional[Dict[str, torch.Tensor]] = None,
        event_kwargs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `TopoLoss.forward` 神经网络前向推理。
        - 输入：`pred` (ClearanceOutput)、`gt_min_clearance` (torch.Tensor)、`gt_crit_s` (Optional[torch.Tensor])、`geo_kwargs` (Optional[Dict[str, torch.Tensor]])、`event_kwargs` (Optional[Dict[str, torch.Tensor]])。
        - 输出：`Tuple[torch.Tensor, Dict[str, torch.Tensor]]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        l_clear, metrics = self.clear_loss(pred, gt_min_clearance, gt_crit_s)
        total = l_clear

        if self.alpha_geo > 0.0 and geo_kwargs:
            l_geo, m_geo = self.geo_loss(**geo_kwargs)
            total = total + self.alpha_geo * l_geo
            metrics.update(m_geo)

        if self.alpha_event > 0.0 and event_kwargs:
            l_event, m_event = self.event_loss(**event_kwargs)
            total = total + self.alpha_event * l_event
            metrics.update(m_event)

        metrics["topo/total"] = total.detach()
        return total, metrics
