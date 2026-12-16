"""Table 3 planner ablations: Clairvoyant average and Open-Loop expected visibility.

Table 3 消融规划器变体（如纯 Action Expert、无几何安全约束等）。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from topobelief.core.registry import PLANNER_REGISTRY
from topobelief.core.types import (
    CandidateManeuverSet,
    CoupledScenarios,
    LatentContext,
    ObservationHistory,
    StrategicDecision,
)
from topobelief.models.planner.base import BaseStrategicEvaluator, ProbeFn
from topobelief.models.planner.branch_evaluator import _compute_stage_utilities


@PLANNER_REGISTRY.register("clairvoyant")
class ClairvoyantEvaluator(BaseStrategicEvaluator):
    """Table 3 ablation 4: Clairvoyant average sum_j w_j max_{A'} U(A', omega^{(j)}).

            Assumes the observer magically learns the exact hidden scenario omega^{(j)} before recourse,
            providing the Proposition 4 upper bound V_clair(A) >= V_cont(A).

    中文说明：
    - 作用：`ClairvoyantEvaluator` 核心模块类（继承自 `BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`compute_clairvoyant_from_utilities`、`evaluate`。
    """

    def __init__(
        self,
        split_step: int = 4,
        delta_safe: float = 0.5,
        visibility_temp: float = 6.0,
        corridor_weight: float = 0.25,
        effort_weight: float = 0.1,
        discount_gamma: float = 0.95,
        **kwargs,
    ) -> None:
        self.split_step = split_step
        self.delta_safe = delta_safe
        self.visibility_temp = visibility_temp
        self.corridor_weight = corridor_weight
        self.effort_weight = effort_weight
        self.discount_gamma = discount_gamma

    def compute_clairvoyant_from_utilities(
        self,
        stage1_util: torch.Tensor,
        stage2_util: torch.Tensor,
        prior_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute V_clair(A) = sum_j w_j max_{A'} U(A', omega^{(j)}).

        中文说明：
        - 作用：实现 `ClairvoyantEvaluator.compute_clairvoyant_from_utilities` 功能逻辑。
        - 输入：`stage1_util` (torch.Tensor)、`stage2_util` (torch.Tensor)、`prior_weights` (Optional[torch.Tensor])。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        B, K, S = stage1_util.shape
        if prior_weights is None:
            w_prior = torch.full(
                (B, S), 1.0 / float(S), device=stage1_util.device, dtype=stage1_util.dtype
            )
        else:
            w_prior = prior_weights / prior_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        v_stage1 = (stage1_util * w_prior[:, None, :]).sum(dim=-1)  # [B, K]
        best_per_scenario = stage2_util.max(dim=1).values  # [B, S]
        v_clair_scalar = (w_prior * best_per_scenario).sum(dim=-1, keepdim=True)  # [B, 1]
        v_clair = v_clair_scalar.expand(B, K)
        total_value = v_stage1 + self.discount_gamma * v_clair
        return total_value, v_clair

    def evaluate(
        self,
        candidates: CandidateManeuverSet,
        scenarios: CoupledScenarios,
        probe_fn: ProbeFn,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> StrategicDecision:
        """Execute `evaluate`.

        中文说明：
        - 作用：实现 `ClairvoyantEvaluator.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        _, u_s1, u_s2 = _compute_stage_utilities(
            candidates=candidates,
            scenarios=scenarios,
            probe_fn=probe_fn,
            z_t=z_t,
            history=history,
            split_step=self.split_step,
            delta_safe=self.delta_safe,
            visibility_temp=self.visibility_temp,
            corridor_weight=self.corridor_weight,
            effort_weight=self.effort_weight,
        )
        scores, v_clair = self.compute_clairvoyant_from_utilities(u_s1, u_s2)
        best_idx = scores.argmax(dim=-1)
        batch_idx = torch.arange(scores.shape[0], device=scores.device)
        return StrategicDecision(
            best_idx=best_idx,
            scores=scores,
            best_trajectory=candidates.trajectories[batch_idx, best_idx],
            best_yaw=candidates.yaws[batch_idx, best_idx],
            diagnostics={"v_clair": v_clair.detach()},
        )


@PLANNER_REGISTRY.register("open_loop")
class OpenLoopExpectedEvaluator(BaseStrategicEvaluator):
    """Table 3 ablation 5: Open-loop expected visibility without recourse branching.

    中文说明：
    - 作用：`OpenLoopExpectedEvaluator` 核心模块类（继承自 `BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`evaluate`。
    """

    def __init__(
        self,
        split_step: int = 4,
        delta_safe: float = 0.5,
        visibility_temp: float = 6.0,
        corridor_weight: float = 0.0,
        effort_weight: float = 0.1,
        discount_gamma: float = 0.95,
        **kwargs,
    ) -> None:
        self.split_step = split_step
        self.delta_safe = delta_safe
        self.visibility_temp = visibility_temp
        self.corridor_weight = corridor_weight
        self.effort_weight = effort_weight
        self.discount_gamma = discount_gamma

    def evaluate(
        self,
        candidates: CandidateManeuverSet,
        scenarios: CoupledScenarios,
        probe_fn: ProbeFn,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> StrategicDecision:
        """Execute `evaluate`.

        中文说明：
        - 作用：实现 `OpenLoopExpectedEvaluator.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        _, u_s1, u_s2 = _compute_stage_utilities(
            candidates=candidates,
            scenarios=scenarios,
            probe_fn=probe_fn,
            z_t=z_t,
            history=history,
            split_step=self.split_step,
            delta_safe=self.delta_safe,
            visibility_temp=self.visibility_temp,
            corridor_weight=self.corridor_weight,
            effort_weight=self.effort_weight,
        )
        # Open-loop: no recourse optimization, simply average over scenarios along A
        scores = (u_s1 + self.discount_gamma * u_s2).mean(dim=-1)  # [B, K]
        best_idx = scores.argmax(dim=-1)
        batch_idx = torch.arange(scores.shape[0], device=scores.device)
        return StrategicDecision(
            best_idx=best_idx,
            scores=scores,
            best_trajectory=candidates.trajectories[batch_idx, best_idx],
            best_yaw=candidates.yaws[batch_idx, best_idx],
            diagnostics={},
        )
