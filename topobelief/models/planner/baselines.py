"""Table 2 reactive & myopic tracking baselines registered in PLANNER_REGISTRY.

经典对照基线规划器（Myopic Pursuit、Visibility Greedy、Clairvoyant Oracle、Open-Loop 等）。
"""

from __future__ import annotations

from typing import Optional

import torch

from topobelief.core.registry import PLANNER_REGISTRY
from topobelief.core.types import (
    CandidateManeuverSet,
    CoupledScenarios,
    CurveQuery,
    LatentContext,
    ObservationHistory,
    StrategicDecision,
)
from topobelief.models.planner.base import BaseStrategicEvaluator
from topobelief.models.probe.base import BaseClearanceProbe


def _select_best(
    candidates: CandidateManeuverSet,
    scores: torch.Tensor,
) -> StrategicDecision:
    """Execute `_select_best`.

    中文说明：
    - 作用：实现 `_select_best` 功能逻辑。
    - 输入：`candidates` (CandidateManeuverSet)、`scores` (torch.Tensor)。
    - 输出：`StrategicDecision` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    B, _, H, _ = candidates.trajectories.shape
    best_idx = scores.argmax(dim=-1)
    idx_traj = best_idx[:, None, None, None].expand(B, 1, H, 3)
    idx_yaw = best_idx[:, None, None].expand(B, 1, H)
    best_traj = torch.gather(candidates.trajectories, dim=1, index=idx_traj).squeeze(1)
    best_yaw = torch.gather(candidates.yaws, dim=1, index=idx_yaw).squeeze(1)
    return StrategicDecision(
        best_idx=best_idx,
        scores=scores,
        best_trajectory=best_traj,
        best_yaw=best_yaw,
    )


@PLANNER_REGISTRY.register("myopic_pursuit")
class MyopicPursuitBaseline(BaseStrategicEvaluator):
    """Table 2 baseline: Reactive Elastic-Tracker-style myopic standoff pursuit.

            Ignores future occlusion branching and selects the candidate maneuver whose endpoint
            best tracks the desired standoff distance behind the last known target position.

    中文说明：
    - 作用：`MyopicPursuitBaseline` 核心模块类（继承自 `BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`evaluate`。
    """

    def __init__(self, desired_standoff: float = 3.2, altitude_weight: float = 0.5) -> None:
        super().__init__()
        self.desired_standoff = desired_standoff
        self.altitude_weight = altitude_weight

    def evaluate(
        self,
        candidates: CandidateManeuverSet,
        scenarios: CoupledScenarios,
        probe_fn: BaseClearanceProbe,
        z_t: LatentContext,
        history: Optional[ObservationHistory] = None,
    ) -> StrategicDecision:
        """Execute `evaluate`.

        中文说明：
        - 作用：实现 `MyopicPursuitBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (BaseClearanceProbe)、`z_t` (LatentContext)、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        del probe_fn, z_t
        trajs = candidates.trajectories  # [B, K, H, 3]
        if history is not None:
            tgt_anchor = history.target_hist[:, -1, :3]  # [B, 3]
        else:
            tgt_anchor = scenarios.target_trajs[:, :, 0, :3].mean(dim=1)

        end_pts = trajs[:, :, -1, :]  # [B, K, 3]
        rel = end_pts - tgt_anchor[:, None, :]  # [B, K, 3]
        dist_xy = torch.linalg.norm(rel[..., :2], dim=-1)
        dist_err = (dist_xy - self.desired_standoff).abs()
        alt_err = (rel[..., 2] - 0.5).abs()
        scores = -(dist_err + self.altitude_weight * alt_err)  # [B, K]
        return _select_best(candidates, scores)


@PLANNER_REGISTRY.register("visibility_greedy")
class VisibilityGreedyBaseline(BaseStrategicEvaluator):
    """Table 2 baseline: Single-step greedy visibility maximizer (no multi-step or branching).

    中文说明：
    - 作用：`VisibilityGreedyBaseline` 核心模块类（继承自 `BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`evaluate`。
    """

    def __init__(
        self,
        temp: float = 1.0,
        standoff_weight: float = 0.08,
        desired_standoff: float = 3.2,
    ) -> None:
        super().__init__()
        self.temp = temp
        self.standoff_weight = standoff_weight
        self.desired_standoff = desired_standoff

    def evaluate(
        self,
        candidates: CandidateManeuverSet,
        scenarios: CoupledScenarios,
        probe_fn: BaseClearanceProbe,
        z_t: LatentContext,
        history: Optional[ObservationHistory] = None,
    ) -> StrategicDecision:
        """Execute `evaluate`.

        中文说明：
        - 作用：实现 `VisibilityGreedyBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (BaseClearanceProbe)、`z_t` (LatentContext)、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        trajs = candidates.trajectories  # [B, K, H, 3]
        B, K, _, _ = trajs.shape

        p_obs_next = trajs[:, :, 0, :]  # [B, K, 3]
        p_tgt_next = scenarios.target_trajs[:, :, 0, :3].mean(dim=1)  # [B, 3]
        los_ctrl = torch.stack(
            [p_obs_next, p_tgt_next[:, None, :].expand(B, K, 3)], dim=-2
        )  # [B, K, 2, 3]
        out = probe_fn(
            scenarios.scene_codes,
            CurveQuery(los_ctrl, "los"),
            z_t=z_t,
            history=history,
        )
        vis_prob = torch.sigmoid(out.min_clearance / max(self.temp, 1e-3)).mean(dim=1)  # [B, K]
        dist_err = (
            torch.linalg.norm(p_obs_next - p_tgt_next[:, None, :], dim=-1) - self.desired_standoff
        ).abs()
        scores = vis_prob - self.standoff_weight * dist_err
        return _select_best(candidates, scores)
