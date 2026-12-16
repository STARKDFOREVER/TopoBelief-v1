"""Base tracking environment abstraction unifying offline simulation and live Elastic-Tracker ROS.

主动空中跟踪仿真环境统一抽象基类（BaseTrackingEnv），规范 reset/step 与观测/安全契约。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from topobelief.core.geometry import compute_curve_min_clearance
from topobelief.core.types import (
    ObservationHistory,
    ObstaclePrimitives,
    StrategicDecision,
)


@dataclass
class StepInfo:
    """Ground-truth and diagnostic metadata returned at each closed-loop environment step.

    中文说明：
    - 作用：`StepInfo` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：数据容器/配置结构。
    """

    is_visible: bool
    collided: bool
    gt_los_clearance: Optional[float] = None
    los_ctrl_pts: Optional[torch.Tensor] = None  # [1, 1, 2, 3]
    done: bool = False


class DeterministicSafetyExecutor:
    """Offline Python mirror of Elastic-Tracker's deterministic MINCO/SFC safety executor.

            Verifies the proposed step segment [p_cur, p_next] against hard clearance threshold;
            if unsafe, performs binary-search braking projection onto the maximally safe free segment
            so hard collision safety is preserved identically to Elastic-Tracker's local replanner.

    中文说明：
    - 作用：`DeterministicSafetyExecutor` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`filter_action`。
    """

    def __init__(self, safety_margin: float = 0.45, num_samples: int = 16) -> None:
        self.safety_margin = safety_margin
        self.num_samples = num_samples

    def filter_action(
        self,
        p_cur: torch.Tensor,
        p_next: torch.Tensor,
        obstacles: ObstaclePrimitives,
    ) -> torch.Tensor:
        """Execute `filter_action`.

        中文说明：
        - 作用：实现 `DeterministicSafetyExecutor.filter_action` 功能逻辑。
        - 输入：`p_cur` (torch.Tensor)、`p_next` (torch.Tensor)、`obstacles` (ObstaclePrimitives)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        seg = torch.stack([p_cur, p_next], dim=1).unsqueeze(1)  # [1, 1, 2, 3]
        min_d, _ = compute_curve_min_clearance(seg, obstacles, num_samples=self.num_samples)
        if float(min_d.item()) >= self.safety_margin:
            return p_next

        # Safe braking projection along [p_cur, p_next]
        lo, hi = 0.0, 1.0
        best_p = p_cur
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            cand = p_cur + mid * (p_next - p_cur)
            seg_mid = torch.stack([p_cur, cand], dim=1).unsqueeze(1)
            d_mid, _ = compute_curve_min_clearance(
                seg_mid, obstacles, num_samples=self.num_samples
            )
            if float(d_mid.item()) >= self.safety_margin:
                best_p = cand
                lo = mid
            else:
                hi = mid
        return best_p


class BaseTrackingEnv(ABC):
    """Unified environment interface for both synthetic benchmarks and live Elastic-Tracker ROS.

    中文说明：
    - 作用：`BaseTrackingEnv` 核心模块类（继承自 `ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`reset`、`step`。
    """

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> Tuple[ObservationHistory, StepInfo]:
        """Reset episode state and return initial ObservationHistory + StepInfo.

        中文说明：
        - 作用：重置 `BaseTrackingEnv.` 环境/规划器状态并初始化首帧观测。
        - 输入：`seed` (Optional[int])。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """

    @abstractmethod
    def step(self, decision: StrategicDecision) -> Tuple[ObservationHistory, StepInfo]:
        """Execute a StrategicDecision through the safety executor and return next observation.

        中文说明：
        - 作用：推进 `BaseTrackingEnv.` 单步闭环交互/规划计算并返回新状态。
        - 输入：`decision` (StrategicDecision)。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
