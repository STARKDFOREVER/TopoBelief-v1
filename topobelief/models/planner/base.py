"""Abstract base interface for Section 4.4 Strategic Decision Evaluator.

候选轨迹生成器、策略评估器与底层轨迹执行器的抽象基类。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional

import torch

from topobelief.core.types import (
    CandidateManeuverSet,
    ClearanceOutput,
    CoupledScenarios,
    CurveQuery,
    LatentContext,
    ObservationHistory,
    StrategicDecision,
)

ProbeFn = Callable[
    [torch.Tensor, CurveQuery, Optional[LatentContext], Optional[ObservationHistory]],
    ClearanceOutput,
]


class BaseStrategicEvaluator(ABC):
    """Evaluates candidate observer maneuvers A_t^{cand} under coupled scenarios omega^{(j)}.

    中文说明：
    - 作用：`BaseStrategicEvaluator` 核心模块类（继承自 `ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`evaluate`。
    """

    @abstractmethod
    def evaluate(
        self,
        candidates: CandidateManeuverSet,
        scenarios: CoupledScenarios,
        probe_fn: ProbeFn,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> StrategicDecision:
        """Select optimal strategic maneuver A_t^{O*} and return StrategicDecision.

        中文说明：
        - 作用：实现 `BaseStrategicEvaluator.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
