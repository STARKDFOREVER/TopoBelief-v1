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

    中文说明：`BaseStrategicEvaluator` 核心类实现，封装对应模块的状态、前向推理与接口契约。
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

        中文：执行 `BaseStrategicEvaluator.evaluate` 验证/评测流程并汇总指标。
        """
