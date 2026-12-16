"""Abstract base interface for Section 4.4 Strategic Decision Evaluator."""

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
    """Evaluates candidate observer maneuvers A_t^{cand} under coupled scenarios omega^{(j)}."""

    @abstractmethod
    def evaluate(
        self,
        candidates: CandidateManeuverSet,
        scenarios: CoupledScenarios,
        probe_fn: ProbeFn,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> StrategicDecision:
        """Select optimal strategic maneuver A_t^{O*} and return StrategicDecision."""
