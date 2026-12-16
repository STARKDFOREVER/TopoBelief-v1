"""Base tracking environment abstraction unifying offline simulation and live Elastic-Tracker ROS."""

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
    """Ground-truth and diagnostic metadata returned at each closed-loop environment step."""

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
    """Unified environment interface for both synthetic benchmarks and live Elastic-Tracker ROS."""

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> Tuple[ObservationHistory, StepInfo]:
        """Reset episode state and return initial ObservationHistory + StepInfo."""

    @abstractmethod
    def step(self, decision: StrategicDecision) -> Tuple[ObservationHistory, StepInfo]:
        """Execute a StrategicDecision through the safety executor and return next observation."""
