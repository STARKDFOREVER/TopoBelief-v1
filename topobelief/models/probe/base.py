"""Abstract base interfaces for Section 4.3 Continuous Relative Topological Probe."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import torch
import torch.nn as nn

from topobelief.core.types import (
    ClearanceOutput,
    CurveQuery,
    LatentContext,
    ObservationHistory,
)


class BaseAnchorSelector(nn.Module, ABC):
    """Selects N monotonic curve anchors s_i in (0, 1) and 3D points q_i = gamma(s_i)."""

    @abstractmethod
    def select(
        self,
        z_t: Optional[LatentContext],
        scene_codes: torch.Tensor,
        query: CurveQuery,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (anchor_s [B, S, Q, N], anchor_pts [B, S, Q, N, 3])."""


class BaseClearanceProbe(nn.Module, ABC):
    """Evaluates continuous signed minimum clearance m_hat_psi along queried 3D curves."""

    @abstractmethod
    def forward(
        self,
        scene_codes: torch.Tensor,
        query: CurveQuery,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> ClearanceOutput:
        """Compute ClearanceOutput for scene_codes [B, S, N_g, d_g] and CurveQuery."""
