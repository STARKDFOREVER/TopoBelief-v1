"""Abstract base interfaces for Section 4.1 Dense RGB-D JEPA."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from topobelief.core.types import LatentContext, ObservationHistory


class BaseSceneEncoder(nn.Module, ABC):
    """Encodes multi-frame RGB-D observation history h_t into static scene context Z_t."""

    @abstractmethod
    def encode(self, history: ObservationHistory) -> LatentContext:
        """Encode observation history into LatentContext (tokens + 3D spatial_coords)."""


class BaseLatentPredictor(nn.Module, ABC):
    """Predicts future / novel-view scene latent tokens conditioned on SE(3) delta pose."""

    @abstractmethod
    def predict(
        self,
        z_t: LatentContext,
        delta_pose: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target tokens [B, N_tok, d] under relative camera motion delta_pose [B, 4, 4]."""


class BaseJEPALoss(nn.Module, ABC):
    """Computes masked prediction loss and anti-collapse regularization."""

    @abstractmethod
    def forward(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        context_tokens: torch.Tensor,
        static_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return total JEPA loss and metric dictionary."""
