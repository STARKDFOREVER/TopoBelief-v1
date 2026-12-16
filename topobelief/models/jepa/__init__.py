"""Section 4.1: Anti-collapse view-conditioned dense RGB-D JEPA."""

from topobelief.models.jepa.base import BaseJEPALoss, BaseLatentPredictor, BaseSceneEncoder
from topobelief.models.jepa.losses import JEPALoss
from topobelief.models.jepa.rgbd_jepa import (
    DenseRGBDJEPA,
    RGBDSceneEncoder,
    ViewConditionedLatentPredictor,
)

__all__ = [
    "BaseSceneEncoder",
    "BaseLatentPredictor",
    "BaseJEPALoss",
    "JEPALoss",
    "RGBDSceneEncoder",
    "ViewConditionedLatentPredictor",
    "DenseRGBDJEPA",
]
