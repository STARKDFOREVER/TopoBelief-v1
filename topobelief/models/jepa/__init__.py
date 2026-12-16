"""Section 4.1: Anti-collapse view-conditioned dense RGB-D JEPA.

§4.1 场景编码器子包导出：纯 RGB Plücker JEPA、抗坍缩损失与 LoRA 微调适配器。
"""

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
