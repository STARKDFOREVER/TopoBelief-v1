"""Core data structures, registry, and geometry utilities.

核心基础子包导出：张量契约数据类型、SE(3) 几何解析工具与组件注册表。
"""

from topobelief.core.types import (
    CandidateManeuverSet,
    ClearanceOutput,
    CoupledScenarios,
    CurveQuery,
    LatentContext,
    ObservationHistory,
    ObstaclePrimitives,
    StrategicDecision,
)
from topobelief.core.registry import (
    ANCHOR_SELECTOR_REGISTRY,
    CLEARANCE_PROBE_REGISTRY,
    FLOW_MODEL_REGISTRY,
    JEPA_LOSS_REGISTRY,
    LATENT_PREDICTOR_REGISTRY,
    PLANNER_REGISTRY,
    PRIVILEGED_TEACHER_REGISTRY,
    SCENE_ENCODER_REGISTRY,
    VELOCITY_FIELD_REGISTRY,
    Registry,
)

__all__ = [
    "ObservationHistory",
    "LatentContext",
    "CoupledScenarios",
    "CurveQuery",
    "ClearanceOutput",
    "ObstaclePrimitives",
    "CandidateManeuverSet",
    "StrategicDecision",
    "Registry",
    "SCENE_ENCODER_REGISTRY",
    "LATENT_PREDICTOR_REGISTRY",
    "JEPA_LOSS_REGISTRY",
    "PRIVILEGED_TEACHER_REGISTRY",
    "VELOCITY_FIELD_REGISTRY",
    "FLOW_MODEL_REGISTRY",
    "ANCHOR_SELECTOR_REGISTRY",
    "CLEARANCE_PROBE_REGISTRY",
    "PLANNER_REGISTRY",
]
