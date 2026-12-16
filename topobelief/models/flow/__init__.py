"""Section 4.2: Scene-Trajectory Coupled Conditional Flow Matching (STC-Flow)."""

from topobelief.models.flow.base import (
    BaseCoupledFlow,
    BaseCoupledVelocityField,
    BasePrivilegedTeacher,
)
from topobelief.models.flow.coupled_transformer import CoupledFlowTransformer
from topobelief.models.flow.factorized_baseline import FactorizedFlowBaseline
from topobelief.models.flow.ot_cfm_wrapper import OTCFMCoupledFlow
from topobelief.models.flow.privileged_teacher import PrivilegedSceneTeacher

__all__ = [
    "BasePrivilegedTeacher",
    "BaseCoupledVelocityField",
    "BaseCoupledFlow",
    "PrivilegedSceneTeacher",
    "CoupledFlowTransformer",
    "FactorizedFlowBaseline",
    "OTCFMCoupledFlow",
]
