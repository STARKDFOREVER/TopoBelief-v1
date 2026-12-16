"""Section 4.2: Scene-Trajectory Coupled Conditional Flow Matching (STC-Flow).

§4.2 未来场景-轨迹耦合流子包导出：OT-CFM 流封装、耦合 Transformer、特权教师与因子分解基线。
"""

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
