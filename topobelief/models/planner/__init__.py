"""Section 4.4: Non-anticipative observation-branch planner, Action Expert, UNIQUE Executor, and analytical baselines.

§4.4 策略规划器与执行器子包导出：非预知分支评估、Action Expert、级联 MPC 与解析基线/消融模块。
（SOTA 学习与外部规划基线已迁移至 third_party/ 与 scripts/run_official_*.py 官方原型接口。）
"""

from topobelief.models.planner.ablations import (
    ClairvoyantEvaluator,
    OpenLoopExpectedEvaluator,
)
from topobelief.models.planner.action_expert import (
    FlowMatchingActionExpert,
    HybridProposalGenerator,
    PureActionExpertBaseline,
)
from topobelief.models.planner.base import BaseStrategicEvaluator
from topobelief.models.planner.baselines import (
    MyopicPursuitBaseline,
    VisibilityGreedyBaseline,
)
from topobelief.models.planner.branch_evaluator import NonAnticipativeBranchEvaluator
from topobelief.models.planner.candidate_gen import CandidateManeuverGenerator
from topobelief.models.planner.temporal_cascaded_mpc import (
    DecoupledSafetyPassthrough,
    TemporalCascadedMPCExecutor,
)

__all__ = [
    "BaseStrategicEvaluator",
    "CandidateManeuverGenerator",
    "FlowMatchingActionExpert",
    "HybridProposalGenerator",
    "PureActionExpertBaseline",
    "TemporalCascadedMPCExecutor",
    "DecoupledSafetyPassthrough",
    "NonAnticipativeBranchEvaluator",
    "ClairvoyantEvaluator",
    "OpenLoopExpectedEvaluator",
    "MyopicPursuitBaseline",
    "VisibilityGreedyBaseline",
]
