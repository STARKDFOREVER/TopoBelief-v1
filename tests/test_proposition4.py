"""Unit tests verifying Proposition 4: V_cont(A^O) <= V_clair(A^O) with strict inequality at myopic positions.

Proposition 4 非预知分支价值不等式 V_cont(A) <= V_clair(A) 的理论验证测试。
"""

from __future__ import annotations

import torch

from topobelief.models.planner.ablations import ClairvoyantEvaluator
from topobelief.models.planner.branch_evaluator import NonAnticipativeBranchEvaluator


def test_proposition4_two_branch_bifurcation() -> None:
    """Construct a synthetic two-branch building bifurcation scenario (left vs. right target branch).

            Candidate A_0 (myopic center position): cannot disambiguate left vs. right branch
            before occlusion (uninformative observation likelihoods -> both scenarios yield o_empty).
            Candidate A_1 (strategic offset position): observes which branch the target takes
            with high probability before deciding recourse A'.

            Proposition 4 assertions:
                1. V_cont(A) <= V_clair(A) for all candidates A.
                2. V_cont(A_myopic) < V_clair(A_myopic) strictly (strict information gap).
                3. Non-anticipative planner strictly prefers strategic A_1 over myopic A_0,
                   whereas clairvoyant planner is blind to information gathering.

    中文说明：
    - 作用：自动化回归测试 `test_proposition4_two_branch_bifurcation`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：构造确定性输入张量或临时测试夹具，运行目标模块并断言输出维度、有限性与数学性质。
    """
    non_ant = NonAnticipativeBranchEvaluator(num_obs_branches=3, discount_gamma=1.0)
    clair = ClairvoyantEvaluator(discount_gamma=1.0)

    # B=1, K=2 candidates (0=myopic, 1=strategic), S=2 scenarios (0=left branch, 1=right branch)
    # Identical immediate stage-1 utility so the difference comes purely from information value
    stage1_util = torch.tensor([[[0.5, 0.5], [0.5, 0.5]]], dtype=torch.float32)

    # Stage-2 recourse utilities U(A', omega^{(j)}):
    # Recourse 0 tracks left branch well (1.0 vs 0.0); Recourse 1 tracks right branch well (0.0 vs 1.0)
    stage2_util = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)

    # Observation likelihoods P(o | A, omega^{(j)}) over B_obs = 3 branches {o_left, o_right, o_empty}
    # A_0 (myopic): both scenarios are occluded -> P(o_empty) = 1.0 (uninformative)
    # A_1 (strategic): left scenario yields o_left w.p. 0.95; right scenario yields o_right w.p. 0.95
    obs_likelihoods = torch.tensor(
        [
            [
                # A_0 (myopic)
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                # A_1 (strategic vantage point)
                [[0.95, 0.0, 0.05], [0.0, 0.95, 0.05]],
            ]
        ],
        dtype=torch.float32,
    )

    _, v_cont = non_ant.compute_branch_values_from_utilities(
        stage1_util, stage2_util, obs_likelihoods
    )
    _, v_clair = clair.compute_clairvoyant_from_utilities(stage1_util, stage2_util)

    # Proposition 4: V_cont(A) <= V_clair(A) everywhere
    assert torch.all(v_cont <= v_clair + 1e-6)
    # Strict inequality at myopic position (0.5 < 1.0)
    assert v_cont[0, 0].item() < v_clair[0, 0].item() - 1e-3
    # Strategic vantage point strictly beats myopic position under non-anticipative evaluation
    assert v_cont[0, 1].item() > v_cont[0, 0].item() + 1e-3


def test_cvar_tail_risk_protection_and_mutual_information() -> None:
    """Verify coherent weighted CVaR protects against catastrophic tails and I(O; Omega | A) > 0 at bifurcation.

    中文说明：
    - 作用：回归测试加权 CVaR 对极端遮挡尾部风险的保护作用与分叉互信息 I(O; Omega | A) 单调性。
    - 输入：无额外输入参数。
    - 输出：无返回值（完成断言校验）。
    - 计算方法：对比均值相同但尾部风险不同的两个候选动作，验证 CVaR 偏好稳健候选且仍严格满足 Proposition 4。
    """
    non_ant = NonAnticipativeBranchEvaluator(
        num_obs_branches=3,
        discount_gamma=1.0,
        cvar_alpha=0.5,
        cvar_weight=0.4,
        info_gain_weight=0.1,
    )
    clair = ClairvoyantEvaluator(discount_gamma=1.0)

    # Candidate 0: risky [0.0, 1.0] (mean=0.5, CVaR_0.5=0.0); Candidate 1: balanced [0.5, 0.5] (mean=0.5, CVaR_0.5=0.5)
    stage1_util = torch.tensor([[[0.0, 1.0], [0.5, 0.5]]], dtype=torch.float32)
    stage2_util = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
    obs_uninf = torch.tensor(
        [[[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]]],
        dtype=torch.float32,
    )
    total_u, v_cont_u = non_ant.compute_branch_values_from_utilities(stage1_util, stage2_util, obs_uninf)
    _, v_clair = clair.compute_clairvoyant_from_utilities(stage1_util, stage2_util)

    assert torch.all(v_cont_u <= v_clair + 1e-6), "CVaR must preserve Proposition 4 V_cont <= V_clair"
    assert total_u[0, 1].item() > total_u[0, 0].item() + 1e-3, "CVaR must prefer lower tail-risk candidate"
    assert non_ant._last_info_gain[0, 0].item() < 1e-5, "Uninformative candidate must have zero mutual information"

    obs_inf = torch.tensor(
        [[[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], [[0.95, 0.0, 0.05], [0.0, 0.95, 0.05]]]],
        dtype=torch.float32,
    )
    non_ant.compute_branch_values_from_utilities(stage1_util, stage2_util, obs_inf)
    assert non_ant._last_info_gain[0, 1].item() > 0.4, "Informative bifurcation vantage point must yield positive MI"
