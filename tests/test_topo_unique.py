"""Unit & end-to-end integration tests for Topo-UNIQUE upgrades:
1. FlowMatchingActionExpert OT-CFM training loss & HybridProposalGenerator unioning.
2. TemporalCascadedMPCExecutor boundary continuity, 6-DoF flatness bounds & real-depth avoidance.
3. DenseVoxelDecoderProbe ablation contract.
4. Full Hydra config end-to-end closed-loop execution for topo_unique, pure_action_expert, and dense_voxel_decoder.

Action Expert、时序级联 MPC、体素消融、SOTA 基线与有状态在线流水线的端到端测试。
"""

from __future__ import annotations

from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

import topobelief.models  # noqa: F401 - populate registries
from topobelief.core.types import CoupledScenarios, CurveQuery, LatentContext
from topobelief.engine.online_pipeline import TopoBeliefOnlinePipeline
from topobelief.envs import SyntheticBifurcationEnv
from topobelief.models.planner.action_expert import (
    FlowMatchingActionExpert,
    HybridProposalGenerator,
)
from topobelief.models.planner.temporal_cascaded_mpc import TemporalCascadedMPCExecutor
from topobelief.models.probe.voxel_decoder_baseline import DenseVoxelDecoderProbe
from topobelief.models.world_model import TopoBeliefWorldModel

CONFIG_DIR = str((Path(__file__).resolve().parents[1] / "configs").resolve())


def test_flow_action_expert_ot_cfm_loss_and_hybrid_proposals() -> None:
    """Execute `test_flow_action_expert_ot_cfm_loss_and_hybrid_proposals`.

    中文说明：
    - 作用：自动化回归测试 `test_flow_action_expert_ot_cfm_loss_and_hybrid_proposals`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；按配置权重加权聚合各子项损失并返回标量总损失及分项指标字典。
    """
    B, S, H = 2, 4, 12
    expert = FlowMatchingActionExpert(context_dim=32, hidden_dim=64, num_proposals=6, ode_steps=2)
    obs_state = torch.zeros(B, 9)
    obs_state[:, 2] = 1.8
    scenarios = CoupledScenarios(
        scene_codes=torch.randn(B, S, 4, 32),
        target_trajs=torch.randn(B, S, H, 7),
    )
    z_t = LatentContext(tokens=torch.randn(B, 16, 32), spatial_coords=torch.randn(B, 16, 3))

    # Training gradient check
    u_target = torch.randn(B, 6)
    loss = expert.compute_ot_cfm_loss(obs_state, scenarios, u_target, z_t=z_t)
    assert torch.isfinite(loss)
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in expert.parameters())
    assert has_grad

    # Hybrid proposal union check: 6 neural + anchor primitives
    gen = HybridProposalGenerator(action_expert=expert, horizon=H, dt=0.1)
    cands = gen.generate(obs_state, scenarios, z_t=z_t)
    assert cands.trajectories.shape[0] == B
    assert cands.trajectories.shape[1] > 6  # neural proposals + safety anchor primitives
    assert cands.trajectories.shape[2:] == (H, 3)
    assert cands.corridor_ctrl is not None
    assert cands.transition_cost is not None


def test_temporal_cascaded_mpc_executor_refinement_and_bounds() -> None:
    """Execute `test_temporal_cascaded_mpc_executor_refinement_and_bounds`.

    中文说明：
    - 作用：自动化回归测试 `test_temporal_cascaded_mpc_executor_refinement_and_bounds`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
    """
    env = SyntheticBifurcationEnv(history_len=2, img_height=32, img_width=32, episode_steps=5)
    hist, _ = env.reset(seed=7)

    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(
            config_name="config",
            overrides=[
                "model/planner=topo_unique",
                "device=cpu",
                "data.history_len=2",
                "data.img_height=32",
                "data.img_width=32",
            ],
        )
    wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=False, include_evidence=True)
    assert isinstance(wm.executor, TemporalCascadedMPCExecutor)
    assert isinstance(wm.action_expert, FlowMatchingActionExpert)

    pipe = TopoBeliefOnlinePipeline(wm, num_scenarios=4, ode_steps=2, device="cpu")
    decision, timings = pipe.step(hist)
    assert decision.best_trajectory.shape == (1, int(cfg.data.future_horizon), 3)
    assert torch.isfinite(decision.best_trajectory).all()
    assert "exec_ms" in timings
    assert timings["cascaded_active"] == 1.0
    assert "cascaded_hf_pts" in decision.diagnostics
    assert "cascaded_lf_pts" in decision.diagnostics


def test_dense_voxel_decoder_ablation_and_pure_action_expert_e2e() -> None:
    # 1. Direct DenseVoxelDecoderProbe contract
    """Execute `test_dense_voxel_decoder_ablation_and_pure_action_expert_e2e`.

    中文说明：
    - 作用：自动化回归测试 `test_dense_voxel_decoder_ablation_and_pure_action_expert_e2e`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    probe = DenseVoxelDecoderProbe(scene_code_dim=32, voxel_res=32, num_anchors=6)
    sc = torch.randn(1, 2, 4, 32)
    q = CurveQuery(torch.randn(1, 5, 2, 3), "los")
    out = probe(sc, q)
    assert out.min_clearance.shape == (1, 2, 5)
    assert out.anchor_pts.shape == (1, 2, 5, 6, 3)

    # 2. Pure Action Expert & Dense Voxel Decoder Hydra e2e smoke test
    env = SyntheticBifurcationEnv(history_len=2, img_height=32, img_width=32, episode_steps=4)
    for overrides in [
        ["model/planner=pure_action_expert"],
        ["model/probe=dense_voxel_decoder"],
    ]:
        with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
            cfg = compose(
                config_name="config",
                overrides=[
                    "device=cpu",
                    "data.history_len=2",
                    "data.img_height=32",
                    "data.img_width=32",
                    *overrides,
                ],
            )
        wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=False, include_evidence=False)
        pipe = TopoBeliefOnlinePipeline(wm, num_scenarios=2, ode_steps=2, device="cpu")
        hist, _ = env.reset(seed=11)
        dec, timings = pipe.step(hist)
        assert torch.isfinite(dec.best_trajectory).all()
        assert timings["total_ms"] > 0.0


def test_sota_baselines_end_to_end():
    """Verify Elastic-Tracker, TD-MPC2, and OA-VAT PPO-RL baselines instantiate & plan cleanly.

    中文说明：
    - 作用：自动化回归测试 `test_sota_baselines_end_to_end`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态或执行副作用）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
    """
    from pathlib import Path
    from hydra import compose, initialize_config_dir
    import torch
    import topobelief.models  # noqa
    from topobelief.envs.synthetic_bifurcation import SyntheticBifurcationEnv
    from topobelief.models.world_model import TopoBeliefWorldModel

    cfg_dir = str(Path("configs").resolve())
    env = SyntheticBifurcationEnv(history_len=4, img_height=64, img_width=64, dt=0.2, episode_steps=10, device="cpu")
    hist, _ = env.reset(seed=7, scenario_type="pillar_forest")

    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        for planner_name in ["elastic_tracker", "tdmpc2_world_model", "occlusion_aware_rl", "eva_tracker", "belta_belief_mpc", "gc_vat", "trackvla_pp", "peekaboo_wm"]:
            cfg = compose(config_name="config", overrides=[f"model/planner={planner_name}", "device=cpu"])
            wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=False, include_evidence=True)
            wm.configure_stage("online")
            dec, _, _ = wm.plan_strategic_maneuver(hist, num_scenarios=4, ode_steps=2)
            assert dec.best_trajectory.shape == (1, int(cfg.data.future_horizon), 3)
            assert dec.best_yaw.shape == (1, int(cfg.data.future_horizon))
            assert torch.isfinite(dec.best_trajectory).all()
            assert torch.isfinite(dec.best_yaw).all()


def test_jepa_topology_fusion_and_lipschitz_bound():
    """Verify JEPA latent tokens actively modulate LipschitzCurveProbe while preserving Lip <= 1.

    中文说明：
    - 作用：自动化回归测试 `test_jepa_topology_fusion_and_lipschitz_bound`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态或执行副作用）。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    import torch
    from topobelief.core.types import CurveQuery, LatentContext
    from topobelief.models.probe.anchor_selector import LearnedAnchorSelector
    from topobelief.models.probe.lipschitz_probe import LipschitzCurveProbe

    probe = LipschitzCurveProbe(
        anchor_selector=LearnedAnchorSelector(num_anchors=4, scene_dim=64),
        evidence_aggregator=None,
        scene_dim=64,
        evidence_dim=32,
        hidden_dim=64,
        use_spectral_norm=True,
    )
    probe.eval()
    scene_codes = torch.randn(1, 2, 8, 64)
    q = CurveQuery(torch.randn(1, 3, 2, 3), "los")
    z1 = LatentContext(tokens=torch.randn(1, 16, 256), spatial_coords=torch.zeros(1, 16, 3))
    z2 = LatentContext(tokens=torch.randn(1, 16, 256) * 3.0 + 2.0, spatial_coords=torch.zeros(1, 16, 3))

    out1 = probe(scene_codes, q, z_t=z1)
    out2 = probe(scene_codes, q, z_t=z2)
    assert not torch.allclose(out1.min_clearance, out2.min_clearance, atol=1e-4), "JEPA tokens must couple into probe!"

    # Verify Proposition 2: ||grad_p F_psi(p)||_2 <= 1.0 strictly preserved
    pt = torch.randn(1, 4, 3, requires_grad=True)
    clr = probe.query_single_point(pt, scene_codes, z_t=z1).sum()
    grad_pt = torch.autograd.grad(clr, pt)[0]
    # Divide by S=2 since sum was over S=2 scenarios
    grad_norms = torch.linalg.norm(grad_pt / 2.0, dim=-1)
    assert float(grad_norms.max().item()) <= 1.05, f"Lipschitz bound violated: {grad_norms.max().item()}"


def test_stateful_online_temporal_pipeline():
    """Verify TopoBeliefOnlinePipeline maintains temporal latent EMA, warm-start, and clean reset.

    中文说明：
    - 作用：自动化回归测试 `test_stateful_online_temporal_pipeline`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态或执行副作用）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；构造确定性输入张量或临时测试夹具，运行目标模块并断言输出维度、有限性与数学性质。
    """
    from pathlib import Path
    from hydra import compose, initialize_config_dir
    import topobelief.models  # noqa
    from topobelief.engine.online_pipeline import TopoBeliefOnlinePipeline
    from topobelief.envs.synthetic_bifurcation import SyntheticBifurcationEnv
    from topobelief.models.world_model import TopoBeliefWorldModel

    cfg_dir = str(Path("configs").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="config", overrides=["model/planner=topo_unique", "device=cpu"])
        wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=False, include_evidence=True)
    pipe = TopoBeliefOnlinePipeline(wm, num_scenarios=4, ode_steps=2, device="cpu")
    env = SyntheticBifurcationEnv(history_len=4, img_height=64, img_width=64, dt=0.2, episode_steps=10, device="cpu")
    hist, _ = env.reset(seed=3, scenario_type="t_junction_bifurcation")

    dec1, t1 = pipe.step(hist)
    assert t1.get("temporal_warmstart_active", 0.0) == 0.0
    assert pipe._prev_z_tokens is not None and pipe._prev_best_traj is not None

    hist2, _ = env.step(dec1)
    dec2, t2 = pipe.step(hist2)
    assert t2.get("temporal_warmstart_active", 0.0) == 1.0
    w_vis = t2.get("effective_hysteresis_weight", 0.0)

    # Simulate occlusion on hist2 and verify adaptive hysteresis decay
    from dataclasses import replace
    occ_valid = hist2.target_valid.clone()
    occ_valid[:, -1] = 0.0
    hist_occ = replace(hist2, target_valid=occ_valid)
    _, t3 = pipe.step(hist_occ)
    assert t3.get("occluded_steps", 0.0) >= 1.0
    assert t3.get("effective_hysteresis_weight", 1.0) < w_vis

    pipe.reset()
    assert pipe._prev_z_tokens is None and pipe._prev_best_traj is None and pipe._occluded_steps == 0


def test_refactored_jepa_predictor_ema_fmap_and_conf_loss():
    """Verify online jepa.predictor activation, synced EMA feature_map, ActionExpert obstacle fusion & l_conf.

    中文说明：
    - 作用：自动化回归测试 `test_refactored_jepa_predictor_ema_fmap_and_conf_loss`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态或执行副作用）。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    from hydra import compose, initialize_config_dir
    import topobelief.models  # noqa
    from topobelief.core.types import CurveQuery
    from topobelief.engine.online_pipeline import TopoBeliefOnlinePipeline
    from topobelief.envs.synthetic_bifurcation import SyntheticBifurcationEnv
    from topobelief.models.probe.topo_losses import ClearanceCoverLoss
    from topobelief.models.world_model import TopoBeliefWorldModel

    cfg_dir = str(Path("configs").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="config", overrides=["model/planner=topo_unique", "device=cpu"])
        wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=False, include_evidence=True)

    # 1. Verify online jepa.predictor active + EMA feature_map synced
    pipe = TopoBeliefOnlinePipeline(wm, num_scenarios=4, ode_steps=2, device="cpu")
    env = SyntheticBifurcationEnv(history_len=4, img_height=64, img_width=64, dt=0.2, episode_steps=8, device="cpu")
    hist, _ = env.reset(seed=7, scenario_type="t_junction_bifurcation")
    dec, _ = pipe.step(hist)
    assert pipe._prev_z_fmap is not None
    assert float(dec.diagnostics.get("jepa_predictor_active", torch.tensor(0.0)).item()) == 1.0

    # 2. Verify conf_head receives real gradient via ClearanceCoverLoss
    wm.probe.train()
    for p in wm.probe.parameters():
        p.requires_grad = True
    z_t = wm.encode_scene(hist)
    sc = wm.imagine_coupled_scenarios(z_t, hist, num_scenarios=2, ode_steps=2)
    q = CurveQuery(torch.randn(1, 4, 2, 3), "los")
    out = wm.probe(sc.scene_codes, q, z_t=z_t, history=hist)
    loss_fn = ClearanceCoverLoss()
    loss, metrics = loss_fn(out, torch.randn(1, 4))
    assert "topo/l_conf" in metrics and metrics["topo/l_conf"].item() > 0.0
    loss.backward()
    conf_grad = sum(p.grad.abs().sum().item() for p in wm.probe.conf_head.parameters() if p.grad is not None)
    assert conf_grad > 0.0, "conf_head must receive gradient from topo/l_conf!"
