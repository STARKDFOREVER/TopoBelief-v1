"""End-to-end integration tests covering TopoBeliefWorldModel, all 4 scenarios, and all planners.

TopoBeliefWorldModel 三阶段冻结协议与四类场景 × 多规划器组合的端到端测试。
"""

from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir

import topobelief.models  # noqa: F401
from topobelief.engine.online_pipeline import TopoBeliefOnlinePipeline
from topobelief.envs.scenarios import SCENARIO_TYPES
from topobelief.envs.synthetic_bifurcation import SyntheticBifurcationEnv
from topobelief.models.world_model import TopoBeliefWorldModel
from topobelief.utils.diagnostics import assert_finite, audit_world_model_stages

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def test_world_model_stage_freeze_protocol() -> None:
    """Execute `test_world_model_stage_freeze_protocol`.

    中文：回归单元测试，验证 `test_world_model_stage_freeze_protocol` 对应的模块契约与数值/逻辑正确性。
    """
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(config_name="config", overrides=["device=cpu"])
    wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=True, include_evidence=True)
    report = audit_world_model_stages(wm)

    # Stage 1: only teacher & probe trainable
    assert report["stage_1"]["teacher"][0] > 0
    assert report["stage_1"]["probe"][0] > 0
    assert report["stage_1"]["jepa"][0] == 0
    assert report["stage_1"]["flow"][0] == 0

    # Stage 2: teacher frozen; jepa & flow trainable
    assert report["stage_2"]["teacher"][0] == 0
    assert report["stage_2"]["jepa"][0] > 0
    assert report["stage_2"]["flow"][0] > 0
    assert report["stage_2"]["probe"][0] == 0

    # Stage 3: teacher removed; only probe trainable
    assert "teacher" not in report["stage_3"]
    assert report["stage_3"]["jepa"][0] == 0
    assert report["stage_3"]["flow"][0] == 0
    assert report["stage_3"]["probe"][0] > 0

    # Online: everything frozen
    assert report["stage_online"]["TOTAL"][0] == 0


def test_all_four_scenarios_and_planner_variants() -> None:
    """Execute `test_all_four_scenarios_and_planner_variants`.

    中文：回归单元测试，验证 `test_all_four_scenarios_and_planner_variants` 对应的模块契约与数值/逻辑正确性。
    """
    env = SyntheticBifurcationEnv(
        history_len=4, img_height=32, img_width=32, episode_steps=5, device="cpu"
    )
    planners = [
        "non_anticipative",
        "clairvoyant",
        "open_loop",
        "myopic_pursuit",
        "visibility_greedy",
    ]
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        for idx, planner_name in enumerate(planners):
            cfg = compose(
                config_name="config",
                overrides=[
                    "device=cpu",
                    "data.img_height=32",
                    "data.img_width=32",
                    f"model/planner={planner_name}",
                ],
            )
            wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=False, include_evidence=True)
            pipe = TopoBeliefOnlinePipeline(wm, num_scenarios=4, ode_steps=2, device="cpu")
            sc_type = SCENARIO_TYPES[idx % len(SCENARIO_TYPES)]
            hist, info = env.reset(seed=idx, scenario_type=sc_type)
            decision, timings = pipe.step(hist)
            assert_finite(decision.best_trajectory, f"{planner_name}/traj")
            assert decision.best_trajectory.shape == (1, int(cfg.data.future_horizon), 3)
            assert timings["total_ms"] > 0.0
            next_hist, next_info = env.step(decision)
            assert_finite(next_hist.depth, f"{planner_name}/next_depth")
            assert next_info.gt_los_clearance is not None
