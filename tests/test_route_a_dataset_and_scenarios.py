"""Verification tests for Route A upgrades: zero-leakage dataset masking, long-horizon static scenarios, and build_dataset utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scripts.build_dataset import (
    EXPLORATION_STYLE_SCHEDULE,
    assign_episode_split,
    count_occlusion_events,
    _diverse_exploration_decision,
    _select_scenario_pool,
)
from topobelief.core.geometry import compute_curve_min_clearance
from topobelief.data.dataset import TopoBeliefDataset
from topobelief.envs.scenarios import (
    LONG_HORIZON_SCENARIO_TYPES,
    SCENARIO_TYPES,
    build_scenario,
)


def test_route_a_long_horizon_scenarios_static_and_bounded() -> None:
    """All 6 scenarios must be strictly static 3D topology and evolve smoothly over 300 steps."""
    assert len(SCENARIO_TYPES) == 6
    assert set(LONG_HORIZON_SCENARIO_TYPES) == {"chained_urban_canyon", "chained_forest_overpass"}

    for sc_name in SCENARIO_TYPES:
        sc = build_scenario(sc_name, seed=13)
        obs = sc.to_obstacle_primitives(torch.device("cpu"))
        assert obs.boxes.shape[-1] == 7
        assert obs.cylinders.shape[-1] == 5

        p_tgt = sc.init_tgt_pos.copy()
        for step in range(300):
            v = sc.target_velocity_fn(step, p_tgt, 0.1)
            assert np.all(np.isfinite(v))
            assert float(np.linalg.norm(v)) < 5.0
            p_tgt = p_tgt + v * 0.1

        # Verify analytical SDF works cleanly on chained courses
        los = torch.stack(
            [torch.from_numpy(sc.init_obs_pos), torch.from_numpy(sc.init_tgt_pos)], dim=0
        ).view(1, 1, 2, 3)
        m, s_crit = compute_curve_min_clearance(los, obs, num_samples=32)
        assert torch.isfinite(m).all() and torch.isfinite(s_crit).all()


def test_dataset_zero_leakage_mask_preserves_future_gt(tmp_path: Path) -> None:
    """Occluded history frames must be zeroed in target_hist while gt_target_trajs keeps true simulator GT."""
    T_len = 24
    sc = build_scenario("chained_urban_canyon", seed=0)
    tgt_states = np.ones((T_len, 7), dtype=np.float32) * 4.25
    tgt_valid = np.ones((T_len,), dtype=np.bool_)
    tgt_valid[2] = False
    tgt_valid[3] = False

    np.savez_compressed(
        tmp_path / "episode_00000.npz",
        rgb=np.zeros((T_len, 3, 32, 32), dtype=np.float32),
        cam_poses=np.broadcast_to(np.eye(4, dtype=np.float32), (T_len, 4, 4)).copy(),
        cam_intrinsics=np.eye(3, dtype=np.float32),
        observer_states=np.zeros((T_len, 9), dtype=np.float32),
        target_states=tgt_states,
        target_valid=tgt_valid,
        dynamic_masks=np.zeros((T_len, 1, 32, 32), dtype=np.float32),
        boxes=sc.boxes,
        cylinders=sc.cylinders,
    )

    ds = TopoBeliefDataset(tmp_path, history_len=4, future_horizon=6, jepa_stride=2)
    sample = ds[0]  # window ends at t=3 (frames 2,3 occluded)
    hist_ctx = sample["history_ctx"]
    assert torch.all(hist_ctx.target_hist[~hist_ctx.target_valid] == 0.0)
    assert torch.all(hist_ctx.target_hist[hist_ctx.target_valid] == 4.25)
    assert torch.all(sample["gt_target_trajs"] == 4.25)


def test_build_dataset_schedule_splits_and_occlusion_counter() -> None:
    """Verify 5-tier style proportions, OOD split partitioning, and occlusion event counting."""
    assert len(EXPLORATION_STYLE_SCHEDULE) == 20
    assert EXPLORATION_STYLE_SCHEDULE.count("expert_track") == 6       # 30%
    assert EXPLORATION_STYLE_SCHEDULE.count("active_peek") == 5        # 25%
    assert EXPLORATION_STYLE_SCHEDULE.count("evasive_flank") == 4      # 20%
    assert EXPLORATION_STYLE_SCHEDULE.count("dagger_recovery") == 3    # 15%
    assert EXPLORATION_STYLE_SCHEDULE.count("safe_explore") == 2       # 10%

    pool = _select_scenario_pool("all")
    assert pool.count("chained_urban_canyon") == 2
    assert pool.count("chained_forest_overpass") == 2

    splits = [assign_episode_split(i, 100, val_ratio=0.10, ood_ratio=0.10) for i in range(100)]
    assert splits.count("train") == 80
    assert splits.count("val") == 10
    assert splits.count("ood_test") == 10

    flags = [True, True, False, False, False, True, False, True, False, False]
    assert count_occlusion_events(flags, min_occluded_len=2) == 2

    rng = np.random.default_rng(0)
    for style in ("expert_track", "active_peek", "evasive_flank", "dagger_recovery", "safe_explore"):
        dec = _diverse_exploration_decision(
            obs_pos=torch.tensor([0.0, 0.0, 2.0]),
            tgt_pos_input=torch.tensor([3.5, 0.5, 1.5]),
            step=10,
            branch_sign=1.0,
            style=style,
            dt=0.1,
            horizon=12,
            rng=rng,
            is_visible=False,
        )
        assert dec.best_trajectory.shape == (1, 12, 3)
        assert torch.isfinite(dec.best_trajectory).all()
