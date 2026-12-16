"""Stage 0: Collect multi-archetype offline episodes from Synthetic, AirSim, or Webots DAT.

Stage 0 离线多场景轨迹数据采集 CLI 入口脚本。
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from topobelief.core.types import StrategicDecision
from topobelief.data.collector import TrajectoryCollector
from topobelief.envs import (
    AirSimTrackingEnv,
    SyntheticBifurcationEnv,
    WebotsDATTrackingEnv,
)
from topobelief.envs.scenarios import SCENARIO_TYPES
from topobelief.utils.seed import seed_everything


def _expert_exploration_decision(
    obs_pos: torch.Tensor,
    tgt_pos: torch.Tensor,
    step: int,
    branch_sign: float,
    dt: float,
    horizon: int,
    rng: np.random.Generator,
) -> StrategicDecision:
    """Safe vantage-seeking exploration policy generating diverse occluded & clear viewpoints.

    中文说明：
    - 作用：实现 `_expert_exploration_decision` 功能逻辑。
    - 输入：`obs_pos` (torch.Tensor)、`tgt_pos` (torch.Tensor)、`step` (int)、`branch_sign` (float)、`dt` (float)、`horizon` (int) 等共 7 个参数。
    - 输出：`StrategicDecision` 类型结果。
    - 计算方法：注入或合并低秩适配矩阵（LoRA A/B）并按配置控制主干参数冻结状态。
    """
    rel = tgt_pos - obs_pos
    dist = float(torch.linalg.norm(rel[:2]).item())
    desired_dir = rel / max(dist, 1e-4)
    lateral_dir = torch.tensor([-desired_dir[1], desired_dir[0], 0.0], dtype=torch.float32)
    peek_amp = 0.65 * branch_sign * float(np.sin(0.18 * step))
    alt_amp = 0.25 * float(np.cos(0.12 * step))
    vel_cmd = (
        desired_dir * float(np.clip((dist - 3.0) * 0.8 + 1.0, -1.5, 2.4))
        + lateral_dir * peek_amp
        + torch.tensor([0.0, 0.0, alt_amp], dtype=torch.float32)
    )
    vel_cmd = vel_cmd + torch.from_numpy(rng.normal(0.0, 0.12, size=3).astype(np.float32))
    next_p = obs_pos + vel_cmd * dt
    next_p[2] = next_p[2].clamp(0.8, 3.6)

    yaw = float(torch.atan2(rel[1], rel[0]).item())
    traj = torch.stack([obs_pos + (k + 1) * (next_p - obs_pos) for k in range(horizon)], dim=0)
    return StrategicDecision(
        best_idx=torch.tensor([0], dtype=torch.long),
        scores=torch.zeros(1, 1),
        best_trajectory=traj.unsqueeze(0),
        best_yaw=torch.full((1, horizon), yaw, dtype=torch.float32),
    )


def _build_collection_env(cfg: DictConfig, dt: float, ep_steps: int):
    """Execute `_build_collection_env`.

    中文说明：
    - 作用：实现 `_build_collection_env` 功能逻辑。
    - 输入：`cfg` (DictConfig)、`dt` (float)、`ep_steps` (int)。
    - 输出：返回计算结果张量/字典/对象。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    collect_env = str(cfg.get("collect_env", "synthetic")).lower()
    if collect_env == "airsim":
        acfg = cfg.eval.get("airsim", {})
        return AirSimTrackingEnv(
            host=str(acfg.get("host", "127.0.0.1")),
            port=int(acfg.get("port", 41451)),
            vehicle_name=str(acfg.get("vehicle_name", "Drone1")),
            camera_name=str(acfg.get("camera_name", "front_center")),
            target_object_name=str(acfg.get("target_object_name", "TargetAgent")),
            obstacle_map_path=acfg.get("obstacle_map_path", None),
            history_len=int(cfg.data.history_len),
            img_height=int(cfg.data.img_height),
            img_width=int(cfg.data.img_width),
            dt=dt,
            episode_steps=ep_steps,
            collision_radius=float(cfg.eval.collision_radius),
            occluded_threshold=float(cfg.eval.occluded_threshold),
            scenario_types=SCENARIO_TYPES,
            mock_mode=bool(acfg.get("mock_mode", False)),
            device="cpu",
        )
    if collect_env == "webots_dat":
        wcfg = cfg.eval.get("webots_dat", {})
        return WebotsDATTrackingEnv(
            host=str(wcfg.get("host", "127.0.0.1")),
            port=int(wcfg.get("port", 5556)),
            mode=str(wcfg.get("mode", "tcp")),
            num_distractors=int(wcfg.get("num_distractors", 2)),
            history_len=int(cfg.data.history_len),
            img_height=int(cfg.data.img_height),
            img_width=int(cfg.data.img_width),
            dt=dt,
            episode_steps=ep_steps,
            collision_radius=float(cfg.eval.collision_radius),
            occluded_threshold=float(cfg.eval.occluded_threshold),
            scenario_types=SCENARIO_TYPES,
            device="cpu",
        )
    return SyntheticBifurcationEnv(
        history_len=int(cfg.data.history_len),
        img_height=int(cfg.data.img_height),
        img_width=int(cfg.data.img_width),
        dt=dt,
        episode_steps=ep_steps,
        collision_radius=float(cfg.eval.collision_radius),
        occluded_threshold=float(cfg.eval.occluded_threshold),
        scenario_types=SCENARIO_TYPES,
        device="cpu",
    )


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Execute `main`.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：`cfg` (DictConfig)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    seed_everything(int(cfg.seed))
    collector = TrajectoryCollector(cfg.data.dir)
    num_episodes = int(cfg.get("num_collect_episodes", 60))
    ep_steps = int(cfg.get("collect_steps", 40))
    dt = float(cfg.get("collect_dt", 0.15))
    horizon = int(cfg.data.future_horizon)
    rng = np.random.default_rng(int(cfg.seed))

    env = _build_collection_env(cfg, dt=dt, ep_steps=ep_steps)
    scenario_counts = {s: 0 for s in SCENARIO_TYPES}
    vis_steps, total_steps = 0, 0

    try:
        for ep_id in range(num_episodes):
            sc_type = SCENARIO_TYPES[ep_id % len(SCENARIO_TYPES)]
            scenario_counts[sc_type] += 1
            history, info = env.reset(seed=int(cfg.seed) + ep_id, scenario_type=sc_type)
            assert env.current_scenario is not None
            collector.start_episode(
                cam_intrinsics=env.K_np,
                boxes=env.current_scenario.boxes,
                cylinders=env.current_scenario.cylinders,
            )

            for step in range(ep_steps):
                collector.add_step(
                    rgb=history.rgb[0, -1].numpy(),
                    depth=history.depth[0, -1].numpy(),
                    cam_pose=history.cam_poses[0, -1].numpy(),
                    observer_state=history.observer_state[0].numpy(),
                    target_state=history.target_hist[0, -1].numpy(),
                    target_valid=bool(history.target_valid[0, -1].item()),
                    dynamic_mask=history.dynamic_mask[0, -1].numpy(),
                )
                vis_steps += int(info.is_visible)
                total_steps += 1

                dec = _expert_exploration_decision(
                    obs_pos=history.observer_state[0, :3],
                    tgt_pos=history.target_hist[0, -1, :3],
                    step=step,
                    branch_sign=env.current_scenario.branch_sign,
                    dt=dt,
                    horizon=horizon,
                    rng=rng,
                )
                history, info = env.step(dec)

            collector.save_episode(ep_id)
    finally:
        if hasattr(env, "close"):
            env.close()

    vr = vis_steps / max(total_steps, 1)
    print(
        f"[Stage 0] Saved {num_episodes} episodes (env={cfg.get('collect_env', 'synthetic')}) to {cfg.data.dir} "
        f"| distribution={scenario_counts} | dataset_visibility_rate={vr:.3f}"
    )


if __name__ == "__main__":
    main()
