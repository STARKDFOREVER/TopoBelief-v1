"""Pre-flight connectivity & tensor-contract diagnostic script for AirSimTrackingEnv.

AirSim 仿真环境起飞前连通性与张量契约自检脚本（支持实机 UE4/AirSim 与离线 --mock 模式）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from topobelief.core.types import StrategicDecision
from topobelief.envs.airsim_env import AirSimTrackingEnv


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for AirSim pre-flight check.

    中文说明：
    - 作用：实现 `parse_args` 功能逻辑。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：`argparse.Namespace` 类型结果。
    - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令；通过 argparse 定义并解析命令行参数配置。
    """
    p = argparse.ArgumentParser(description="TopoBelief AirSim connectivity & contract check")
    p.add_argument("--host", type=str, default="127.0.0.1", help="AirSim RPC host IP.")
    p.add_argument("--port", type=int, default=41451, help="AirSim RPC port (default 41451).")
    p.add_argument("--vehicle-name", type=str, default="Drone1", help="AirSim vehicle name.")
    p.add_argument("--camera-name", type=str, default="front_center", help="AirSim camera name.")
    p.add_argument("--target-name", type=str, default="TargetAgent", help="UE4 target actor name.")
    p.add_argument(
        "--obstacle-map",
        type=str,
        default="sim/airsim/obstacle_map_example.json",
        help="Optional ENU obstacle map JSON path.",
    )
    p.add_argument("--steps", type=int, default=5, help="Number of test rollout steps.")
    p.add_argument("--mock", action="store_true", help="Run offline mock check without UE4/AirSim.")
    return p.parse_args()


def main() -> None:
    """Run AirSim reset/step check and verify observation shapes and finiteness.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    args = parse_args()
    obs_map = args.obstacle_map if Path(args.obstacle_map).exists() else None

    print(
        f"[AirSim Check] host={args.host}:{args.port} vehicle={args.vehicle_name} "
        f"camera={args.camera_name} mock={args.mock} obstacle_map={obs_map}"
    )
    env = AirSimTrackingEnv(
        host=args.host,
        port=args.port,
        vehicle_name=args.vehicle_name,
        camera_name=args.camera_name,
        target_object_name=args.target_name,
        obstacle_map_path=obs_map,
        img_height=128,
        img_width=128,
        episode_steps=max(args.steps + 2, 10),
        mock_mode=args.mock,
    )

    t0 = time.perf_counter()
    obs, info = env.reset(seed=42, scenario_type="t_junction_bifurcation")
    reset_ms = (time.perf_counter() - t0) * 1000.0
    assert torch.isfinite(obs.rgb).all(), "Non-finite RGB in AirSim reset()"
    assert torch.isfinite(obs.cam_poses).all(), "Non-finite cam_poses in AirSim reset()"
    print(
        f"  reset() OK ({reset_ms:.1f} ms) | rgb={tuple(obs.rgb.shape)} "
        f"depth={tuple(obs.depth.shape) if obs.depth is not None else None} "
        f"cam_poses={tuple(obs.cam_poses.shape)} los={info.gt_los_clearance:.3f}m"
    )

    step_times = []
    for k in range(args.steps):
        o_p = obs.observer_state[0, :3]
        t_p = obs.target_hist[0, -1, :3]
        ref = torch.stack([o_p + (t_p - o_p) * (0.05 * i) for i in range(12)], dim=0).unsqueeze(0)
        dec = StrategicDecision(
            best_idx=torch.tensor([0]),
            scores=torch.zeros((1, 1)),
            best_trajectory=ref,
            best_yaw=torch.zeros((1, 12)),
        )
        ts = time.perf_counter()
        obs, info = env.step(dec)
        step_times.append((time.perf_counter() - ts) * 1000.0)
        assert torch.isfinite(obs.rgb).all() and torch.isfinite(obs.cam_poses).all()
        if info.done:
            break

    avg_ms = sum(step_times) / max(len(step_times), 1)
    print(
        f"  step() x{len(step_times)} OK | avg={avg_ms:.2f} ms/step | "
        f"visible={info.is_visible} collision={info.collided} los={info.gt_los_clearance:.3f}m"
    )
    print("[AirSim Check] PASS")


if __name__ == "__main__":
    main()
