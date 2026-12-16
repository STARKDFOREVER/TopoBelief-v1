"""Closed-loop evaluation runner supporting Synthetic, AirSim, Webots DAT, and Elastic-Tracker ROS.

Includes per-scenario breakdown, rich trajectory trace dumps, and optional direct
MATLAB (.mat) export via scripts/export_matlab_dataset.py.

闭环主动跟踪评测 CLI：统计分场景 TSR/VR/CR/延迟指标，支持轨迹 trace 与 MATLAB .mat 导出。
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

import topobelief.models  # noqa: F401 - populate registries
from topobelief.core.types import CurveQuery
from topobelief.engine.online_pipeline import TopoBeliefOnlinePipeline
from topobelief.envs import (
    AirSimTrackingEnv,
    BaseTrackingEnv,
    ElasticTrackerROSEnv,
    SyntheticBifurcationEnv,
    WebotsDATTrackingEnv,
)
from topobelief.envs.scenarios import SCENARIO_TYPES
from topobelief.models.world_model import TopoBeliefWorldModel
from topobelief.utils.checkpoint import load_checkpoint
from topobelief.utils.seed import seed_everything


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Execute `compute_ece`.

    中文说明：
    - 作用：实现 `compute_ece` 功能逻辑。
    - 输入：`probs` (np.ndarray)、`labels` (np.ndarray)、`n_bins` (int)。
    - 输出：`float` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(probs), 1)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (probs >= b0) & (probs < b1)
        if mask.any():
            ece += (mask.sum() / n) * abs(labels[mask].mean() - probs[mask].mean())
    return float(ece)


def build_pipeline(cfg: DictConfig) -> TopoBeliefOnlinePipeline:
    """Execute `build_pipeline`.

    中文说明：
    - 作用：实现 `build_pipeline` 功能逻辑。
    - 输入：`cfg` (DictConfig)。
    - 输出：`TopoBeliefOnlinePipeline` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；序列化或安全恢复模型权重字典（state_dict）与训练元信息。
    """
    world_model = TopoBeliefWorldModel.from_config(
        cfg, include_teacher=False, include_evidence=True
    )
    if Path(cfg.checkpoints.stage2).exists():
        ckpt2 = load_checkpoint(cfg.checkpoints.stage2, map_location="cpu")
        world_model.jepa.load_state_dict(ckpt2["jepa"], strict=False)
        world_model.flow.load_state_dict(ckpt2["flow"], strict=False)
        if world_model.action_expert is not None and "action_expert" in ckpt2:
            world_model.action_expert.load_state_dict(ckpt2["action_expert"], strict=False)
    if Path(cfg.checkpoints.stage3).exists():
        ckpt3 = load_checkpoint(cfg.checkpoints.stage3, map_location="cpu")
        world_model.probe.load_state_dict(ckpt3["probe"], strict=False)
        calib = ckpt3.get("calibration")
        if calib and hasattr(world_model.planner, "apply_calibration"):
            world_model.planner.apply_calibration(calib["T_temp"], calib["rho_det"])

    return TopoBeliefOnlinePipeline(
        world_model=world_model,
        num_scenarios=int(cfg.online.num_scenarios),
        ode_steps=int(cfg.online.ode_steps),
        device=str(cfg.device),
        replan_stride=int(cfg.online.get("replan_stride", 1)),
        replan_pos_err_thresh=float(cfg.online.get("replan_pos_err_thresh", 0.75)),
        replan_on_visibility_change=bool(cfg.online.get("replan_on_visibility_change", True)),
    )


def build_env(cfg: DictConfig, device: torch.device) -> BaseTrackingEnv:
    """Execute `build_env`.

    中文说明：
    - 作用：实现 `build_env` 功能逻辑。
    - 输入：`cfg` (DictConfig)、`device` (torch.device)。
    - 输出：`BaseTrackingEnv` 类型结果。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    env_type = str(cfg.eval.get("env_type", "synthetic")).lower()
    scenarios = tuple(cfg.eval.get("scenario_types", list(SCENARIO_TYPES)))

    if env_type == "elastic_ros":
        H_img, W_img = int(cfg.data.img_height), int(cfg.data.img_width)
        K_np = np.array(
            [
                [float(W_img), 0.0, W_img / 2.0],
                [0.0, float(W_img), H_img / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        return ElasticTrackerROSEnv(
            cam_intrinsics=K_np,
            history_len=int(cfg.data.history_len),
            rate_hz=float(cfg.online.get("rate_hz", 25.0)),
            episode_steps=int(cfg.eval.episode_steps),
        )

    if env_type == "airsim":
        acfg = cfg.eval.get("airsim", {})
        return AirSimTrackingEnv(
            host=str(acfg.get("host", "127.0.0.1")),
            port=int(acfg.get("port", 41451)),
            vehicle_name=str(acfg.get("vehicle_name", "Drone1")),
            camera_name=str(acfg.get("camera_name", "front_center")),
            target_object_name=str(acfg.get("target_object_name", "TargetAgent")),
            target_vehicle_name=acfg.get("target_vehicle_name", None),
            target_segmentation_id=acfg.get("target_segmentation_id", None),
            obstacle_map_path=acfg.get("obstacle_map_path", None),
            fov_deg=float(acfg.get("fov_deg", 90.0)),
            history_len=int(cfg.data.history_len),
            img_height=int(cfg.data.img_height),
            img_width=int(cfg.data.img_width),
            dt=float(cfg.eval.dt),
            episode_steps=int(cfg.eval.episode_steps),
            collision_radius=float(cfg.eval.collision_radius),
            occluded_threshold=float(cfg.eval.occluded_threshold),
            scenario_types=scenarios,
            mock_mode=bool(acfg.get("mock_mode", False)),
            device=str(device),
        )

    if env_type == "webots_dat":
        wcfg = cfg.eval.get("webots_dat", {})
        return WebotsDATTrackingEnv(
            host=str(wcfg.get("host", "127.0.0.1")),
            port=int(wcfg.get("port", 5556)),
            mode=str(wcfg.get("mode", "tcp")),
            num_distractors=int(wcfg.get("num_distractors", 2)),
            history_len=int(cfg.data.history_len),
            img_height=int(cfg.data.img_height),
            img_width=int(cfg.data.img_width),
            dt=float(cfg.eval.dt),
            episode_steps=int(cfg.eval.episode_steps),
            collision_radius=float(cfg.eval.collision_radius),
            occluded_threshold=float(cfg.eval.occluded_threshold),
            scenario_types=scenarios,
            socket_timeout_s=float(wcfg.get("socket_timeout_s", 15.0)),
            device=str(device),
        )

    return SyntheticBifurcationEnv(
        history_len=int(cfg.data.history_len),
        img_height=int(cfg.data.img_height),
        img_width=int(cfg.data.img_width),
        dt=float(cfg.eval.dt),
        episode_steps=int(cfg.eval.episode_steps),
        collision_radius=float(cfg.eval.collision_radius),
        occluded_threshold=float(cfg.eval.occluded_threshold),
        scenario_types=scenarios,
        use_privileged_safety_filter=bool(cfg.eval.get("use_privileged_safety_filter", False)),
        device=str(device),
    )


def evaluate_config(cfg: DictConfig) -> Dict[str, object]:
    """Programmatic entry point shared by eval_closed_loop.py and run_benchmark_suite.py.

    中文说明：
    - 作用：实现 `evaluate_config` 功能逻辑。
    - 输入：`cfg` (DictConfig)。
    - 输出：`Dict[str, object]` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    seed_everything(int(cfg.seed))
    pipeline = build_pipeline(cfg)
    env = build_env(cfg, pipeline.device)
    env_type = str(cfg.eval.get("env_type", "synthetic")).lower()

    num_episodes = int(cfg.eval.num_episodes)
    ep_steps = int(cfg.eval.episode_steps)
    dt = float(cfg.eval.dt)
    tsr_vis_ratio = float(cfg.eval.get("tsr_vis_ratio", 0.6))
    save_traces = bool(cfg.eval.get("save_traces", False)) or bool(cfg.eval.get("output_mat", None))

    success_count = 0
    collision_count = 0
    visible_steps = 0
    total_steps = 0
    reacq_times: List[float] = []
    latencies_ms: List[float] = []
    clearance_errs: List[float] = []
    vis_probs: List[float] = []
    vis_labels: List[float] = []
    dat_rewards: List[float] = []
    per_scenario = defaultdict(lambda: {"episodes": 0, "success": 0, "vis_steps": 0, "steps": 0})
    traces = []

    try:
        for ep in range(num_episodes):
            history, info = env.reset(seed=int(cfg.seed) + int(cfg.eval.get("seed_offset", 10000)) + ep)
            if hasattr(pipeline, "reset"):
                pipeline.reset()
            sc_name = (
                env.current_scenario.name
                if hasattr(env, "current_scenario") and env.current_scenario is not None
                else env_type
            )
            collided = False
            lost_steps = 0
            currently_lost = False
            ep_vis = 0
            ep_trace = []

            for step_idx in range(ep_steps):
                decision, timings = pipeline.step(history)
                latencies_ms.append(timings["total_ms"])

                history, info = env.step(decision)
                if info.collided:
                    collided = True

                dat_r = float(getattr(env, "last_dat_reward", 0.0))
                if hasattr(env, "last_dat_reward"):
                    dat_rewards.append(dat_r)

                pred_m = None
                pred_conf = None
                if info.gt_los_clearance is not None and info.los_ctrl_pts is not None:
                    with torch.inference_mode():
                        hist_dev = history.to(pipeline.device)
                        z_t = pipeline.world_model.encode_scene(hist_dev)
                        sc = pipeline.world_model.imagine_coupled_scenarios(
                            z_t, hist_dev, num_scenarios=4, ode_steps=2
                        )
                        pred_out = pipeline.world_model.query_topology(
                            sc,
                            CurveQuery(info.los_ctrl_pts.to(pipeline.device), "los"),
                            z_t=z_t,
                            history=hist_dev,
                        )
                        pred_m = float(pred_out.min_clearance.mean().item())
                        if pred_out.confidence is not None:
                            pred_conf = float(pred_out.confidence.mean().item())
                    clearance_errs.append(abs(pred_m - info.gt_los_clearance))
                    vis_probs.append(float(torch.sigmoid(torch.tensor(6.0 * pred_m)).item()))
                    vis_labels.append(1.0 if info.is_visible else 0.0)

                if save_traces:
                    ep_trace.append(
                        {
                            "step": step_idx,
                            "time_s": round(step_idx * dt, 4),
                            "obs_pos": history.observer_state[0, :3].detach().cpu().tolist(),
                            "obs_vel": history.observer_state[0, 3:6].detach().cpu().tolist(),
                            "tgt_pos": history.target_hist[0, -1, :3].detach().cpu().tolist(),
                            "tgt_vel": history.target_hist[0, -1, 3:6].detach().cpu().tolist(),
                            "is_visible": info.is_visible,
                            "gt_los": info.gt_los_clearance,
                            "pred_los": pred_m,
                            "pred_conf": pred_conf,
                            "best_cand": int(decision.best_idx[0].item()),
                            "hysteresis_weight": float(timings.get("effective_hysteresis_weight", 0.0)),
                            "occluded_steps": int(getattr(pipeline, "_occluded_steps", 0)),
                            "dat_reward": dat_r,
                            "total_ms": float(timings.get("total_ms", 0.0)),
                            "encode_ms": float(timings.get("encode_ms", 0.0)),
                            "flow_ms": float(timings.get("flow_ms", 0.0)),
                            "plan_ms": float(timings.get("plan_ms", 0.0)),
                        }
                    )

                total_steps += 1
                per_scenario[sc_name]["steps"] += 1
                if info.is_visible:
                    visible_steps += 1
                    ep_vis += 1
                    per_scenario[sc_name]["vis_steps"] += 1
                    if currently_lost:
                        reacq_times.append(lost_steps * dt)
                        currently_lost = False
                        lost_steps = 0
                else:
                    currently_lost = True
                    lost_steps += 1

                if info.done:
                    break

            per_scenario[sc_name]["episodes"] += 1
            if collided:
                collision_count += 1
            elif ep_vis >= int(tsr_vis_ratio * ep_steps):
                success_count += 1
                per_scenario[sc_name]["success"] += 1

            if save_traces:
                boxes_list = (
                    env.current_scenario.boxes.tolist()
                    if hasattr(env, "current_scenario") and env.current_scenario is not None
                    else []
                )
                cyls_list = (
                    env.current_scenario.cylinders.tolist()
                    if hasattr(env, "current_scenario") and env.current_scenario is not None
                    else []
                )
                traces.append(
                    {
                        "episode": ep,
                        "scenario": sc_name,
                        "collided": collided,
                        "boxes": boxes_list,
                        "cylinders": cyls_list,
                        "steps": ep_trace,
                    }
                )
    finally:
        if hasattr(env, "close"):
            env.close()

    summary: Dict[str, object] = {
        "env_type": env_type,
        "TSR": round(success_count / max(num_episodes, 1), 4),
        "VR": round(visible_steps / max(total_steps, 1), 4),
        "ART": round(float(np.mean(reacq_times)) if reacq_times else 0.0, 4),
        "CR": round(collision_count / max(num_episodes, 1), 4),
        "Latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        "MAE": round(float(np.mean(clearance_errs)) if clearance_errs else 0.0, 4),
        "ECE": round(compute_ece(np.asarray(vis_probs), np.asarray(vis_labels)), 4),
        "Mean_DAT_Reward": round(float(np.mean(dat_rewards)) if dat_rewards else 0.0, 4),
        "per_scenario": {
            k: {
                "TSR": round(v["success"] / max(v["episodes"], 1), 4),
                "VR": round(v["vis_steps"] / max(v["steps"], 1), 4),
                "episodes": v["episodes"],
            }
            for k, v in sorted(per_scenario.items())
        },
    }

    out_path = Path(cfg.eval.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if save_traces:
        trace_path = out_path.with_name(out_path.stem + "_traces.json")
        trace_path.write_text(json.dumps(traces, indent=2), encoding="utf-8")

    output_mat = cfg.eval.get("output_mat", None)
    if output_mat:
        from scripts.export_matlab_dataset import save_matlab_dataset

        save_matlab_dataset(
            output_mat_path=output_mat,
            summary=summary,
            traces=traces,
            method_name=str(cfg.eval.get("benchmark_name", "TopoBelief_v2")),
            env_type=env_type,
        )
    return summary


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Execute `main`.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：`cfg` (DictConfig)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：将内存中的数组/指标结构化序列化并写入磁盘文件（.npz/.mat/.json/.csv）。
    """
    results = evaluate_config(cfg)
    print(f"[Eval: {cfg.eval.benchmark_name}] {json.dumps(results, indent=2)}")


if __name__ == "__main__":
    main()
