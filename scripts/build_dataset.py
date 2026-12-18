"""Publication-Grade Pure-RGB Dataset Builder for TopoBelief-v1 (Route A: Static 3D Topology + High-Maneuverability Target).

Upgraded per top-conference active tracking & world-model best practices (DAT NeurIPS 2025,
OA-VAT CVPR 2026 Planning-20k, DINO-WM, AirSim Dual-UAV):
  1. Long-horizon multi-occlusion episodes: default 144 episodes x 240 steps (~34.5k frames,
     ~32k sliding windows, ~5-7 GB compressed .npz, ~45-75 min on a local laptop).
  2. Chained multi-occlusion scenarios (`chained_urban_canyon`, `chained_forest_overpass`)
     weighted 2x alongside the 4 classic archetypes so every episode exercises approach ->
     occlusion -> bifurcation -> re-acquisition -> next obstacle.
  3. 5-tier anti-covariate-shift exploration mix:
       30% expert_track | 25% active_peek | 20% evasive_flank |
       15% dagger_recovery (intentional deviation + re-acquisition) | 10% safe_explore.
  4. Strictly Pure-RGB `.npz` (no depth) + TRUE simulator target states saved for Stage 2
     `gt_target_trajs` supervision (paired with zero-leakage input masking in `dataset.py`).
  5. Automatic episode-level Train / Val / OOD-Test split tagging (holding out a dedicated
     weather/lighting regime for OOD generalization) + per-episode occlusion-event counter
     and visibility-rate quality monitor (target VR: 0.55 - 0.75).

Usage examples:
  # Recommended full convergence dataset on local laptop (144 eps x 240 steps, ~55 min, ~6 GB)
  python3 scripts/build_dataset.py --env-type airsim --out-dir data/airsim_episodes \
    --episodes 144 --steps 240 --img-size 224 --randomize-weather --resume

  # Fast pilot sanity dataset (36 eps x 200 steps, ~15 min)
  python3 scripts/build_dataset.py --env-type airsim --out-dir data/airsim_pilot \
    --episodes 36 --steps 200 --img-size 224 --randomize-weather

  # Webots DAT (port 5556) with moving visual distractors
  python3 scripts/build_dataset.py --env-type webots_dat --out-dir data/webots_dat_episodes \
    --episodes 120 --steps 240 --img-size 224 --port 5556 --num-distractors 3 --resume
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from topobelief.core.types import StrategicDecision
from topobelief.data.collector import TrajectoryCollector
from topobelief.envs import AirSimTrackingEnv, WebotsDATTrackingEnv
from topobelief.envs.gym_wrapper import extract_last_valid_target_state
from topobelief.envs.scenarios import (
    CLASSIC_SCENARIO_TYPES,
    LONG_HORIZON_SCENARIO_TYPES,
    SCENARIO_TYPES,
)
from topobelief.utils.seed import seed_everything

# 5-tier anti-covariate-shift exploration mix (20-slot deterministic cycle):
# 30% expert_track (6) | 25% active_peek (5) | 20% evasive_flank (4) |
# 15% dagger_recovery (3) | 10% safe_explore (2)
EXPLORATION_STYLE_SCHEDULE: Tuple[str, ...] = (
    "expert_track",
    "active_peek",
    "evasive_flank",
    "expert_track",
    "dagger_recovery",
    "active_peek",
    "expert_track",
    "evasive_flank",
    "safe_explore",
    "active_peek",
    "expert_track",
    "dagger_recovery",
    "evasive_flank",
    "active_peek",
    "expert_track",
    "safe_explore",
    "evasive_flank",
    "active_peek",
    "dagger_recovery",
    "expert_track",
)

EXPLORATION_STYLES = (
    "expert_track",
    "active_peek",
    "evasive_flank",
    "dagger_recovery",
    "safe_explore",
)


def _select_scenario_pool(scenario_set: str) -> Tuple[str, ...]:
    """Return weighted scenario cycle according to `--scenario-set`."""
    if scenario_set == "classic":
        return CLASSIC_SCENARIO_TYPES
    if scenario_set == "chained":
        return LONG_HORIZON_SCENARIO_TYPES
    # Default "all": give 2x weight to the 2 long-horizon chained courses (8-slot cycle)
    return CLASSIC_SCENARIO_TYPES + LONG_HORIZON_SCENARIO_TYPES + LONG_HORIZON_SCENARIO_TYPES


def assign_episode_split(
    ep_id: int,
    total_episodes: int,
    val_ratio: float = 0.10,
    ood_ratio: float = 0.10,
) -> str:
    """Assign deterministic episode-level split (`train` / `val` / `ood_test`) with zero leakage."""
    if total_episodes < 10:
        return "train" if ep_id < max(1, total_episodes - 2) else ("val" if ep_id == total_episodes - 2 else "ood_test")
    n_ood = max(1, int(round(total_episodes * ood_ratio)))
    n_val = max(1, int(round(total_episodes * val_ratio)))
    if ep_id >= total_episodes - n_ood:
        return "ood_test"
    if ep_id >= total_episodes - n_ood - n_val:
        return "val"
    return "train"


def count_occlusion_events(valid_flags: Sequence[bool], min_occluded_len: int = 2) -> int:
    """Count distinct visible -> occluded transition events lasting >= `min_occluded_len` frames."""
    events = 0
    in_occ = False
    occ_len = 0
    seen_visible = False
    for vis in valid_flags:
        if vis:
            seen_visible = True
            if in_occ and occ_len >= min_occluded_len:
                events += 1
            in_occ = False
            occ_len = 0
        else:
            if seen_visible:
                in_occ = True
                occ_len += 1
    if in_occ and occ_len >= min_occluded_len:
        events += 1
    return events


def _diverse_exploration_decision(
    obs_pos: torch.Tensor,
    tgt_pos_input: torch.Tensor,
    step: int,
    branch_sign: float,
    style: str,
    dt: float,
    horizon: int,
    rng: np.random.Generator,
    is_visible: bool = True,
) -> StrategicDecision:
    """Generate diverse, safe vantage-seeking commands using ONLY valid (unleaked) target obs."""
    rel = tgt_pos_input - obs_pos
    dist = float(torch.linalg.norm(rel[:2]).item())
    desired_dir = rel / max(dist, 1e-4)
    lateral_dir = torch.tensor([-desired_dir[1], desired_dir[0], 0.0], dtype=torch.float32)

    if style == "expert_track":
        standoff = 3.0
        peek_amp = 0.55 * branch_sign * float(np.sin(0.14 * step))
        alt_target = 2.0 + 0.25 * float(np.cos(0.10 * step))
        noise_std = 0.08
    elif style == "active_peek":
        # Proactive lateral peeking around obstacle corners, amplified when occluded
        standoff = 3.2
        occ_boost = 1.45 if not is_visible else 1.0
        peek_amp = 1.20 * occ_boost * branch_sign * float(np.sin(0.16 * step + 0.4))
        alt_target = 2.1 + 0.55 * float(np.sin(0.11 * step))
        noise_std = 0.14
    elif style == "evasive_flank":
        # Aggressive left/right corner wrap to capture steep parallax and occlusion edges
        standoff = 2.6
        flank_sign = branch_sign if ((step // 60) % 2 == 0) else -branch_sign
        peek_amp = 1.35 * flank_sign * float(0.45 + 0.55 * np.sin(0.18 * step))
        alt_target = 1.75 + 0.45 * float(np.cos(0.13 * step))
        noise_std = 0.16
    elif style == "dagger_recovery":
        # Periodic intentional off-center / lag perturbation followed by brisk recovery
        cycle_pos = step % 48
        if cycle_pos < 14:
            # Perturbation phase: drift laterally & lag behind to induce recovery scenarios
            standoff = 4.6
            peek_amp = -1.30 * branch_sign
            alt_target = 1.45
            noise_std = 0.22
        else:
            # Active recovery phase: close standoff & swing around occluder
            standoff = 2.5
            peek_amp = 1.15 * branch_sign * float(np.sin(0.20 * step))
            alt_target = 2.25
            noise_std = 0.12
    else:  # safe_explore
        # Broad altitude & lateral parallax sweep for rich 3D visual coverage
        standoff = 3.6
        peek_amp = 0.95 * float(np.sin(0.13 * step))
        alt_target = 2.75 + 0.65 * float(np.sin(0.09 * step))
        noise_std = 0.20

    alt_vel = float(np.clip((alt_target - float(obs_pos[2].item())) * 0.9, -1.1, 1.1))
    fwd_vel = float(np.clip((dist - standoff) * 0.85 + 1.1, -1.6, 2.6))
    vel_cmd = (
        desired_dir * fwd_vel
        + lateral_dir * peek_amp
        + torch.tensor([0.0, 0.0, alt_vel], dtype=torch.float32)
    )
    vel_cmd = vel_cmd + torch.from_numpy(rng.normal(0.0, noise_std, size=3).astype(np.float32))

    next_p = obs_pos + vel_cmd * dt
    next_p[2] = next_p[2].clamp(0.8, 4.0)
    yaw = float(torch.atan2(rel[1], rel[0]).item())
    traj = torch.stack([obs_pos + (k + 1) * (next_p - obs_pos) for k in range(horizon)], dim=0)
    return StrategicDecision(
        best_idx=torch.tensor([0], dtype=torch.long),
        scores=torch.zeros(1, 1, dtype=torch.float32),
        best_trajectory=traj.unsqueeze(0),
        best_yaw=torch.full((1, horizon), yaw, dtype=torch.float32),
    )


def _try_randomize_airsim_domain(
    env: AirSimTrackingEnv,
    rng: np.random.Generator,
    split: str = "train",
) -> Dict[str, object]:
    """Randomize AirSim lighting & weather with dedicated OOD holdout regime for `ood_test`."""
    meta: Dict[str, object] = {"weather": "clear", "lighting": "day"}
    client = getattr(env, "client", None)
    if client is None:
        return meta
    try:
        import airsim  # type: ignore[import-not-found]

        client.simEnableWeather(True)
        if split == "ood_test":
            # Held-out OOD regime: late dusk/low-light + moderate fog (never seen in train/val)
            hour = int(rng.integers(18, 20))
            minute = int(rng.integers(0, 45))
            sim_time = f"2026-06-15 {hour:02d}:{minute:02d}:00"
            client.simSetTimeOfDay(is_enabled=True, start_datetime=sim_time, celestial_clock_speed=1)
            client.simSetWeatherParameter(airsim.WeatherParameter.Fog, float(rng.uniform(0.30, 0.48)))
            client.simSetWeatherParameter(airsim.WeatherParameter.Rain, 0.0)
            meta = {"time_of_day": sim_time, "weather": "ood_fog", "lighting": "dusk"}
        else:
            hour = int(rng.integers(7, 17))
            minute = int(rng.integers(0, 60))
            sim_time = f"2026-06-15 {hour:02d}:{minute:02d}:00"
            client.simSetTimeOfDay(is_enabled=True, start_datetime=sim_time, celestial_clock_speed=1)
            w_pick = float(rng.random())
            if w_pick < 0.18:
                client.simSetWeatherParameter(airsim.WeatherParameter.Fog, float(rng.uniform(0.05, 0.20)))
                client.simSetWeatherParameter(airsim.WeatherParameter.Rain, 0.0)
                weather_name = "light_fog"
            elif w_pick < 0.30:
                client.simSetWeatherParameter(airsim.WeatherParameter.Fog, 0.0)
                client.simSetWeatherParameter(airsim.WeatherParameter.Rain, float(rng.uniform(0.10, 0.30)))
                weather_name = "light_rain"
            else:
                client.simSetWeatherParameter(airsim.WeatherParameter.Fog, 0.0)
                client.simSetWeatherParameter(airsim.WeatherParameter.Rain, 0.0)
                weather_name = "clear"
            meta = {"time_of_day": sim_time, "weather": weather_name, "lighting": "day"}
    except Exception:
        pass
    return meta


def _get_true_target_state_7d(env: object, fallback_tgt: np.ndarray) -> np.ndarray:
    """Extract ground-truth 7D target state [px,py,pz, vx,vy,vz, yaw] from simulator for offline supervision."""
    p_obs = getattr(env, "_p_obs", None)
    p_tgt = getattr(env, "_p_tgt", None)
    v_tgt = getattr(env, "_v_tgt", None)
    if p_tgt is not None and v_tgt is not None:
        yaw = 0.0
        if p_obs is not None:
            rel = p_tgt - p_obs
            yaw = float(math.atan2(float(rel[1]), float(rel[0])))
        return np.concatenate(
            [
                np.asarray(p_tgt, dtype=np.float32),
                np.asarray(v_tgt, dtype=np.float32),
                np.array([yaw], dtype=np.float32),
            ],
            axis=0,
        )
    return fallback_tgt.astype(np.float32)


def _build_env(args: argparse.Namespace):
    if args.env_type == "airsim":
        return AirSimTrackingEnv(
            host=args.host,
            port=args.port,
            vehicle_name=args.vehicle_name,
            camera_name=args.camera_name,
            target_object_name=args.target_object_name,
            target_segmentation_id=args.target_seg_id,
            obstacle_map_path=args.obstacle_map,
            history_len=args.history_len,
            img_height=args.img_size,
            img_width=args.img_size,
            dt=args.dt,
            episode_steps=args.steps,
            collision_radius=args.collision_radius,
            occluded_threshold=args.occluded_threshold,
            scenario_types=SCENARIO_TYPES,
            use_safety_filter=True,
            device="cpu",
        )
    if args.env_type == "webots_dat":
        return WebotsDATTrackingEnv(
            host=args.host,
            port=args.port,
            mode="tcp",
            num_distractors=args.num_distractors,
            history_len=args.history_len,
            img_height=args.img_size,
            img_width=args.img_size,
            dt=args.dt,
            episode_steps=args.steps,
            collision_radius=args.collision_radius,
            occluded_threshold=args.occluded_threshold,
            scenario_types=SCENARIO_TYPES,
            device="cpu",
        )
    raise ValueError(f"Unsupported env_type={args.env_type!r}. Choose 'airsim' or 'webots_dat'.")


def _format_eta(seconds: float) -> str:
    seconds = max(0.0, seconds)
    mins, secs = divmod(int(seconds), 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build publication-grade Pure-RGB TopoBelief-v1 dataset (Route A: long-horizon static topology + high-maneuverability target)"
    )
    parser.add_argument("--env-type", type=str, default="airsim", choices=["airsim", "webots_dat"])
    parser.add_argument("--out-dir", type=str, default="data/airsim_episodes")
    parser.add_argument("--episodes", type=int, default=144, help="Total episodes (120-160 recommended)")
    parser.add_argument("--steps", type=int, default=240, help="Steps per episode (200-250 recommended for multi-occlusion)")
    parser.add_argument(
        "--scenario-set",
        type=str,
        default="all",
        choices=["all", "chained", "classic"],
        help="'all' weights long-horizon chained courses 2x alongside 4 classic archetypes",
    )
    parser.add_argument("--img-size", type=int, default=224, help="Square RGB resolution (224 aligns DINOv2-14 & V-JEPA2-16)")
    parser.add_argument("--history-len", type=int, default=4)
    parser.add_argument("--future-horizon", type=int, default=12)
    parser.add_argument("--dt", type=float, default=0.10, help="Sim step dt in seconds (0.10s => 24s per 240-step episode)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--collision-radius", type=float, default=0.35)
    parser.add_argument("--occluded-threshold", type=float, default=0.05)
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Episode-level validation split ratio")
    parser.add_argument("--ood-ratio", type=float, default=0.10, help="Episode-level held-out OOD weather/lighting split ratio")
    parser.add_argument("--resume", action="store_true", help="Skip already saved episode_XXXXX.npz files")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451, help="AirSim: 41451, Webots DAT: 5556")
    parser.add_argument("--vehicle-name", type=str, default="Drone1")
    parser.add_argument("--camera-name", type=str, default="front_center")
    parser.add_argument("--target-object-name", type=str, default="TargetAgent")
    parser.add_argument("--target-seg-id", type=int, default=None, help="AirSim target segmentation ID for exact dynamic_mask")
    parser.add_argument("--obstacle-map", type=str, default=None, help="Path to ENU obstacle map JSON")
    parser.add_argument("--num-distractors", type=int, default=3, help="Webots DAT moving visual distractors")
    parser.add_argument("--randomize-weather", action="store_true", help="Randomize AirSim lighting/weather with OOD holdout")
    args = parser.parse_args()

    if args.steps <= args.history_len + args.future_horizon:
        raise ValueError(
            f"--steps ({args.steps}) must be > history_len + future_horizon ({args.history_len + args.future_horizon})."
        )

    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    collector = TrajectoryCollector(out_dir)
    rng = np.random.default_rng(args.seed)
    scenario_pool = _select_scenario_pool(args.scenario_set)

    env = _build_env(args)
    scenario_counts: Dict[str, int] = {s: 0 for s in SCENARIO_TYPES}
    style_counts: Dict[str, int] = {s: 0 for s in EXPLORATION_STYLES}
    split_episodes: Dict[str, List[int]] = {"train": [], "val": [], "ood_test": []}

    vis_steps, total_steps, skipped_eps, recorded_eps, total_occ_events = 0, 0, 0, 0, 0
    low_quality_eps = 0
    t_start = time.perf_counter()
    episode_meta: List[Dict[str, object]] = []

    try:
        for ep_id in range(args.episodes):
            ep_path = out_dir / f"episode_{ep_id:05d}.npz"
            sc_type = scenario_pool[ep_id % len(scenario_pool)]
            style = EXPLORATION_STYLE_SCHEDULE[ep_id % len(EXPLORATION_STYLE_SCHEDULE)]
            split = assign_episode_split(ep_id, args.episodes, args.val_ratio, args.ood_ratio)
            split_episodes[split].append(ep_id)

            if args.resume and ep_path.exists():
                skipped_eps += 1
                scenario_counts[sc_type] += 1
                style_counts[style] += 1
                continue

            domain_meta: Dict[str, object] = {}
            if args.env_type == "airsim" and args.randomize_weather:
                domain_meta = _try_randomize_airsim_domain(env, rng, split=split)  # type: ignore[arg-type]

            ep_seed = args.seed + ep_id
            history, info = env.reset(seed=ep_seed, scenario_type=sc_type)
            assert env.current_scenario is not None

            collector.start_episode(
                cam_intrinsics=env.K_np,
                boxes=env.current_scenario.boxes,
                cylinders=env.current_scenario.cylinders,
            )

            ep_valid_flags: List[bool] = []
            last_valid_tgt_np: Optional[np.ndarray] = None
            t_ep = time.perf_counter()
            for step in range(args.steps):
                # 1. Valid-only observation for exploration policy (no future peeking)
                last_tgt_np, is_vis = extract_last_valid_target_state(history, last_valid_tgt_np)
                if is_vis or last_valid_tgt_np is None:
                    last_valid_tgt_np = last_tgt_np.copy()

                # 2. TRUE simulator target state saved to .npz for Stage 2 future supervision!
                #    (TopoBeliefDataset._slice_history masks occluded input frames to 0.0 automatically.)
                gt_tgt_state = _get_true_target_state_7d(env, fallback_tgt=last_valid_tgt_np)
                cur_vis = bool(info.is_visible)
                collector.add_step(
                    rgb=history.rgb[0, -1].numpy(),
                    cam_pose=history.cam_poses[0, -1].numpy(),
                    observer_state=history.observer_state[0].numpy(),
                    target_state=gt_tgt_state,
                    target_valid=cur_vis,
                    dynamic_mask=history.dynamic_mask[0, -1].numpy(),
                )
                ep_valid_flags.append(cur_vis)
                vis_steps += int(cur_vis)
                total_steps += 1

                dec = _diverse_exploration_decision(
                    obs_pos=history.observer_state[0, :3],
                    tgt_pos_input=torch.from_numpy(last_valid_tgt_np[:3]),
                    step=step,
                    branch_sign=env.current_scenario.branch_sign,
                    style=style,
                    dt=args.dt,
                    horizon=args.future_horizon,
                    rng=rng,
                    is_visible=cur_vis,
                )
                history, info = env.step(dec)

            collector.save_episode(ep_id)
            recorded_eps += 1
            scenario_counts[sc_type] += 1
            style_counts[style] += 1

            ep_dt = time.perf_counter() - t_ep
            ep_vr = sum(ep_valid_flags) / max(len(ep_valid_flags), 1)
            occ_events = count_occlusion_events(ep_valid_flags, min_occluded_len=2)
            total_occ_events += occ_events
            quality_flag = "ok"
            if ep_vr > 0.90 or ep_vr < 0.30 or occ_events == 0:
                quality_flag = "check_vr_or_occ"
                low_quality_eps += 1

            episode_meta.append(
                {
                    "ep_id": ep_id,
                    "split": split,
                    "scenario": sc_type,
                    "style": style,
                    "visibility_rate": round(ep_vr, 4),
                    "occlusion_events": occ_events,
                    "quality": quality_flag,
                    "elapsed_s": round(ep_dt, 2),
                    **domain_meta,
                }
            )

            elapsed_total = time.perf_counter() - t_start
            avg_ep_s = elapsed_total / max(recorded_eps, 1)
            remaining_eps = args.episodes - (ep_id + 1)
            eta_str = _format_eta(avg_ep_s * remaining_eps)
            print(
                f"[Collect] ep {ep_id + 1:03d}/{args.episodes} [{split:<8s}] | {sc_type:<23s} | "
                f"{style:<15s} | VR={ep_vr:.2f} | OccEv={occ_events:d} | {ep_dt:.1f}s | ETA={eta_str}",
                flush=True,
            )
    finally:
        if hasattr(env, "close"):
            env.close()

    total_bytes = sum(p.stat().st_size for p in out_dir.glob("episode_*.npz"))
    overall_vr = vis_steps / max(total_steps, 1) if total_steps > 0 else 0.0
    avg_occ = total_occ_events / max(recorded_eps, 1) if recorded_eps > 0 else 0.0
    valid_windows = max(0, args.steps - args.history_len - args.future_horizon) * args.episodes

    manifest = {
        "env_type": args.env_type,
        "scenario_set": args.scenario_set,
        "episodes_total": args.episodes,
        "episodes_recorded_this_run": recorded_eps,
        "episodes_skipped_resume": skipped_eps,
        "steps_per_episode": args.steps,
        "estimated_sliding_windows": valid_windows,
        "img_size": args.img_size,
        "dt": args.dt,
        "dataset_visibility_rate": round(overall_vr, 4),
        "avg_occlusion_events_per_ep": round(avg_occ, 2),
        "flagged_low_quality_episodes": low_quality_eps,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "scenario_counts": scenario_counts,
        "style_counts": style_counts,
        "split_episodes": split_episodes,
        "episodes": episode_meta,
    }
    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== Dataset Recording Summary ===")
    print(f"  Output Dir          : {out_dir}")
    print(f"  Recorded / Skipped  : {recorded_eps} / {skipped_eps} (Total planned: {args.episodes})")
    print(f"  Total Frames        : {args.episodes * args.steps:,} (~{valid_windows:,} training windows)")
    print(f"  Total Size          : {manifest['total_size_mb']:.1f} MB")
    print(f"  Visibility Rate     : {overall_vr:.3f} (recommended target: 0.55 - 0.75)")
    print(f"  Avg Occlusion Events: {avg_occ:.2f} / episode")
    print(f"  Splits (ep count)   : train={len(split_episodes['train'])}, val={len(split_episodes['val'])}, ood_test={len(split_episodes['ood_test'])}")
    if total_steps > 0 and overall_vr > 0.85:
        print("  [WARN] Visibility rate > 0.85! Consider using --scenario-set chained or lowering altitude.")
    elif total_steps > 0 and overall_vr < 0.40:
        print("  [WARN] Visibility rate < 0.40! Target is occluded too often; check obstacle density.")
    print(f"  Manifest saved      : {manifest_path}")


if __name__ == "__main__":
    main()
