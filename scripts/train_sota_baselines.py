"""Train learned SOTA baselines (TD-MPC2 latent world model & OA-VAT Recurrent PPO RL) in the unified env.

Usage:
  # Train TD-MPC2 latent world model + MPPI baseline:
  python3 scripts/train_sota_baselines.py --algo tdmpc2 --out checkpoints/tdmpc2_baseline.pt --episodes 80 --device cuda

  # Train OA-VAT / UAST recurrent PPO RL policy baseline:
  python3 scripts/train_sota_baselines.py --algo ppo_rl --out checkpoints/oavat_rl_baseline.pt --episodes 80 --device cuda

可学习 SOTA 基线（TD-MPC2 / PPO-RL / GC-VAT / TrackVLA++）统一训练脚本。
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal

from topobelief.core.types import ObservationHistory, StrategicDecision
from topobelief.envs.scenarios import SCENARIO_TYPES
from topobelief.envs import (
    AirSimTrackingEnv,
    BaseTrackingEnv,
    SyntheticBifurcationEnv,
    WebotsDATTrackingEnv,
)
from topobelief.models.planner.sota_baselines import (
    OcclusionAwareRLBaseline,
    TDMPC2WorldModelBaseline,
)
from topobelief.models.planner.sota_baselines_extra import (
    GCVATPolicyBaseline,
    TrackVLAPPBaseline,
)
from topobelief.utils.seed import seed_everything


def _obs_to_feat(hist: ObservationHistory, device: torch.device) -> torch.Tensor:
    """Convert ObservationHistory (B=1) to 20-dim feature vector matching sota_baselines._extract_proprio_features.

    中文说明：
    - 作用：实现 `_obs_to_feat` 功能逻辑。
    - 输入：`hist` (ObservationHistory)、`device` (torch.device)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    raw_obs = hist.observer_state.to(device)
    obs_state = raw_obs[:, :7] if raw_obs.shape[-1] >= 7 else F.pad(raw_obs, (0, 7 - raw_obs.shape[-1]))
    obs_pos = obs_state[:, :3]
    tgt_last = hist.target_hist[:, -1, :3].to(device)
    if hist.target_hist.shape[1] >= 2:
        tgt_vel = (hist.target_hist[:, -1, :3] - hist.target_hist[:, -2, :3]).to(device) / 0.2
    else:
        tgt_vel = torch.zeros_like(tgt_last)
    vis_flag = hist.target_valid[:, -1:].float().to(device)
    rel_pos = tgt_last - obs_pos
    rel_dist = torch.linalg.norm(rel_pos, dim=-1, keepdim=True)
    # Use depth summary stats in the 5-dim visual summary slot when JEPA tokens aren't passed
    depth = hist.depth[:, -1].to(device)  # [1, 1, H, W]
    d_mean = depth.mean(dim=(-2, -1))
    d_min = depth.amin(dim=(-2, -1))
    d_std = depth.std(dim=(-2, -1))
    d_left = depth[..., : depth.shape[-1] // 2].mean(dim=(-2, -1))
    d_right = depth[..., depth.shape[-1] // 2 :].mean(dim=(-2, -1))
    z_summary = torch.cat([d_mean, d_min, d_std, d_left, d_right], dim=-1) / 10.0  # [1, 5]
    return torch.cat([obs_state, rel_pos, tgt_vel, rel_dist, vis_flag, z_summary], dim=-1)  # [1, 20]


def _obs_to_seq(hist: ObservationHistory, device: torch.device) -> torch.Tensor:
    """Execute `_obs_to_seq`.

    中文说明：
    - 作用：实现 `_obs_to_seq` 功能逻辑。
    - 输入：`hist` (ObservationHistory)、`device` (torch.device)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    feat = _obs_to_feat(hist, device)  # [1, 20]
    T = hist.target_hist.shape[1]
    obs_pos = hist.observer_state[:, :3].to(device)
    seq = feat[:, None, :].repeat(1, T, 1)
    for t in range(T):
        tgt_t = hist.target_hist[:, t, :3].to(device)
        rel_t = tgt_t - obs_pos
        seq[:, t, 7:10] = rel_t
        seq[:, t, 13:14] = torch.linalg.norm(rel_t, dim=-1, keepdim=True)
        seq[:, t, 14:15] = hist.target_valid[:, t : t + 1].float().to(device)
    return seq  # [1, T, 20]


def _action_to_decision(
    obs_pos: torch.Tensor,
    tgt_pos: torch.Tensor,
    act: torch.Tensor,
    max_vel: float,
    dt: float,
    horizon: int = 12,
) -> StrategicDecision:
    """Execute `_action_to_decision`.

    中文说明：
    - 作用：实现 `_action_to_decision` 功能逻辑。
    - 输入：`obs_pos` (torch.Tensor)、`tgt_pos` (torch.Tensor)、`act` (torch.Tensor)、`max_vel` (float)、`dt` (float)、`horizon` (int)。
    - 输出：`StrategicDecision` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    vel = act.clamp(-1.0, 1.0) * max_vel
    steps = torch.arange(1, horizon + 1, device=obs_pos.device, dtype=obs_pos.dtype)[None, :, None]
    traj = obs_pos[:, None, :] + vel[:, None, :] * (dt * steps)
    traj[..., 2] = traj[..., 2].clamp(0.8, 3.6)
    rel = tgt_pos - obs_pos
    yaw = torch.atan2(rel[:, 1], rel[:, 0])[:, None].expand(1, horizon)
    return StrategicDecision(
        best_idx=torch.zeros(1, dtype=torch.long, device=obs_pos.device),
        scores=torch.zeros(1, 1, device=obs_pos.device),
        best_trajectory=traj,
        best_yaw=yaw,
    )


def _compute_step_reward(info, obs_pos: torch.Tensor, tgt_pos: torch.Tensor) -> float:
    """Dense active-tracking reward: visibility + standoff + collision penalty.

    中文说明：
    - 作用：实现 `_compute_step_reward` 功能逻辑。
    - 输入：`info`、`obs_pos` (torch.Tensor)、`tgt_pos` (torch.Tensor)。
    - 输出：`float` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    vis = 1.0 if bool(getattr(info, 'is_visible', getattr(info, 'visible', True))) else -0.6
    dist_xy = float(torch.linalg.norm((obs_pos - tgt_pos)[0, :2]).item())
    standoff_pen = -0.15 * abs(dist_xy - 3.2)
    coll_pen = -5.0 if bool(getattr(info, 'collision', getattr(info, 'collided', False))) else 0.0
    return float(vis + standoff_pen + coll_pen)




def _build_training_env(args: argparse.Namespace, device: torch.device) -> BaseTrackingEnv:
    """Build Synthetic, AirSim, or Webots DAT environment for SOTA baseline training.

    中文说明：
    - 作用：实现 `_build_training_env` 功能逻辑。
    - 输入：`args` (argparse.Namespace)、`device` (torch.device)。
    - 输出：`BaseTrackingEnv` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    env_type = str(getattr(args, "env_type", "synthetic")).lower()
    if env_type == "airsim":
        return AirSimTrackingEnv(
            host=str(getattr(args, "airsim_host", "127.0.0.1")),
            port=int(getattr(args, "airsim_port", 41451)),
            history_len=4,
            img_height=64,
            img_width=64,
            dt=args.dt,
            episode_steps=args.episode_steps,
            mock_mode=bool(getattr(args, "airsim_mock", False)),
            device=str(device),
        )
    if env_type == "webots_dat":
        return WebotsDATTrackingEnv(
            host=str(getattr(args, "webots_host", "127.0.0.1")),
            port=int(getattr(args, "webots_port", 5556)),
            mode=str(getattr(args, "webots_mode", "tcp")),
            history_len=4,
            img_height=64,
            img_width=64,
            dt=args.dt,
            episode_steps=args.episode_steps,
            device=str(device),
        )
    return SyntheticBifurcationEnv(
        history_len=4,
        img_height=64,
        img_width=64,
        dt=args.dt,
        episode_steps=args.episode_steps,
        device=str(device),
    )


def train_tdmpc2(args: argparse.Namespace) -> None:
    """Execute `train_tdmpc2`.

    中文说明：
    - 作用：实现 `train_tdmpc2` 功能逻辑。
    - 输入：`args` (argparse.Namespace)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；注入或合并低秩适配矩阵（LoRA A/B）并按配置控制主干参数冻结状态。
    """
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = TDMPC2WorldModelBaseline(max_vel=2.4, dt=args.dt).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    env = _build_training_env(args, device)
    buffer: List[Tuple[torch.Tensor, torch.Tensor, float, torch.Tensor, float]] = []

    print(f"[Train TD-MPC2] device={device} | episodes={args.episodes} | steps={args.episode_steps}")
    for ep in range(args.episodes):
        sc_type = SCENARIO_TYPES[ep % len(SCENARIO_TYPES)]
        hist, _ = env.reset(seed=args.seed + ep, scenario_type=sc_type)
        ep_ret = 0.0
        for step in range(args.episode_steps):
            feat = _obs_to_feat(hist, device)
            obs_pos = hist.observer_state[:, :3].to(device)
            tgt_pos = hist.target_hist[:, -1, :3].to(device)

            with torch.no_grad():
                z = model.encode(feat)
                act = model.policy_prior(z)
                # Exploration noise decaying over training
                eps = max(0.15, 0.7 * (1.0 - ep / max(args.episodes, 1)))
                act = (act + eps * torch.randn_like(act)).clamp(-1.0, 1.0)

            dec = _action_to_decision(obs_pos, tgt_pos, act, model.max_vel, args.dt)
            next_hist, info = env.step(dec)
            done = bool(getattr(info, 'done', False))
            rew = _compute_step_reward(info, next_hist.observer_state[:, :3].to(device), next_hist.target_hist[:, -1, :3].to(device))
            next_feat = _obs_to_feat(next_hist, device)
            buffer.append((feat.squeeze(0).cpu(), act.squeeze(0).cpu(), rew, next_feat.squeeze(0).cpu(), float(done)))
            if len(buffer) > 8000:
                buffer.pop(0)
            ep_ret += rew
            hist = next_hist
            if done:
                break

        # Gradient updates (TD-MPC2 joint latent consistency + reward + twin-Q + policy prior)
        if len(buffer) >= args.batch_size:
            for _ in range(args.updates_per_ep):
                idxs = np.random.randint(0, len(buffer), size=args.batch_size)
                s_b = torch.stack([buffer[i][0] for i in idxs]).to(device)
                a_b = torch.stack([buffer[i][1] for i in idxs]).to(device)
                r_b = torch.tensor([buffer[i][2] for i in idxs], dtype=torch.float32, device=device)
                ns_b = torch.stack([buffer[i][3] for i in idxs]).to(device)
                d_b = torch.tensor([buffer[i][4] for i in idxs], dtype=torch.float32, device=device)

                z = model.encode(s_b)
                with torch.no_grad():
                    nz_tgt = model.encode(ns_b)
                    na = model.policy_prior(nz_tgt)
                    nq1, nq2 = model.predict_q(nz_tgt, na)
                    td_target = r_b + (1.0 - d_b) * model.discount * torch.minimum(nq1, nq2)

                nz_pred = model.next_latent(z, a_b)
                r_pred = model.predict_reward(z, a_b)
                q1_pred, q2_pred = model.predict_q(z, a_b)

                loss_dyn = F.mse_loss(nz_pred, nz_tgt)
                loss_rew = F.mse_loss(r_pred, r_b)
                loss_q = F.mse_loss(q1_pred, td_target) + F.mse_loss(q2_pred, td_target)

                # Policy prior maximizes Q(sg(z), pi(sg(z)))
                a_pi = model.policy_prior(z.detach())
                qp1, qp2 = model.predict_q(z.detach(), a_pi)
                loss_pi = -torch.minimum(qp1, qp2).mean()

                loss = 2.0 * loss_dyn + loss_rew + 0.5 * loss_q + 0.1 * loss_pi
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()

        if (ep + 1) % max(1, args.episodes // 5) == 0 or ep == 0:
            print(f"  [TD-MPC2] ep={ep+1}/{args.episodes} | ep_ret={ep_ret:.2f} | buf={len(buffer)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "algo": "tdmpc2"}, out_path)
    print(f"[Train TD-MPC2] Saved checkpoint -> {out_path}")


def train_ppo_rl(args: argparse.Namespace) -> None:
    """Execute `train_ppo_rl`.

    中文说明：
    - 作用：实现 `train_ppo_rl` 功能逻辑。
    - 输入：`args` (argparse.Namespace)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；按配置权重加权聚合各子项损失并返回标量总损失及分项指标字典。
    """
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = OcclusionAwareRLBaseline(max_vel=2.4, dt=args.dt).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    env = _build_training_env(args, device)
    gamma, lam, clip_eps = 0.96, 0.95, 0.2

    print(f"[Train OA-VAT PPO-RL] device={device} | episodes={args.episodes} | steps={args.episode_steps}")
    for ep in range(args.episodes):
        sc_type = SCENARIO_TYPES[ep % len(SCENARIO_TYPES)]
        hist, _ = env.reset(seed=args.seed + ep, scenario_type=sc_type)

        seqs, acts, logps, vals, rews, dones, occs = [], [], [], [], [], [], []
        for _ in range(args.episode_steps):
            seq = _obs_to_seq(hist, device)
            obs_pos = hist.observer_state[:, :3].to(device)
            tgt_pos = hist.target_hist[:, -1, :3].to(device)
            with torch.no_grad():
                mean, std, val, _ = model.forward_actor_critic(seq)
                dist = Normal(mean, std)
                act = dist.sample().clamp(-1.0, 1.0)
                logp = dist.log_prob(act).sum(dim=-1)

            dec = _action_to_decision(obs_pos, tgt_pos, act, model.max_vel, args.dt)
            next_hist, info = env.step(dec)
            done = bool(getattr(info, 'done', False))
            rew = _compute_step_reward(info, next_hist.observer_state[:, :3].to(device), next_hist.target_hist[:, -1, :3].to(device))

            seqs.append(seq.squeeze(0))
            acts.append(act.squeeze(0))
            logps.append(logp.squeeze(0))
            vals.append(val.squeeze(0))
            rews.append(rew)
            dones.append(float(done))
            occs.append(0.0 if bool(getattr(info, 'is_visible', getattr(info, 'visible', True))) else 1.0)

            hist = next_hist
            if done:
                break

        # Compute GAE advantages and returns
        T = len(rews)
        adv = torch.zeros(T, device=device)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_v = vals[t + 1].item() if t + 1 < T else 0.0
            delta = rews[t] + gamma * next_v * (1.0 - dones[t]) - vals[t].item()
            last_gae = delta + gamma * lam * (1.0 - dones[t]) * last_gae
            adv[t] = last_gae
        vals_t = torch.stack(vals)
        ret_t = adv + vals_t
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        seq_b = torch.stack(seqs)  # [T, H_hist, 20]
        act_b = torch.stack(acts)
        old_logp_b = torch.stack(logps).detach()
        occ_b = torch.tensor(occs, dtype=torch.float32, device=device)

        # PPO epochs + auxiliary occlusion prediction loss (OA-VAT style)
        for _ in range(4):
            mean, std, v_pred, occ_logit = model.forward_actor_critic(seq_b)
            dist = Normal(mean, std)
            new_logp = dist.log_prob(act_b).sum(dim=-1)
            ratio = (new_logp - old_logp_b).exp()
            surr1 = ratio * adv
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
            loss_pi = -torch.minimum(surr1, surr2).mean()
            loss_v = F.mse_loss(v_pred, ret_t.detach())
            loss_ent = -0.01 * dist.entropy().sum(dim=-1).mean()
            loss_occ = F.binary_cross_entropy_with_logits(occ_logit, occ_b)
            loss = loss_pi + 0.5 * loss_v + loss_ent + 0.3 * loss_occ
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if (ep + 1) % max(1, args.episodes // 5) == 0 or ep == 0:
            print(f"  [PPO-RL] ep={ep+1}/{args.episodes} | ep_ret={sum(rews):.2f} | steps={T}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "algo": "ppo_rl"}, out_path)
    print(f"[Train OA-VAT PPO-RL] Saved checkpoint -> {out_path}")




def train_gc_vat(args: argparse.Namespace) -> None:
    """Execute `train_gc_vat`.

    中文说明：
    - 作用：实现 `train_gc_vat` 功能逻辑。
    - 输入：`args` (argparse.Namespace)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；按配置权重加权聚合各子项损失并返回标量总损失及分项指标字典。
    """
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = GCVATPolicyBaseline(max_vel=2.4, dt=args.dt).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    env = _build_training_env(args, device)
    gamma, lam, clip_eps = 0.96, 0.95, 0.2
    print(f"[Train GC-VAT] device={device} | episodes={args.episodes} | steps={args.episode_steps}")
    for ep in range(args.episodes):
        sc_type = SCENARIO_TYPES[ep % len(SCENARIO_TYPES)]
        hist, _ = env.reset(seed=args.seed + ep, scenario_type=sc_type)
        seqs, acts, logps, vals, rews, dones = [], [], [], [], [], []
        for _ in range(args.episode_steps):
            seq = _obs_to_seq(hist, device)
            obs_pos = hist.observer_state[:, :3].to(device)
            tgt_pos = hist.target_hist[:, -1, :3].to(device)
            with torch.no_grad():
                mean, std, val = model.forward_actor_critic(seq)
                dist = Normal(mean, std)
                act = dist.sample().clamp(-1.0, 1.0)
                logp = dist.log_prob(act).sum(dim=-1)
            dec = _action_to_decision(obs_pos, tgt_pos, act, model.max_vel, args.dt)
            next_hist, info = env.step(dec)
            done = bool(getattr(info, "done", False))
            rew = _compute_step_reward(info, next_hist.observer_state[:, :3].to(device), next_hist.target_hist[:, -1, :3].to(device))
            seqs.append(seq.squeeze(0))
            acts.append(act.squeeze(0))
            logps.append(logp.squeeze(0))
            vals.append(val.squeeze(0))
            rews.append(rew)
            dones.append(float(done))
            hist = next_hist
            if done:
                break
        T = len(rews)
        adv = torch.zeros(T, device=device)
        last_gae = 0.0
        for t in reversed(range(T)):
            nv = vals[t + 1].item() if t + 1 < T else 0.0
            delta = rews[t] + gamma * nv * (1.0 - dones[t]) - vals[t].item()
            last_gae = delta + gamma * lam * (1.0 - dones[t]) * last_gae
            adv[t] = last_gae
        ret_t = adv + torch.stack(vals)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        seq_b, act_b, old_lp = torch.stack(seqs), torch.stack(acts), torch.stack(logps).detach()
        for _ in range(4):
            mean, std, vp = model.forward_actor_critic(seq_b)
            dist = Normal(mean, std)
            ratio = (dist.log_prob(act_b).sum(dim=-1) - old_lp).exp()
            loss_pi = -torch.minimum(ratio * adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()
            loss = loss_pi + 0.5 * F.mse_loss(vp, ret_t.detach()) - 0.01 * dist.entropy().sum(dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "algo": "gc_vat"}, args.out)
    print(f"[Train GC-VAT] Saved checkpoint -> {args.out}")


def train_trackvla_pp(args: argparse.Namespace) -> None:
    """Execute `train_trackvla_pp`.

    中文说明：
    - 作用：实现 `train_trackvla_pp` 功能逻辑。
    - 输入：`args` (argparse.Namespace)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；序列化或安全恢复模型权重字典（state_dict）与训练元信息。
    """
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = TrackVLAPPBaseline(max_vel=2.4, dt=args.dt).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    env = _build_training_env(args, device)
    print(f"[Train TrackVLA++] device={device} | episodes={args.episodes} | steps={args.episode_steps}")
    seq_buf, tgt_buf = [], []
    for ep in range(args.episodes):
        sc_type = SCENARIO_TYPES[ep % len(SCENARIO_TYPES)]
        hist, _ = env.reset(seed=args.seed + ep, scenario_type=sc_type)
        for _ in range(args.episode_steps):
            seq = _obs_to_seq(hist, device)
            obs_pos = hist.observer_state[:, :3].to(device)
            tgt_pos = hist.target_hist[:, -1, :3].to(device)
            rel = tgt_pos - obs_pos
            dist = torch.linalg.norm(rel[:, :2], dim=-1, keepdim=True).clamp(min=1e-4)
            # Expert teacher action chunk: maintain 3.2m standoff toward target
            desired_p = tgt_pos - (rel / dist) * 3.2
            desired_p[:, 2] = (tgt_pos[:, 2] + 0.4).clamp(1.0, 3.4)
            expert_vel = ((desired_p - obs_pos) / max(args.dt * 2.0, 1e-3)).clamp(-model.max_vel, model.max_vel) / model.max_vel
            expert_chunk = expert_vel[:, None, :].expand(1, model.horizon, 3)

            seq_buf.append(seq.squeeze(0).cpu())
            tgt_buf.append(expert_chunk.squeeze(0).cpu())
            if len(seq_buf) > 6000:
                seq_buf.pop(0)
                tgt_buf.pop(0)

            with torch.no_grad():
                pred_vel = model.forward_chunk(seq)[:, 0, :]
            act = 0.5 * pred_vel + 0.5 * expert_vel
            dec = _action_to_decision(obs_pos, tgt_pos, act, model.max_vel, args.dt)
            hist, info = env.step(dec)
            if bool(getattr(info, "done", False)):
                break
        if len(seq_buf) >= args.batch_size:
            for _ in range(args.updates_per_ep):
                idxs = np.random.randint(0, len(seq_buf), size=args.batch_size)
                sb = torch.stack([seq_buf[i] for i in idxs]).to(device)
                tb = torch.stack([tgt_buf[i] for i in idxs]).to(device)
                loss = F.smooth_l1_loss(model.forward_chunk(sb), tb)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "algo": "trackvla_pp"}, args.out)
    print(f"[Train TrackVLA++] Saved checkpoint -> {args.out}")


def main() -> None:
    """Execute `main`.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
    """
    parser = argparse.ArgumentParser(description="Train SOTA baselines (TD-MPC2 / OA-VAT PPO-RL)")
    parser.add_argument("--algo", type=str, required=True, choices=["tdmpc2", "ppo_rl", "gc_vat", "trackvla_pp"])
    parser.add_argument("--out", type=str, required=True, help="Output checkpoint path")
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--episode-steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--updates-per-ep", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--env-type", type=str, default="synthetic", choices=["synthetic", "airsim", "webots_dat"])
    parser.add_argument("--airsim-host", type=str, default="127.0.0.1")
    parser.add_argument("--airsim-port", type=int, default=41451)
    parser.add_argument("--airsim-mock", action="store_true")
    parser.add_argument("--webots-host", type=str, default="127.0.0.1")
    parser.add_argument("--webots-port", type=int, default=5556)
    parser.add_argument("--webots-mode", type=str, default="tcp", choices=["tcp", "mock"])
    args = parser.parse_args()

    seed_everything(args.seed)
    if args.algo == "tdmpc2":
        train_tdmpc2(args)
    elif args.algo == "ppo_rl":
        train_ppo_rl(args)
    elif args.algo == "gc_vat":
        train_gc_vat(args)
    else:
        train_trackvla_pp(args)


if __name__ == "__main__":
    main()
