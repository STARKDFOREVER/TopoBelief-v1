"""Algorithm 1: Stateful 20-30 Hz receding-horizon online inference pipeline powered by TopoBeliefWorldModel.

Reinforced online temporal logic:
  1. Persistent JEPA Latent Memory (EMA over Z_t.tokens) to resist transient occlusion/depth spikes.
  2. Receding-Horizon Trajectory Continuity & Branch Hysteresis (shifts previous optimal trajectory
     forward by 1 step to penalize inter-frame branch chattering).
  3. Receding-Horizon Warm-Start passed directly into `TemporalCascadedMPCExecutor.refine(...)`.
  4. Consecutive Occlusion Duration Tracking for closed-loop diagnostics & adaptive robustness.

Algorithm 1 有状态滚动时域在线规划流水线（20–30 Hz），串联 JEPA、STC-Flow、拓扑探针与级联 MPC。
"""

from __future__ import annotations

from dataclasses import replace
import math
import time
from typing import Dict, Optional, Tuple

import torch

from topobelief.core.types import LatentContext, ObservationHistory, StrategicDecision
from topobelief.models.world_model import TopoBeliefWorldModel


class TopoBeliefOnlinePipeline:
    """Stateful Algorithm 1 receding-horizon inference loop (privileged teacher removed).

    中文说明：
    - 作用：`TopoBeliefOnlinePipeline` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`reset`、`_shift_trajectory`、`_fuse_temporal_latent`、`step`。
    """

    def __init__(
        self,
        world_model: TopoBeliefWorldModel,
        num_scenarios: int = 16,
        ode_steps: int = 4,
        device: str = "cuda",
        latent_ema_alpha: float = 0.75,
        temporal_hysteresis_weight: float = 0.08,
        hysteresis_decay_rate: float = 1.2,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.world_model = world_model.to(self.device)
        self.world_model.configure_stage("online")
        self.num_scenarios = num_scenarios
        self.ode_steps = ode_steps
        self.latent_ema_alpha = float(latent_ema_alpha)
        self.temporal_hysteresis_weight = float(temporal_hysteresis_weight)
        self.hysteresis_decay_rate = float(hysteresis_decay_rate)

        # Online temporal states (cleared via reset() at episode boundaries)
        self._prev_z_tokens: Optional[torch.Tensor] = None
        self._prev_z_fmap: Optional[torch.Tensor] = None
        self._prev_best_traj: Optional[torch.Tensor] = None
        self._occluded_steps: int = 0

    def reset(self) -> None:
        """Reset all online temporal memory buffers at episode boundaries.

        中文说明：
        - 作用：重置 `TopoBeliefOnlinePipeline.` 环境/规划器状态并初始化首帧观测。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        self._prev_z_tokens = None
        self._prev_z_fmap = None
        self._prev_best_traj = None
        self._occluded_steps = 0

    @staticmethod
    def _shift_trajectory(prev_traj: torch.Tensor) -> torch.Tensor:
        """Shift previous [B, H, 3] trajectory forward by 1 step with linear terminal extrapolation.

        中文说明：
        - 作用：实现 `TopoBeliefOnlinePipeline._shift_trajectory` 功能逻辑。
        - 输入：`prev_traj` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        if prev_traj.shape[1] <= 1:
            return prev_traj
        tail_delta = prev_traj[:, -1:, :] - prev_traj[:, -2:-1, :]
        last_extrap = prev_traj[:, -1:, :] + tail_delta
        return torch.cat([prev_traj[:, 1:, :], last_extrap], dim=1)

    def _fuse_temporal_latent(self, z_t: LatentContext) -> LatentContext:
        """Apply synchronized EMA memory over BOTH JEPA tokens AND feature_map.

        中文说明：
        - 作用：实现 `TopoBeliefOnlinePipeline._fuse_temporal_latent` 功能逻辑。
        - 输入：`z_t` (LatentContext)。
        - 输出：`LatentContext` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        tokens = z_t.tokens
        a = self.latent_ema_alpha
        if (
            self._prev_z_tokens is not None
            and self._prev_z_tokens.shape == tokens.shape
            and self._prev_z_tokens.device == tokens.device
        ):
            fused_tokens = a * tokens + (1.0 - a) * self._prev_z_tokens
        else:
            fused_tokens = tokens
        self._prev_z_tokens = fused_tokens.detach()

        fused_fmap = z_t.feature_map
        if fused_fmap is not None:
            if (
                self._prev_z_fmap is not None
                and self._prev_z_fmap.shape == fused_fmap.shape
                and self._prev_z_fmap.device == fused_fmap.device
            ):
                fused_fmap = a * fused_fmap + (1.0 - a) * self._prev_z_fmap
            self._prev_z_fmap = fused_fmap.detach()
        return replace(z_t, tokens=fused_tokens, feature_map=fused_fmap)

    @torch.no_grad()
    def step(self, history: ObservationHistory) -> Tuple[StrategicDecision, Dict[str, float]]:
        """Run one stateful receding-horizon strategic decision + execution cycle.

        中文说明：
        - 作用：推进 `TopoBeliefOnlinePipeline.` 单步闭环交互/规划计算并返回新状态。
        - 输入：`history` (ObservationHistory)。
        - 输出：`Tuple[StrategicDecision, Dict[str, float]]` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        t0 = time.perf_counter()
        hist = history.to(self.device)

        # Track consecutive target occlusion steps
        if hist.target_valid is not None and hist.target_valid.numel() > 0:
            is_vis = bool(hist.target_valid[0, -1].item() > 0.5)
            self._occluded_steps = 0 if is_vis else (self._occluded_steps + 1)

        # 1. Encode live RGB-D context + Temporal Latent EMA Memory
        z_t_raw = self.world_model.encode_scene(hist)
        z_t = self._fuse_temporal_latent(z_t_raw)
        t1 = time.perf_counter()

        # 2. Coupled STC-Flow future scenario imagination
        scenarios = self.world_model.imagine_coupled_scenarios(
            z_t, hist, num_scenarios=self.num_scenarios, ode_steps=self.ode_steps
        )
        t2 = time.perf_counter()

        # 3. Hybrid continuous (Action Expert) + conservative anchor candidate generation
        candidates = self.world_model.generate_candidates(hist.observer_state, scenarios, z_t=z_t)
        t3 = time.perf_counter()

        # 4. Strategic branch evaluation (now with JEPA-coupled 1-Lipschitz probe)
        eval_kwargs = dict(
            candidates=candidates,
            scenarios=scenarios,
            probe_fn=self.world_model.probe,
            z_t=z_t,
            history=hist,
        )
        if getattr(self.world_model.planner, "supports_jepa_predictor", False):
            eval_kwargs["jepa_predictor"] = self.world_model.jepa.predictor
        decision = self.world_model.planner.evaluate(**eval_kwargs)

        # 4b. Occlusion-Adaptive Temporal Hysteresis: stabilize steady tracking, unlock agile switching under occlusion
        eff_hysteresis = (
            self.temporal_hysteresis_weight * math.exp(-self.hysteresis_decay_rate * float(self._occluded_steps))
            if self.temporal_hysteresis_weight > 0.0
            else 0.0
        )
        prev_shifted: Optional[torch.Tensor] = None
        if (
            self._prev_best_traj is not None
            and self._prev_best_traj.shape == decision.best_trajectory.shape
        ):
            prev_shifted = self._shift_trajectory(self._prev_best_traj)
            if (
                eff_hysteresis > 0.0
                and decision.scores.ndim == 2
                and decision.scores.shape[1] == candidates.trajectories.shape[1]
                and decision.scores.abs().sum().item() > 0.0
            ):
                # Reward candidates whose near-horizon path stays smooth relative to prev_shifted
                near_h = min(4, candidates.trajectories.shape[2])
                diff = torch.linalg.norm(
                    candidates.trajectories[:, :, :near_h, :] - prev_shifted[:, None, :near_h, :],
                    dim=-1,
                ).mean(dim=-1)  # [B, K]
                adj_scores = decision.scores - eff_hysteresis * diff
                best_idx = adj_scores.argmax(dim=-1)
                B, _, H, _ = candidates.trajectories.shape
                idx_t = best_idx[:, None, None, None].expand(B, 1, H, 3)
                idx_y = best_idx[:, None, None].expand(B, 1, H)
                decision = replace(
                    decision,
                    best_idx=best_idx,
                    scores=adj_scores,
                    best_trajectory=torch.gather(candidates.trajectories, dim=1, index=idx_t).squeeze(1),
                    best_yaw=torch.gather(candidates.yaws, dim=1, index=idx_y).squeeze(1),
                )
        t4 = time.perf_counter()

        # 5. UNIQUE Temporal-Cascaded MPC Refinement with receding-horizon warm-start
        decision, exec_diag = self.world_model.executor.refine(
            decision=decision,
            history=hist,
            scenarios=scenarios,
            probe_fn=self.world_model.probe,
            z_t=z_t,
            prev_trajectory=prev_shifted,
        )
        t5 = time.perf_counter()

        # Persist optimal trajectory for next receding-horizon tick
        self._prev_best_traj = decision.best_trajectory.detach()

        timings_ms = {
            "jepa_ms": (t1 - t0) * 1000.0,
            "flow_ms": (t2 - t1) * 1000.0,
            "cand_ms": (t3 - t2) * 1000.0,
            "plan_ms": (t4 - t3) * 1000.0,
            "exec_ms": (t5 - t4) * 1000.0,
            "total_ms": (t5 - t0) * 1000.0,
            "occluded_steps": float(self._occluded_steps),
            "effective_hysteresis_weight": float(eff_hysteresis),
        }
        timings_ms.update({k: float(v) for k, v in exec_diag.items() if k != "executor_ms"})
        return decision, timings_ms
