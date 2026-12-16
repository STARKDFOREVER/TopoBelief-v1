"""Stage 2 Trainer: Freeze T_eta; train Anti-Collapse Dense JEPA + STC-Flow (+ optional Action Expert).

Stage 2 训练器：冻结特权教师，训练纯 RGB Plücker JEPA、场景-轨迹耦合流（STC-Flow）与 Action Expert。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from topobelief.core.geometry import compute_curve_min_clearance
from topobelief.core.types import CoupledScenarios
from topobelief.engine.base_trainer import BaseStageTrainer
from topobelief.models.flow.base import BaseCoupledFlow, BasePrivilegedTeacher
from topobelief.models.jepa.rgbd_jepa import DenseRGBDJEPA
from topobelief.models.planner.action_expert import FlowMatchingActionExpert


class Stage2WorldFlowTrainer(BaseStageTrainer):
    """Freezes privileged teacher T_eta and jointly optimizes DenseRGBDJEPA + STC-Flow + Action Expert.

    中文说明：
    - 作用：`Stage2WorldFlowTrainer` 核心模块类（继承自 `BaseStageTrainer`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_build_oracle_los_action`、`_forward_batch`、`train_step`、`val_step`、`build_checkpoint_payload`、`fit`。
    """

    stage_name = "stage2_world_flow"

    def __init__(
        self,
        teacher: BasePrivilegedTeacher,
        jepa: DenseRGBDJEPA,
        flow: BaseCoupledFlow,
        action_expert: Optional[FlowMatchingActionExpert] = None,
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        lambda_fm: float = 1.0,
        lambda_act: float = 0.25,
        device: str = "cuda",
        log_dir: str | Path = "logs",
    ) -> None:
        super().__init__(device=device, log_dir=log_dir)
        self.teacher = teacher.to(self.device).eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        self.jepa = jepa.to(self.device)
        self.flow = flow.to(self.device)
        self.action_expert = action_expert.to(self.device) if action_expert is not None else None
        self.lambda_fm = lambda_fm
        self.lambda_act = lambda_act

        self.params = [p for p in self.jepa.parameters() if p.requires_grad] + [
            p for p in self.flow.parameters() if p.requires_grad
        ]
        if self.action_expert is not None:
            self.params += [p for p in self.action_expert.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=weight_decay)

    @staticmethod
    def _build_oracle_los_action(
        obs_state: torch.Tensor,
        gt_target_trajs: torch.Tensor,
        obstacles=None,
        desired_dist: float = 4.0,
    ) -> torch.Tensor:
        """Compute obstacle- & LOS-clearance-verified strategic endpoint [d_fwd, d_lat, d_up, v_fwd, v_lat, v_up].

        中文说明：
        - 作用：实现 `Stage2WorldFlowTrainer._build_oracle_los_action` 功能逻辑。
        - 输入：`obs_state` (torch.Tensor)、`gt_target_trajs` (torch.Tensor)、`obstacles`、`desired_dist` (float)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B = obs_state.shape[0]
        device, dtype = obs_state.device, obs_state.dtype
        p0 = obs_state[:, :3]
        p_tgt_start = gt_target_trajs[:, 0, :3]
        p_tgt_end = gt_target_trajs[:, -1, :3]
        v_tgt_end = gt_target_trajs[:, -1, 3:6]

        rel0 = p_tgt_end - p0
        fwd = rel0 / rel0.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 3).expand_as(p0)
        lat = torch.linalg.cross(up, fwd, dim=-1)
        lat = lat / lat.norm(dim=-1, keepdim=True).clamp(min=1e-4)

        tgt_disp = p_tgt_end - p_tgt_start
        lat_turn = (tgt_disp * lat).sum(dim=-1, keepdim=True)
        d_fwd = torch.zeros_like(lat_turn)
        d_lat = (0.85 * lat_turn).clamp(-3.5, 3.5)
        d_up = torch.full_like(lat_turn, 0.65)

        # When privileged obstacles are available, select the highest safe + LOS-clear vantage endpoint
        if obstacles is not None:
            lat_grid = torch.tensor([-3.0, -1.5, 0.0, 1.5, 3.0], device=device, dtype=dtype)
            up_grid = torch.tensor([0.2, 1.0], device=device, dtype=dtype)
            cand_lat, cand_up = torch.meshgrid(lat_grid, up_grid, indexing="ij")
            cand_lat = cand_lat.reshape(1, -1)  # [1, M]
            cand_up = cand_up.reshape(1, -1)    # [1, M]
            M = cand_lat.shape[1]

            # Nominal standoff point at target end + lateral/altitude offsets
            p_nom = p_tgt_end - desired_dist * fwd  # [B, 3]
            p_cand = (
                p_nom[:, None, :]
                + cand_lat[:, :, None] * lat[:, None, :]
                + cand_up[:, :, None] * up[:, None, :]
            )  # [B, M, 3]
            p_cand[..., 2] = p_cand[..., 2].clamp(min=0.8, max=6.0)

            # Evaluate BOTH travel corridor clearance (p0 -> p_cand) AND future LOS clearance (p_cand -> p_tgt_end)
            q_travel = torch.stack([p0[:, None, :].expand(B, M, 3), p_cand], dim=-2)
            q_los = torch.stack([p_cand, p_tgt_end[:, None, :].expand(B, M, 3)], dim=-2)
            m_travel, _ = compute_curve_min_clearance(q_travel, obstacles, num_samples=12)
            m_los, _ = compute_curve_min_clearance(q_los, obstacles, num_samples=12)

            # Prefer safe travel (m_travel > 0.45m) + high LOS clearance + minimal unnecessary detour
            safe_pen = torch.where(m_travel < 0.45, -5.0 * (0.45 - m_travel), torch.zeros_like(m_travel))
            score = torch.tanh(m_los) + 0.35 * torch.tanh(m_travel) + safe_pen - 0.03 * (cand_lat.abs() + cand_up.abs())
            best_m = score.argmax(dim=-1)  # [B]
            d_lat = cand_lat[0, best_m].unsqueeze(-1)
            d_up = cand_up[0, best_m].unsqueeze(-1)

        v_fwd = (0.5 * v_tgt_end * fwd).sum(dim=-1, keepdim=True).clamp(-2.5, 2.5)
        v_lat = (0.5 * v_tgt_end * lat).sum(dim=-1, keepdim=True).clamp(-2.5, 2.5)
        v_up = torch.zeros_like(v_fwd)
        return torch.cat([d_fwd, d_lat, d_up, v_fwd, v_lat, v_up], dim=-1)

    def _forward_batch(self, batch: Dict) -> tuple[torch.Tensor, Dict[str, float]]:
        """Execute `_forward_batch`.

        中文说明：
        - 作用：实现 `Stage2WorldFlowTrainer._forward_batch` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`tuple[torch.Tensor, Dict[str, float]]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        history_ctx = batch["history_ctx"].to(self.device)
        history_fut = batch["history_fut"].to(self.device)
        obstacles = batch["obstacles"].to(self.device)
        delta_pose = batch["delta_pose"].to(self.device)
        delta_t = batch["delta_t"].to(self.device)
        gt_target_trajs = batch["gt_target_trajs"].to(self.device)

        with torch.no_grad():
            gt_scene_codes = self.teacher.encode_gt(obstacles, history=history_ctx)

        loss_jepa, z_ctx, m_jepa = self.jepa.forward_loss(
            history_ctx=history_ctx,
            history_fut=history_fut,
            delta_pose=delta_pose,
            delta_t=delta_t,
        )
        loss_fm, m_fm = self.flow.compute_loss(
            gt_scene_codes=gt_scene_codes,
            gt_target_trajs=gt_target_trajs,
            z_t=z_ctx,
            target_hist=history_ctx.target_hist,
            target_valid=history_ctx.target_valid,
        )

        loss = loss_jepa + self.lambda_fm * loss_fm
        metrics = {k: float(v.item()) for k, v in {**m_jepa, **m_fm}.items()}

        if self.action_expert is not None:
            gt_scenarios = CoupledScenarios(
                scene_codes=gt_scene_codes.unsqueeze(1),
                target_trajs=gt_target_trajs.unsqueeze(1),
            )
            u_oracle = self._build_oracle_los_action(history_ctx.observer_state, gt_target_trajs, obstacles=obstacles)
            loss_act = self.action_expert.compute_ot_cfm_loss(
                observer_state=history_ctx.observer_state,
                scenarios=gt_scenarios,
                target_action_u=u_oracle,
                z_t=z_ctx,
            )
            loss = loss + self.lambda_act * loss_act
            metrics["action_expert/ot_cfm"] = float(loss_act.item())

        metrics["loss_total"] = float(loss.item())
        return loss, metrics

    def train_step(self, batch: Dict) -> Dict[str, float]:
        """Execute `train_step`.

        中文说明：
        - 作用：实现 `Stage2WorldFlowTrainer.train_step` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        self.jepa.train()
        self.flow.train()
        if self.action_expert is not None:
            self.action_expert.train()
        loss, metrics = self._forward_batch(batch)
        metrics["grad_norm"] = self._step_optimizer(loss, self.optimizer, self.params)
        self.jepa.update_ema()
        return metrics

    @torch.no_grad()
    def val_step(self, batch: Dict) -> Dict[str, float]:
        """Execute `val_step`.

        中文说明：
        - 作用：实现 `Stage2WorldFlowTrainer.val_step` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        self.jepa.eval()
        self.flow.eval()
        if self.action_expert is not None:
            self.action_expert.eval()
        _, metrics = self._forward_batch(batch)
        return metrics

    def build_checkpoint_payload(self) -> Dict:
        """Execute `build_checkpoint_payload`.

        中文说明：
        - 作用：实现 `Stage2WorldFlowTrainer.build_checkpoint_payload` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Dict` 类型结果。
        - 计算方法：序列化或安全恢复模型权重字典（state_dict）与训练元信息。
        """
        payload = {
            "jepa": self.jepa.state_dict(),
            "flow": self.flow.state_dict(),
        }
        if self.action_expert is not None:
            payload["action_expert"] = self.action_expert.state_dict()
        return payload

    def fit(
        self,
        dataloader: DataLoader,
        epochs: int,
        save_path: str | Path,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """Execute `fit`.

        中文说明：
        - 作用：实现 `Stage2WorldFlowTrainer.fit` 功能逻辑。
        - 输入：`dataloader` (DataLoader)、`epochs` (int)、`save_path` (str | Path)、`val_loader` (Optional[DataLoader])。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        return self.fit_loop(
            train_loader=dataloader,
            val_loader=val_loader,
            epochs=epochs,
            save_path=save_path,
            optimizer=self.optimizer,
            monitor_key="loss_total",
        )
