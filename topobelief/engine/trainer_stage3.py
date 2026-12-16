"""Stage 3 Trainer: Freeze JEPA & STC-Flow (remove T_eta); fine-tune probe + calibrate T_temp/rho_det.

Stage 3 训练器：冻结 JEPA 与 STC-Flow，对齐微调三态视觉证据聚合器、拓扑探针与置信度校准。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from topobelief.core.geometry import compute_curve_min_clearance
from topobelief.core.types import CurveQuery
from topobelief.data.query_sampler import TopoQuerySampler
from topobelief.engine.base_trainer import BaseStageTrainer
from topobelief.models.flow.base import BaseCoupledFlow
from topobelief.models.jepa.rgbd_jepa import DenseRGBDJEPA
from topobelief.models.probe.base import BaseClearanceProbe
from topobelief.models.probe.topo_losses import TopoLoss
from topobelief.utils.checkpoint import save_checkpoint


class Stage3ProbeCalibrationTrainer(BaseStageTrainer):
    """Fine-tunes S_omega & F_psi on STC-Flow scenarios with full L_topo and calibrates (T_temp, rho_det).

    中文说明：
    - 作用：`Stage3ProbeCalibrationTrainer` 核心模块类（继承自 `BaseStageTrainer`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_forward_batch`、`train_step`、`val_step`、`build_checkpoint_payload`、`calibrate_on_validation`、`fit`。
    """

    stage_name = "stage3_probe"

    def __init__(
        self,
        jepa: DenseRGBDJEPA,
        flow: BaseCoupledFlow,
        probe: BaseClearanceProbe,
        loss_fn: TopoLoss,
        query_sampler: TopoQuerySampler,
        num_scenarios: int = 8,
        ode_steps: int = 4,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        device: str = "cuda",
        log_dir: str | Path = "logs",
    ) -> None:
        super().__init__(device=device, log_dir=log_dir)
        self.jepa = jepa.to(self.device).eval()
        self.flow = flow.to(self.device).eval()
        for p in list(self.jepa.parameters()) + list(self.flow.parameters()):
            p.requires_grad = False

        self.probe = probe.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        self.query_sampler = query_sampler
        self.num_scenarios = num_scenarios
        self.ode_steps = ode_steps

        self.log_temp = nn.Parameter(torch.zeros(1, device=self.device))
        self.logit_rho = nn.Parameter(torch.tensor([2.0], device=self.device))

        self.params = list(self.probe.parameters())
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=weight_decay)

    def _forward_batch(self, batch: Dict) -> tuple[torch.Tensor, Dict[str, float]]:
        """Execute `_forward_batch`.

        中文说明：
        - 作用：实现 `Stage3ProbeCalibrationTrainer._forward_batch` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`tuple[torch.Tensor, Dict[str, float]]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        history_ctx = batch["history_ctx"].to(self.device)
        obstacles = batch["obstacles"].to(self.device)
        gt_target_trajs = batch["gt_target_trajs"].to(self.device)

        obs_pos = history_ctx.observer_state[:, :3]
        tgt_pos = history_ctx.target_hist[:, -1, :3]

        with torch.no_grad():
            z_ctx = self.jepa.encode_context(history_ctx)
            scenarios = self.flow.sample(
                z_ctx,
                num_scenarios=self.num_scenarios,
                ode_steps=self.ode_steps,
                target_hist=history_ctx.target_hist,
                target_valid=history_ctx.target_valid,
            )

        los_q = self.query_sampler.sample_los_and_tangency(obs_pos, tgt_pos, obstacles)
        out_los = self.probe(
            scenarios.scene_codes,
            CurveQuery(los_q["ctrl_points"], "los"),
            z_t=z_ctx,
            history=history_ctx,
        )

        B, H, _ = gt_target_trajs.shape
        obs_exp = obs_pos[:, None, :].expand(B, H, 3)
        seq_ctrl = torch.stack([obs_exp, gt_target_trajs[..., :3]], dim=-2)
        out_seq = self.probe(
            scenarios.scene_codes[:, :1],
            CurveQuery(seq_ctrl, "los"),
            z_t=z_ctx,
            history=history_ctx,
        )
        gt_seq_m, _ = compute_curve_min_clearance(seq_ctrl, obstacles, num_samples=32)

        occluded = gt_seq_m < 0.0
        occ_censored = ~occluded.any(dim=-1)
        occ_first = occluded.float().argmax(dim=-1)
        occ_step = torch.where(occ_censored, torch.full_like(occ_first, H - 1), occ_first)

        visible = ~occluded
        reapp_censored = ~visible.any(dim=-1)
        reapp_first = visible.float().argmax(dim=-1)
        reapp_step = torch.where(reapp_censored, torch.full_like(reapp_first, H - 1), reapp_first)

        pairs = self.query_sampler.sample_consistency_pairs(los_q["ctrl_points"])
        m_rev = self.probe(
            scenarios.scene_codes, CurveQuery(pairs["ctrl_rev"], "los"), z_ctx, history_ctx
        ).min_clearance
        m_p1 = self.probe(
            scenarios.scene_codes, CurveQuery(pairs["ctrl_part1"], "los"), z_ctx, history_ctx
        ).min_clearance
        m_p2 = self.probe(
            scenarios.scene_codes, CurveQuery(pairs["ctrl_part2"], "los"), z_ctx, history_ctx
        ).min_clearance
        m_cat = self.probe(
            scenarios.scene_codes, CurveQuery(pairs["ctrl_concat"], "corridor"), z_ctx, history_ctx
        ).min_clearance
        m_sh_b = self.probe(
            scenarios.scene_codes, CurveQuery(pairs["ctrl_shared_b"], "corridor"), z_ctx, history_ctx
        ).min_clearance

        geo_kwargs = {
            "m_concat": m_cat,
            "m_part1": m_p1,
            "m_part2": m_p2,
            "m_fwd": out_los.min_clearance,
            "m_rev": m_rev,
        }
        if hasattr(self.probe, "query_single_point"):
            f_sh_pt = self.probe.query_single_point(
                pairs["shared_pt"], scenarios.scene_codes, z_ctx, history_ctx
            )
            geo_kwargs["m_shared_a"] = m_cat
            geo_kwargs["m_shared_b"] = m_sh_b
            geo_kwargs["f_shared_pt"] = f_sh_pt

        pred_seq = out_seq.min_clearance[:, 0, :]
        loss, metrics = self.loss_fn(
            pred=out_los,
            gt_min_clearance=los_q["gt_min_clearance"],
            gt_crit_s=los_q["gt_crit_s"],
            geo_kwargs=geo_kwargs,
            event_kwargs={
                "los_clearance_seq": pred_seq,
                "event_step": occ_step,
                "censored": occ_censored,
                "event_type": "occlusion",
            },
        )
        if self.loss_fn.alpha_event > 0.0:
            l_reapp, m_reapp = self.loss_fn.event_loss(
                pred_seq, reapp_step, reapp_censored, event_type="reappearance"
            )
            loss = loss + 0.5 * self.loss_fn.alpha_event * l_reapp
            metrics.update(m_reapp)

        out_metrics = {k: float(v.item()) for k, v in metrics.items()}
        out_metrics["loss_total"] = float(loss.item())
        out_metrics["los_mae"] = float(
            (out_los.min_clearance.mean(dim=1) - los_q["gt_min_clearance"]).abs().mean().item()
        )
        return loss, out_metrics

    def train_step(self, batch: Dict) -> Dict[str, float]:
        """Execute `train_step`.

        中文说明：
        - 作用：实现 `Stage3ProbeCalibrationTrainer.train_step` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        self.probe.train()
        loss, metrics = self._forward_batch(batch)
        metrics["grad_norm"] = self._step_optimizer(loss, self.optimizer, self.params)
        return metrics

    @torch.no_grad()
    def val_step(self, batch: Dict) -> Dict[str, float]:
        """Execute `val_step`.

        中文说明：
        - 作用：实现 `Stage3ProbeCalibrationTrainer.val_step` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        self.probe.eval()
        _, metrics = self._forward_batch(batch)
        return metrics

    def build_checkpoint_payload(self) -> Dict:
        """Execute `build_checkpoint_payload`.

        中文说明：
        - 作用：实现 `Stage3ProbeCalibrationTrainer.build_checkpoint_payload` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Dict` 类型结果。
        - 计算方法：序列化或安全恢复模型权重字典（state_dict）与训练元信息。
        """
        return {"probe": self.probe.state_dict()}

    def calibrate_on_validation(self, val_loader: DataLoader, steps: int = 50) -> Dict[str, float]:
        """Execute `calibrate_on_validation`.

        中文说明：
        - 作用：实现 `Stage3ProbeCalibrationTrainer.calibrate_on_validation` 功能逻辑。
        - 输入：`val_loader` (DataLoader)、`steps` (int)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        self.probe.eval()
        cal_opt = torch.optim.Adam([self.log_temp, self.logit_rho], lr=5e-2)

        all_pred_m = []
        all_gt_vis = []
        with torch.no_grad():
            for batch in val_loader:
                history_ctx = batch["history_ctx"].to(self.device)
                obstacles = batch["obstacles"].to(self.device)
                obs_pos = history_ctx.observer_state[:, :3]
                tgt_pos = history_ctx.target_hist[:, -1, :3]
                z_ctx = self.jepa.encode_context(history_ctx)
                scenarios = self.flow.sample(
                    z_ctx,
                    num_scenarios=4,
                    ode_steps=self.ode_steps,
                    target_hist=history_ctx.target_hist,
                    target_valid=history_ctx.target_valid,
                )
                los_q = self.query_sampler.sample_los_and_tangency(obs_pos, tgt_pos, obstacles)
                out = self.probe(
                    scenarios.scene_codes, CurveQuery(los_q["ctrl_points"], "los"), z_ctx, history_ctx
                )
                all_pred_m.append(out.min_clearance.mean(dim=1))
                all_gt_vis.append((los_q["gt_min_clearance"] > 0.0).float())

        if not all_pred_m:
            return {"T_temp": 1.0, "rho_det": 0.9}

        pred_m = torch.cat(all_pred_m, dim=0)
        gt_vis = torch.cat(all_gt_vis, dim=0)

        for _ in range(steps):
            temp = torch.exp(self.log_temp).clamp(0.1, 20.0)
            rho = torch.sigmoid(self.logit_rho).clamp(0.5, 0.999)
            prob = (torch.sigmoid(pred_m / temp) * rho).clamp(1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(prob, gt_vis)
            cal_opt.zero_grad()
            loss.backward()
            cal_opt.step()

        return {
            "T_temp": float(torch.exp(self.log_temp).item()),
            "rho_det": float(torch.sigmoid(self.logit_rho).item()),
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        epochs: int,
        save_path: str | Path,
        calibration_steps: int = 50,
    ) -> Dict[str, float]:
        """Execute `fit`.

        中文说明：
        - 作用：实现 `Stage3ProbeCalibrationTrainer.fit` 功能逻辑。
        - 输入：`train_loader` (DataLoader)、`val_loader` (Optional[DataLoader])、`epochs` (int)、`save_path` (str | Path)、`calibration_steps` (int)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：序列化或安全恢复模型权重字典（state_dict）与训练元信息。
        """
        self.fit_loop(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            save_path=save_path,
            optimizer=self.optimizer,
            monitor_key="loss_total",
        )
        calib = (
            self.calibrate_on_validation(val_loader, steps=calibration_steps)
            if val_loader is not None
            else {"T_temp": 1.0, "rho_det": 0.9}
        )
        self.logger.log(calib, step=self.global_step, split="calibration", print_console=True)
        save_checkpoint(
            save_path,
            {"probe": self.probe.state_dict(), "calibration": calib},
            epoch=epochs,
            metrics=calib,
        )
        return calib
