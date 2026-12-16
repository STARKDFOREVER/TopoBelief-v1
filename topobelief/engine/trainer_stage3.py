"""Stage 3 Trainer: Freeze JEPA & STC-Flow (remove T_eta); fine-tune probe + joint (T_temp, rho_det, alpha_cover) & conformal calibration.

Stage 3 训练器：冻结 JEPA 与 STC-Flow，微调 JEPA 原生多视角极线证据融合与 1-Lipschitz 探针，
并在验证集上执行温度、覆盖半径折扣与分裂共形（Split-Conformal）安全松弛联合标定。
"""

from __future__ import annotations

import math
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


def _compute_ece(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability predictions."""
    p = probs.detach().reshape(-1)
    y = targets.detach().reshape(-1)
    if p.numel() == 0:
        return 0.0
    ece = torch.zeros((), device=p.device, dtype=p.dtype)
    bins = torch.linspace(0.0, 1.0, n_bins + 1, device=p.device, dtype=p.dtype)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.any():
            ece = ece + (mask.float().mean()) * (p[mask].mean() - y[mask].mean()).abs()
    return float(ece.item())


class Stage3ProbeCalibrationTrainer(BaseStageTrainer):
    """Fine-tunes S_omega & F_psi on STC-Flow scenarios with full L_topo and calibrates (T_temp, rho_det, alpha_cover, conformal_q90).

    中文说明：
    - 作用：`Stage3ProbeCalibrationTrainer` 在冻结 JEPA 与 STC-Flow 的前提下微调探针，并执行温度/覆盖半径/共形安全标定。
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
        self.logit_alpha_cover = nn.Parameter(torch.tensor([0.0], device=self.device))
        self.last_calibration: Dict[str, float] = {}

        self.params = list(self.probe.parameters())
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=weight_decay)

    def _forward_batch(self, batch: Dict) -> tuple[torch.Tensor, Dict[str, float]]:
        """Execute `_forward_batch`.

        中文说明：
        - 作用：前向执行 Stage 3 探针推理并计算 LOS/走廊/几何一致性/事件似然复合损失。
        - 输入：`batch` (Dict)。
        - 输出：`tuple[torch.Tensor, Dict[str, float]]`。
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
        out_metrics["cover_radius_mean"] = float(out_los.cover_radius.mean().item())
        return loss, out_metrics

    def train_step(self, batch: Dict) -> Dict[str, float]:
        """Execute `train_step`.

        中文说明：
        - 作用：执行单步 Stage 3 探针训练并更新梯度。
        - 输入：`batch` (Dict)。
        - 输出：`Dict[str, float]`。
        """
        self.probe.train()
        loss, metrics = self._forward_batch(batch)
        metrics["grad_norm"] = self._step_optimizer(loss, self.optimizer, self.params)
        return metrics

    @torch.no_grad()
    def val_step(self, batch: Dict) -> Dict[str, float]:
        """Execute `val_step`.

        中文说明：
        - 作用：执行单步 Stage 3 验证评估。
        - 输入：`batch` (Dict)。
        - 输出：`Dict[str, float]`。
        """
        self.probe.eval()
        _, metrics = self._forward_batch(batch)
        return metrics

    def build_checkpoint_payload(self) -> Dict:
        """Execute `build_checkpoint_payload`.

        中文说明：
        - 作用：构建 Stage 3 checkpoint 载荷（含探针权重与标定参数）。
        - 输出：`Dict`。
        """
        payload: Dict = {"probe": self.probe.state_dict()}
        if self.last_calibration:
            payload["calibration"] = dict(self.last_calibration)
        return payload

    def calibrate_on_validation(self, val_loader: DataLoader, steps: int = 50) -> Dict[str, float]:
        """Jointly calibrate (T_temp, rho_det, alpha_cover) and compute split-conformal safety slack.

        中文说明：
        - 作用：在验证集上联合标定温度 `T_temp`、检测可靠率 `rho_det` 与覆盖半径折扣系数 `alpha_cover`，
          同时计算分裂共形 90% 安全松弛分位数 `conformal_q90`、ECE 与 Brier 指标。
        - 输入：`val_loader` (DataLoader)、`steps` (int)。
        - 输出：`Dict[str, float]` 标定结果字典。
        """
        self.probe.eval()
        cal_opt = torch.optim.Adam([self.log_temp, self.logit_rho, self.logit_alpha_cover], lr=5e-2)

        all_pred_m = []
        all_cover_r = []
        all_gt_m = []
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
                all_cover_r.append(out.cover_radius.mean(dim=1))
                all_gt_m.append(los_q["gt_min_clearance"])
                all_gt_vis.append((los_q["gt_min_clearance"] > 0.0).float())

        if not all_pred_m:
            return {"T_temp": 1.0, "rho_det": 0.9, "alpha_cover": 0.5, "conformal_q90": 0.0}

        pred_m = torch.cat(all_pred_m, dim=0)
        cover_r = torch.cat(all_cover_r, dim=0)
        gt_m = torch.cat(all_gt_m, dim=0)
        gt_vis = torch.cat(all_gt_vis, dim=0)

        for _ in range(steps):
            temp = torch.exp(self.log_temp).clamp(0.1, 20.0)
            rho = torch.sigmoid(self.logit_rho).clamp(0.5, 0.999)
            alpha_cov = torch.sigmoid(self.logit_alpha_cover)
            m_eff = pred_m - alpha_cov * cover_r
            prob = (torch.sigmoid(m_eff / temp) * rho).clamp(1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(prob, gt_vis)
            cal_opt.zero_grad()
            loss.backward()
            cal_opt.step()

        with torch.no_grad():
            temp = torch.exp(self.log_temp).clamp(0.1, 20.0)
            rho = torch.sigmoid(self.logit_rho).clamp(0.5, 0.999)
            alpha_cov = torch.sigmoid(self.logit_alpha_cover)
            m_eff = pred_m - alpha_cov * cover_r
            prob = (torch.sigmoid(m_eff / temp) * rho).clamp(1e-6, 1.0 - 1e-6)
            ece = _compute_ece(prob, gt_vis)
            brier = float(((prob - gt_vis) ** 2).mean().item())
            # One-sided split-conformal safety slack: 90th percentile of (m_eff - gt_m)
            # Subtracting conformal_q90 guarantees P(m_cert <= gt_m) >= 0.90 on exchangeable queries
            over_err = (m_eff - gt_m).reshape(-1)
            n = over_err.numel()
            q_level = min(math.ceil(0.90 * (n + 1)) / max(n, 1), 1.0)
            conformal_q90 = float(torch.quantile(over_err, q_level).clamp(min=0.0).item())
            mean_cover = float(cover_r.mean().item())

        result = {
            "T_temp": float(temp.item()),
            "rho_det": float(rho.item()),
            "alpha_cover": float(alpha_cov.item()),
            "conformal_q90": conformal_q90,
            "cover_radius_mean": mean_cover,
            "ece": ece,
            "brier": brier,
        }
        self.last_calibration = result
        return result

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
        - 作用：执行 Stage 3 完整训练循环，随后在验证集上完成温度/覆盖半径/共形标定并写回 checkpoint。
        - 输入：`train_loader`、`val_loader`、`epochs`、`save_path`、`calibration_steps`。
        - 输出：`Dict[str, float]`。
        """
        self.fit_loop(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            save_path=save_path,
            optimizer=self.optimizer,
            monitor_key="loss_total",
        )
        cal: Dict[str, float] = {"T_temp": 1.0, "rho_det": 0.9}
        if val_loader is not None:
            cal = self.calibrate_on_validation(val_loader, steps=calibration_steps)
            self.logger.log(
                stage=self.stage_name,
                split="calibration",
                step=self.global_step,
                metrics=cal,
            )
            save_checkpoint(
                save_path,
                self.build_checkpoint_payload(),
                metadata={"stage": self.stage_name, "calibration": cal},
            )
        return cal
