"""Stage 1 Trainer: Privileged Scene Teacher T_eta + Base Topological Probe F_psi (Eq. 10).

Stage 1 训练器：联合训练特权场景教师（PrivilegedSceneTeacher）与 1-Lipschitz 拓扑曲线探针。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from topobelief.core.types import CurveQuery
from topobelief.data.query_sampler import TopoQuerySampler
from topobelief.engine.base_trainer import BaseStageTrainer
from topobelief.models.flow.base import BasePrivilegedTeacher
from topobelief.models.probe.base import BaseClearanceProbe
from topobelief.models.probe.topo_losses import TopoLoss


class Stage1TeacherTrainer(BaseStageTrainer):
    """Optimizes privileged teacher T_eta and base probe F_psi with L_teacher + L_geo.

    中文说明：
    - 作用：`Stage1TeacherTrainer` 核心模块类（继承自 `BaseStageTrainer`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_forward_batch`、`train_step`、`val_step`、`build_checkpoint_payload`、`fit`。
    """

    stage_name = "stage1_teacher"

    def __init__(
        self,
        teacher: BasePrivilegedTeacher,
        probe: BaseClearanceProbe,
        loss_fn: TopoLoss,
        query_sampler: TopoQuerySampler,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        device: str = "cuda",
        log_dir: str | Path = "logs",
    ) -> None:
        super().__init__(device=device, log_dir=log_dir)
        self.teacher = teacher.to(self.device)
        self.probe = probe.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        self.query_sampler = query_sampler
        self.params = list(self.teacher.parameters()) + list(self.probe.parameters())
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=weight_decay)

    def _forward_batch(self, batch: Dict) -> tuple[torch.Tensor, Dict[str, float]]:
        """Execute `_forward_batch`.

        中文说明：
        - 作用：实现 `Stage1TeacherTrainer._forward_batch` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`tuple[torch.Tensor, Dict[str, float]]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        history_ctx = batch["history_ctx"].to(self.device)
        obstacles = batch["obstacles"].to(self.device)

        obs_pos = history_ctx.observer_state[:, :3]
        tgt_pos = history_ctx.target_hist[:, -1, :3]

        scene_codes = self.teacher.encode_gt(obstacles, history=history_ctx).unsqueeze(1)  # [B, 1, N_g, d_g]

        los_q = self.query_sampler.sample_los_and_tangency(obs_pos, tgt_pos, obstacles)
        cor_q = self.query_sampler.sample_homotopy_corridors(obs_pos, tgt_pos, obstacles)

        out_los = self.probe(scene_codes, CurveQuery(los_q["ctrl_points"], "los"), history=history_ctx)
        out_cor = self.probe(scene_codes, CurveQuery(cor_q["ctrl_points"], "corridor"), history=history_ctx)

        pairs = self.query_sampler.sample_consistency_pairs(los_q["ctrl_points"])
        m_rev = self.probe(scene_codes, CurveQuery(pairs["ctrl_rev"], "los"), history=history_ctx).min_clearance
        m_p1 = self.probe(scene_codes, CurveQuery(pairs["ctrl_part1"], "los"), history=history_ctx).min_clearance
        m_p2 = self.probe(scene_codes, CurveQuery(pairs["ctrl_part2"], "los"), history=history_ctx).min_clearance
        m_cat = self.probe(scene_codes, CurveQuery(pairs["ctrl_concat"], "corridor"), history=history_ctx).min_clearance
        m_sh_b = self.probe(scene_codes, CurveQuery(pairs["ctrl_shared_b"], "corridor"), history=history_ctx).min_clearance

        geo_kwargs = {
            "m_concat": m_cat,
            "m_part1": m_p1,
            "m_part2": m_p2,
            "m_fwd": out_los.min_clearance,
            "m_rev": m_rev,
        }
        if hasattr(self.probe, "query_single_point"):
            f_sh_pt = self.probe.query_single_point(pairs["shared_pt"], scene_codes, history=history_ctx)
            geo_kwargs["m_shared_a"] = m_cat
            geo_kwargs["m_shared_b"] = m_sh_b
            geo_kwargs["f_shared_pt"] = f_sh_pt

        loss_los, metrics_los = self.loss_fn(
            out_los,
            los_q["gt_min_clearance"],
            los_q["gt_crit_s"],
            geo_kwargs=geo_kwargs,
        )
        loss_cor, _ = self.loss_fn(out_cor, cor_q["gt_min_clearance"], cor_q["gt_crit_s"])
        loss = loss_los + loss_cor

        out_metrics = {k: float(v.item()) for k, v in metrics_los.items()}
        out_metrics["loss_total"] = float(loss.item())
        out_metrics["loss_corridor"] = float(loss_cor.item())
        out_metrics["los_mae"] = float(
            (out_los.min_clearance[:, 0] - los_q["gt_min_clearance"]).abs().mean().item()
        )
        return loss, out_metrics

    def train_step(self, batch: Dict) -> Dict[str, float]:
        """Execute `train_step`.

        中文说明：
        - 作用：实现 `Stage1TeacherTrainer.train_step` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        self.teacher.train()
        self.probe.train()
        loss, metrics = self._forward_batch(batch)
        metrics["grad_norm"] = self._step_optimizer(loss, self.optimizer, self.params)
        return metrics

    @torch.no_grad()
    def val_step(self, batch: Dict) -> Dict[str, float]:
        """Execute `val_step`.

        中文说明：
        - 作用：实现 `Stage1TeacherTrainer.val_step` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        self.teacher.eval()
        self.probe.eval()
        _, metrics = self._forward_batch(batch)
        return metrics

    def build_checkpoint_payload(self) -> Dict:
        """Execute `build_checkpoint_payload`.

        中文说明：
        - 作用：实现 `Stage1TeacherTrainer.build_checkpoint_payload` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Dict` 类型结果。
        - 计算方法：序列化或安全恢复模型权重字典（state_dict）与训练元信息。
        """
        return {
            "teacher": self.teacher.state_dict(),
            "probe": self.probe.state_dict(),
        }

    def fit(
        self,
        dataloader: DataLoader,
        epochs: int,
        save_path: str | Path,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """Execute `fit`.

        中文说明：
        - 作用：实现 `Stage1TeacherTrainer.fit` 功能逻辑。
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
