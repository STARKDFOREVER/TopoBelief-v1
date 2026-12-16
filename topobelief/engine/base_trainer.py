"""Shared BaseStageTrainer providing gradient-norm tracking, NaN guards, validation, and JSONL logging.

通用阶段训练基类，提供 JSONL 指标记录、NaN/Inf 守卫、训练/验证循环与原子化权重保存。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
from torch.utils.data import DataLoader

from topobelief.utils.checkpoint import save_checkpoint
from topobelief.utils.diagnostics import assert_finite
from topobelief.utils.logging import ExperimentLogger


class BaseStageTrainer(ABC):
    """Common engineering infrastructure shared by Stage 1, Stage 2, and Stage 3 trainers.

    中文说明：
    - 作用：`BaseStageTrainer` 核心模块类（继承自 `ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_step_optimizer`、`train_step`、`val_step`、`build_checkpoint_payload`、`_average_metrics`、`run_epoch` 等。
    """

    stage_name: str = "stage"

    def __init__(
        self,
        device: str = "cuda",
        log_dir: str | Path = "logs",
        max_grad_norm: float = 1.0,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_grad_norm = max_grad_norm
        self.logger = ExperimentLogger(log_dir=log_dir, stage_name=self.stage_name)
        self.global_step = 0

    def _step_optimizer(
        self,
        loss: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        params: Iterable[torch.nn.Parameter],
    ) -> float:
        """Execute `_step_optimizer`.

        中文说明：
        - 作用：实现 `BaseStageTrainer._step_optimizer` 功能逻辑。
        - 输入：`loss` (torch.Tensor)、`optimizer` (torch.optim.Optimizer)、`params` (Iterable[torch.nn.Parameter])。
        - 输出：`float` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        assert_finite(loss, f"{self.stage_name}/loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(list(params), max_norm=self.max_grad_norm).item()
        )
        optimizer.step()
        self.global_step += 1
        return grad_norm

    @abstractmethod
    def train_step(self, batch: Dict) -> Dict[str, float]:
        """Run one optimization step and return scalar metrics.

        中文说明：
        - 作用：实现 `BaseStageTrainer.train_step` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """

    @torch.no_grad()
    def val_step(self, batch: Dict) -> Dict[str, float]:
        """Optional validation step; subclasses override for true held-out evaluation.

        中文说明：
        - 作用：实现 `BaseStageTrainer.val_step` 功能逻辑。
        - 输入：`batch` (Dict)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        return {}

    @abstractmethod
    def build_checkpoint_payload(self) -> Dict:
        """Return state_dict bundle for saving checkpoints.

        中文说明：
        - 作用：实现 `BaseStageTrainer.build_checkpoint_payload` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Dict` 类型结果。
        - 计算方法：序列化或安全恢复模型权重字典（state_dict）与训练元信息。
        """

    @staticmethod
    def _average_metrics(records: list[Dict[str, float]]) -> Dict[str, float]:
        """Execute `_average_metrics`.

        中文说明：
        - 作用：实现 `BaseStageTrainer._average_metrics` 功能逻辑。
        - 输入：`records` (list[Dict[str, float]])。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
        """
        if not records:
            return {}
        acc: Dict[str, float] = defaultdict(float)
        counts: Dict[str, int] = defaultdict(int)
        for rec in records:
            for k, v in rec.items():
                acc[k] += float(v)
                counts[k] += 1
        return {k: acc[k] / max(counts[k], 1) for k in sorted(acc.keys())}

    def run_epoch(
        self,
        dataloader: DataLoader,
        is_train: bool = True,
    ) -> Dict[str, float]:
        """Execute `run_epoch`.

        中文说明：
        - 作用：实现 `BaseStageTrainer.run_epoch` 功能逻辑。
        - 输入：`dataloader` (DataLoader)、`is_train` (bool)。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
        """
        records = []
        for batch in dataloader:
            m = self.train_step(batch) if is_train else self.val_step(batch)
            if m:
                records.append(m)
        return self._average_metrics(records)

    def fit_loop(
        self,
        train_loader: DataLoader,
        epochs: int,
        save_path: str | Path,
        optimizer: torch.optim.Optimizer,
        val_loader: Optional[DataLoader] = None,
        monitor_key: Optional[str] = None,
        extra_checkpoint_fields: Optional[Dict] = None,
    ) -> Dict[str, float]:
        """Execute `fit_loop`.

        中文说明：
        - 作用：实现 `BaseStageTrainer.fit_loop` 功能逻辑。
        - 输入：`train_loader` (DataLoader)、`epochs` (int)、`save_path` (str | Path)、`optimizer` (torch.optim.Optimizer)、`val_loader` (Optional[DataLoader])、`monitor_key` (Optional[str]) 等共 7 个参数。
        - 输出：`Dict[str, float]` 类型结果。
        - 计算方法：序列化或安全恢复模型权重字典（state_dict）与训练元信息。
        """
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1)
        )
        best_val = float("inf")
        last_metrics: Dict[str, float] = {}

        for epoch in range(1, epochs + 1):
            train_m = self.run_epoch(train_loader, is_train=True)
            train_m["lr"] = float(optimizer.param_groups[0]["lr"])
            scheduler.step()
            self.logger.log(
                train_m,
                step=self.global_step,
                epoch=epoch,
                split="train",
                print_console=(epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0),
            )
            last_metrics = train_m

            if val_loader is not None:
                val_m = self.run_epoch(val_loader, is_train=False)
                if val_m:
                    self.logger.log(
                        val_m,
                        step=self.global_step,
                        epoch=epoch,
                        split="val",
                        print_console=(
                            epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0
                        ),
                    )
                    if monitor_key and monitor_key in val_m and val_m[monitor_key] < best_val:
                        best_val = val_m[monitor_key]
                        payload = self.build_checkpoint_payload()
                        if extra_checkpoint_fields:
                            payload.update(extra_checkpoint_fields)
                        save_checkpoint(save_path, payload, epoch=epoch, metrics=val_m)

        payload = self.build_checkpoint_payload()
        if extra_checkpoint_fields:
            payload.update(extra_checkpoint_fields)
        if best_val == float("inf"):
            save_checkpoint(save_path, payload, epoch=epochs, metrics=last_metrics)
        return last_metrics
