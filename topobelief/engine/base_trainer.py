"""Shared BaseStageTrainer providing gradient-norm tracking, NaN guards, validation, and JSONL logging."""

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
    """Common engineering infrastructure shared by Stage 1, Stage 2, and Stage 3 trainers."""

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
        """Run one optimization step and return scalar metrics."""

    @torch.no_grad()
    def val_step(self, batch: Dict) -> Dict[str, float]:
        """Optional validation step; subclasses override for true held-out evaluation."""
        return {}

    @abstractmethod
    def build_checkpoint_payload(self) -> Dict:
        """Return state_dict bundle for saving checkpoints."""

    @staticmethod
    def _average_metrics(records: list[Dict[str, float]]) -> Dict[str, float]:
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
