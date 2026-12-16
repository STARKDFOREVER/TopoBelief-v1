"""Structured JSONL + console experiment logger for training and debugging.

零外部依赖的结构化 JSONL 训练/评测日志记录器。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional


class ExperimentLogger:
    """Writes per-epoch and per-step scalar metrics to both console and a JSONL file.

            Keeps zero external dependencies (no wandb/tensorboard required) while making
            loss curves, gradient norms, and calibration metrics trivial to inspect or plot.

    中文说明：
    - 作用：`ExperimentLogger` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`log`。
    """

    def __init__(self, log_dir: str | Path, stage_name: str) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.stage_name = stage_name
        self.jsonl_path = self.log_dir / f"{stage_name}_metrics.jsonl"
        self._start_time = time.perf_counter()

    def log(
        self,
        metrics: Dict[str, float],
        step: int,
        epoch: Optional[int] = None,
        split: str = "train",
        print_console: bool = True,
    ) -> None:
        """Execute `log`.

        中文说明：
        - 作用：实现 `ExperimentLogger.log` 功能逻辑。
        - 输入：`metrics` (Dict[str, float])、`step` (int)、`epoch` (Optional[int])、`split` (str)、`print_console` (bool)。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：将内存中的数组/指标结构化序列化并写入磁盘文件（.npz/.mat/.json/.csv）。
        """
        record: Dict[str, object] = {
            "stage": self.stage_name,
            "split": split,
            "step": int(step),
            "elapsed_s": round(time.perf_counter() - self._start_time, 3),
        }
        if epoch is not None:
            record["epoch"] = int(epoch)
        for k, v in metrics.items():
            record[k] = round(float(v), 6)

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if print_console:
            ep_str = f"Epoch {epoch:03d}" if epoch is not None else f"Step {step:05d}"
            summary = " | ".join(f"{k}={float(v):.4f}" for k, v in metrics.items())
            print(f"[{self.stage_name} | {split}] {ep_str} | {summary}", flush=True)
