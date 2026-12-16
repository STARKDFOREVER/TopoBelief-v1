"""Stage 2 training entry point: Freeze T_eta; train Dense RGB-D JEPA + STC-Flow.

Stage 2（纯 RGB JEPA + STC-Flow + Action Expert）Hydra 训练 CLI 入口。
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pathlib import Path

import hydra
from omegaconf import DictConfig
from torch.utils.data import DataLoader

import topobelief.models  # noqa: F401 - populate registries
from topobelief.data.dataset import TopoBeliefDataset, collate_topobelief_batch, split_dataset_by_episode
from topobelief.engine.trainer_stage2 import Stage2WorldFlowTrainer
from topobelief.models.world_model import TopoBeliefWorldModel
from topobelief.utils.checkpoint import load_checkpoint
from topobelief.utils.seed import seed_everything


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Execute `main`.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：`cfg` (DictConfig)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    seed_everything(int(cfg.seed))

    full_ds = TopoBeliefDataset(
        data_dir=cfg.data.dir,
        history_len=int(cfg.data.history_len),
        future_horizon=int(cfg.data.future_horizon),
        max_boxes=int(cfg.data.max_boxes),
        max_cylinders=int(cfg.data.max_cylinders),
    )
    train_ds, val_ds = split_dataset_by_episode(
        full_ds, val_ratio=0.15, seed=int(cfg.seed)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.data.batch_size),
        shuffle=True,
        num_workers=int(cfg.data.num_workers),
        collate_fn=collate_topobelief_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.data.batch_size),
        shuffle=False,
        num_workers=int(cfg.data.num_workers),
        collate_fn=collate_topobelief_batch,
    )

    world_model = TopoBeliefWorldModel.from_config(
        cfg, include_teacher=True, include_evidence=False
    )
    assert world_model.teacher is not None
    if Path(cfg.checkpoints.stage1).exists():
        ckpt = load_checkpoint(cfg.checkpoints.stage1, map_location="cpu")
        world_model.teacher.load_state_dict(ckpt["teacher"])
    world_model.configure_stage(2)

    trainer = Stage2WorldFlowTrainer(
        teacher=world_model.teacher,
        jepa=world_model.jepa,
        flow=world_model.flow,
        action_expert=world_model.action_expert,
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
        lambda_fm=float(cfg.train.get("lambda_fm", 1.0)),
        device=str(cfg.device),
        log_dir=str(cfg.get("log_dir", "logs")),
    )
    trainer.fit(
        dataloader=train_loader,
        val_loader=val_loader,
        epochs=int(cfg.train.epochs),
        save_path=cfg.checkpoints.stage2,
    )
    print(f"[Stage 2] Checkpoint saved to {cfg.checkpoints.stage2}")


if __name__ == "__main__":
    main()
