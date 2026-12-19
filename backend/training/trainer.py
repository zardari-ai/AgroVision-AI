"""Automated training engine: training/validation loop, checkpointing, resume, early stopping."""
from __future__ import annotations

import gc
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from backend import config as cfg
from backend.models.efficientnet import freeze_backbone as freeze_efficientnet_backbone
from backend.models.factory import count_parameters
from backend.models.mobilenet import freeze_backbone as freeze_mobilenet_backbone
from backend.models.mobilenet import unfreeze_last_blocks
from backend.training.callbacks import (
    EarlyStopping,
    EpochTimer,
    TrainingHistory,
    load_checkpoint,
    save_checkpoint,
)
from backend.training.configuration import TrainConfig

logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _optimizer_to(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


class Trainer:
    """Trains one architecture with AdamW + cosine schedule + early stopping."""

    def __init__(self, config: TrainConfig, model: nn.Module, train_loader, val_loader,
                 class_names: list[str], checkpoint_dir: Path | None = None,
                 reports_dir: Path | None = None,
                 status_callback: Callable[[dict, TrainingHistory, bool], None] | None = None):
        self.config = config
        self.device = torch.device(config.device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        checkpoint_dir = Path(checkpoint_dir or cfg.path_of("checkpoints_dir"))
        reports_dir = Path(reports_dir or cfg.path_of("reports_dir"))
        self.best_path = checkpoint_dir / f"{config.model_name}_best.pt"
        self.last_path = checkpoint_dir / f"{config.model_name}_last.pt"
        self.history_path = reports_dir / f"history_{config.model_name}.json"
        self.status_callback = status_callback
        self.criterion = nn.CrossEntropyLoss()
        self.early = EarlyStopping(patience=config.patience, mode="max")
        self.history: TrainingHistory | None = None
        self.best_metric: float = 0.0
        self.best_epoch: int = 0
        self.phase: str = "train"
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        self.start_epoch: int = 1

    # ------------------------------------------------------------------ setup
    def _configure_phase(self, phase: str) -> None:
        """(Re)build optimizer + scheduler for the requested training phase."""
        cfgd = self.config
        if phase == "head":
            freeze_mobilenet_backbone(self.model)
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            lr, t_max = cfgd.lr, max(1, cfgd.head_warmup_epochs)
            groups = [{"params": trainable, "lr": lr}]
        elif phase == "finetune":
            # Re-freeze first so a resumed run matches the original trainable set.
            freeze_mobilenet_backbone(self.model)
            unfreeze_last_blocks(self.model, cfgd.unfreeze_blocks)
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            lr = cfgd.lr_backbone or cfgd.lr
            t_max = max(1, cfgd.epochs - cfgd.head_warmup_epochs)
            groups = [{"params": trainable, "lr": lr}]
        else:
            if cfgd.model_name == "efficientnet_b0":
                lr_backbone = cfgd.lr_backbone or cfgd.lr
                backbone = [p for n, p in self.model.named_parameters() if n.startswith("features.") and p.requires_grad]
                head = [p for n, p in self.model.named_parameters() if not n.startswith("features.") and p.requires_grad]
                groups = [{"params": backbone, "lr": lr_backbone}, {"params": head, "lr": cfgd.lr}]
                lr = cfgd.lr
            else:
                trainable = [p for p in self.model.parameters() if p.requires_grad]
                lr = cfgd.lr
                groups = [{"params": trainable, "lr": lr}]
            t_max = max(1, cfgd.epochs)
        self.optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=cfgd.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=t_max, eta_min=lr * 0.02
        )
        self.phase = phase
        logger.info("[%s] phase=%s trainable_params=%d lr=%s t_max=%d", cfgd.model_name, phase,
                    sum(p.numel() for p in self.model.parameters() if p.requires_grad), lr, t_max)

    def _payload(self, epoch: int, record: dict) -> dict:
        return {
            "model_name": self.config.model_name,
            "display_name": self.config.display_name,
            "architecture": "custom_cnn" if self.config.model_name == "custom_cnn" else self.config.model_name,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "model_state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "epoch": epoch,
            "phase": self.phase,
            "train_config": self.config.to_dict(),
            "profile": self.config.profile,
            "dataset_version": cfg.CONFIG["dataset"]["version"],
            "selection_metric": self.config.selection_metric,
            "best_metric_name": self.config.selection_metric,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "val_metrics": record,
            "early_stopping": self.early.state_dict(),
            "num_parameters": count_parameters(self.model),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "torch_version": torch.__version__,
        }

    # ------------------------------------------------------------------ epoch
    def _train_epoch(self) -> dict:
        """Train one epoch, halving the batch size if the host runs out of memory."""
        loader = self.train_loader
        while True:
            try:
                return self._run_epoch(loader, training=True)
            except RuntimeError as exc:
                msg = str(exc).lower()
                oom = ("not enough memory" in msg or "out of memory" in msg or "defaultcpuallocator" in msg)
                batch = int(getattr(loader, "batch_size", self.config.batch_size) or self.config.batch_size)
                if not oom or batch <= 4:
                    raise
                new_batch = max(4, batch // 2)
                logger.warning("[%s] Out of memory at batch size %d; retrying epoch with batch size %d",
                               self.config.model_name, batch, new_batch)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                loader = type(loader)(loader.dataset, batch_size=new_batch, shuffle=True,
                                      num_workers=int(getattr(loader, "num_workers", 0) or 0))
                self.train_loader = loader

    def _run_epoch(self, loader, training: bool) -> dict:
        self.model.train(training)
        total_loss = 0.0
        total = 0
        correct = 0
        y_true: list[np.ndarray] = []
        y_pred: list[np.ndarray] = []
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for images, labels in loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                if training:
                    loss.backward()
                    self.optimizer.step()
                total_loss += float(loss.item()) * labels.size(0)
                preds = logits.detach().argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += int(labels.size(0))
                y_true.append(labels.detach().cpu().numpy())
                y_pred.append(preds.cpu().numpy())
        y_true_all = np.concatenate(y_true)
        y_pred_all = np.concatenate(y_pred)
        return {
            "loss": round(total_loss / max(total, 1), 5),
            "accuracy": round(correct / max(total, 1), 5),
            "macro_f1": round(float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)), 5),
        }

    # ------------------------------------------------------------------ fit
    def fit(self) -> dict:
        cfgd = self.config
        seed_everything(cfgd.seed)
        self.best_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)

        resumed = False
        if cfgd.resume and self.last_path.exists():
            ckpt = load_checkpoint(self.last_path, map_location=str(self.device))
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.start_epoch = int(ckpt["epoch"]) + 1
            self.best_metric = float(ckpt.get("best_metric", 0.0))
            self.best_epoch = int(ckpt.get("best_epoch", 0))
            self.early.load_state_dict(ckpt.get("early_stopping", {}))
            self._configure_phase(ckpt.get("phase", "train"))
            try:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                _optimizer_to(self.optimizer, self.device)
                self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception as exc:  # noqa: BLE001
                logger.warning("[%s] could not restore optimizer/scheduler state: %s", cfgd.model_name, exc)
            self.history = TrainingHistory.load_or_new(self.history_path, cfgd.model_name, cfgd.profile, cfgd.epochs)
            self.history.epochs_planned = cfgd.epochs
            resumed = True
            logger.info("[%s] Resuming from epoch %d (best val_macro_f1=%.4f @ epoch %d)",
                        cfgd.model_name, self.start_epoch, self.best_metric, self.best_epoch)
        else:
            if self.history_path.exists():
                self.history_path.unlink()
            if self.best_path.exists():
                self.best_path.unlink()
            if self.last_path.exists():
                self.last_path.unlink()
            self.history = TrainingHistory(
                model_name=cfgd.model_name, profile=cfgd.profile, epochs_planned=cfgd.epochs,
                path=self.history_path,
            )
            self.history.extra = {
                "display_name": cfgd.display_name,
                "device": str(self.device),
                "num_classes": self.num_classes,
                "num_parameters": count_parameters(self.model),
                "train_config": cfgd.to_dict(),
                "dataset_version": cfg.CONFIG["dataset"]["version"],
                "transfer_learning": cfgd.model_name != "custom_cnn",
            }
            self._configure_phase("head" if cfgd.uses_phases else "train")

        stopped_early = False
        for epoch in range(self.start_epoch, cfgd.epochs + 1):
            if cfgd.uses_phases and self.phase == "head" and epoch > cfgd.head_warmup_epochs:
                logger.info("[%s] Switching from frozen-head training to fine-tuning (last %d blocks)",
                            cfgd.model_name, cfgd.unfreeze_blocks)
                self._configure_phase("finetune")

            with EpochTimer() as timer:
                current_lr = float(self.optimizer.param_groups[-1]["lr"])
                train_metrics = self._train_epoch()
                val_metrics = self._run_epoch(self.val_loader, training=False)
            self.scheduler.step()

            record = {
                "epoch": epoch,
                "phase": self.phase,
                "lr": round(current_lr, 8),
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "epoch_time_sec": round(timer.elapsed, 1),
            }
            self.history.append(record)
            self.history.save()
            gc.collect()

            should_stop = self.early.step(record["val_macro_f1"], epoch)
            if self.early.improved:
                self.best_metric = float(record["val_macro_f1"])
                self.best_epoch = epoch
                save_checkpoint(self.best_path, self._payload(epoch, record))
            save_checkpoint(self.last_path, self._payload(epoch, record))

            flag = " *best*" if self.early.improved else ""
            logger.info(
                "[%s] epoch %02d/%02d (%s) | train loss %.4f acc %.4f | val loss %.4f acc %.4f macroF1 %.4f | lr %.2e | %.1fs%s",
                cfgd.model_name, epoch, cfgd.epochs, self.phase,
                record["train_loss"], record["train_accuracy"], record["val_loss"],
                record["val_accuracy"], record["val_macro_f1"], current_lr, timer.elapsed, flag,
            )
            if self.status_callback:
                self.status_callback(record, self.history, should_stop)
            if should_stop:
                stopped_early = True
                logger.info("[%s] Early stopping triggered at epoch %d (best epoch %d, val_macro_f1=%.4f)",
                            cfgd.model_name, epoch, self.best_epoch, self.best_metric)
                break

        return {
            "model_name": cfgd.model_name,
            "profile": cfgd.profile,
            "epochs_run": len(self.history.records),
            "epochs_planned": cfgd.epochs,
            "best_epoch": self.best_epoch,
            "best_val_macro_f1": round(self.best_metric, 5),
            "best_val_accuracy": round(self.history.best_val_accuracy, 5),
            "best_checkpoint": str(self.best_path),
            "last_checkpoint": str(self.last_path),
            "history_path": str(self.history_path),
            "stopped_early": stopped_early,
            "resumed": resumed,
        }
