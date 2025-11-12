"""
Training service coordinating optimization of the classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from app.models.base_model import IExplainableClassifier
from app.utils.logger import get_logger
from app.utils.metrics import MetricsTracker

LOGGER = get_logger(__name__)


@dataclass
class OptimizerConfig:
    lr: float = 1e-4
    weight_decay: float = 1e-4


@dataclass
class TrainerConfig:
    epochs: int = 10
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    grad_clip: Optional[float] = 1.0
    checkpoint_dir: Path = field(default_factory=lambda: Path("checkpoints"))


class Trainer:
    """
    Encapsulates the training loop for a classifier model.
    """

    def __init__(
        self,
        model: IExplainableClassifier,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainerConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to_device(self.device)
        self.optimizer = optim.AdamW(
            self.model.model.parameters(),  # type: ignore[attr-defined]
            lr=config.optimizer.lr,
            weight_decay=config.optimizer.weight_decay,
        )
        self.best_val_acc = 0.0
        self.metrics = MetricsTracker()

    def fit(self) -> Dict[str, float]:
        """
        Execute training and validation loops for configured epochs.
        """
        LOGGER.info("Starting training for %s epochs", self.config.epochs)

        for epoch in range(1, self.config.epochs + 1):
            train_metrics = self._run_epoch(self.train_loader, train=True)
            val_metrics = self._run_epoch(self.val_loader, train=False)
            LOGGER.info(
                "Epoch %s | Train loss: %.4f acc: %.4f | Val loss: %.4f acc: %.4f",
                epoch,
                train_metrics["loss"],
                train_metrics["accuracy"],
                val_metrics["loss"],
                val_metrics["accuracy"],
            )
            if val_metrics["accuracy"] > self.best_val_acc:
                self.best_val_acc = val_metrics["accuracy"]
                checkpoint_path = self.config.checkpoint_dir / "best_model.pt"
                self.model.save(checkpoint_path)
                LOGGER.info("New best model saved to %s", checkpoint_path)

        return {"best_val_acc": self.best_val_acc}

    def _run_epoch(self, loader: DataLoader, train: bool) -> Dict[str, float]:
        mode = "train" if train else "eval"
        if train:
            self.model.train_mode()
        else:
            self.model.eval_mode()

        epoch_loss = 0.0
        epoch_correct = 0
        total = 0

        pbar = tqdm(loader, desc=f"{mode} loop", leave=False)
        for batch in pbar:
            outputs = self.model.forward(batch)
            loss = outputs["loss"]
            logits = outputs["logits"]
            targets = outputs["targets"]

            if train:
                self.optimizer.zero_grad()
                loss.backward()
                if self.config.grad_clip:
                    nn.utils.clip_grad_norm_(self.model.model.parameters(), self.config.grad_clip)  # type: ignore[attr-defined]
                self.optimizer.step()

            epoch_loss += loss.item() * targets.size(0)
            preds = torch.argmax(logits, dim=1)
            epoch_correct += (preds == targets).sum().item()
            total += targets.size(0)
            pbar.set_postfix({"loss": loss.item()})

        metrics = {
            "loss": epoch_loss / total,
            "accuracy": epoch_correct / total,
        }
        self.metrics.log(mode, metrics)
        return metrics

