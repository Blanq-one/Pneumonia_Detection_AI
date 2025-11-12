"""
CLI entry point for training workflow.
"""

from __future__ import annotations

from pathlib import Path

import torch

from app.config import AppConfig, load_config
from app.data import ChestXRayDatasetFactory, DataConfig, create_dataloaders, build_transforms
from app.models import ResNetPneumoniaClassifier
from app.services.trainer import Trainer, TrainerConfig, OptimizerConfig
from app.utils.logger import get_logger

LOGGER = get_logger(__name__)


class TrainingController:
    """
    Orchestrates the end-to-end training pipeline.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def run(self) -> None:
        LOGGER.info("Initializing training controller")
        data_config = DataConfig(
            root_dir=Path(self.config.data.root_dir),
            batch_size=self.config.data.batch_size,
            num_workers=self.config.data.num_workers,
        )
        factory = ChestXRayDatasetFactory(
            root_dir=data_config.root_dir,
            transform_builder=build_transforms,
        )
        dataloaders = create_dataloaders(factory, data_config)

        model = ResNetPneumoniaClassifier(num_classes=2)

        trainer_config = TrainerConfig(
            epochs=self.config.training.epochs,
            optimizer=OptimizerConfig(
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
            ),
            grad_clip=self.config.training.grad_clip,
            checkpoint_dir=Path(self.config.checkpoint_dir),
        )

        trainer = Trainer(
            model=model,
            train_loader=dataloaders["train"],
            val_loader=dataloaders["val"],
            config=trainer_config,
        )
        summary = trainer.fit()
        LOGGER.info("Training complete | Best validation accuracy: %.4f", summary["best_val_acc"])


def main() -> None:
    config = load_config()
    controller = TrainingController(config)
    controller.run()


if __name__ == "__main__":
    main()

