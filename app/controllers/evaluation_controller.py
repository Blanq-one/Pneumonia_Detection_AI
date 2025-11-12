"""
CLI entry point for evaluating trained models on the test set.
"""

from __future__ import annotations

from pathlib import Path

import torch

from app.config import AppConfig, load_config
from app.data import ChestXRayDatasetFactory, DataConfig, create_dataloaders, build_transforms
from app.models import ResNetPneumoniaClassifier
from app.services import EvaluationService
from app.utils.logger import get_logger

LOGGER = get_logger(__name__)


class EvaluationController:
    """
    Orchestrates evaluation over the held-out test split.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def run(self) -> None:
        LOGGER.info("Starting evaluation controller")
        data_config = DataConfig(
            root_dir=Path(self.config.data.root_dir),
            batch_size=self.config.data.batch_size,
            num_workers=0,  # deterministic evaluation on Windows
            pin_memory=False,
        )
        factory = ChestXRayDatasetFactory(
            root_dir=data_config.root_dir,
            transform_builder=build_transforms,
        )
        dataloaders = create_dataloaders(factory, data_config)

        model = ResNetPneumoniaClassifier(num_classes=2, pretrained=False)
        checkpoint_path = Path(self.config.checkpoint_dir) / "best_model.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
        model.load(checkpoint_path)
        model.to_device(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

        evaluator = EvaluationService(
            model=model,
            data_loader=dataloaders["test"],
            output_dir=Path("reports"),
        )
        artifacts = evaluator.evaluate()

        LOGGER.info("Test accuracy: %.4f | AUROC: %.4f", artifacts.accuracy, artifacts.roc_auc)
        LOGGER.info("Classification report:\n%s", artifacts.classification_report)
        LOGGER.info(
            "Artifacts saved to: confusion=%s roc=%s pr=%s",
            artifacts.confusion_matrix_path,
            artifacts.roc_curve_path,
            artifacts.pr_curve_path,
        )


def main() -> None:
    config = load_config()
    controller = EvaluationController(config)
    controller.run()


if __name__ == "__main__":
    main()

