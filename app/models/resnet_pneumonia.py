"""
ResNet-based pneumonia classifier implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from torchvision import models

from app.models.base_model import IExplainableClassifier, IExplainabilityEngine, IImagePreprocessor


class ResNetPneumoniaClassifier(IExplainableClassifier):
    """
    Thin wrapper around a ResNet architecture fine-tuned for pneumonia detection.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.3, pretrained: bool = True) -> None:
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        try:
            backbone = models.resnet34(weights=weights)
        except Exception:  # pragma: no cover - fallback for offline environments
            backbone = models.resnet34(weights=None)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        self.model = backbone
        self.device = torch.device("cpu")

    def load(self, checkpoint_path: Path) -> None:
        state = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state["model_state_dict"])

    def save(self, checkpoint_path: Path) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": self.model.state_dict()}, checkpoint_path)

    def predict(self, input_tensor: torch.Tensor) -> Tuple[int, float]:
        self.eval_mode()
        with torch.no_grad():
            logits = self.model(input_tensor.to(self.device))
            probs = torch.softmax(logits, dim=1)
            conf, cls = torch.max(probs, dim=1)
        return int(cls.item()), float(conf.item())

    def to_device(self, device: torch.device) -> None:
        self.device = device
        self.model.to(device)

    def eval_mode(self) -> None:
        self.model.eval()

    def train_mode(self) -> None:
        self.model.train()

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        images = batch["image"].to(self.device)
        targets = batch["label"].to(self.device)
        logits = self.model(images)
        loss = nn.functional.cross_entropy(logits, targets)
        return {"loss": loss, "logits": logits, "targets": targets}

    def explain(
        self,
        input_tensor: torch.Tensor,
        preprocessor: IImagePreprocessor,
        engine: IExplainabilityEngine,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate Grad-CAM or similar explainability artifacts.
        """
        self.eval_mode()
        image_tensor = input_tensor.to(self.device)
        class_idx, _ = self.predict(image_tensor)
        explanation = engine.explain(image_tensor, class_idx)
        return {"heatmap": explanation, "class_idx": class_idx}

