"""
Inference controller exposing prediction and explanation methods.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
from PIL import Image

from app.config import load_config
from app.models import ResNetPneumoniaClassifier
from app.services.explainability import GradCamConfig, GradCamService, GradCamArtifact
from app.utils import ImagePreprocessor, get_logger

LOGGER = get_logger(__name__)


class InferenceController:
    """
    Handles model loading and inference + explainability generation.
    """

    def __init__(self, checkpoint_path: Path | None = None) -> None:
        self.config = load_config()
        self.model = ResNetPneumoniaClassifier(num_classes=2)
        checkpoint_path = checkpoint_path or Path(self.config.checkpoint_dir) / "best_model.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
        self.model.load(checkpoint_path)
        self.model.to_device(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.grad_cam = GradCamService(self.model, GradCamConfig())
        self.preprocessor = ImagePreprocessor(split="val")

    def predict(self, image_tensor: torch.Tensor) -> Dict[str, object]:
        image_tensor = image_tensor.to(self.model.device)
        class_idx, confidence, probabilities = self._predict_with_probs(image_tensor)
        artifact = self.grad_cam.explain(image_tensor, class_idx)
        label = "Pneumonia" if class_idx == 1 else "Normal"
        return {
            "label": label,
            "confidence": confidence,
            "probabilities": probabilities,
            "explanation_path": str(artifact.path),
            "explanation_base64": artifact.base64_image,
        }

    def _predict_with_probs(self, image_tensor: torch.Tensor) -> Tuple[int, float, Dict[str, float]]:
        class_idx, confidence = self.model.predict(image_tensor)
        with torch.no_grad():
            logits = self.model.model(image_tensor)  # type: ignore[attr-defined]
            probs = torch.softmax(logits, dim=1).squeeze().cpu().tolist()
        probability_map = {"Normal": float(probs[0]), "Pneumonia": float(probs[1])}
        return class_idx, confidence, probability_map

    def predict_from_path(self, image_path: Path) -> Dict[str, object]:
        tensor = self.preprocessor(image_path)
        return self.predict(tensor)

    def predict_from_pil(self, image: Image.Image) -> Dict[str, object]:
        tensor = self.preprocessor.from_pil(image)
        return self.predict(tensor)

