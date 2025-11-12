"""
Explainability service using Grad-CAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional
from uuid import uuid4

import base64
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from app.models.base_model import IExplainabilityEngine, IExplainableClassifier
from app.utils.logger import get_logger

LOGGER = get_logger(__name__)


@dataclass
class GradCamConfig:
    target_layer: Optional[str] = None
    output_dir: Path = Path("reports/explanations")


@dataclass
class GradCamArtifact:
    """
    Representation of a Grad-CAM artifact returned to callers.
    """

    path: Path
    base64_image: str


class GradCamService(IExplainabilityEngine):
    """
    Generates Grad-CAM heatmaps for model predictions.
    """

    def __init__(self, model: IExplainableClassifier, config: GradCamConfig) -> None:
        self.model = model
        self.config = config
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def explain(self, input_tensor: torch.Tensor, class_idx: int) -> GradCamArtifact:
        """
        Produce heatmap overlay saved to disk and returned as base64.
        """
        target_layer = self._resolve_target_layer()
        with GradCAM(model=self.model.model, target_layers=[target_layer]) as cam:  # type: ignore[attr-defined]
            grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0]

        image_np = input_tensor.cpu().squeeze().permute(1, 2, 0).numpy()
        image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-8)
        visualization = show_cam_on_image(image_np, grayscale_cam, use_rgb=True)

        filename = f"{uuid4().hex}.png"
        path = self.output_dir / filename
        heatmap_image = Image.fromarray(visualization)
        heatmap_image.save(path)

        buffer = BytesIO()
        heatmap_image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

        LOGGER.debug("Saved Grad-CAM visualization to %s", path)
        return GradCamArtifact(path=path, base64_image=encoded)

    def _resolve_target_layer(self):
        if self.config.target_layer:
            return dict(self.model.model.named_modules())[self.config.target_layer]  # type: ignore[attr-defined]
        # Default to final convolutional layer
        return list(self.model.model.layer4.children())[-1]  # type: ignore[attr-defined]

