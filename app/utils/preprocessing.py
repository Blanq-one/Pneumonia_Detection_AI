"""
Image preprocessing utilities shared across the app.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.data.transforms import build_transforms


class ImagePreprocessor:
    """
    Transforms raw image files into model-ready tensors.
    """

    def __init__(self, split: str = "val") -> None:
        self.transform = build_transforms(split)

    def __call__(self, image_path: Path) -> torch.Tensor:
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image)
        return tensor.unsqueeze(0)

    def from_pil(self, image: Image.Image) -> torch.Tensor:
        tensor = self.transform(image)
        return tensor.unsqueeze(0)

