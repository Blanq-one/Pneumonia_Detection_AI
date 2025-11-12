"""
Unit tests for data transforms.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.data.transforms import build_transforms


def test_build_transforms_train_output_shape():
    transform = build_transforms("train")
    dummy_image = Image.fromarray(np.uint8(np.random.rand(256, 256, 3) * 255))
    tensor = transform(dummy_image)
    assert tensor.shape == (3, 224, 224)

