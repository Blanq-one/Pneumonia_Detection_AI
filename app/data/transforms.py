"""
Transform builders for chest X-ray dataset.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from albumentations import (
    CenterCrop,
    Compose,
    Normalize,
    RandomBrightnessContrast,
    Resize,
    ShiftScaleRotate,
)
from albumentations.pytorch import ToTensorV2


class AlbumentationsTransform:
    """
    Wrapper to make albumentations pipelines picklable for DataLoader workers.
    """

    def __init__(self, transforms):
        self.pipeline = Compose(transforms)

    def __call__(self, image):
        image_np = np.array(image)
        augmented = self.pipeline(image=image_np)
        return augmented["image"]


def build_transforms(split: str) -> Callable:
    """
    Return transformation pipeline per split.
    """
    common = [
        Resize(height=256, width=256),
        CenterCrop(height=224, width=224),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]

    if split == "train":
        augmentations = [
            ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.5),
            RandomBrightnessContrast(p=0.3),
        ]
        transforms = augmentations + common
    else:
        transforms = common

    return AlbumentationsTransform(transforms)

