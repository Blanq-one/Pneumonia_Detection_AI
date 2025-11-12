"""
Model abstractions to support MVC + SOLID structure.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Protocol, Tuple

import torch


class IImagePreprocessor(Protocol):
    """
    Interface for preprocessing raw images into model-ready tensors.
    """

    def __call__(self, image_path: Path) -> torch.Tensor:
        ...


class IExplainabilityEngine(Protocol):
    """
    Interface for generating model explainability artifacts.
    """

    def explain(self, input_tensor: torch.Tensor, class_idx: int) -> Any:
        ...


class IExplainableClassifier(ABC):
    """
    Base abstraction for classifiers that provide explainability hooks.
    """

    @abstractmethod
    def load(self, checkpoint_path: Path) -> None:
        """
        Load trained weights or state.
        """

    @abstractmethod
    def save(self, checkpoint_path: Path) -> None:
        """
        Persist current model state.
        """

    @abstractmethod
    def predict(self, input_tensor: torch.Tensor) -> Tuple[int, float]:
        """
        Predict class label and probability.
        """

    @abstractmethod
    def to_device(self, device: torch.device) -> None:
        """
        Move internal model representation to target device.
        """

    @abstractmethod
    def eval_mode(self) -> None:
        """
        Switch to evaluation mode.
        """

    @abstractmethod
    def train_mode(self) -> None:
        """
        Switch to training mode.
        """

    @abstractmethod
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass used by the trainer.
        """

    @abstractmethod
    def explain(
        self,
        input_tensor: torch.Tensor,
        preprocessor: IImagePreprocessor,
        engine: IExplainabilityEngine,
    ) -> Any:
        """
        Produce explainability output given an engine implementation.
        """

