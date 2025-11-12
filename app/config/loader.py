"""
Configuration loader wrapping OmegaConf for type safety.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf


@dataclass
class DataSection:
    root_dir: str
    batch_size: int
    num_workers: int


@dataclass
class TrainingSection:
    epochs: int
    learning_rate: float
    weight_decay: float
    grad_clip: float


@dataclass
class AppConfig:
    data: DataSection
    training: TrainingSection
    checkpoint_dir: str


def load_config(path: Path = Path("app/config/config.yaml")) -> AppConfig:
    """
    Load configuration from YAML file.
    """
    cfg = OmegaConf.load(path)
    data = DataSection(**cfg.data)
    training = TrainingSection(**cfg.training)
    return AppConfig(
        data=data,
        training=training,
        checkpoint_dir=cfg.checkpoint_dir,
    )

