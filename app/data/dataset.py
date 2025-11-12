"""
Dataset factories and dataloader helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets


@dataclass(frozen=True)
class DataConfig:
    """
    Configuration for dataset creation.
    """

    root_dir: Path
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    augment: bool = True


class ChestXRayDatasetFactory:
    """
    Factory responsible for creating dataset instances for each split.
    """

    def __init__(
        self,
        root_dir: Path,
        transform_builder: Callable[[str], Callable],
    ) -> None:
        if not root_dir.exists():
            raise FileNotFoundError(f"Dataset root not found: {root_dir}")
        self.root_dir = root_dir
        self.transform_builder = transform_builder

    def get_dataset(self, split: str) -> Dataset:
        """
        Return torchvision ImageFolder dataset for the given split.
        """
        split_dir = self.root_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory missing: {split_dir}")
        transform = self.transform_builder(split)
        return datasets.ImageFolder(root=split_dir, transform=transform)


def _collate_batch(batch):
    images, labels = zip(*batch)
    images_tensor = torch.stack(images)
    labels_tensor = torch.tensor(labels)
    return {"image": images_tensor, "label": labels_tensor}


def create_dataloaders(
    factory: ChestXRayDatasetFactory,
    config: DataConfig,
) -> Dict[str, DataLoader]:
    """
    Create dataloaders for train/val/test splits.
    """
    dataloaders: Dict[str, DataLoader] = {}
    splits = ("train", "val", "test")
    for split in splits:
        dataset = factory.get_dataset(split)
        shuffle = split == "train"

        dataloaders[split] = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=shuffle,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            collate_fn=_collate_batch,
        )
    return dataloaders

