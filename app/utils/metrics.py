"""
Metrics tracking helper.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


class MetricsTracker:
    """
    Simple in-memory metrics store for training/evaluation loops.
    """

    def __init__(self) -> None:
        self.store: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    def log(self, split: str, metrics: Dict[str, float]) -> None:
        self.store[split].append(metrics)

    def history(self, split: str) -> List[Dict[str, float]]:
        return self.store.get(split, [])

