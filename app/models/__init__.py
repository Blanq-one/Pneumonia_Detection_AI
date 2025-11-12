"""
Model implementations and interfaces.
"""

from .base_model import IExplainableClassifier
from .resnet_pneumonia import ResNetPneumoniaClassifier

__all__ = ["IExplainableClassifier", "ResNetPneumoniaClassifier"]

