"""
Evaluation utilities for trained models.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from app.models.base_model import IExplainableClassifier
from app.utils.logger import get_logger

LOGGER = get_logger(__name__)


@dataclass
class EvaluationArtifacts:
    accuracy: float
    roc_auc: float
    confusion_matrix_path: Path
    roc_curve_path: Path
    pr_curve_path: Path
    classification_report: str


class EvaluationService:
    """
    Computes evaluation metrics and generates plots for reporting.
    """

    def __init__(
        self,
        model: IExplainableClassifier,
        data_loader: DataLoader,
        device: Optional[torch.device] = None,
        output_dir: Path = Path("reports"),
    ) -> None:
        self.model = model
        self.data_loader = data_loader
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model.to_device(self.device)

    def evaluate(self) -> EvaluationArtifacts:
        LOGGER.info("Evaluating model on %s samples", len(self.data_loader.dataset))
        y_true: List[int] = []
        y_pred: List[int] = []
        y_scores: List[float] = []

        self.model.eval_mode()
        with torch.no_grad():
            for batch in self.data_loader:
                outputs = self.model.forward(batch)
                logits = outputs["logits"]
                targets = outputs["targets"].cpu().numpy()
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                preds = torch.argmax(logits, dim=1).cpu().numpy()

                y_true.extend(targets.tolist())
                y_pred.extend(preds.tolist())
                y_scores.extend(probs.tolist())

        accuracy = accuracy_score(y_true, y_pred)
        roc_auc = roc_auc_score(y_true, y_scores)
        report = classification_report(y_true, y_pred, target_names=["Normal", "Pneumonia"])

        cm_path = self._plot_confusion_matrix(y_true, y_pred)
        roc_path = self._plot_roc(y_true, y_scores)
        pr_path = self._plot_pr(y_true, y_scores)

        LOGGER.info("Evaluation complete | Accuracy: %.4f | AUROC: %.4f", accuracy, roc_auc)
        return EvaluationArtifacts(
            accuracy=accuracy,
            roc_auc=roc_auc,
            confusion_matrix_path=cm_path,
            roc_curve_path=roc_path,
            pr_curve_path=pr_path,
            classification_report=report,
        )

    def _plot_confusion_matrix(self, y_true, y_pred) -> Path:
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Pneumonia"])
        disp.plot(cmap="Blues")
        path = self.output_dir / "confusion_matrix.png"
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        return path

    def _plot_roc(self, y_true, y_scores) -> Path:
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUROC = {roc_auc:.2f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Receiver Operating Characteristic")
        plt.legend(loc="lower right")
        path = self.output_dir / "roc_curve.png"
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        return path

    def _plot_pr(self, y_true, y_scores) -> Path:
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        plt.figure()
        plt.plot(recall, precision, label="PR Curve")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend(loc="lower left")
        path = self.output_dir / "pr_curve.png"
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        return path

