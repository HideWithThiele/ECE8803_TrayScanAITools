from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from pipelineReport.schemas import PlotStyleConfig


class Stage3CurvePlotter:
    """Plots multi-model Precision-Recall curves for imbalanced HARD-mode excursion evaluation."""

    def __init__(self, style: PlotStyleConfig) -> None:
        self.style = style

    def plot_pr_comparison(
        self,
        model_curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
        save_path: Path,
        title: str = "Precision-Recall Curve — Harmful Excursion Detection",
    ) -> Path:
        """
        model_curves: dict mapping model_name -> (y_true_binary, y_score_prob)
        """
        fig, ax = plt.subplots(figsize=(6.8, 5.2))
        colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]

        for idx, (name, (y_true, y_score)) in enumerate(model_curves.items()):
            precision, recall, _ = precision_recall_curve(y_true, y_score)
            ap = average_precision_score(y_true, y_score) if np.any(y_true) else 0.0
            ax.plot(
                recall, precision,
                linewidth=2.0,
                color=colors[idx % len(colors)],
                label=f"{name} (PR-AUC = {ap:.3f})",
            )

        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Recall (Excursion Detection Rate)")
        ax.set_ylabel("Precision")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", frameon=True)

        fig.tight_layout()
        fig.savefig(save_path, dpi=self.style.dpi, bbox_inches="tight")
        plt.close(fig)
        return save_path