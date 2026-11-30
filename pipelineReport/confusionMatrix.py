from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pipelineReport.schemas import CLASS_LABELS, PlotStyleConfig


class Stage1ConfusionPlotter:
    """Renders a row-normalized 4x4 confusion matrix annotated with both % and raw counts."""

    def __init__(self, style: PlotStyleConfig) -> None:
        self.style = style

    def plot(
        self,
        raw_cm: np.ndarray,
        norm_cm: np.ndarray,
        model_name: str,
        save_path: Path,
    ) -> Path:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(norm_cm, interpolation="nearest", cmap=self.style.cmap_cm, vmin=0.0, vmax=1.0)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

        n = len(CLASS_LABELS)
        ax.set(
            xticks=np.arange(n),
            yticks=np.arange(n),
            xticklabels=CLASS_LABELS,
            yticklabels=CLASS_LABELS,
            ylabel="True Disposition",
            xlabel="Predicted Disposition",
            title=f"Disposition Confusion Matrix — {model_name}",
        )
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

        thresh = 0.55
        for i in range(n):
            for j in range(n):
                pct = norm_cm[i, j] * 100.0
                cnt = int(raw_cm[i, j])
                color = "white" if norm_cm[i, j] > thresh else "black"
                ax.text(
                    j, i, f"{pct:.1f}%\n(n={cnt})",
                    ha="center", va="center", color=color, fontsize=self.style.font_size - 1,
                )

        fig.tight_layout()
        fig.savefig(save_path, dpi=self.style.dpi, bbox_inches="tight")
        plt.close(fig)
        return save_path