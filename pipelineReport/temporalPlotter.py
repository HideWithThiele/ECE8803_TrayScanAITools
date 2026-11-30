from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pipelineReport.schemas import PlotStyleConfig


class Stage2TemporalPlotter:
    """Plots P(Harmful | T_1..T_t) across a lot with shaded excursion onset and TTD callout."""

    def __init__(self, style: PlotStyleConfig) -> None:
        self.style = style

    def plot(
        self,
        lot_id: str,
        scores: List[float],
        threshold: float,
        excursion_start_idx: Optional[int],
        model_name: str,
        save_path: Path,
    ) -> Path:
        t = np.arange(len(scores))
        probs = np.array(scores, dtype=np.float32)

        fig, ax = plt.subplots(figsize=(8.5, 4.0))
        ax.plot(t, probs, marker="o", linewidth=2.0, markersize=4.5, color="#1f77b4", label="P(Harmful Excursion)")
        ax.axhline(threshold, color="#d62728", linestyle="--", linewidth=1.4, label=f"Alarm Threshold ({threshold:.2f})")

        if excursion_start_idx is not None:
            ax.axvspan(
                excursion_start_idx, len(scores) - 1,
                color="#ff9896", alpha=0.25, label="Ground-Truth Excursion Active",
            )
            ax.axvline(excursion_start_idx, color="#8c1d18", linestyle=":", linewidth=1.2)

            alarms = np.where(probs[excursion_start_idx:] >= threshold)[0]
            if alarms.size > 0:
                ttd = int(alarms[0])
                det_t = excursion_start_idx + ttd
                ax.scatter([det_t], [probs[det_t]], color="#d62728", s=70, zorder=5)
                ax.annotate(
                    f"Detected (TTD = {ttd} trays)",
                    xy=(det_t, probs[det_t]),
                    xytext=(max(0, det_t - 4), min(0.95, probs[det_t] + 0.14)),
                    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
                    fontsize=self.style.font_size - 1,
                    fontweight="bold",
                    color="#8c1d18",
                )

        ax.set_ylim(-0.05, 1.08)
        ax.set_xlim(-0.5, len(scores) - 0.5)
        ax.set_xlabel("Tray Sequence Index (t)")
        ax.set_ylabel("Harmful Excursion Probability")
        ax.set_title(f"Temporal Excursion Tracking — {lot_id} ({model_name})")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", frameon=True, fontsize=self.style.font_size - 1)

        fig.tight_layout()
        fig.savefig(save_path, dpi=self.style.dpi, bbox_inches="tight")
        plt.close(fig)
        return save_path