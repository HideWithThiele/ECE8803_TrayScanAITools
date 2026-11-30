from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pipelineReport.schemas import PlotStyleConfig, SweepCellResult


class Stage4SweepReporter:
    """Exports Difficulty x Camera Quality sweep tables (CSV, Markdown, LaTeX) and SNR sensitivity plots."""

    def __init__(self, style: PlotStyleConfig) -> None:
        self.style = style

    def export_tables(
        self, results: List[SweepCellResult], output_dir: Path
    ) -> Dict[str, Path]:
        rows = []
        for r in results:
            rows.append(
                {
                    "Model": r.model_type,
                    "Difficulty": r.difficulty.capitalize(),
                    "Camera Quality": f"{r.camera_quality:.2f}",
                    "Recall": f"{r.recall_mean:.3f} +/- {r.recall_std:.3f}",
                    "FAR": f"{r.far_mean:.3f} +/- {r.far_std:.3f}",
                    "F1": f"{r.f1_mean:.3f}",
                    "PR-AUC": f"{r.pr_auc_mean:.3f}",
                    "Avg TTD (trays)": f"{r.avg_ttd_trays:.1f}" if r.avg_ttd_trays is not None else "N/A",
                }
            )
        df = pd.DataFrame(rows)

        csv_path = output_dir / "sweep_summary.csv"
        md_path = output_dir / "sweep_summary.md"
        tex_path = output_dir / "sweep_summary.tex"

        df.to_csv(csv_path, index=False)
        md_path.write_text(df.to_markdown(index=False), encoding="utf-8")
        tex_path.write_text(df.to_latex(index=False, escape=True), encoding="utf-8")

        return {"sweep_csv": csv_path, "sweep_md": md_path, "sweep_tex": tex_path}

    def plot_snr_sensitivity(
        self, results: List[SweepCellResult], difficulty: str, save_path: Path
    ) -> Path:
        """Plots PR-AUC vs. Camera Quality for each model at a fixed difficulty tier."""
        subset = [r for r in results if r.difficulty.lower() == difficulty.lower()]
        models = sorted({r.model_type for r in subset})

        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        for m in models:
            pts = sorted([r for r in subset if r.model_type == m], key=lambda x: x.camera_quality)
            qs = [p.camera_quality for p in pts]
            aucs = [p.pr_auc_mean for p in pts]
            ax.plot(qs, aucs, marker="o", linewidth=2.0, label=m)

        ax.set_xlabel("Camera Quality Dial (SNR Proxy)")
        ax.set_ylabel("Harmful Excursion PR-AUC")
        ax.set_title(f"Optical Degradation Sensitivity — {difficulty.capitalize()} Mode")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True)

        fig.tight_layout()
        fig.savefig(save_path, dpi=self.style.dpi, bbox_inches="tight")
        plt.close(fig)
        return save_path