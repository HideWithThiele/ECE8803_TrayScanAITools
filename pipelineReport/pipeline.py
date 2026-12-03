from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pipelineReport.schemas import PlotStyleConfig, ReportBundle, SweepCellResult
from pipelineReport.confusionMatrix import Stage1ConfusionPlotter
from pipelineReport.temporalPlotter import Stage2TemporalPlotter
from pipelineReport.curverPlotter import Stage3CurvePlotter
from pipelineReport.sweepReport import Stage4SweepReporter


class ReportingPipeline:
    """Orchestrates Stages 1–4 of the Evaluation & Reporting Visuals engine."""

    def __init__(
        self,
        output_dir: Path | str,
        style: Optional[PlotStyleConfig] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.style = style or PlotStyleConfig()

        self.stage1 = Stage1ConfusionPlotter(self.style)
        self.stage2 = Stage2TemporalPlotter(self.style)
        self.stage3 = Stage3CurvePlotter(self.style)
        self.stage4 = Stage4SweepReporter(self.style)

    def generate_full_report(
        self,
        model_name: List[str],
        raw_cm: Dict[str, np.ndarray],
        norm_cm: Dict[str, np.ndarray],
        sample_lot_id: str,
        sample_lot_scores: Dict[str, List[float]],
        sample_excursion_start: Optional[int],
        threshold: float,
        pr_curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
        sweep_results: List[SweepCellResult],
        sweep_plot_difficulty: str = "hard",
    ) -> ReportBundle:
        ext = self.style.save_format
        bundle = ReportBundle(output_dir=self.output_dir)

        if isinstance(model_name, str):
            raise TypeError("model_name must be a list of model names, not a single string.")

        for mod in model_name:
            bundle.saved_files[f"confusion_matrix_{mod}"] = self.stage1.plot(
                raw_cm[mod], norm_cm[mod], mod, self.output_dir / f"cm_{mod}.{ext}"
            )
            bundle.saved_files[f"temporal_excursion_{mod}"] = self.stage2.plot(
                sample_lot_id,
                sample_lot_scores[mod],
                threshold,
                sample_excursion_start,
                mod,
                self.output_dir / f"temporal_{mod}_{sample_lot_id}.{ext}",
            )
            
        bundle.saved_files["pr_curve"] = self.stage3.plot_pr_comparison(
            pr_curves, self.output_dir / f"pr_comparison.{ext}"
        )
        bundle.saved_files.update(self.stage4.export_tables(sweep_results, self.output_dir))
        bundle.saved_files["snr_sensitivity"] = self.stage4.plot_snr_sensitivity(
            sweep_results,
            sweep_plot_difficulty,
            self.output_dir / f"snr_sensitivity_{sweep_plot_difficulty}.{ext}",
        )
        return bundle


if __name__ == "__main__":
    # Standalone smoke test generating all 4 visuals + tables with mock data
    out = Path(__file__).resolve().parent / "output"
    pipe = ReportingPipeline(out)

    raw_cm = np.array([
        [180, 5, 4, 2],
        [6, 75, 3, 1],
        [5, 2, 48, 3],
        [3, 1, 4, 62],
    ])
    norm_cm = raw_cm / raw_cm.sum(axis=1, keepdims=True)

    rng = np.random.default_rng(7)
    lot_scores = np.concatenate([
        rng.uniform(0.05, 0.22, 10),
        np.linspace(0.28, 0.94, 15) + rng.normal(0, 0.04, 15),
    ])
    lot_scores = np.clip(lot_scores, 0.0, 1.0).tolist()

    y_bin = np.array([0] * 200 + [1] * 50)
    pr_curves = {
        "MLP Baseline": (y_bin, np.clip(y_bin * 0.45 + rng.uniform(0.0, 0.55, 250), 0, 1)),
        "Supervised GRU": (y_bin, np.clip(y_bin * 0.65 + rng.uniform(0.0, 0.38, 250), 0, 1)),
        "Transformer-GRU AE": (y_bin, np.clip(y_bin * 0.72 + rng.uniform(0.0, 0.30, 250), 0, 1)),
    }

    sweep = [
        SweepCellResult("mlp_baseline", "hard", 0.3, 0.42, 0.05, 0.14, 0.02, 0.46, 0.51, 7.2),
        SweepCellResult("mlp_baseline", "hard", 0.6, 0.58, 0.04, 0.09, 0.02, 0.61, 0.66, 5.4),
        SweepCellResult("mlp_baseline", "hard", 0.9, 0.71, 0.03, 0.06, 0.01, 0.73, 0.77, 3.8),
        SweepCellResult("gru", "hard", 0.3, 0.68, 0.04, 0.08, 0.02, 0.71, 0.76, 4.1),
        SweepCellResult("gru", "hard", 0.6, 0.84, 0.03, 0.04, 0.01, 0.85, 0.89, 2.5),
        SweepCellResult("gru", "hard", 0.9, 0.92, 0.02, 0.02, 0.01, 0.93, 0.95, 1.4),
        SweepCellResult("transformer_gru_ae", "hard", 0.3, 0.74, 0.03, 0.06, 0.01, 0.76, 0.81, 3.3),
        SweepCellResult("transformer_gru_ae", "hard", 0.6, 0.88, 0.02, 0.03, 0.01, 0.89, 0.92, 1.9),
        SweepCellResult("transformer_gru_ae", "hard", 0.9, 0.95, 0.01, 0.01, 0.01, 0.95, 0.97, 1.1),
    ]

    bundle = pipe.generate_full_report(
        model_name=["transformer_gru_ae"],
        raw_cm={"transformer_gru_ae": raw_cm},
        norm_cm={"transformer_gru_ae": norm_cm},
        sample_lot_id="LOT_0042",
        sample_lot_scores={"transformer_gru_ae": lot_scores},
        sample_excursion_start=10,
        threshold=0.50,
        pr_curves=pr_curves,
        sweep_results=sweep,
    )
    print(f"Generated report bundle in: {bundle.output_dir}")
    for key, path in bundle.saved_files.items():
        print(f"  {key:20s} -> {path.name}")