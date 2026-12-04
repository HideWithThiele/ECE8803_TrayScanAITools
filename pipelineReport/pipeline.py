from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pipelineReport.schemas import PlotStyleConfig, ReportBundle, SweepCellResult
from pipelineReport.confusionMatrix import Stage1ConfusionPlotter
from pipelineReport.temporalPlotter import Stage2TemporalPlotter
from pipelineReport.curverPlotter import Stage3CurvePlotter
from pipelineReport.sweepReport import Stage4SweepReporter
from pipelineReport.robustnessPlots import Stage5RobustnessPlotter


class ReportingPipeline:
    """Orchestrates Stages 1–5 of the Evaluation & Reporting Visuals engine."""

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
        self.stage5 = Stage5RobustnessPlotter(self.style)

    def generate_robustness_report(
        self,
        robustness: Dict,
        example_camera_quality: Optional[float] = None,
    ) -> ReportBundle:
        """
        Low-data learning curves, noise-robustness charts, and harmful-class summaries.
        robustness keys: learning_curve, noise, harmful, pooled_pr (each keyed by model name).
        """
        ext = self.style.save_format
        bundle = ReportBundle(output_dir=self.output_dir)

        if robustness.get("learning_curve"):
            bundle.saved_files["learning_curve"] = self.stage5.plot_learning_curve(
                robustness["learning_curve"], self.output_dir / f"learning_curve.{ext}"
            )

        noise = robustness.get("noise") or {}
        if noise:
            bundle.saved_files["noise_robustness"] = self.stage5.plot_noise_bars(
                noise, self.output_dir / f"noise_robustness.{ext}"
            )
            for model, per_q in noise.items():
                cms = {q: v for q, v in per_q.items() if "cm_norm" in v}
                if cms:
                    bundle.saved_files[f"cm_clean_vs_noisy_{model}"] = self.stage5.plot_noise_confusion(
                        model,
                        {q: {"norm": v["cm_norm"], "raw": v["cm_raw"]} for q, v in cms.items()},
                        self.output_dir / f"cm_clean_vs_noisy_{model}.{ext}",
                    )

        harmful = robustness.get("harmful") or {}
        if harmful:
            bundle.saved_files["harmful_class_summary"] = self.stage5.plot_harmful_summary(
                harmful, self.output_dir / f"harmful_class_summary.{ext}"
            )
        if robustness.get("pooled_pr"):
            bundle.saved_files["pr_harmful_pooled"] = self.stage3.plot_pr_comparison(
                robustness["pooled_pr"],
                self.output_dir / f"pr_harmful_pooled.{ext}",
                title="Harmful Excursion PR Curve — All Cells Pooled",
            )

        if example_camera_quality is not None:
            from pipelineReport.trayExample import render_compact_fm_example

            bundle.saved_files["compact_fm_example"] = render_compact_fm_example(
                self.output_dir / f"compact_fm_example.{ext}",
                camera_quality=example_camera_quality,
                style=self.style,
            )
        return bundle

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
        label: Optional[str] = None,
    ) -> ReportBundle:
        ext = self.style.save_format
        bundle = ReportBundle(output_dir=self.output_dir)
        suffix = f"_{label}" if label else ""

        if isinstance(model_name, str):
            raise TypeError("model_name must be a list of model names, not a single string.")

        for mod in model_name:
            bundle.saved_files[f"confusion_matrix_{mod}{suffix}"] = self.stage1.plot(
                raw_cm[mod], norm_cm[mod], f"{mod} ({label})" if label else mod,
                self.output_dir / f"cm_{mod}{suffix}.{ext}",
            )
            bundle.saved_files[f"temporal_excursion_{mod}{suffix}"] = self.stage2.plot(
                sample_lot_id,
                sample_lot_scores[mod],
                threshold,
                sample_excursion_start,
                mod,
                self.output_dir / f"temporal_{mod}_{sample_lot_id}.{ext}",
            )

        bundle.saved_files[f"pr_curve{suffix}"] = self.stage3.plot_pr_comparison(
            pr_curves,
            self.output_dir / f"pr_comparison{suffix}.{ext}",
            title=(
                f"Precision-Recall Curve — Harmful Excursion Detection ({label.capitalize()})"
                if label else "Precision-Recall Curve — Harmful Excursion Detection"
            ),
        )
        bundle.saved_files.update(self.stage4.export_tables(sweep_results, self.output_dir))
        bundle.saved_files[f"snr_sensitivity_{sweep_plot_difficulty}"] = self.stage4.plot_snr_sensitivity(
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