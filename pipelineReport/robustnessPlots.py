from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pipelineReport.schemas import CLASS_LABELS, PlotStyleConfig

_PALETTE = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#8c564b", "#17becf"]
_MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


class Stage5RobustnessPlotter:
    """Learning curves, noise-robustness charts, and harmful-class summaries across models."""

    def __init__(self, style: PlotStyleConfig) -> None:
        self.style = style

    def _save(self, fig: plt.Figure, save_path: Path) -> Path:
        fig.tight_layout()
        fig.savefig(save_path, dpi=self.style.dpi, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def plot_learning_curve(
        self, curves: Dict[str, List[Tuple[float, int, float, float]]], save_path: Path
    ) -> Path:
        """curves: model -> [(train_fraction, n_train_lots, macro_f1_mean, macro_f1_std), ...]"""
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        tick_lots: Dict[int, float] = {}
        for i, (model, pts) in enumerate(curves.items()):
            if not pts:
                continue
            pts = sorted(pts)
            n = np.array([p[1] for p in pts])
            mean = np.array([p[2] for p in pts])
            std = np.array([p[3] for p in pts])
            color = _PALETTE[i % len(_PALETTE)]
            ax.plot(n, mean, marker=_MARKERS[i % len(_MARKERS)], linewidth=2.0, color=color, label=model)
            if np.any(std > 0):
                ax.fill_between(n, mean - std, mean + std, color=color, alpha=0.15)
            tick_lots.update({int(p[1]): p[0] for p in pts})

        ticks = sorted(tick_lots)
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{n}\n({tick_lots[n]:.0%})" for n in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Training Lots (fraction of full training set)")
        ax.set_ylabel("Macro-F1 (4-class, shared test set)")
        ax.set_title("Learning Curve — Low-Data Regime (WIP / NPI)", fontsize=self.style.title_size)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", frameon=True, fontsize=self.style.font_size - 1)
        return self._save(fig, save_path)

    def plot_noise_bars(
        self, noise: Dict[str, Dict[float, Dict[str, float]]], save_path: Path
    ) -> Path:
        """noise: model -> camera_quality -> {macro_f1, fpr_benign, fpr_incoming, ...}"""
        models = list(noise)
        qualities = sorted({q for m in noise.values() for q in m}, reverse=True)  # cleanest first
        panels = [
            ("macro_f1", "Macro-F1 (higher is better)"),
            ("fpr_benign", "False-Alarm Rate on Benign Trays (lower is better)"),
            ("fpr_incoming", "False-Alarm Rate on Incoming-Only Trays (lower is better)"),
        ]
        shades = plt.cm.viridis(np.linspace(0.85, 0.15, max(1, len(qualities))))
        width = 0.8 / max(1, len(qualities))

        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.0), sharey=False)
        for ax, (key, title) in zip(axes, panels):
            vals_all = []
            for j, q in enumerate(qualities):
                vals = [noise[m].get(q, {}).get(key, np.nan) for m in models]
                vals_all.extend(vals)
                x = np.arange(len(models)) + (j - (len(qualities) - 1) / 2) * width
                label = f"q = {q:.2f}" + (" (clean)" if j == 0 else " (noisiest)" if j == len(qualities) - 1 else "")
                ax.bar(x, vals, width=width * 0.92, color=shades[j], label=label)
            ax.set_xticks(np.arange(len(models)))
            ax.set_xticklabels(models, rotation=25, ha="right")
            ax.set_title(title, fontsize=self.style.font_size)
            ax.set_ylim(0.0, 1.0)
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)
            if np.all(np.isnan(vals_all)):
                ax.text(0.5, 0.5, "No trays of this class\nin the test set", ha="center", va="center",
                        transform=ax.transAxes, fontsize=self.style.font_size, color="gray")
        axes[0].set_ylabel("Metric value")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=True,
                   fontsize=self.style.font_size - 1)
        fig.suptitle(
            "Noise Robustness — Camera Degradation, Warpage, and Harmless Defects",
            fontsize=self.style.title_size,
        )
        fig.tight_layout(rect=(0, 0.07, 1, 0.97))
        fig.savefig(save_path, dpi=self.style.dpi, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def plot_noise_confusion(
        self, model: str, per_quality: Dict[float, Dict[str, np.ndarray]], save_path: Path
    ) -> Path:
        """Side-by-side row-normalized confusion matrices for the cleanest and noisiest camera quality."""
        qualities = sorted(per_quality, reverse=True)
        picks = [qualities[0], qualities[-1]] if len(qualities) > 1 else qualities
        fig, axes = plt.subplots(1, len(picks), figsize=(6.2 * len(picks), 5.4), squeeze=False)
        n = len(CLASS_LABELS)
        im = None
        for k, (ax, q) in enumerate(zip(axes[0], picks)):
            norm, raw = per_quality[q]["norm"], per_quality[q]["raw"]
            im = ax.imshow(norm, interpolation="nearest", cmap=self.style.cmap_cm, vmin=0.0, vmax=1.0)
            ax.set(
                xticks=np.arange(n), yticks=np.arange(n),
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS if k == 0 else [],
                xlabel="Predicted Disposition",
                title=f"q = {q:.2f} ({'clean' if q == picks[0] else 'noisy'})",
            )
            if k == 0:
                ax.set_ylabel("True Disposition")
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
            for i in range(n):
                for j in range(n):
                    ax.text(
                        j, i, f"{norm[i, j] * 100:.1f}%\n(n={int(raw[i, j])})", ha="center", va="center",
                        color="white" if norm[i, j] > 0.55 else "black", fontsize=self.style.font_size - 2,
                    )
        fig.colorbar(im, ax=list(axes[0]), fraction=0.025, pad=0.03, label="Row-Normalized Recall")
        fig.suptitle(f"Clean vs. Noisy Test Sets — {model}", fontsize=self.style.title_size)
        fig.savefig(save_path, dpi=self.style.dpi, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def plot_harmful_summary(
        self, harmful: Dict[str, Dict[str, float]], save_path: Path
    ) -> Path:
        """Harmful-class recall, precision, PR-AUC, and recall isolated to compact (low aspect ratio) foreign material."""
        models = list(harmful)
        metrics = [
            ("recall", "Harmful recall (all causes)", None),
            ("compact_fm_recall", "Recall: compact foreign material", "//"),
            ("precision", "Harmful precision", None),
            ("pr_auc", "Harmful PR-AUC", None),
        ]
        metrics = [m for m in metrics if any(m[0] in harmful[mod] for mod in models)]
        width = 0.8 / len(metrics)

        fig, ax = plt.subplots(figsize=(max(7.5, 1.7 * len(models) + 3), 4.8))
        for j, (key, label, hatch) in enumerate(metrics):
            vals = [harmful[m].get(key, np.nan) for m in models]
            x = np.arange(len(models)) + (j - (len(metrics) - 1) / 2) * width
            bars = ax.bar(x, vals, width=width * 0.92, color=_PALETTE[j % len(_PALETTE)],
                          hatch=hatch, edgecolor="white" if hatch else None, label=label)
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center",
                            fontsize=self.style.font_size - 3)
        n_fm = next((int(h["compact_fm_n"]) for h in harmful.values() if h.get("compact_fm_n")), None)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels(models, rotation=25, ha="right")
        ax.set_ylim(0.0, 1.12)
        ax.set_ylabel("Metric value")
        subtitle = f" (compact-FM harmful trays in test set: {n_fm})" if n_fm else ""
        ax.set_title(f"Harmful Excursion Class — Subtle Foreign Material{subtitle}", fontsize=self.style.title_size)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=True,
                  fontsize=self.style.font_size - 2)
        return self._save(fig, save_path)
