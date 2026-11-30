from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


CLASS_LABELS: Tuple[str, ...] = (
    "Clean",
    "Incoming Only",
    "Benign Anomaly",
    "Harmful Excursion",
)


@dataclass
class PlotStyleConfig:
    """Global styling for publication-ready Matplotlib figures."""
    dpi: int = 300
    font_size: int = 10
    title_size: int = 12
    cmap_cm: str = "Blues"
    save_format: str = "png"


@dataclass
class SweepCellResult:
    """Aggregated metrics for one (Model, Difficulty, Camera Quality) test cell."""
    model_type: str
    difficulty: str              # "easy", "medium", "hard"
    camera_quality: float        # e.g., 0.9, 0.6, 0.3
    recall_mean: float
    recall_std: float = 0.0
    far_mean: float = 0.0
    far_std: float = 0.0
    f1_mean: float = 0.0
    pr_auc_mean: float = 0.0
    avg_ttd_trays: Optional[float] = None


@dataclass
class ReportBundle:
    """Paths to all generated figures and summary tables."""
    output_dir: Path
    saved_files: Dict[str, Path] = field(default_factory=dict)