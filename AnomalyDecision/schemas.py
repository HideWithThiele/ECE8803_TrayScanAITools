from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np


# Exact feature ordering from DefectEngine.schemas.TrayInspectionResult.to_tray_feature_vector()
FEATURE_NAMES = [
    "mean_warpage_mag",
    "media_bump_contrast",
    "missing_die_count",
    "shifted_die_count",
    "max_die_shift_px",
    "incoming_defect_count",
    "process_active_defect_count",
    "process_street_defect_count",
    "process_active_total_area",
    "process_active_max_eccentricity",
    "process_active_max_intensity",
    "process_active_max_contrast",
    "process_active_mean_gradient",
    "process_active_max_signed_diff",
    "process_active_min_signed_diff",
    "reg_confidence",
    "process_active_min_intensity",
    "process_active_min_contrast",
    "process_active_max_pos_contrast",
    "process_active_min_solidity",
    "process_active_max_aspect_ratio",
    "process_bond_pad_count",
    "process_street_total_area",
]

class DispositionClass(IntEnum):
    CLEAN = 0
    INCOMING_ONLY = 1
    BENIGN_ANOMALY = 2
    HARMFUL_EXCURSION = 3


@dataclass
class ModelConfig:
    model_type: str = "gru"          # "gru", "lstm", "ccnn_gru", "transformer_gru_ae", or "mlp_baseline"
    input_dim: int = len(FEATURE_NAMES)
    hidden_dim: int = 64
    num_layers: int = 2
    num_classes: int = len(DispositionClass)
    dropout: float = 0.2
    # Causal CNN-GRU specific parameters
    conv_channels: int = 32
    kernel_size: int = 3
    # Transformer-GRU Autoencoder specific parameters
    nhead: int = 2
    latent_dim: int = 16
    ae_loss_weight: float = 0.3      # Weight on reconstruction MSE vs classification CE


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"             # "auto", "cuda", or "cpu"
    harmful_class_boost: float = 1.5


@dataclass
class LotRecord:
    """One sequential lot of trays (T timesteps x len(FEATURE_NAMES) features)."""
    lot_id: str
    features: np.ndarray             # Shape: (T, len(FEATURE_NAMES)), float32
    labels: np.ndarray               # Shape: (T,), int64 (DispositionClass values)
    excursion_start_idx: Optional[int] = None  # First tray where harmful excursion begins
    # Ground truth: True where the tray is harmful solely because of compact (low aspect ratio) foreign material
    compact_fm: Optional[np.ndarray] = None    # Shape: (T,), bool


@dataclass
class EvaluationReport:
    model_type: str
    threshold: float
    confusion_matrix: np.ndarray           # Raw 4x4 counts
    normalized_cm: np.ndarray              # Row-normalized 4x4
    harmful_recall: float
    harmful_precision: float
    harmful_f1: float
    false_alarm_rate: float                # FAR on non-harmful trays
    pr_auc: float
    avg_ttd_trays: Optional[float]         # Mean trays to detect after excursion_start_idx
    detected_excursion_lots: int
    total_excursion_lots: int
    per_lot_scores: Dict[str, List[float]] = field(default_factory=dict)