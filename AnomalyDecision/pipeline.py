from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch.nn as nn

from AnomalyDecision.schemas import (
    DispositionClass,
    EvaluationReport,
    FEATURE_NAMES,
    LotRecord,
    ModelConfig,
    TrainConfig,
)
from AnomalyDecision.rnnDataset import FeatureScaler, build_dataloader
from AnomalyDecision.rnnDataloader import build_model
from AnomalyDecision.rnnTrainer import Stage3Trainer
from AnomalyDecision.rnnEval import Stage4Evaluator


class DecisionEnginePipeline:
    """Orchestrates Stages 1–4 of the Sequence Decision Layer."""

    def __init__(
        self,
        model_cfg: ModelConfig | None = None,
        train_cfg: TrainConfig | None = None,
        harmful_threshold: float = 0.5,
    ) -> None:
        self.model_cfg = model_cfg or ModelConfig()
        self.train_cfg = train_cfg or TrainConfig()
        self.harmful_threshold = harmful_threshold

        self.scaler = FeatureScaler()
        self.model: nn.Module = build_model(self.model_cfg)
        self.trainer = Stage3Trainer(self.model_cfg, self.train_cfg)
        self.evaluator = Stage4Evaluator(self.trainer.device, harmful_threshold)

    def fit_and_evaluate(
        self,
        train_lots: List[LotRecord],
        val_lots: List[LotRecord],
        test_lots: List[LotRecord],
    ) -> Tuple[Dict[str, List[float]], EvaluationReport]:
        # Stage 1: Leak-free scaling & DataLoaders
        self.scaler.fit(train_lots)
        tr_scaled = self.scaler.transform(train_lots)
        va_scaled = self.scaler.transform(val_lots)
        te_scaled = self.scaler.transform(test_lots)

        train_loader = build_dataloader(tr_scaled, self.train_cfg.batch_size, shuffle=True)
        val_loader = build_dataloader(va_scaled, self.train_cfg.batch_size, shuffle=False)

        # Stage 3: Train model
        history = self.trainer.fit(self.model, train_loader, val_loader, tr_scaled)

        # Stage 4: Evaluate on held-out test lots
        report = self.evaluator.evaluate(self.model, te_scaled, self.model_cfg.model_type)
        return history, report


def _make_dummy_lots(n_lots: int = 40, seq_len: int = 25, seed: int = 0) -> List[LotRecord]:
    """Quick synthetic smoke test mimicking healthy lots vs HARD-mode sparse excursions."""
    rng = np.random.default_rng(seed)
    lots: List[LotRecord] = []
    for i in range(n_lots):
        feats = rng.normal(0.0, 0.4, (seq_len, len(FEATURE_NAMES))).astype(np.float32)
        labels = np.zeros(seq_len, dtype=np.int64)
        start_idx = None

        if i % 2 == 1:  # Inject a sparse HARD-mode excursion starting mid-lot
            start_idx = int(rng.integers(6, 14))
            labels[start_idx:] = int(DispositionClass.HARMFUL_EXCURSION)
            for t in range(start_idx, seq_len):
                if rng.random() < 0.35:  # Sparse shaving signal (eccentricity + intensity spike)
                    feats[t, 9] += 2.5   # process_active_max_eccentricity
                    feats[t, 10] += 2.5  # process_active_max_intensity

        lots.append(LotRecord(f"LOT_{i:03d}", feats, labels, excursion_start_idx=start_idx))
    return lots


if __name__ == "__main__":
    lots = _make_dummy_lots(n_lots=60, seq_len=25, seed=42)
    train_lots, val_lots, test_lots = lots[:36], lots[36:48], lots[48:]

    for mtype in ("mlp_baseline", "gru", "lstm", "ccnn_gru", "transformer_gru_ae"):
        pipe = DecisionEnginePipeline(
            model_cfg=ModelConfig(model_type=mtype),
            train_cfg=TrainConfig(epochs=20, batch_size=8),
        )
        _, report = pipe.fit_and_evaluate(train_lots, val_lots, test_lots)
        print(
            f"[{mtype:18s}] Recall={report.harmful_recall:.2f} | "
            f"FAR={report.false_alarm_rate:.2f} | PR-AUC={report.pr_auc:.3f} | "
            f"Avg TTD={report.avg_ttd_trays} trays"
        )