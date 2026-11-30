from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix

from AnomalyDecision.schemas import DispositionClass, EvaluationReport, LotRecord


class Stage4Evaluator:
    """Computes normalized confusion matrices, PR-AUC, FAR, and Time-to-Detection (TTD)."""

    def __init__(self, device: torch.device, harmful_threshold: float = 0.5) -> None:
        self.device = device
        self.harmful_threshold = harmful_threshold

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        test_lots: List[LotRecord],
        model_type: str,
    ) -> EvaluationReport:
        model.eval()
        model.to(self.device)

        y_true_all: List[int] = []
        y_pred_all: List[int] = []
        p_harmful_all: List[float] = []
        per_lot_scores: Dict[str, List[float]] = {}

        ttd_values: List[int] = []
        total_excursion_lots = 0

        for lot in test_lots:
            x = torch.from_numpy(lot.features).float().unsqueeze(0).to(self.device)
            mask = torch.ones((1, len(lot.features)), dtype=torch.bool, device=self.device)
            logits, _ = model(x, mask)
            probs = torch.softmax(logits.squeeze(0), dim=-1).cpu().numpy()

            preds = probs.argmax(axis=-1)
            p_harmful = probs[:, int(DispositionClass.HARMFUL_EXCURSION)]

            y_true_all.extend(lot.labels.tolist())
            y_pred_all.extend(preds.tolist())
            p_harmful_all.extend(p_harmful.tolist())
            per_lot_scores[lot.lot_id] = [float(p) for p in p_harmful]

            # Time-to-Detection (TTD) on lots with a known excursion onset
            if lot.excursion_start_idx is not None:
                total_excursion_lots += 1
                alarms = np.where(p_harmful[lot.excursion_start_idx :] >= self.harmful_threshold)[0]
                if alarms.size > 0:
                    ttd_values.append(int(alarms[0]))

        y_true = np.array(y_true_all)
        y_pred = np.array(y_pred_all)
        p_harm = np.array(p_harmful_all)

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(DispositionClass))))
        row_sums = cm.sum(axis=1, keepdims=True)
        norm_cm = np.divide(cm.astype(np.float32), np.where(row_sums == 0, 1, row_sums))

        # Binary harmful metrics at operating threshold
        true_harm = (y_true == int(DispositionClass.HARMFUL_EXCURSION))
        pred_harm = (p_harm >= self.harmful_threshold)

        tp = int(np.sum(true_harm & pred_harm))
        fp = int(np.sum((~true_harm) & pred_harm))
        fn = int(np.sum(true_harm & (~pred_harm)))
        tn = int(np.sum((~true_harm) & (~pred_harm)))

        recall = tp / max(1, tp + fn)
        precision = tp / max(1, tp + fp)
        f1 = 2 * precision * recall / max(1e-6, precision + recall)
        far = fp / max(1, fp + tn)
        pr_auc = float(average_precision_score(true_harm.astype(int), p_harm)) if true_harm.any() else 0.0

        return EvaluationReport(
            model_type=model_type,
            threshold=self.harmful_threshold,
            confusion_matrix=cm,
            normalized_cm=norm_cm,
            harmful_recall=recall,
            harmful_precision=precision,
            harmful_f1=f1,
            false_alarm_rate=far,
            pr_auc=pr_auc,
            avg_ttd_trays=float(np.mean(ttd_values)) if ttd_values else None,
            detected_excursion_lots=len(ttd_values),
            total_excursion_lots=total_excursion_lots,
            per_lot_scores=per_lot_scores,
        )