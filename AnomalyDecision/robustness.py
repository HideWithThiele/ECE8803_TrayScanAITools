from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from AnomalyDecision.schemas import DispositionClass, EvaluationReport, LotRecord


def macro_f1_from_cm(cm: np.ndarray) -> float:
    """4-class Macro-F1 computed directly from a confusion matrix."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    return float(np.mean(np.where(denom > 0, (2.0 * tp) / denom, 0.0)))


def _group_key(lot: LotRecord) -> tuple:
    """(cell prefix, lot type) parsed from LOT_<difficulty>_q<quality>_<idx>."""
    prefix, idx = lot.lot_id.rsplit("_", 1)
    return prefix, int(idx) % 3


def stratified_order(lots: Sequence[LotRecord], seed: int = 0) -> List[LotRecord]:
    """
    Orders lots so that every prefix is balanced across (cell, lot type) groups and prefixes are nested.
    Taking the first n lots therefore gives a stratified subsample, and larger subsets contain smaller ones.
    """
    rng = np.random.default_rng(seed)
    groups: Dict[tuple, List[LotRecord]] = {}
    for lot in lots:
        groups.setdefault(_group_key(lot), []).append(lot)
    perms = {k: [g[i] for i in rng.permutation(len(g))] for k, g in sorted(groups.items())}

    ordered: List[LotRecord] = []
    for pos in range(max(len(g) for g in perms.values())):
        for g in perms.values():
            if pos < len(g):
                ordered.append(g[pos])
    return ordered


def subsample_lots(ordered_lots: Sequence[LotRecord], fraction: float) -> List[LotRecord]:
    n = len(ordered_lots) if fraction >= 1.0 else max(1, int(round(fraction * len(ordered_lots))))
    return list(ordered_lots[:n])


def _scores_and_labels(report: EvaluationReport, lots: Sequence[LotRecord]) -> tuple:
    scores = np.concatenate([np.asarray(report.per_lot_scores[l.lot_id], dtype=np.float32) for l in lots])
    labels = np.concatenate([l.labels for l in lots])
    return scores, labels


def pooled_pr_inputs(report: EvaluationReport, lots: Sequence[LotRecord]) -> tuple:
    scores, labels = _scores_and_labels(report, lots)
    return (labels == int(DispositionClass.HARMFUL_EXCURSION)).astype(int), scores


def class_false_alarm_rate(
    report: EvaluationReport, lots: Sequence[LotRecord], cls: DispositionClass, threshold: float
) -> Optional[float]:
    """Fraction of trays of class `cls` that raise a harmful-excursion alarm."""
    scores, labels = _scores_and_labels(report, lots)
    sel = labels == int(cls)
    return float(np.mean(scores[sel] >= threshold)) if sel.any() else None


def noise_slice_metrics(
    report: EvaluationReport, lots: Sequence[LotRecord], threshold: float
) -> Dict[str, Optional[float]]:
    return {
        "macro_f1": macro_f1_from_cm(report.confusion_matrix),
        "fpr_benign": class_false_alarm_rate(report, lots, DispositionClass.BENIGN_ANOMALY, threshold),
        "fpr_incoming": class_false_alarm_rate(report, lots, DispositionClass.INCOMING_ONLY, threshold),
    }


def harmful_metrics(
    report: EvaluationReport, lots: Sequence[LotRecord], threshold: float
) -> Dict[str, Optional[float]]:
    """Harmful-class recall/precision/PR-AUC, plus recall split by compact foreign material vs other causes."""
    scores, labels = _scores_and_labels(report, lots)
    harmful = labels == int(DispositionClass.HARMFUL_EXCURSION)
    out: Dict[str, Optional[float]] = {
        "recall": report.harmful_recall,
        "precision": report.harmful_precision,
        "f1": report.harmful_f1,
        "pr_auc": report.pr_auc,
        "compact_fm_recall": None,
        "other_harmful_recall": None,
        "compact_fm_n": 0,
    }
    if all(l.compact_fm is not None for l in lots):
        compact = np.concatenate([l.compact_fm for l in lots]).astype(bool) & harmful
        other = harmful & ~compact
        out["compact_fm_n"] = int(compact.sum())
        if compact.any():
            out["compact_fm_recall"] = float(np.mean(scores[compact] >= threshold))
        if other.any():
            out["other_harmful_recall"] = float(np.mean(scores[other] >= threshold))
    return out
