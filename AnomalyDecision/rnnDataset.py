from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from AnomalyDecision.schemas import LotRecord

IGNORE_INDEX = -100


class FeatureScaler:
    """Z-score scaler fit strictly on training lots to prevent data leakage."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, lots: List[LotRecord]) -> "FeatureScaler":
        stacked = np.concatenate([lot.features for lot in lots], axis=0)
        self.mean_ = stacked.mean(axis=0).astype(np.float32)
        self.std_ = np.where(stacked.std(axis=0) < 1e-6, 1.0, stacked.std(axis=0)).astype(np.float32)
        return self

    def transform(self, lots: List[LotRecord]) -> List[LotRecord]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("FeatureScaler must be fit before calling transform().")
        scaled: List[LotRecord] = []
        for lot in lots:
            x = (lot.features.astype(np.float32) - self.mean_) / self.std_
            scaled.append(
                LotRecord(
                    lot_id=lot.lot_id,
                    features=x,
                    labels=lot.labels.astype(np.int64),
                    excursion_start_idx=lot.excursion_start_idx,
                    compact_fm=lot.compact_fm,
                )
            )
        return scaled


class LotSequenceDataset(Dataset):
    def __init__(self, lots: List[LotRecord]) -> None:
        self.lots = lots

    def __len__(self) -> int:
        return len(self.lots)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        lot = self.lots[idx]
        return (
            torch.from_numpy(lot.features).float(),
            torch.from_numpy(lot.labels).long(),
            len(lot.features),
        )


def collate_lots(
    batch: List[Tuple[torch.Tensor, torch.Tensor, int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pads variable-length lots into (B, T_max, F), (B, T_max), and valid mask (B, T_max)."""
    xs, ys, lengths = zip(*batch)
    x_pad = pad_sequence(list(xs), batch_first=True, padding_value=0.0)
    y_pad = pad_sequence(list(ys), batch_first=True, padding_value=IGNORE_INDEX)

    max_len = x_pad.size(1)
    mask = torch.zeros((len(lengths), max_len), dtype=torch.bool)
    for i, length in enumerate(lengths):
        mask[i, :length] = True

    return x_pad, y_pad, mask


def build_dataloader(lots: List[LotRecord], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        LotSequenceDataset(lots),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_lots,
    )