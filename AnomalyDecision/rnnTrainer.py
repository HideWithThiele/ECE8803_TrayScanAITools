from __future__ import annotations

import copy
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from AnomalyDecision.schemas import LotRecord, ModelConfig, TrainConfig
from AnomalyDecision.rnnDataset import IGNORE_INDEX


class Stage3Trainer:
    """Trains sequence models with class-weighted CE loss, optional AE MSE, and early stopping."""

    def __init__(self, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.device = self._resolve_device(train_cfg.device)

    def fit(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        train_lots: List[LotRecord],
    ) -> Dict[str, List[float]]:
        torch.manual_seed(self.train_cfg.seed)
        model.to(self.device)

        class_weights = self._compute_class_weights(train_lots).to(self.device)
        ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.train_cfg.lr,
            weight_decay=self.train_cfg.weight_decay,
        )

        best_val_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        patience_counter = 0
        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

        for _ in range(self.train_cfg.epochs):
            train_loss = self._run_epoch(model, train_loader, ce_loss_fn, optimizer)
            val_loss = self._run_epoch(model, val_loader, ce_loss_fn, optimizer=None)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.train_cfg.patience:
                    break

        model.load_state_dict(best_state)
        return history

    def _run_epoch(
        self,
        model: nn.Module,
        loader: DataLoader,
        ce_loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer | None,
    ) -> float:
        is_train = optimizer is not None
        model.train() if is_train else model.eval()
        total_loss = 0.0
        steps = 0

        with torch.set_grad_enabled(is_train):
            for x, y, mask in loader:
                x, y, mask = x.to(self.device), y.to(self.device), mask.to(self.device)
                logits, recon = model(x, mask)

                ce = ce_loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss = ce

                if recon is not None:
                    mask_f = mask.unsqueeze(-1).float()
                    mse = ((recon - x) ** 2 * mask_f).sum() / mask_f.sum().clamp_min(1.0)
                    loss = ce + self.model_cfg.ae_loss_weight * mse

                if is_train:
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), self.train_cfg.grad_clip)
                    optimizer.step()

                total_loss += float(loss.item())
                steps += 1

        return total_loss / max(1, steps)

    def _compute_class_weights(self, lots: List[LotRecord]) -> torch.Tensor:
        all_y = np.concatenate([lot.labels for lot in lots])
        counts = np.bincount(all_y, minlength=self.model_cfg.num_classes).astype(np.float32)
        counts = np.where(counts == 0, 1.0, counts)
        weights = counts.sum() / (self.model_cfg.num_classes * counts)

        harmful_boost = getattr(self.train_cfg, "harmful_class_boost", 1.0)
        if len(weights) > 3:
            weights[3] *= harmful_boost

        return torch.tensor(weights, dtype=torch.float32)

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        if device_str == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_str)