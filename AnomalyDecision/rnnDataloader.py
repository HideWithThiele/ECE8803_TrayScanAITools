from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from AnomalyDecision.schemas import ModelConfig


class SupervisedGRU(nn.Module):
    """Stateful GRU sequence classifier for lot-level dispositioning."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=cfg.input_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.head = nn.Linear(cfg.hidden_dim, cfg.num_classes)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        out, _ = self.gru(x)
        logits = self.head(self.norm(out))
        return logits, None


class TransformerGRUAutoencoder(nn.Module):
    """
    Dual-Head Transformer-GRU Autoencoder:
      - GRU captures local continuity & media_age drift
      - Causal Self-Attention links sparse HARD-mode shavings across trays
      - Bottleneck splits into a Supervised Disposition Head + Reconstruction Decoder
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.encoder_gru = nn.GRU(
            input_size=cfg.input_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        attn_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=cfg.nhead,
            dim_feedforward=cfg.hidden_dim * 2,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(attn_layer, num_layers=1)
        self.to_latent = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.latent_dim),
            nn.GELU(),
        )

        # Head 1: Supervised disposition classifier (Anomalous vs Harmful)
        self.cls_head = nn.Linear(cfg.latent_dim, cfg.num_classes)

        # Head 2: Reconstruction decoder (Unsupervised anomaly score)
        self.decoder_gru = nn.GRU(
            input_size=cfg.latent_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.recon_head = nn.Linear(cfg.hidden_dim, cfg.input_dim)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.size(1)
        h, _ = self.encoder_gru(x)

        # Causal mask prevents future trays from leaking into current tray's TTD prediction
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
        )
        key_padding_mask = ~mask if mask is not None else None
        h_attn = self.transformer(h, mask=causal_mask, src_key_padding_mask=key_padding_mask)

        z = self.to_latent(h_attn)
        logits = self.cls_head(z)

        dec_out, _ = self.decoder_gru(z)
        recon = self.recon_head(dec_out)
        return logits, recon


class MLPBaseline(nn.Module):
    """Non-temporal per-tray baseline for Phase 3 ablation comparisons."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.num_classes),
        )

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self.net(x), None

class CausalCNNGRU(nn.Module):
    """Causal 1D-CNN front-end (denoises single-tray camera jitter) -> GRU."""
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.kernel_size = cfg.kernel_size
        self.conv1 = nn.Conv1d(cfg.input_dim, cfg.conv_channels, kernel_size=cfg.kernel_size)
        self.conv_norm = nn.LayerNorm(cfg.conv_channels)
        self.conv_drop = nn.Dropout(cfg.dropout)

        self.gru = nn.GRU(
            input_size=cfg.conv_channels,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.num_classes),
        )

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: (B, T, F) -> Conv1d expects (B, F, T)
        h = x.transpose(1, 2)
        # Left-pad only by (kernel_size - 1) to preserve causality & sequence length T
        h = F.pad(h, (self.kernel_size - 1, 0))
        h = F.gelu(self.conv1(h)).transpose(1, 2)  # Back to (B, T, C)
        h = self.conv_drop(self.conv_norm(h))

        gru_out, _ = self.gru(h)                   # (B, T, hidden_dim)
        return self.head(gru_out), None            # (B, T, num_classes)


class LSTMClassifier(nn.Module):
    """Causal sequence-to-sequence LSTM for separating slow wear from sudden excursions."""
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=cfg.input_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.num_classes),
        )

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: (B, T, F)
        lstm_out, _ = self.lstm(x)                 # (B, T, hidden_dim)
        return self.head(lstm_out), None           # (B, T, num_classes)


def build_model(cfg: ModelConfig) -> nn.Module:
    if cfg.model_type == "gru":
        return SupervisedGRU(cfg)
    if cfg.model_type == "transformer_gru_ae":
        return TransformerGRUAutoencoder(cfg)
    if cfg.model_type == "mlp_baseline":
        return MLPBaseline(cfg)
    if cfg.model_type == "lstm":
        return LSTMClassifier(cfg)
    if cfg.model_type == "ccnn_gru":
        return CausalCNNGRU(cfg)
    raise ValueError(f"Unknown model_type: {cfg.model_type}")