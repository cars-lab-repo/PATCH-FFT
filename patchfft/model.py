"""PatchFFT model: a patch-based Transformer encoder over 1-D spectra.

The classifier operates on the rFFT log-magnitude spectrum of a power trace
(produced by :mod:`patchfft.data`). The spectrum is split into non-overlapping
patches, each patch is linearly projected to a token, sinusoidal positional
encodings are added, a learned ``CLS`` token is prepended, and a standard
Transformer encoder produces the final ``CLS`` representation used for binary
classification (Trojan present vs. absent).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_positional_encoding(length: int, d_model: int, device: torch.device) -> torch.Tensor:
    """Standard fixed sinusoidal positional encodings of shape ``[length, d_model]``."""
    pe = torch.zeros(length, d_model, device=device)
    position = torch.arange(0, length, dtype=torch.float, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device).float() * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class PatchFFTClassifier(nn.Module):
    """Patch Transformer classifier for 1-D (frequency- or time-domain) signals.

    Parameters
    ----------
    d_model, nhead, num_layers, dim_ff, dropout:
        Standard Transformer encoder hyper-parameters.
    patch_size:
        Number of consecutive samples grouped into one token. The input length
        is right-padded with zeros to a multiple of ``patch_size``.
    num_classes:
        Number of output classes (2 for Trojan / no-Trojan).
    """

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_ff: int = 256,
        patch_size: int = 16,
        dropout: float = 0.1,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        # Defined here (not lazily) so the parameter name matches saved checkpoints
        # and state_dict loading is exact.
        self.patch_proj = nn.Linear(patch_size, d_model, bias=False)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 1, T] -> [B, Np, patch_size] with zero right-padding as needed."""
        B, C, T = x.shape
        ps = self.patch_size
        pad_len = (ps - (T % ps)) % ps
        if pad_len > 0:
            x = torch.nn.functional.pad(x, (0, pad_len))
            T = T + pad_len
        return x.view(B, C, T // ps, ps).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ``[B, 1, T]`` -> logits ``[B, num_classes]``."""
        B = x.size(0)
        patches = self._patchify(x)                       # [B, Np, ps]
        Np = patches.size(1)
        tokens = self.patch_proj(patches)                 # [B, Np, d_model]

        pe = sinusoidal_positional_encoding(Np, self.d_model, x.device).unsqueeze(0)
        tokens = tokens + pe

        cls = self.cls_token.expand(B, -1, -1)            # [B, 1, d_model]
        seq = torch.cat([cls, tokens], dim=1)             # [B, 1 + Np, d_model]

        enc = self.norm(self.encoder(seq))
        return self.head(enc[:, 0, :])                    # CLS token -> logits

    @classmethod
    def from_checkpoint(cls, ckpt: dict, device: torch.device) -> "PatchFFTClassifier":
        """Rebuild a model from a checkpoint dict saved by ``train.py``."""
        cfg = ckpt.get("config", {})
        model = cls(
            d_model=cfg.get("d_model", 128),
            nhead=cfg.get("nhead", 8),
            num_layers=cfg.get("num_layers", 4),
            dim_ff=cfg.get("dim_ff", 256),
            patch_size=cfg.get("patch_size", 16),
            dropout=cfg.get("dropout", 0.1),
        ).to(device)
        model.load_state_dict(ckpt["model"])
        return model
