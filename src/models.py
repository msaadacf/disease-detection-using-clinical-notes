"""
Writing neural text classifiers to be trained from level zero.

All models map token ids [B, T] with one logit per note [B].
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .data import PAD


def _masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """This would concatenate mean- and max-pooling over valid time steps. h: [B,T,D], mask: [B,T] (True = token)."""
    m = mask.unsqueeze(-1).float()
    mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
    mx = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
    return torch.cat([mean, mx], dim=-1)


class RNNClassifier(nn.Module):
    """Bidirectional GRU or LSTM with mean plus max pooling."""

    def __init__(self, vocab_size, cell="gru", emb_dim=128, hidden=128, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, 1)

    def forward(self, x, lengths):
        # Batches are length-bucketed, so padding is minimal and I'm skipping pack_padded_sequence
        # Padded positions are excluded from pooling.
        h, _ = self.rnn(self.drop(self.emb(x)))
        return self.out(self.drop(_masked_mean_max(h, x != PAD))).squeeze(-1)


class CNNClassifier(nn.Module):
    """Kim-style 1D CNN: parallel convolutions (k=3,4,5) with global max pooling."""

    def __init__(self, vocab_size, emb_dim=128, n_filters=128, kernels=(3, 4, 5), dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, n_filters, k, padding=k // 2) for k in kernels)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(n_filters * len(kernels), 1)

    def forward(self, x, lengths):
        mask = (x != PAD).unsqueeze(1)                      # [B,1,T]
        e = self.emb(x).transpose(1, 2)                     # [B,E,T]
        feats = []
        for conv in self.convs:
            h = torch.relu(conv(e))[:, :, : x.size(1)]
            feats.append(h.masked_fill(~mask, -1e4).max(2).values)
        return self.out(self.drop(torch.cat(feats, 1))).squeeze(-1)


class TransformerClassifier(nn.Module):
    """Creating a small transformer encoder (2 layers, 4 heads) with learned positions and masked mean and max pooling."""

    def __init__(self, vocab_size, max_len, d_model=128, n_heads=4, n_layers=2, ff=256, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * d_model, 1)

    def forward(self, x, lengths):
        mask = x != PAD
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = self.drop(self.emb(x) + self.pos(pos))
        h = self.norm(self.enc(h, src_key_padding_mask=~mask))
        return self.out(self.drop(_masked_mean_max(h, mask))).squeeze(-1)


NEURAL_MODELS = ["gru", "lstm", "cnn", "transformer"]


def build_model(name: str, vocab_size: int, max_len: int) -> nn.Module:
    if name in ("gru", "lstm"):
        return RNNClassifier(vocab_size, cell=name)
    if name == "cnn":
        return CNNClassifier(vocab_size)
    if name == "transformer":
        return TransformerClassifier(vocab_size, max_len)
    raise ValueError(name)
