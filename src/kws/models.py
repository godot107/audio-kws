"""Two small sequence models over the same (40 x 101) log-mel input.

- RNNClassifier: a frame-by-frame recurrent reader (GRU or LSTM, optionally bidirectional) with
  attention pooling over time, in the spirit of de Andrade et al. (2018).
- SmallCNN: a compact 2-D CNN that treats the spectrogram as an image; the usual strong baseline
  for keyword spotting.

Both normalise each mel band with statistics fitted on the training set (stored as buffers, so
they're saved with the weights).
"""
from __future__ import annotations

import torch
from torch import nn

from . import config


class _Norm(nn.Module):
    def __init__(self, n_mels):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_mels))
        self.register_buffer("std", torch.ones(n_mels))

    def forward(self, x):                      # (B, M, T)
        return (x - self.mean[:, None]) / self.std[:, None]


class RNNClassifier(nn.Module):
    def __init__(self, cell="gru", hidden=128, layers=2, bidirectional=True, dropout=0.2,
                 n_mels=config.N_MELS, n_classes=len(config.WORDS)):
        super().__init__()
        self.norm = _Norm(n_mels)
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = rnn(n_mels, hidden, layers, batch_first=True, bidirectional=bidirectional,
                       dropout=dropout if layers > 1 else 0.0)
        d = hidden * (2 if bidirectional else 1)
        self.attn = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x):                      # x: (B, M, T) log-mel
        h, _ = self.rnn(self.norm(x).transpose(1, 2))          # (B, T, d)
        w = torch.softmax(self.attn(h).squeeze(-1), dim=1)       # attention weights over time
        return self.head((w.unsqueeze(-1) * h).sum(1))

    @torch.no_grad()
    def attention(self, x):
        h, _ = self.rnn(self.norm(x).transpose(1, 2))
        return torch.softmax(self.attn(h).squeeze(-1), dim=1)


class SmallCNN(nn.Module):
    def __init__(self, width=32, dropout=0.2, n_mels=config.N_MELS, n_classes=len(config.WORDS)):
        super().__init__()
        self.norm = _Norm(n_mels)

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.body = nn.Sequential(block(1, width), block(width, 2 * width), block(2 * width, 4 * width))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(4 * width, n_classes))

    def forward(self, x):
        return self.head(self.body(self.norm(x).unsqueeze(1)))


ARCHS = {
    "gru": lambda **kw: RNNClassifier("gru", **kw),
    "lstm": lambda **kw: RNNClassifier("lstm", **kw),
    "cnn": SmallCNN,
}


def build(arch: str, **kw) -> nn.Module:
    return ARCHS[arch](**kw)


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
