"""Feature extractors feeding the liquid core.

Three conditions from the grid:
  - CNN4: the 4-layer convolutional front-end (pixel obs only)
  - MLP: small conv-free extractor on flattened pixels (intermediate condition)
  - Identity: no preprocessing; flattens pixels or passes the state vector
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _center(x: torch.Tensor, is_image: bool) -> torch.Tensor:
    # pixel obs are [0,1] with a mostly-white background; center to [-1,1]
    # so features/gradients are not dominated by the constant background
    return (x - 0.5) * 2.0 if is_image else x


class CNN4(nn.Module):
    def __init__(self, in_shape: tuple[int, ...], feat_dim: int = 32):
        super().__init__()
        c = in_shape[0]
        self.conv = nn.Sequential(
            nn.Conv2d(c, 16, 5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 5, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2), nn.ReLU(),
        )
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, *in_shape)).flatten(1).shape[1]
        self.head = nn.Linear(n_flat, feat_dim)
        # without normalization the raw features have std ~0.04 (constant
        # background dominates) and the liquid core downstream sees almost no
        # signal — BC then never escapes the predict-the-mean plateau
        self.norm = nn.LayerNorm(feat_dim)
        self.out_dim = feat_dim

    def forward(self, x):
        return self.norm(self.head(self.conv(_center(x, True)).flatten(1)))


class MLPFrontend(nn.Module):
    def __init__(self, in_shape: tuple[int, ...], feat_dim: int = 32, hidden: int = 128):
        super().__init__()
        n_in = int(np.prod(in_shape))
        self.is_image = len(in_shape) == 3
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, feat_dim)
        )
        self.norm = nn.LayerNorm(feat_dim) if self.is_image else nn.Identity()
        self.out_dim = feat_dim

    def forward(self, x):
        return self.norm(self.net(_center(x, self.is_image)))


class IdentityFrontend(nn.Module):
    def __init__(self, in_shape: tuple[int, ...]):
        super().__init__()
        self.flatten = nn.Flatten()
        self.is_image = len(in_shape) == 3
        self.out_dim = int(np.prod(in_shape))
        # parameter-free standardization for image inputs, matching the
        # LayerNorm the learned front-ends get — otherwise this condition's
        # failure could be input conditioning, not absence of convolution
        self.norm = nn.LayerNorm(self.out_dim, elementwise_affine=False) if self.is_image else nn.Identity()

    def forward(self, x):
        return self.norm(self.flatten(_center(x, self.is_image)))


def make_frontend(name: str, in_shape: tuple[int, ...], feat_dim: int = 32) -> nn.Module:
    if name == "cnn4":
        return CNN4(in_shape, feat_dim)
    if name == "mlp":
        return MLPFrontend(in_shape, feat_dim)
    if name in ("none", "direct", "identity"):
        return IdentityFrontend(in_shape)
    raise ValueError(f"unknown frontend {name!r}")
