#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feedforward controller blocks used as recurrent-free baselines.

The refactor keeps a plain MLP option inside the same train/test/simulator
pipeline so recurrent and non-recurrent controllers can be compared without
maintaining a separate code path.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def _activation(name: str) -> type[nn.Module]:
    """Map a config string to the corresponding PyTorch activation class."""
    name = name.lower()
    if name == "relu":
        return nn.ReLU
    if name == "tanh":
        return nn.Tanh
    if name == "gelu":
        return nn.GELU
    if name == "mish":
        return nn.Mish
    if name == "silu":
        return nn.SiLU
    raise ValueError(f"Unsupported feedforward activation '{name}'.")


class FeedForwardSequenceController(nn.Module):
    """
    MLP controller applied independently to every sample or timestep.

    Supported input shapes:
        Rank 2: (batch, features)
        Rank 3: (batch, sequence, features)
        Rank 4: (batch, sequence, history, features)

    Returns:
        Rank 2 input -> (batch, output_dim)
        Rank 3/4 input -> (batch, sequence, output_dim)

    The `(output, hidden_state)` return contract is preserved.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers: Sequence[int],
        activation: str = "relu",
        clamp_output: bool = False,
    ) -> None:
        super().__init__()

        if not hidden_layers:
            raise ValueError(
                "hidden_layers must contain at least one entry."
            )

        activation_cls = _activation(activation)

        layers: list[nn.Module] = []
        prev_dim = input_dim

        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(activation_cls())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        if clamp_output:
            layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        hx=None,
        timespans=None,
    ):
        if x.ndim == 2:
            # Flattened MLP input:
            # (batch, features) -> (batch, output_dim)
            y = self.network(x)
            return y, None

        if x.ndim == 4:
            # Assuming:
            # (batch, sequence, history, features)
            #
            # Keep only the latest history timestep.
            x = x[:, :, -1, :]

        if x.ndim == 3:
            # Sequence input:
            # (batch, sequence, features)
            batch_size, seq_len, feat_dim = x.shape

            if feat_dim != self.network[0].in_features:
                raise ValueError(
                    f"Expected {self.network[0].in_features} input features, "
                    f"but received {feat_dim}. Input shape: {tuple(x.shape)}"
                )

            y = self.network(
                x.reshape(batch_size * seq_len, feat_dim)
            )

            y = y.reshape(batch_size, seq_len, -1)
            return y, None
        

__all__ = ["FeedForwardSequenceController"]
