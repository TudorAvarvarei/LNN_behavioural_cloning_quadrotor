"""Non-liquid policy cores used to isolate the source of LNN behaviour.

The three baselines form a small factorial ladder:

* ``CTRNNCore``: continuous-time and recurrent, but not liquid.  Its time
  constants are learned parameters and do not depend on the input or state.
* ``RNNCore``: recurrent, but discrete-time and not liquid.
* ``MLPCore``: neither recurrent nor continuous-time.

All cores expose the same step-wise interface as :class:`LiquidCore`.  They
use the same hidden width and motor readout width so the training, evaluation,
and probing code can be shared without architecture-specific branches.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DenseCore(nn.Module):
    """Common metadata and motor projection for fully connected baselines."""

    has_wiring = False
    has_timescales = False

    def __init__(self, input_dim: int, units: int, motor_units: int, cell_type: str):
        super().__init__()
        self.input_dim = input_dim
        self.units = units
        self.state_size = units
        self.out_dim = motor_units
        self.cell_type = cell_type
        self.wiring_type = "dense"
        self.readout = nn.Linear(units, motor_units)

    def initial_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.state_size, device=device)


class CTRNNCore(_DenseCore):
    """Leaky continuous-time RNN with fixed (non-liquid) learned timescales.

    The underlying dynamics are ``dh/dt = (tanh(Wx + Uh + b) - h) / tau``.
    A stable exponential leak update is used for each environment interval.
    Unlike LTC/CfC, ``tau`` is one global learned vector: it never adapts to
    the current observation or hidden state.
    """

    has_timescales = True

    def __init__(
        self,
        input_dim: int,
        units: int = 24,
        motor_units: int = 4,
        tau_init: float = 1.0,
        min_tau: float = 0.05,
    ):
        super().__init__(input_dim, units, motor_units, "ctrnn")
        if tau_init <= min_tau:
            raise ValueError(f"tau_init must exceed min_tau ({min_tau}), got {tau_init}")
        self.input_linear = nn.Linear(input_dim, units)
        self.recurrent_linear = nn.Linear(units, units, bias=False)
        self.min_tau = float(min_tau)
        raw_tau = math.log(math.expm1(tau_init - min_tau))
        self.raw_tau = nn.Parameter(torch.full((units,), raw_tau))

    @property
    def tau(self) -> torch.Tensor:
        return self.min_tau + F.softplus(self.raw_tau)

    def step(self, x: torch.Tensor, h: torch.Tensor, ts: float = 1.0, record_tau: bool = False):
        target = torch.tanh(self.input_linear(x) + self.recurrent_linear(h))
        tau = self.tau
        alpha = -torch.expm1(-torch.as_tensor(ts, dtype=x.dtype, device=x.device) / tau)
        h_new = h + alpha * (target - h)
        recorded_tau = tau.unsqueeze(0).expand(x.shape[0], -1) if record_tau else None
        return self.readout(h_new), h_new, recorded_tau


class RNNCore(_DenseCore):
    """Standard fully connected tanh RNN baseline."""

    def __init__(self, input_dim: int, units: int = 24, motor_units: int = 4):
        super().__init__(input_dim, units, motor_units, "rnn")
        self.cell = nn.RNNCell(input_dim, units, nonlinearity="tanh")

    def step(self, x: torch.Tensor, h: torch.Tensor, ts: float = 1.0, record_tau: bool = False):
        del ts, record_tau
        h_new = self.cell(x, h)
        return self.readout(h_new), h_new, None


class GRUCore(_DenseCore):
    """Standard fully connected tanh GRU baseline."""

    def __init__(self, input_dim: int, units: int = 24, motor_units: int = 4):
        super().__init__(input_dim, units, motor_units, "gru")
        self.cell = nn.GRUCell(input_dim, units)

    def step(self, x: torch.Tensor, h: torch.Tensor, ts: float = 1.0, record_tau: bool = False):
        del ts, record_tau
        h_new = self.cell(x, h)
        return self.readout(h_new), h_new, None


class LSTMCore(_DenseCore):
    """LSTM with h/c packed into one tensor for the shared rollout interface."""

    def __init__(self, input_dim: int, units: int = 24, motor_units: int = 4):
        super().__init__(input_dim, units, motor_units, "lstm")
        self.cell = nn.LSTMCell(input_dim, units)
        self.state_size = 2 * units
        self.critic_state_size = units
        self.packed_state = True

    def critic_features(self, state):
        return state[:, :self.units]

    def step(self, x: torch.Tensor, h: torch.Tensor, ts: float = 1.0, record_tau: bool = False):
        del ts, record_tau
        hidden, memory = h.split(self.units, dim=-1)
        h_new, c_new = self.cell(x, (hidden, memory))
        return self.readout(h_new), torch.cat((h_new, c_new), dim=-1), None


class MLPCore(_DenseCore):
    """Parameter-matched feed-forward baseline with no temporal state.

    ``h_new`` is returned for the shared critic and representation probes, but
    it is recomputed solely from ``x`` on every step and never fed back.
    """

    def __init__(self, input_dim: int, units: int = 24, motor_units: int = 4):
        super().__init__(input_dim, units, motor_units, "mlp")
        self.input_linear = nn.Linear(input_dim, units)
        self.hidden_linear = nn.Linear(units, units)

    def step(self, x: torch.Tensor, h: torch.Tensor, ts: float = 1.0, record_tau: bool = False):
        del h, ts, record_tau
        h_new = torch.tanh(self.hidden_linear(torch.tanh(self.input_linear(x))))
        return self.readout(h_new), h_new, None


def make_core(
    cell_type: str,
    input_dim: int,
    units: int = 24,
    motor_units: int = 4,
    wiring_type: str = "ncp",
    seed: int = 22222,
    tau_init: float = 1.0,
    min_tau: float = 0.05,
) -> nn.Module:
    """Construct any supported core behind the common step interface."""
    if cell_type in ("cfc", "ltc"):
        # Local import avoids making the non-liquid baselines depend on ncps.
        from .liquid import LiquidCore

        return LiquidCore(
            input_dim,
            units=units,
            motor_units=motor_units,
            cell_type=cell_type,
            wiring_type=wiring_type,
            seed=seed,
        )
    if cell_type == "ctrnn":
        return CTRNNCore(input_dim, units, motor_units, tau_init=tau_init, min_tau=min_tau)
    elif cell_type == "rnn":
        return RNNCore(input_dim, units, motor_units)
    elif cell_type == "gru":
        return GRUCore(input_dim, units, motor_units)
    elif cell_type == "lstm":
        return LSTMCore(input_dim, units, motor_units)
    elif cell_type == "mlp":
        return MLPCore(input_dim, units, motor_units)
    else:
        raise ValueError(f"unknown cell {cell_type!r}; expected cfc, ltc, ctrnn, rnn, or mlp")
