# -*- coding: utf-8 -*-
"""
File: networks.py

Purpose:
    Defines standard recurrent baselines for the behavioural-cloning models.
    The CTRNN integrates a leaky continuous-time state with a fixed, configurable
    time constant and accepts one elapsed time per recurrent step.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    """
    Wrapper around PyTorch's nn.RNN for discrete-time sequence modeling.

    Performs stepwise unrolling and outputs full sequence.
    """
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        # Batch-first RNN layer
        self.rnn = nn.RNN(input_dim, hidden_dim, batch_first=True)
        # Linear projection for each time step
        self.fc = nn.Linear(hidden_dim, output_dim)

    @property
    def state_size(self):
        return self.hidden_dim

    def forward(self,
                x: torch.Tensor,
                hx: torch.Tensor = None,
                timespans: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Step through input sequence one time step at a time.

        Args:
            x: input [batch, seq_length, input_dim]
            hx: optional initial hidden state [1, batch, hidden_dim]
            timespans: unused placeholder for API consistency

        Returns:
            readout: the whole output [batch, seq_length, output_dim]
            hx: final hidden state [1, batch, hidden_dim]
        """
        batch_size, seq_len, _ = x.size()
        outputs = []
        h_state = hx
        # Unroll manually to capture hidden at each step
        for t in range(seq_len):
            # RNN expects input [batch, input_dim]
            inp = x[:, t]
            h_out, h_state = self.rnn(inp.unsqueeze(1), h_state)
            # Project hidden to output dimension
            out_t = self.fc(h_out.squeeze(1))
            outputs.append(out_t)
        # Stack outputs along time
        readout = torch.stack(outputs, dim=1)
        return readout, h_state


class RecurrentLayer(torch.nn.Module):
    """Paper Eq. (1): tau * dh/dt = -h + tanh(W_x x + W_h h + b)."""

    def __init__(self, input_dim, hidden_size, time_constant=0.1, default_dt=0.01):
        super().__init__()
        if not all(math.isfinite(value) and value > 0 for value in (time_constant, default_dt)):
            raise ValueError("CTRNN time_constant and default_dt must be positive seconds.")
        self.time_constant = float(time_constant)
        self.default_dt = float(default_dt)
        # Require retraining: old checkpoints encoded the reset-state dynamics.
        self.register_buffer("dynamics_version", torch.tensor(2, dtype=torch.int64))
        self.activation = torch.sigmoid
        self.hidden_size = hidden_size
        self.input_layer = torch.nn.Linear(input_dim, hidden_size)
        self.hidden_layer = torch.nn.Linear(hidden_size, hidden_size, bias=False)

    def recurrence_Euler(self, v_t, u_t, dt):
        # Exponential Euler integrates the leak exactly while holding the
        # input and recurrent drive fixed for this step.
        alpha = -torch.expm1(-dt / self.time_constant)
        drive = self.input_layer(u_t) + self.hidden_layer(self.activation(v_t))
        v_t = v_t + alpha * (drive - v_t)
        return self.activation(v_t), v_t

    # Normalize the expression as in the RL problem. It includes same activation,
    # same alpha and same drive point
    def recurrence(self, v_t, u_t, dt):
        # Explicit Euler for the tanh state equation, matching the local model.
        self.activation = torch.tanh
        alpha = dt / self.time_constant
        drive = self.activation(self.input_layer(u_t) + self.hidden_layer(v_t))
        v_t = v_t + alpha * (drive - v_t)
        return v_t, v_t

    def forward(self, inputs, state=None, timespans=None):
        """Process (T, B, F); return firing rates and final voltage (B, H)."""
        v_t = inputs.new_zeros((inputs.shape[1], self.hidden_size)) if state is None else state
        if v_t.shape != (inputs.shape[1], self.hidden_size):
            raise ValueError("CTRNN state must have shape (batch, hidden_size).")
        if timespans is None:
            timespans = inputs.new_full((inputs.shape[0], inputs.shape[1]), self.default_dt)
        if timespans.shape != (inputs.shape[0], inputs.shape[1]):
            raise ValueError("CTRNN timespans must have shape (steps, batch).")
        if not torch.isfinite(timespans).all() or (timespans < 0).any():
            raise ValueError("CTRNN timespans must be finite and nonnegative seconds.")
        outputs = []
        for u_t, dt_t in zip(inputs.unbind(0), timespans.unbind(0)):
            fr_t, v_t = self.recurrence(v_t, u_t, dt_t.unsqueeze(-1))
            outputs.append(fr_t)
        return torch.stack(outputs, dim=0), v_t


class CTRNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, time_constant=0.1, default_dt=0.01):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.recurrent_layer = RecurrentLayer(input_dim, hidden_dim, time_constant, default_dt)
        self.readout_layer = torch.nn.Linear(hidden_dim, output_dim)

    @property
    def state_size(self):
        return self.hidden_dim

    def forward(self, inputs, hx=None, timespans=None):
        if inputs.ndim != 3:
            raise ValueError("CTRNN inputs must have shape (batch, steps, features).")
        if timespans is not None:
            timespans = torch.as_tensor(timespans, device=inputs.device, dtype=inputs.dtype)
            if timespans.ndim == 3 and timespans.shape[-1] == 1:
                timespans = timespans[..., 0]
            if timespans.shape != inputs.shape[:2]:
                raise ValueError("CTRNN timespans must have shape (batch, steps).")
            timespans = timespans.transpose(0, 1)
        rates, next_state = self.recurrent_layer(inputs.transpose(0, 1), hx, timespans)
        return self.readout_layer(rates.transpose(0, 1)), next_state


class LegacyRecurrentLayer(torch.nn.Module):
    """Exact recurrent equations used by the pre-dynamics-v2 CT-RNN runs.

    The voltage is reset to zero on every call while the firing-rate state is
    carried between calls. Elapsed-time inputs are intentionally ignored. This
    class exists only to evaluate checkpoints trained with those equations.
    """

    def __init__(self, input_dim, hidden_size):
        super().__init__()
        self.alpha = 0.95
        self.preact_noise, self.postact_noise = 0.0, 0.0
        self.activation = torch.sigmoid
        self.hidden_size = hidden_size
        self.input_layer = torch.nn.Linear(input_dim, hidden_size)
        self.hidden_layer = torch.nn.Linear(hidden_size, hidden_size)

    def recurrence(self, fr_t, v_t, u_t):
        v_t = (1 - self.alpha) * v_t + self.alpha * (
            self.hidden_layer(fr_t) + self.input_layer(u_t)
        )
        if self.preact_noise > 0:
            epsilon = torch.randn(
                (u_t.size(0), self.hidden_size), device=u_t.device
            ) * self.preact_noise
            v_t = v_t + self.alpha * epsilon
        fr_t = self.activation(v_t)
        if self.postact_noise > 0:
            epsilon = torch.randn(
                (u_t.size(0), self.hidden_size), device=u_t.device
            ) * self.postact_noise
            fr_t = fr_t + epsilon
        return fr_t, v_t

    def forward(self, inputs, fr_t=None, timespans=None):
        del timespans  # The historical implementation did not use elapsed time.
        v_t = torch.zeros((inputs.size(1), self.hidden_size), device=inputs.device)
        if fr_t is None:
            fr_t = self.activation(v_t)
        stacked_states = []
        for u_t in inputs.unbind(0):
            fr_t, v_t = self.recurrence(fr_t, v_t, u_t)
            stacked_states.append(fr_t)
        return torch.stack(stacked_states, dim=0)


class LegacyCTRNN(torch.nn.Module):
    """Compatibility model for legacy CT-RNN checkpoints; do not train anew."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.recurrent_layer = LegacyRecurrentLayer(input_dim, hidden_dim)
        self.readout_layer = torch.nn.Linear(hidden_dim, output_dim)

    @property
    def state_size(self):
        return self.hidden_dim

    def forward(self, inputs, hx=None, timespans=None):
        if inputs.ndim != 3:
            raise ValueError("LegacyCTRNN inputs must have shape (batch, steps, features).")
        hidden_states = self.recurrent_layer(inputs.transpose(0, 1), hx, timespans)
        output = self.readout_layer(hidden_states.float()).transpose(0, 1)
        next_state = hidden_states.transpose(0, 1)[:, -1, :]
        return output, next_state



class GRU(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, batch_first=True):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.gru = torch.nn.GRU(input_dim, hidden_dim, batch_first=batch_first)
        self.readout_layer = torch.nn.Linear(hidden_dim, output_dim)

    @property
    def state_size(self):
        return self.hidden_dim
    
    def forward(self, inputs, hx=None, timespans=None):
        if hx is not None:
            hx = hx.unsqueeze(0)  # (1, batch, hidden_dim)
        hidden_states, hx = self.gru(inputs, hx)
        output = self.readout_layer(hidden_states.float())
        return output, hx[-1, :, :]


class LSTM(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, batch_first=True):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.lstm = torch.nn.LSTM(input_dim, hidden_dim, batch_first=batch_first)
        self.readout_layer = torch.nn.Linear(hidden_dim, output_dim)

    @property
    def state_size(self):
        return self.hidden_dim
    
    def forward(self, inputs, hx=None, timespans=None):
        if hx is not None:
            h_n, c_n = hx
            h_n = h_n.unsqueeze(0)  # (1, batch, hidden_dim)
            c_n = c_n.unsqueeze(0)  # (1, batch, hidden_dim)
            hx = (h_n, c_n)  
        hidden_states, (h_n, c_n) = self.lstm(inputs, hx)
        output = self.readout_layer(hidden_states.float())
        return output, (h_n[-1, :, :], c_n[-1, :, :])
