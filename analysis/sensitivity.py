"""Exploratory local and finite-history policy sensitivities."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .models import model_output_and_hidden, unflatten_hidden


def _input_tensor(window: np.ndarray, use_sequencing: bool, device: torch.device) -> torch.Tensor:
    window = np.asarray(window, dtype=np.float32)
    values = window[None, None, :, :] if use_sequencing else window[-1:, :][None, :, :]
    return torch.tensor(values, dtype=torch.float32, device=device, requires_grad=True)


def instantaneous_action_jacobian(
    model: torch.nn.Module,
    model_input_window: np.ndarray,
    incoming_hidden_values: np.ndarray | None,
    hidden_component_sizes: list[int],
    dt: float,
    use_sequencing: bool,
    device: torch.device,
    physical_input_ranges: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Jacobian for the current observation with incoming recurrent state fixed."""
    tensor = _input_tensor(model_input_window, use_sequencing, device)
    hidden = None
    if incoming_hidden_values is not None:
        hidden = unflatten_hidden(incoming_hidden_values, hidden_component_sizes, device, model=model)
    timespan = (
        torch.tensor(dt, dtype=torch.float32, device=device).reshape(1, 1, 1)
        if getattr(model, "with_time", False) else None
    )
    prediction, _ = model_output_and_hidden(model(tensor, hx=hidden, timespans=timespan))
    action = prediction.reshape(-1, prediction.shape[-1])[-1]
    rows = []
    for motor in range(action.numel()):
        gradient = torch.autograd.grad(action[motor], tensor, retain_graph=motor + 1 < action.numel())[0]
        rows.append(gradient.reshape(-1, gradient.shape[-1])[-1])
    normalized = torch.stack(rows).detach().cpu().numpy()
    result = {"normalized_observation_jacobian": normalized}
    if physical_input_ranges is not None:
        ranges = np.asarray(physical_input_ranges, dtype=np.float64).reshape(1, -1)
        result["physical_observation_jacobian"] = normalized / np.maximum(ranges, 1e-12)
    return result


def finite_history_saliency(
    model: torch.nn.Module,
    model_input_windows: np.ndarray,
    dts: np.ndarray,
    use_sequencing: bool,
    device: torch.device,
    initial_hidden_values: np.ndarray | None = None,
    hidden_component_sizes: list[int] | None = None,
) -> np.ndarray:
    """Differentiate the final action through an unbroken recurrent unroll.

    Returns ``(lag, input_feature)`` mean absolute sensitivity, where lag zero
    is the final/current observation.  The newest element of each model history
    window is used, avoiding double-counting overlapping convolution windows.
    """
    windows = np.asarray(model_input_windows, dtype=np.float32)
    dts = np.asarray(dts, dtype=np.float32).reshape(-1)
    if len(windows) != len(dts):
        raise ValueError("model_input_windows and dts lengths differ.")
    tensors = [_input_tensor(window, use_sequencing, device) for window in windows]
    hidden = None
    if initial_hidden_values is not None:
        hidden = unflatten_hidden(initial_hidden_values, hidden_component_sizes or [], device, model=model)
    final_action = None
    for tensor, dt in zip(tensors, dts):
        timespan = (
            torch.tensor(float(dt), dtype=torch.float32, device=device).reshape(1, 1, 1)
            if getattr(model, "with_time", False) else None
        )
        prediction, hidden = model_output_and_hidden(model(tensor, hx=hidden, timespans=timespan))
        final_action = prediction.reshape(-1, prediction.shape[-1])[-1]
    if final_action is None:
        raise ValueError("At least one unroll step is required.")
    sensitivities = []
    for tensor in tensors:
        per_motor = []
        for motor in range(final_action.numel()):
            gradient = torch.autograd.grad(
                final_action[motor], tensor,
                retain_graph=True, allow_unused=True,
            )[0]
            if gradient is None:
                per_motor.append(torch.zeros(tensor.shape[-1], device=device))
            else:
                per_motor.append(gradient.reshape(-1, gradient.shape[-1])[-1])
        sensitivities.append(torch.stack(per_motor).abs().mean(dim=0))
    # Input order is oldest -> newest; output is lag 0 -> oldest.
    return torch.stack(sensitivities[::-1]).detach().cpu().numpy()


def aggregate_jacobians(jacobians: list[np.ndarray]) -> dict[str, np.ndarray]:
    values = np.asarray(jacobians, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("jacobians must stack to (samples, actions, observations).")
    return {
        "mean": np.mean(values, axis=0),
        "std": np.std(values, axis=0),
        "mean_absolute": np.mean(np.abs(values), axis=0),
    }
