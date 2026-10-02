"""Checkpoint/config loading and recurrent-state adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from utils.config import load_yaml, resolve_checkpoint, resolve_saved_config
from utils.quadrotor_sim import build_lightning_model


def load_model_bundle(
    checkpoint: str | Path,
    project_root: Path,
    device: torch.device,
    config_path: str | Path | None = None,
) -> tuple[torch.nn.Module, dict[str, Any], Path, Path]:
    checkpoint_path = resolve_checkpoint(str(checkpoint), project_root)
    if config_path is None:
        config_file = resolve_saved_config(checkpoint_path.stem, project_root / "configs")
    else:
        config_file = Path(config_path)
        if not config_file.is_absolute():
            config_file = (project_root / config_file).resolve()
    config = load_yaml(config_file)
    model = build_lightning_model(config, str(checkpoint_path), project_root, device)
    return model, config, checkpoint_path.resolve(), config_file.resolve()


def architecture_name(config: dict[str, Any]) -> str:
    return str(config.get("model", {}).get("type", "legacy_or_unknown")).lower()


def is_recurrent(config: dict[str, Any]) -> bool:
    return architecture_name(config) not in {"mlp", "ff_mlp", "nn"}


def hidden_components(hidden: Any) -> list[torch.Tensor]:
    if hidden is None:
        return []
    if isinstance(hidden, torch.Tensor):
        return [hidden]
    if isinstance(hidden, (tuple, list)):
        result: list[torch.Tensor] = []
        for item in hidden:
            result.extend(hidden_components(item))
        return result
    raise TypeError(f"Unsupported recurrent state type: {type(hidden)!r}")


def flatten_hidden(hidden: Any) -> tuple[np.ndarray, list[int]]:
    components = hidden_components(hidden)
    sizes = [int(component.numel()) for component in components]
    if not components:
        return np.empty((0,), dtype=np.float32), sizes
    flat = torch.cat([component.detach().reshape(-1).cpu() for component in components])
    return flat.numpy().astype(np.float32, copy=False), sizes


def flatten_hidden_tensor(hidden: Any) -> torch.Tensor:
    components = hidden_components(hidden)
    if not components:
        raise ValueError("No recurrent hidden state is available.")
    return torch.cat([component.reshape(-1) for component in components])


def unflatten_hidden(
    values: np.ndarray | torch.Tensor,
    component_sizes: Iterable[int],
    device: torch.device,
    requires_grad: bool = False,
    model: torch.nn.Module | None = None,
):
    vector = torch.as_tensor(values, dtype=torch.float32, device=device).reshape(-1)
    vector = vector.clone().detach().requires_grad_(requires_grad)
    sizes = [int(size) for size in component_sizes]
    if sum(sizes) != vector.numel():
        raise ValueError(f"Hidden vector has {vector.numel()} values but component sizes sum to {sum(sizes)}.")
    components = []
    cursor = 0
    simple_rnn = bool(
        model is not None
        and architecture_name(getattr(model, "config", {})) == "simplernn"
    )
    for component_index, size in enumerate(sizes):
        shape = (1, 1, size) if simple_rnn and component_index == 0 else (1, size)
        components.append(vector[cursor:cursor + size].reshape(*shape))
        cursor += size
    if not components:
        return None
    return components[0] if len(components) == 1 else tuple(components)


def detach_hidden(hidden: Any):
    if hidden is None:
        return None
    if isinstance(hidden, torch.Tensor):
        return hidden.detach()
    if isinstance(hidden, tuple):
        return tuple(detach_hidden(item) for item in hidden)
    if isinstance(hidden, list):
        return [detach_hidden(item) for item in hidden]
    return hidden


def model_output_and_hidden(output: Any) -> tuple[torch.Tensor, Any]:
    if isinstance(output, tuple):
        return output[0], output[1]
    return output, None


def find_recurrent_core(model: torch.nn.Module) -> torch.nn.Module:
    """Return the innermost project/ncps recurrent module when discoverable."""
    core = getattr(model, "model", model)
    visited: set[int] = set()
    while id(core) not in visited:
        visited.add(id(core))
        nested = getattr(core, "rnn", None)
        if nested is None:
            break
        core = nested
    return core


def ncp_wiring_metadata(model: torch.nn.Module) -> dict[str, Any] | None:
    if architecture_name(getattr(model, "config", {})) != "ncp":
        return None
    core = find_recurrent_core(model)
    wiring = getattr(core, "wiring", getattr(core, "_wiring", None))
    if wiring is None:
        return None
    metadata: dict[str, Any] = {
        "units": int(getattr(wiring, "units", 0)),
        "output_dim": int(getattr(wiring, "output_dim", 0)),
        "synapses": int(getattr(wiring, "synapse_count", 0)),
        "sensory_synapses": int(getattr(wiring, "sensory_synapse_count", 0)),
    }
    for group in ("sensory", "inter", "command", "motor"):
        indices = getattr(wiring, f"{group}_neurons", None)
        if indices is not None:
            metadata[f"{group}_neurons"] = [int(value) for value in indices]
    return metadata
