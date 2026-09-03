# -*- coding: utf-8 -*-
"""Dataset-derived normalization bounds and quadrotor physical constants."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import torch


def compute_normalization_limits_from_dataset(dataset_path: str, input_labels=None) -> dict:
    """Compute min/max normalization bounds directly from an NPZ dataset."""
    labels = tuple(input_labels or ())
    resolved_path = os.path.abspath(os.fspath(dataset_path))
    if not os.path.isfile(resolved_path):
        raise FileNotFoundError(f"Dataset not found: {resolved_path}")

    global_min: dict[str, float] = {}
    global_max: dict[str, float] = {}

    with np.load(resolved_path) as dataset:
        for key in labels:
            if key in {"t", "dt"}:
                # get_data() creates the time channel and get_norm_vectors()
                # assigns its explicit [0, 1] normalization bounds.
                continue

            if key == "omega":
                if key not in dataset.files:
                    raise KeyError(f"Dataset {resolved_path} has no '{key}' array.")
                values = np.asarray(dataset[key])
                if values.size == 0:
                    raise ValueError(f"Dataset array '{key}' is empty: {resolved_path}")
                global_min["omega_min"] = float(np.min(values))
                global_max["omega_max"] = float(np.max(values))
                continue

            if key == "distance_error":
                required = ("dx", "dy", "dz")
                missing = [name for name in required if name not in dataset.files]
                if missing:
                    raise KeyError(f"Cannot derive '{key}'; missing arrays: {missing}")
                values = np.sqrt(sum(np.asarray(dataset[name]) ** 2 for name in required))
            elif key == "attitude_error":
                required = ("phi", "theta", "psi")
                missing = [name for name in required if name not in dataset.files]
                if missing:
                    raise KeyError(f"Cannot derive '{key}'; missing arrays: {missing}")
                values = np.sqrt(sum(np.asarray(dataset[name]) ** 2 for name in required))
            else:
                if key not in dataset.files:
                    raise KeyError(f"Dataset {resolved_path} has no '{key}' array.")
                values = np.asarray(dataset[key])

            if values.size == 0:
                raise ValueError(f"Dataset array '{key}' is empty: {resolved_path}")
            global_min[key] = float(np.min(values))
            global_max[key] = float(np.max(values))

    if not global_min:
        raise ValueError("No normalizable input labels were supplied.")

    return {"GLOBAL_MIN": global_min, "GLOBAL_MAX": global_max}


@lru_cache(maxsize=16)
def _cached_dataset_limits(dataset_path: str, input_labels: tuple[str, ...]) -> dict:
    return compute_normalization_limits_from_dataset(dataset_path, input_labels)


def get_normalization_limits(model_name=None, dataset_path=None, input_labels=None) -> dict:
    """Return normalization limits derived from the required dataset path.

    ``model_name`` is accepted for compatibility with older callers but no
    longer selects hard-coded bounds.
    """
    del model_name
    if dataset_path is None:
        raise ValueError(
            "dataset_path is required: normalization limits are derived "
            "automatically from the training dataset."
        )

    resolved_path = os.path.abspath(os.fspath(dataset_path))
    labels = tuple(input_labels or ())
    limits = _cached_dataset_limits(resolved_path, labels)
    return {
        "GLOBAL_MIN": dict(limits["GLOBAL_MIN"]),
        "GLOBAL_MAX": dict(limits["GLOBAL_MAX"]),
    }

# TODO: Change based on the drone model. Current ones are for Bebop1
# Physical constants used by the simulator (not normalization values).
# G = torch.tensor(9.81, dtype=torch.float32)
# MASS = torch.tensor(0.389, dtype=torch.float32)
# IXX = torch.tensor(0.000906, dtype=torch.float32)
# IYY = torch.tensor(0.001242, dtype=torch.float32)
# IZZ = torch.tensor(0.002054, dtype=torch.float32)
# KX = torch.tensor(1.07933887e-05, dtype=torch.float32)
# KY = torch.tensor(9.65250793e-06, dtype=torch.float32)
# KZ = torch.tensor(2.7862899e-05, dtype=torch.float32)
# KOMEGA = torch.tensor(4.36301076e-08, dtype=torch.float32)
# KH = torch.tensor(0.06255013, dtype=torch.float32)
# KP = torch.tensor(1.4119331e-09, dtype=torch.float32)
# KPV = torch.tensor(-0.00797102, dtype=torch.float32)
# KQ = torch.tensor(1.21601884e-09, dtype=torch.float32)
# KQV = torch.tensor(0.01292637, dtype=torch.float32)
# KR1 = torch.tensor(2.57035545e-06, dtype=torch.float32)
# KR2 = torch.tensor(4.10923364e-07, dtype=torch.float32)
# KRR = torch.tensor(0.00081293, dtype=torch.float32)
# OMEGA_MAX = torch.tensor(1.00000000e04, dtype=torch.float32)
# OMEGA_MIN = torch.tensor(5.00000000e03, dtype=torch.float32)
# TAU = torch.tensor(0.06, dtype=torch.float32)
