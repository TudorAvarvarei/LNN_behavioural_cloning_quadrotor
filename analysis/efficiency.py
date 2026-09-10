"""Controller-only batch-size-one inference benchmarks."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .models import model_output_and_hidden


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_inference(
    model: torch.nn.Module,
    model_input: torch.Tensor,
    device: torch.device,
    checkpoint_path: Path,
    nominal_dt: float,
    warmup: int = 100,
    iterations: int = 1000,
) -> dict[str, Any]:
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be non-negative and iterations must be positive.")
    sample = model_input[:1].to(device)
    sample, timespans = model._split_time_channel(sample)
    # Benchmark one controller call.  For a convolutional policy the inner
    # history window is retained, but the outer recurrent sequence has length 1.
    sample = sample[:, :1]
    timespans = None if timespans is None else timespans[:, :1]

    hidden = None
    with torch.inference_mode():
        for _ in range(warmup):
            _, hidden = model_output_and_hidden(model(sample, hx=hidden, timespans=timespans))
        hidden = None  # timed run begins from a clean episode state
        durations = np.empty(iterations, dtype=np.float64)
        for index in range(iterations):
            _synchronize(device)
            start = time.perf_counter_ns()
            _, hidden = model_output_and_hidden(model(sample, hx=hidden, timespans=timespans))
            _synchronize(device)
            durations[index] = (time.perf_counter_ns() - start) * 1e-9

    mean = float(durations.mean())
    return {
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
        "checkpoint_size_bytes": int(checkpoint_path.stat().st_size),
        "inference_batch_size": 1,
        "warmup_iterations": int(warmup),
        "timing_iterations": int(iterations),
        "latency_mean_seconds": mean,
        "latency_median_seconds": float(np.median(durations)),
        "latency_p95_seconds": float(np.quantile(durations, 0.95)),
        "latency_p99_seconds": float(np.quantile(durations, 0.99)),
        "latency_std_seconds": float(durations.std(ddof=1)) if iterations >= 2 else 0.0,
        "theoretical_inference_hz": float(1.0 / mean),
        "nominal_control_period_seconds": float(nominal_dt),
        "nominal_required_control_hz": float(1.0 / nominal_dt),
        "mean_latency_within_control_period": bool(mean <= nominal_dt),
        "device": str(device),
    }
