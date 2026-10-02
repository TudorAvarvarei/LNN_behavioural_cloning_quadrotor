"""Shared time-channel extraction and batching for controller inputs."""

import torch
from ncps.torch import CfC, LTC


def split_time_channel(x, with_time):
    """Return features and one elapsed time per sample/recurrent step.

    Data is (B, F), (B, T, F), or (B, T, history, F), with time in the last
    feature. A history window produces one recurrent update, aligned with its
    newest sample, so only that sample's elapsed time is passed to the core.
    Time values and feature normalization are left unchanged.
    """
    if not with_time:
        return x, None
    if x.ndim not in (2, 3, 4):
        raise ValueError(f"Unsupported input rank for time splitting: {x.shape}")
    timespans = x[..., -1]
    if x.ndim == 4:
        timespans = timespans[:, :, -1]
    return x[..., :-1], timespans


def prepare_timespans(x, timespans):
    """Normalize explicit sequence times to (B, T), including legacy layouts."""
    timespans = timespans.to(device=x.device, dtype=x.dtype)
    if timespans.ndim == 4 and timespans.shape[-1] == 1:
        timespans = timespans[:, :, -1, 0]
    elif timespans.ndim == 3 and timespans.shape[-1] == 1:
        timespans = timespans[..., 0]
    if timespans.shape != x.shape[:2]:
        raise ValueError(
            f"Expected one timespan per sample and step, shape {tuple(x.shape[:2])}, "
            f"but received {tuple(timespans.shape)}."
        )
    return timespans


def call_with_timespans(model, x, hx=None, timespans=None):
    """Run a batch-first controller using the same scalar-time data contract.

    NCPS 1.0.1 squeezes per-step timespans, losing the batch/feature distinction.
    Map its original sequence API over individual trajectories with torch.vmap:
    each library call sees one scalar time per step, while PyTorch vectorizes
    the batch and preserves gradients. This also supports wired CfC layers of
    different widths, without expanding time over hidden units or changing cells.
    Frontends run before this mapping so batch normalization keeps its semantics.
    """
    if timespans is None:
        return model(x, hx=hx, timespans=None)
    if x.ndim in (3, 4):
        timespans = prepare_timespans(x, timespans)
    if not isinstance(model, (CfC, LTC)):
        return model(x, hx=hx, timespans=timespans)
    if x.ndim != 3 or not model.batch_first:
        raise ValueError("Controller batching requires NCPS input shaped (B, T, F) and batch_first=True.")
    if x.shape[0] == 1:
        # NCPS's squeeze is safe for a single trajectory (a scalar per step).
        return model(x, hx=hx, timespans=timespans)
    if hx is None:
        return torch.vmap(
            lambda sample, dt: model(sample, timespans=dt), randomness="different"
        )(x, timespans)
    # vmap maps each tensor in a mixed-memory (h, c) tuple along its batch axis.
    return torch.vmap(
        lambda sample, state, dt: model(sample, hx=state, timespans=dt),
        randomness="different",
    )(x, hx, timespans)
