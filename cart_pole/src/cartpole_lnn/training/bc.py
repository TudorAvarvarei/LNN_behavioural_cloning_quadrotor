"""Behavioral cloning with truncated BPTT over expert episodes.

Batches are (L, B) windows sampled uniformly from episodes; the liquid state
is zero-initialized at each window start with a burn-in prefix whose loss is
masked, so the core must build up its own state estimate within the window —
matching how it will be deployed from an arbitrary reset.
"""

from __future__ import annotations

import time
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from filelock import FileLock
import numpy as np
import torch

from ..models import Policy


class _IndexedRows:
    """Whole-episode subsets without copying a large mapped observation array."""

    def __init__(self, source, rows):
        self.source, self.rows = source, rows
        self.shape = (len(rows), *source.shape[1:])
        self.dtype = source.dtype

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        return self.source[self.rows[key]]


def _load_arrays(npz_path, cache_dir=None, mmap=None):
    """Stream large NPZ members to lossless NPY files, then map them read-only.

    mmap_mode does not map compressed NPZ members. Extracting in bounded chunks
    avoids materializing the entire image dataset in every training process.
    A source fingerprint invalidates stale caches; a lock and atomic replacement
    prevent another worker from opening a partly extracted array.
    """
    source = Path(npz_path).resolve()
    names = ("obs", "act", "ep_idx")
    with zipfile.ZipFile(source) as archive:
        members = [archive.getinfo(name + ".npy") for name in names]
        if mmap is None:
            mmap = members[0].file_size >= 128 * 1024**2
        if not mmap:
            with np.load(source, allow_pickle=False) as data:
                return tuple(data[name] for name in names)
        stat = source.stat()
        fingerprint = [str(source), stat.st_size, stat.st_mtime_ns,
                       [(item.filename, item.file_size, item.CRC) for item in members]]
        key = hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest()[:20]
        base = Path(cache_dir) if cache_dir else source.parent / ".npy_cache"
        directory = base / f"{source.stem}-{key}"
        directory.mkdir(parents=True, exist_ok=True)
        with FileLock(str(directory / ".lock")):
            for orphan in directory.glob(".extract-*.npy"):
                orphan.unlink()
            for item in members:
                destination = directory / item.filename
                if destination.exists():
                    continue
                print(f"[data] streaming {source.name}/{item.filename} to {destination}", flush=True)
                fd, temporary = tempfile.mkstemp(prefix=".extract-", suffix=".npy", dir=directory)
                temporary = Path(temporary)
                try:
                    with os.fdopen(fd, "wb") as output, archive.open(item) as input_file:
                        shutil.copyfileobj(input_file, output, length=1024 * 1024)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
    return tuple(np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                 for name in names)


class EpisodeDataset:
    def __init__(self, npz_path: str | Path, max_transitions: int | None = None,
                 rng: np.random.Generator | None = None, *, cache_dir=None, mmap=None):
        self.obs, self.act, self.ep_idx = _load_arrays(npz_path, cache_dir, mmap)
        if max_transitions is not None and max_transitions < len(self.obs):
            # subsample whole episodes to keep temporal structure
            rng = rng or np.random.default_rng(0)
            eps = rng.permutation(np.unique(self.ep_idx))
            keep, total = [], 0
            for e in eps:
                n = int(np.sum(self.ep_idx == e))
                keep.append(e)
                total += n
                if total >= max_transitions:
                    break
            mask = np.isin(self.ep_idx, keep)
            rows = np.flatnonzero(mask)
            self.obs, self.act = _IndexedRows(self.obs, rows), _IndexedRows(self.act, rows)
            self.ep_idx = self.ep_idx[rows]
        # episode boundaries for window sampling
        self.starts, self.lengths = [], []
        for e in np.unique(self.ep_idx):
            idx = np.flatnonzero(self.ep_idx == e)
            self.starts.append(idx[0])
            self.lengths.append(len(idx))
        self.starts = np.asarray(self.starts)
        self.lengths = np.asarray(self.lengths)

    def sample_windows(self, batch: int, length: int, rng: np.random.Generator):
        valid = np.flatnonzero(self.lengths >= length)
        if not len(valid):
            raise ValueError(f"no dataset episode is long enough for a {length}-step window")
        eps = rng.choice(valid, size=batch)
        offs = np.array([rng.integers(0, self.lengths[e] - length + 1) for e in eps])
        idx = self.starts[eps][:, None] + offs[:, None] + np.arange(length)[None, :]
        # Gather directly in time-major order; avoid a second full image-batch copy.
        return np.ascontiguousarray(self.obs[idx.T]), np.ascontiguousarray(self.act[idx.T])


def train_bc(
    policy: Policy,
    dataset: EpisodeDataset,
    device,
    steps: int = 4000,
    batch: int = 64,
    window: int = 48,
    burn_in: int = 8,
    lr: float = 3e-4,
    val_dataset: EpisodeDataset | None = None,
    seed: int = 0,
    log_every: int = 200,
) -> dict:
    policy.to(device).train()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    history = {"step": [], "loss": [], "val_loss": []}
    t0 = time.time()
    for step in range(1, steps + 1):
        obs, act = dataset.sample_windows(batch, window, rng)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        act_t = torch.as_tensor(act, dtype=torch.float32, device=device)
        h0 = policy.initial_state(batch, device)
        means, _, _, _ = policy.forward_sequence(obs_t, h0)
        loss = ((means[burn_in:] - act_t[burn_in:]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        cell = getattr(policy.core, "cell", None)
        if hasattr(cell, "apply_weight_constraints"):
            cell.apply_weight_constraints()

        if step == 1:
            print(f"[BC] step 1/{steps} loss {loss.detach().item():.6g}", flush=True)

        if step % log_every == 0 or step == steps:
            val_loss = float("nan")
            if val_dataset is not None:
                with torch.no_grad():
                    vo, va = val_dataset.sample_windows(min(batch, 64), window, rng)
                    vo_t = torch.as_tensor(vo, dtype=torch.float32, device=device)
                    va_t = torch.as_tensor(va, dtype=torch.float32, device=device)
                    vm, _, _, _ = policy.forward_sequence(vo_t, policy.initial_state(vo_t.shape[1], device))
                    val_loss = float(((vm[burn_in:] - va_t[burn_in:]) ** 2).mean())
            history["step"].append(step)
            history["loss"].append(loss.detach().item())
            history["val_loss"].append(val_loss)
            print(f"[BC] step {step}/{steps} loss {history['loss'][-1]:.6g} "
                  f"val_loss {val_loss:.6g} elapsed {time.time()-t0:.0f}s", flush=True)
    history["train_seconds"] = time.time() - t0
    return history
