"""Is the front-end a learned state estimator?

Three probes on pixel policies, all testing whether features encode
theta_dot (recoverable only from the frame difference):

1. Gradient saliency of the action w.r.t. each input frame — if the policy
   uses motion, saliency mass sits on BOTH frames around the pole, with
   opposite-signed lobes (a temporal-difference operator).
2. Frame-difference ablation: replace the older frame with the newer one at
   eval; a velocity-estimating front-end should degrade sharply.
   (Implemented as the "dropout" robustness sweep; reused here for plots.)
3. Linear probe: ridge-regress each true state variable from the frontend
   features over held-out rollouts. R^2(theta_dot) is the direct test.
"""

from __future__ import annotations

import numpy as np
import torch

from ..envs import make_env
from ..eval.rollout import PolicyController, rollout


@torch.enable_grad()
def action_saliency(policy, device, obs_batch: np.ndarray, h: torch.Tensor | None = None) -> np.ndarray:
    """|d action / d pixel| per frame, averaged over a batch of observations.

    Returns (n_frames, H, W). Hidden state defaults to zeros (memoryless
    probe: what does the front-end itself extract from a single stack?).
    """
    policy = policy.to(device).eval()
    obs = torch.as_tensor(obs_batch, dtype=torch.float32, device=device).requires_grad_(True)
    hh = policy.initial_state(obs.shape[0], device) if h is None else h
    res = policy.step(obs, hh)
    res["mean"].sum().backward()
    return obs.grad.abs().mean(dim=0).cpu().numpy()


def signed_saliency(policy, device, obs_batch: np.ndarray) -> np.ndarray:
    """Signed d action / d pixel, averaged; opposite lobes across frames are
    the signature of a frame-difference (velocity) operator."""
    policy = policy.to(device).eval()
    obs = torch.as_tensor(obs_batch, dtype=torch.float32, device=device).requires_grad_(True)
    res = policy.step(obs, policy.initial_state(obs.shape[0], device))
    res["mean"].sum().backward()
    return obs.grad.mean(dim=0).cpu().numpy()


def collect_probe_data(policy, device, obs_type: str, n_episodes: int = 20, seed: int = 8000, env_kwargs: dict | None = None,
                       pool_raw_pixels: bool = False):
    """Record frontend features, hidden state and true state along rollouts.

    Optionally apply the raw-pixel probe's 3x3 pooling before storing each
    feature vector, avoiding two full copies of all unpooled frames in RAM.
    Policy inputs and the observations retained for saliency stay unchanged.
    """
    env = make_env(obs_type, perturb={"magnitude": 5.0, "duration": 3, "n_impulses": 2}, **(env_kwargs or {}))
    policy = policy.to(device).eval()
    feats, hiddens, states, obs_list = [], [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        h = policy.initial_state(1, device)
        done = False
        while not done:
            with torch.no_grad():
                o = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                res = policy.step(o, h, record=True)
                a = np.clip(res["mean"].cpu().numpy()[0], -1, 1)
            feature = res["features"].cpu().numpy()[0]
            if pool_raw_pixels and obs_type == "pixel" and feature.size > 4096:
                frames, height, width = obs.shape
                image = feature.reshape(obs.shape)[:, :height - height % 3, :width - width % 3]
                feature = image.reshape(frames, height // 3, 3, width // 3, 3).mean(axis=(2, 4)).reshape(-1)
            feats.append(feature)
            hiddens.append(res["h"].cpu().numpy()[0])
            states.append(info["true_state"])
            if len(obs_list) < 512:
                obs_list.append(obs)
            h = res["h"]
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(hiddens, dtype=np.float32),
        np.asarray(states, dtype=np.float32),
        np.asarray(obs_list, dtype=np.float32),
    )


def linear_probe_r2(features: np.ndarray, states: np.ndarray, ridge: float = 1e-3, train_frac: float = 0.7, seed: int = 0) -> dict:
    """Held-out R^2 of ridge regression from features to each state variable.

    Solve the augmented least-squares problem in float64. Forming X.T @ X
    in float32 can lose the ridge penalty for large, correlated features
    (including LSTM cell states), making the normal equations singular.
    The intercept remains penalized, matching the original probe objective.
    """
    features = np.asarray(features, dtype=np.float64)
    states = np.asarray(states, dtype=np.float64)
    if features.ndim != 2 or states.shape != (len(features), 4):
        raise ValueError("probe features must have shape (n, d) and states (n, 4)")
    if not np.isfinite(features).all() or not np.isfinite(states).all():
        raise ValueError("probe features and states must contain only finite values")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("probe ridge must be finite and non-negative")
    n = len(features)
    if not 0 < train_frac < 1 or not 1 <= int(train_frac * n) < n:
        raise ValueError("probe split must contain at least one training and one test sample")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = int(train_frac * n)
    tr, te = idx[:n_tr], idx[n_tr:]
    X = np.concatenate([features, np.ones((n, 1), dtype=np.float64)], axis=1)
    Xtr, Xte = X[tr], X[te]
    design = np.vstack([Xtr, np.sqrt(ridge) * np.eye(X.shape[1])])
    targets = np.vstack([states[tr], np.zeros((X.shape[1], 4))])
    # One SVD-based solve for all four targets also handles redundant columns.
    weights, _, _, _ = np.linalg.lstsq(design, targets, rcond=None)
    pred = Xte @ weights
    ss_res = np.sum((states[te] - pred) ** 2, axis=0)
    ss_tot = np.sum((states[te] - states[te].mean(axis=0)) ** 2, axis=0) + 1e-12
    scores = 1.0 - ss_res / ss_tot
    return dict(zip(["x", "x_dot", "theta", "theta_dot"], map(float, scores)))
