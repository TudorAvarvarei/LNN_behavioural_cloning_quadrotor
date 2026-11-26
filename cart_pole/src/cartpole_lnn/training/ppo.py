"""Minimal PPO with first-class recurrent-core state handling.

Why not stable-baselines3: sb3-contrib's RecurrentPPO hard-codes LSTM cells;
the policy core's hidden state and tau logging need to be first-class. SB3 is
still used elsewhere as an MLP-PPO sanity baseline on the same env.

Design (standard recurrent PPO, CleanRL-style):
  - N sync envs, immediate reset on done, hidden state zeroed per-env on done
  - rollout of T steps storing obs/action/logp/value/reward/done and the
    core state at every step
  - GAE with proper bootstrap for time-limit truncation (V(final_obs))
  - update: rollout split into BPTT chunks of length L; each chunk re-forwarded
    from its stored initial liquid state; clipped surrogate + value loss
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from ..models import Policy


class SyncVecEnv:
    """Tiny synchronous vec env with same-step autoreset.

    step() returns (obs, reward, done, timeout, final_value_obs) where obs is
    already the reset observation when done; the pre-reset final observation
    is returned separately for truncation bootstrapping.
    """

    def __init__(self, env_fns, seed: int = 0):
        self.envs = [fn() for fn in env_fns]
        self.n = len(self.envs)
        for i, e in enumerate(self.envs):
            e.reset(seed=seed + i)

    def reset(self):
        return np.stack([e.reset()[0] for e in self.envs])

    def step(self, actions: np.ndarray):
        obs, rews, dones, timeouts, final_obs = [], [], [], [], []
        for e, a in zip(self.envs, actions):
            o, r, term, trunc, _ = e.step(a)
            done = term or trunc
            f_o = o
            if done:
                o, _ = e.reset()
            obs.append(o)
            rews.append(r)
            dones.append(done)
            timeouts.append(trunc and not term)
            final_obs.append(f_o)
        return (
            np.stack(obs),
            np.asarray(rews, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
            np.asarray(timeouts, dtype=np.float32),
            np.stack(final_obs),
        )


@dataclass
class PPOConfig:
    total_steps: int = 300_000
    n_envs: int = 16
    rollout_len: int = 128
    chunk_len: int = 16
    epochs: int = 10
    minibatch_seqs: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    log: list = field(default_factory=list)


def train_ppo(policy: Policy, env_fns, device, cfg: PPOConfig, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    policy.to(device).train()
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    venv = SyncVecEnv(env_fns, seed=seed)
    N, T, L = cfg.n_envs, cfg.rollout_len, cfg.chunk_len
    assert T % L == 0
    obs_shape = policy.obs_shape

    obs_np = venv.reset()
    h = policy.initial_state(N, device)
    ep_returns = np.zeros(N)
    ep_lens = np.zeros(N, dtype=int)
    finished_returns: list[float] = []
    finished_lens: list[int] = []
    history = {"steps": [], "mean_return": [], "mean_len": [], "sps": []}
    global_step = 0
    t_start = time.time()

    n_updates = cfg.total_steps // (N * T)
    print(f"[PPO] {n_updates} updates on {device}; {N} environments, {T} rollout steps", flush=True)
    for update in range(1, n_updates + 1):
        # ---------- rollout ----------
        buf_obs = torch.zeros((T, N, *obs_shape), device=device)
        buf_act = torch.zeros((T, N, 1), device=device)
        buf_logp = torch.zeros((T, N), device=device)
        buf_val = torch.zeros((T, N), device=device)
        buf_rew = torch.zeros((T, N), device=device)
        buf_done = torch.zeros((T, N), device=device)  # done AFTER this step
        buf_h = torch.zeros((T, N, policy.core.state_size), device=device)
        buf_boot = torch.zeros((T, N), device=device)  # V(final_obs) when timeout

        with torch.no_grad():
            for t in range(T):
                obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                buf_obs[t] = obs_t
                buf_h[t] = h
                res = policy.step(obs_t, h)
                dist = policy.dist(res["mean"])
                act = dist.sample()
                buf_act[t] = act
                buf_logp[t] = dist.log_prob(act).sum(-1)
                buf_val[t] = res["value"]
                h = res["h"]

                obs_np, rew, done, timeout, final_obs = venv.step(act.cpu().numpy())
                buf_rew[t] = torch.as_tensor(rew, device=device)
                buf_done[t] = torch.as_tensor(done, device=device)
                global_step += N

                ep_returns += rew
                ep_lens += 1
                for i in np.flatnonzero(done):
                    finished_returns.append(float(ep_returns[i]))
                    finished_lens.append(int(ep_lens[i]))
                    ep_returns[i], ep_lens[i] = 0.0, 0
                if timeout.any():
                    f_obs = torch.as_tensor(final_obs, dtype=torch.float32, device=device)
                    boot = policy.step(f_obs, h)["value"]
                    buf_boot[t] = torch.as_tensor(timeout, device=device) * boot
                # zero recurrent state where episode ended (harmless for MLP)
                h = h * (1.0 - torch.as_tensor(done, dtype=torch.float32, device=device)).unsqueeze(-1)

            # ---------- GAE ----------
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
            next_val = policy.step(obs_t, h)["value"]
            adv = torch.zeros_like(buf_rew)
            lastgae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nonterminal = 1.0 - buf_done[t]
                v_next = next_val if t == T - 1 else buf_val[t + 1]
                # timeout: bootstrap with V(final_obs) instead of cutting
                v_next = v_next * nonterminal + buf_boot[t]
                delta = buf_rew[t] + cfg.gamma * v_next - buf_val[t]
                lastgae = delta + cfg.gamma * cfg.gae_lambda * nonterminal * lastgae
                adv[t] = lastgae
            ret = adv + buf_val

        # ---------- update over BPTT chunks ----------
        n_chunks = T // L
        # (chunk, env) -> sequence; initial h from rollout, loss masked by dones inside chunk
        seq_ids = [(c, e) for c in range(n_chunks) for e in range(N)]
        adv_flat = (adv - adv.mean()) / (adv.std() + 1e-8)
        rng = np.random.default_rng(seed + update)
        clip_fracs, pg_losses, v_losses = [], [], []
        for _ in range(cfg.epochs):
            order = rng.permutation(len(seq_ids))
            for mb_start in range(0, len(seq_ids), cfg.minibatch_seqs):
                mb = [seq_ids[i] for i in order[mb_start : mb_start + cfg.minibatch_seqs]]
                cs = torch.tensor([c for c, _ in mb], device=device)
                es = torch.tensor([e for _, e in mb], device=device)
                t0s = cs * L
                # gather (L, B, ...) slices
                idx_t = (t0s[:, None] + torch.arange(L, device=device)[None, :]).T  # (L, B)
                o = buf_obs[idx_t, es[None, :].expand(L, -1)]
                a = buf_act[idx_t, es[None, :].expand(L, -1)]
                lp_old = buf_logp[idx_t, es[None, :].expand(L, -1)]
                advm = adv_flat[idx_t, es[None, :].expand(L, -1)]
                retm = ret[idx_t, es[None, :].expand(L, -1)]
                dones_m = buf_done[idx_t, es[None, :].expand(L, -1)]
                h0 = buf_h[t0s, es].clone()

                # forward chunk with per-step done masking of hidden state
                hh = h0
                means, values = [], []
                for t in range(L):
                    res = policy.step(o[t], hh, record=False)
                    hh = res["h"] * (1.0 - dones_m[t]).unsqueeze(-1)
                    means.append(res["mean"])
                    values.append(res["value"])
                means = torch.stack(means)
                values = torch.stack(values)

                dist = policy.dist(means)
                logp = dist.log_prob(a).sum(-1)
                entropy = dist.entropy().sum(-1).mean()
                ratio = (logp - lp_old).exp()
                pg1 = -advm * ratio
                pg2 = -advm * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((values - retm) ** 2).mean()
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                opt.step()
                cell = getattr(policy.core, "cell", None)
                if hasattr(cell, "apply_weight_constraints"):
                    cell.apply_weight_constraints()
                with torch.no_grad():
                    clip_fracs.append(float(((ratio - 1).abs() > cfg.clip).float().mean()))
                    pg_losses.append(float(pg_loss))
                    v_losses.append(float(v_loss))

        recent = finished_returns[-50:] if finished_returns else [0.0]
        recent_len = finished_lens[-50:] if finished_lens else [0]
        history["steps"].append(global_step)
        history["mean_return"].append(float(np.mean(recent)))
        history["mean_len"].append(float(np.mean(recent_len)))
        history["sps"].append(global_step / (time.time() - t_start))
        cfg.log.append(
            f"update {update}/{n_updates} step {global_step} return {np.mean(recent):.1f} "
            f"len {np.mean(recent_len):.0f} pg {np.mean(pg_losses):.4f} v {np.mean(v_losses):.3f} "
            f"clip {np.mean(clip_fracs):.2f} sps {history['sps'][-1]:.0f}"
        )
        print(cfg.log[-1], flush=True)
    history["train_seconds"] = time.time() - t_start
    return history
