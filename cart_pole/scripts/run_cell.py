#!/usr/bin/env python
"""Train + evaluate + analyze one grid cell.

Usage:
  python scripts/run_cell.py --config configs/bc_pixel_cnn.yaml --seed 0 \
      [--device cuda:0] [--max-transitions 5000] [--out results]

Everything for the run lands in results/<name>/<tag>/: checkpoint, training
history, performance and robustness CSVs, applicable temporal diagnostics,
and the condition-appropriate interpretability artifacts.
"""

from __future__ import annotations

import argparse
import sys
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cartpole_lnn.envs import make_env
from cartpole_lnn.eval import PolicyController, rollout, run_all_sweeps
from cartpole_lnn.interpret import (
    action_saliency,
    collect_probe_data,
    gain_comparison,
    hidden_probe_sensitivity,
    linear_probe_r2,
    neuron_state_sensitivity,
    perturbation_triggered_average,
    plot_wiring,
    record_tau_traces,
    signed_saliency,
    tau_summary,
)
from cartpole_lnn.models import make_policy
from cartpole_lnn.training import EpisodeDataset, PPOConfig, train_bc, train_ppo
from cartpole_lnn.utils import load_config, save_json, set_seed

TRAIN_PERTURB = {"magnitude": 5.0, "duration": 3, "n_impulses": 2}


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--analyze-only", type=Path, metavar="RUN_DIR",
                      help="Recompute interpretability from a saved run; use its metadata and checkpoint")
    mode.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-transitions", type=int, default=None, help="BC dataset subsample override")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-interpret", action="store_true")
    ap.add_argument("--bc-batch", type=int, help="Override BC batch size; saved in run metadata")
    ap.add_argument("--dataset-cache", type=Path, help="Directory for lossless memory-mapped BC data")
    ap.add_argument("--require-cuda", action="store_true", help="Fail instead of running on CPU")
    args = ap.parse_args()
    if args.analyze_only is not None:
        if args.skip_interpret or args.bc_batch is not None or args.max_transitions is not None or args.dataset_cache is not None:
            ap.error("--analyze-only cannot be combined with training or --skip-interpret options")
        out = args.analyze_only
        required = ("meta.json", "policy.pt", "history.json", "performance.json", "performance.csv", "robustness.csv")
        missing = [name for name in required if not (out / name).is_file()]
        if missing:
            ap.error(f"saved training/evaluation files missing in {out}: {', '.join(missing)}")
        meta = json.loads((out / "meta.json").read_text())
        cfg = meta["cfg"]
        args.seed = int(meta["seed"])
        tag = out.name
    else:
        cfg = load_config(args.config)
        tag = f"seed{args.seed}" + (f"_n{args.max_transitions}" if args.max_transitions else "")
        out = Path(args.out) / cfg["name"] / tag
        out.mkdir(parents=True, exist_ok=True)
    if args.bc_batch is not None:
        if args.bc_batch < 1 or cfg["paradigm"] != "bc":
            ap.error("--bc-batch requires a positive batch size and a BC configuration")
        cfg["bc"]["batch"] = args.bc_batch
    set_seed(args.seed)
    device = torch.device(args.device)
    if (args.require_cuda and device.type != "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        ap.error(f"CUDA is unavailable for this run: python={sys.executable}, torch={torch.__version__}, "
                 f"CUDA build={torch.version.cuda}, requested device={device}")
    print(f"[runtime] python={sys.executable} torch={torch.__version__} CUDA build={torch.version.cuda} "
          f"device={device}", flush=True)
    obs_type = cfg["obs_type"]
    env_kwargs = cfg.get("env", {})

    probe_env = make_env(obs_type, **env_kwargs)
    obs_shape = probe_env.observation_space.shape
    probe_env.close()
    policy = make_policy(obs_shape, cfg)
    if args.analyze_only is not None:
        policy.load_state_dict(torch.load(out / "policy.pt", map_location="cpu", weights_only=True))
        policy = policy.to(device).eval()
        print(f"[{cfg['name']}/{tag}] analyzing saved checkpoint -> {out}", flush=True)
        t0 = time.time()
        analyze_policy(policy, device, cfg, out, obs_shape)
        print(f"[{cfg['name']}/{tag}] analysis done in {time.time()-t0:.0f}s -> {out}", flush=True)
        return
    save_json({"cfg": cfg, "seed": args.seed, "param_counts": policy.param_counts()}, out / "meta.json")
    print(f"[{cfg['name']}/{tag}] params: {policy.param_counts()}", flush=True)

    t0 = time.time()
    if cfg["paradigm"] == "bc":
        bc = cfg["bc"]
        rng = np.random.default_rng(args.seed)
        print(f"[BC] loading dataset {bc['dataset']} (batch={bc.get('batch', 64)})", flush=True)
        ds = EpisodeDataset(bc["dataset"], max_transitions=args.max_transitions or bc.get("max_transitions"),
                            rng=rng, cache_dir=args.dataset_cache)
        val = EpisodeDataset(bc["val_dataset"], cache_dir=args.dataset_cache) if bc.get("val_dataset") else None
        print(f"[BC] dataset ready: {len(ds.obs)} transitions", flush=True)
        history = train_bc(
            policy, ds, device,
            steps=bc.get("steps", 4000), batch=bc.get("batch", 64),
            window=bc.get("window", 48), burn_in=bc.get("burn_in", 8),
            lr=float(bc.get("lr", 3e-4)), val_dataset=val, seed=args.seed,
        )
        history["dataset_transitions"] = len(ds.obs)
    elif cfg["paradigm"] == "rl":
        ppo_cfg = PPOConfig(**{k: v for k, v in cfg.get("ppo", {}).items()})
        ppo_cfg.lr = float(ppo_cfg.lr)

        def env_fn():
            return make_env(obs_type, perturb=TRAIN_PERTURB, **env_kwargs)

        history = train_ppo(policy, [env_fn] * ppo_cfg.n_envs, device, ppo_cfg, seed=args.seed)
        (out / "ppo_log.txt").write_text("\n".join(ppo_cfg.log))
    else:
        raise ValueError(f"unknown paradigm {cfg['paradigm']!r}")
    print(f"[{cfg['name']}/{tag}] trained in {time.time()-t0:.0f}s", flush=True)

    torch.save(policy.state_dict(), out / "policy.pt")
    save_json(history, out / "history.json")

    # ---------------- evaluation ----------------
    ctrl = PolicyController(policy, device, deterministic=True)
    perf_env = make_env(obs_type, perturb=TRAIN_PERTURB, **env_kwargs)
    perf = rollout(ctrl, perf_env, n_episodes=30, seed=10_000)
    save_json(perf["summary"], out / "performance.json")
    pd.DataFrame(perf["metrics"]).to_csv(out / "performance.csv", index=False)

    sweeps = run_all_sweeps(ctrl, obs_type, n_episodes=20, env_kwargs=env_kwargs)
    sweeps.to_csv(out / "robustness.csv", index=False)
    print(f"[{cfg['name']}/{tag}] return {perf['summary']['return'][0]:.1f} len {perf['summary']['length'][0]:.0f}", flush=True)

    if args.skip_interpret:
        save_json({"interpretability": "skipped"}, out / "run_complete.json")
        return

    analyze_policy(policy, device, cfg, out, obs_shape)
    print(f"[{cfg['name']}/{tag}] done in {time.time()-t0:.0f}s -> {out}", flush=True)


def analyze_policy(policy, device, cfg, out, obs_shape):
    """Write interpretability artifacts and mark completion after all succeed."""
    obs_type = cfg["obs_type"]
    env_kwargs = cfg.get("env", {})
    # ---------------- interpretability ----------------
    if policy.core.has_timescales:
        tau_res = record_tau_traces(policy, device, obs_type, n_episodes=10, env_kwargs=env_kwargs)
        pta = perturbation_triggered_average(tau_res["traces"])
        np.savez_compressed(
            out / "tau_traces.npz",
            window=pta["window"], t=pta["t"],
            tau_ep0=tau_res["traces"][0]["tau"],
            state_ep0=tau_res["traces"][0]["true_state"],
            perturb_ep0=tau_res["traces"][0]["perturb_force"],
            hidden_ep0=tau_res["traces"][0]["hidden"],
        )
        tau_summary(tau_res["traces"]).to_csv(out / "tau_summary.csv", index=False)

    feats, hiddens, states, obs_samples = collect_probe_data(
        policy, device, obs_type, n_episodes=15, env_kwargs=env_kwargs, pool_raw_pixels=True)
    if feats.shape[1] > 4096:
        # identity frontend on pixels: probe 3x3-avg-pooled frames instead
        # (null model: is theta_dot linearly decodable from raw frame pairs?)
        f = feats.reshape(len(feats), *obs_shape)
        f = f[:, :, : 84 - 84 % 3, : 84 - 84 % 3].reshape(len(feats), obs_shape[0], 28, 3, 28, 3).mean(axis=(3, 5))
        feats = f.reshape(len(feats), -1)
    probes = {
        "frontend_r2": linear_probe_r2(feats, states),
        "hidden_r2": linear_probe_r2(hiddens, states),
    }
    save_json(probes, out / "probes.json")

    if obs_type == "pixel":
        sal = action_saliency(policy, device, obs_samples[:256])
        sal_signed = signed_saliency(policy, device, obs_samples[:256])
        np.savez_compressed(out / "saliency.npz", abs=sal, signed=sal_signed, sample_obs=obs_samples[:8])
    else:
        sens = neuron_state_sensitivity(policy, device, obs_samples[:256])
        np.save(out / "sensitivity.npy", sens)
        if policy.core.has_wiring:
            plot_wiring(policy.core, sensitivity=sens, path=str(out / "wiring.png"),
                        sensory_names=["x", "x_dot", "th", "th_d"] if policy.core.wiring.input_dim == 4 else None)
        gc = gain_comparison(policy, device, obs_type, env_kwargs=env_kwargs)
        np.savez_compressed(out / "gains.npz", gains=gc.pop("gains_all"), states=gc.pop("states_all"))
        save_json(gc, out / "lqr_compare.json")

    # pixel policies: hidden-unit/state correlation for wiring plot
    if obs_type == "pixel":
        sens_h = hidden_probe_sensitivity(hiddens, states)
        np.save(out / "sensitivity.npy", sens_h)
        # A raw 2x84x84 input creates 14,112 sensory graph nodes. Plotting
        # those nodes is neither legible nor tractable; learned frontends and
        # state inputs remain small enough for the structural wiring plot.
        if policy.core.has_wiring and policy.core.wiring.input_dim <= 256:
            plot_wiring(policy.core, sensitivity=sens_h, path=str(out / "wiring.png"))

    save_json({"interpretability": "complete"}, out / "run_complete.json")


if __name__ == "__main__":
    main()
