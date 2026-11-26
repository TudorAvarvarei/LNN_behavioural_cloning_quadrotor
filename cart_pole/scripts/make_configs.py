#!/usr/bin/env python
"""Generate the YAML config for every grid cell + ablations (checked in, so
the grid definition lives in one place)."""

from pathlib import Path

import yaml

BASE = {"units": 24, "motor_units": 4, "feat_dim": 32, "cell_type": "cfc", "wiring_type": "ncp"}

BC_VEC = {"steps": 4000, "batch": 64, "window": 48, "burn_in": 8, "lr": 3e-4}
BC_PIX = {"steps": 5000, "batch": 256, "window": 32, "burn_in": 8, "lr": 3e-4}
PPO_VEC = {"total_steps": 300_000, "n_envs": 16, "rollout_len": 128, "chunk_len": 16, "lr": 1e-3, "epochs": 10}
PPO_PIX = {"total_steps": 1_500_000, "n_envs": 16, "rollout_len": 128, "chunk_len": 16, "lr": 3e-4, "epochs": 10}

CELLS = [
    # (name, paradigm, obs_type, frontend)
    ("bc_full_direct", "bc", "full", "none"),
    ("bc_partial_direct", "bc", "partial", "none"),
    ("bc_pixel_cnn", "bc", "pixel", "cnn4"),
    ("bc_pixel_direct", "bc", "pixel", "none"),
    ("bc_pixel_mlp", "bc", "pixel", "mlp"),
    ("rl_full_direct", "rl", "full", "none"),
    ("rl_partial_direct", "rl", "partial", "none"),
    ("rl_pixel_cnn", "rl", "pixel", "cnn4"),
    ("rl_pixel_direct", "rl", "pixel", "none"),
    ("rl_pixel_mlp", "rl", "pixel", "mlp"),
]

ABLATIONS = [
    # wiring / cell-type ablations on the two headline pixel-CNN cells
    ("bc_pixel_cnn_fcwiring", "bc", "pixel", "cnn4", {"wiring_type": "fc"}),
    ("rl_pixel_cnn_fcwiring", "rl", "pixel", "cnn4", {"wiring_type": "fc"}),
    ("bc_pixel_cnn_ltc", "bc", "pixel", "cnn4", {"cell_type": "ltc"}),
    ("rl_pixel_cnn_ltc", "rl", "pixel", "cnn4", {"cell_type": "ltc"}),
    ("bc_pixel_cnn_ltc_fcwiring", "bc", "pixel", "cnn4", {"cell_type": "ltc", "wiring_type": "fc"}),
    ("rl_pixel_cnn_ltc_fcwiring", "rl", "pixel", "cnn4", {"cell_type": "ltc", "wiring_type": "fc"}),
    # fully connected liquid cores on vector observations
    ("bc_full_direct_fcwiring", "bc", "full", "none", {"wiring_type": "fc"}),
    ("rl_full_direct_fcwiring", "rl", "full", "none", {"wiring_type": "fc"}),
    ("bc_partial_direct_fcwiring", "bc", "partial", "none", {"wiring_type": "fc"}),
    ("rl_partial_direct_fcwiring", "rl", "partial", "none", {"wiring_type": "fc"}),
    ("bc_full_direct_ltc_fcwiring", "bc", "full", "none", {"cell_type": "ltc", "wiring_type": "fc"}),
    ("rl_full_direct_ltc_fcwiring", "rl", "full", "none", {"cell_type": "ltc", "wiring_type": "fc"}),
    ("bc_partial_direct_ltc_fcwiring", "bc", "partial", "none", {"cell_type": "ltc", "wiring_type": "fc"}),
    ("rl_partial_direct_ltc_fcwiring", "rl", "partial", "none", {"cell_type": "ltc", "wiring_type": "fc"}),
]

# Dynamics baselines for the causal comparison:
#   liquid+continuous+recurrent (CfC/LTC) vs
#   continuous+recurrent (CT-RNN) vs recurrent (RNN) vs neither (MLP).
# Vision always uses the same CNN4 frontend so this comparison changes only
# the policy core; vector observations use the same direct frontend.
BASELINES = [
    (
        f"{paradigm}_{condition}_{core}",
        paradigm,
        obs_type,
        frontend,
        {
            "cell_type": core,
            **({"tau_init": 1.0, "min_tau": 0.05} if core == "ctrnn" else {}),
        },
    )
    for core in ("ctrnn", "rnn", "mlp", "gru", "lstm")
    for paradigm in ("bc", "rl")
    for condition, obs_type, frontend in (
        ("full_direct", "full", "none"),
        ("partial_direct", "partial", "none"),
        ("pixel_cnn", "pixel", "cnn4"),
    )
]

# Raw-vision RL comparison: no CNN or learned frontend.  The stacked frames
# are flattened by the identity frontend and fed directly to each core.
CONVFREE_RL = [
    ("rl_pixel_direct_fcwiring", "rl", "pixel", "none", {"cell_type": "cfc", "wiring_type": "fc"}),
    ("rl_pixel_direct_ltc_fcwiring", "rl", "pixel", "none", {"cell_type": "ltc", "wiring_type": "fc"}),
    ("rl_pixel_direct_ctrnn", "rl", "pixel", "none", {"cell_type": "ctrnn", "tau_init": 1.0, "min_tau": 0.05}),
    ("rl_pixel_direct_rnn", "rl", "pixel", "none", {"cell_type": "rnn"}),
    ("rl_pixel_direct_mlp", "rl", "pixel", "none", {"cell_type": "mlp"}),
    ("rl_pixel_direct_gru", "rl", "pixel", "none", {"cell_type": "gru"}),
    ("rl_pixel_direct_lstm", "rl", "pixel", "none", {"cell_type": "lstm"}),
]


def cell_cfg(name, paradigm, obs_type, frontend, extra=None):
    cfg = dict(BASE)
    cfg.update({"name": name, "paradigm": paradigm, "obs_type": obs_type, "frontend": frontend})
    cfg["env"] = {"noise_std": 0.02} if obs_type == "partial" else ({"n_frames": 2} if obs_type == "pixel" else {})
    if paradigm == "bc":
        cfg["bc"] = dict(BC_PIX if obs_type == "pixel" else BC_VEC)
        cfg["bc"]["dataset"] = f"results/expert_data/{obs_type}_train.npz"
        cfg["bc"]["val_dataset"] = f"results/expert_data/{obs_type}_val.npz"
    else:
        cfg["ppo"] = dict(PPO_PIX if obs_type == "pixel" else PPO_VEC)
    if extra:
        cfg.update(extra)
    return cfg


def main():
    out = Path(__file__).resolve().parents[1] / "configs"
    out.mkdir(exist_ok=True)
    for name, paradigm, obs_type, frontend in CELLS:
        cfg = cell_cfg(name, paradigm, obs_type, frontend)
        (out / f"{name}.yaml").write_text(yaml.dump(cfg, sort_keys=False))
    for name, paradigm, obs_type, frontend, extra in ABLATIONS:
        cfg = cell_cfg(name, paradigm, obs_type, frontend, extra)
        (out / f"{name}.yaml").write_text(yaml.dump(cfg, sort_keys=False))
    for name, paradigm, obs_type, frontend, extra in BASELINES:
        cfg = cell_cfg(name, paradigm, obs_type, frontend, extra)
        # Wiring is a property of CfC/LTC, not of the dense baselines.
        cfg.pop("wiring_type", None)
        (out / f"{name}.yaml").write_text(yaml.dump(cfg, sort_keys=False))
    for name, paradigm, obs_type, frontend, extra in CONVFREE_RL:
        cfg = cell_cfg(name, paradigm, obs_type, frontend, extra)
        if cfg["cell_type"] not in ("cfc", "ltc"):
            cfg.pop("wiring_type", None)
        (out / f"{name}.yaml").write_text(yaml.dump(cfg, sort_keys=False))
    total = len(CELLS) + len(ABLATIONS) + len(BASELINES) + len(CONVFREE_RL)
    print(f"wrote {total} configs to {out}")


if __name__ == "__main__":
    main()
