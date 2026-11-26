# Reinforcement-learning experiments

This package trains and evaluates direct motor-command policies on the Bebop~2
figure-eight task. This entry point supports MLP, RNN, CT-RNN, CfC, and LTC.
The supplied manuscript also reports GRU/LSTM; those quadrotor RL extensions
are absent here, although the cart-pole and BC implementations are present.

Commands below are run from the repository root after installing the root
`requirements.txt`.

## Training

The common paper hyperparameters are 64 parallel environments, rollout horizon
256, batch size 4096, six PPO epochs, learning rate `1e-4`, discount `0.999`,
entropy coefficient `0.005`, value coefficient `0.5`, and a 10 ms controller
period. For example, train a full-state CfC policy with:

```bash
python -m rl.drone_ppo_bebop2 \
  --track figure8_gates \
  --policy-type cfc \
  --experiment-id cfc_full_seed0 \
  --seed 0 \
  --cell-size 64 \
  --num-envs 64 \
  --rollout-fragment-length 256 \
  --batch-size 4096 \
  --n-epochs 6 \
  --learning-rate 0.0001 \
  --gamma 0.999 \
  --entropy-coeff 0.005 \
  --vf-coeff 0.5 \
  --total-timesteps 100000000 \
  --checkpoint-freq 78125 \
  --dt 0.01 \
  --motor-tau 0.06 \
  --rotor-yaw-sign 1 \
  --integration-method heun \
  --device auto
```

Change only `--policy-type` for the principal architecture comparison:

| Architecture | CLI value |
| --- | --- |
| MLP | `mlp` |
| RNN | `rnn` |
| CT-RNN | `ct_rnn` |
| CfC | `cfc` |
| LTC | `recurrent_ppo_ltc` |

Use `--no-vel` or `--no-ang-vel` to train the partial-observation variants.
The manuscript specifies RK4 for evaluation, whereas this training example uses
the current Heun default. Confirm the original solver from each run’s metadata.
Dynamics-randomized training uses `--randomize-dynamics --randomization-factor 0.1`. Do not infer
the settings of a saved checkpoint from its filename: the artifact metadata
is authoritative.

A short installation smoke test is:

```bash
python -m rl.drone_ppo_bebop2 \
  --track figure8_gates --policy-type mlp --num-envs 2 \
  --rollout-fragment-length 8 --batch-size 16 --total-timesteps 16 \
  --checkpoint-freq 16 --max-steps 20 --device auto
```

Checkpoints are written below `rl/checkpoints/`; TensorBoard and temporary run
data are written below `rl/runs/`. Both directories are ignored and should be
published separately only for the selected paper models.

## Nominal 100-episode evaluation

Use the generic collector rather than a campaign shell script. This example
uses explicit full-state settings and RK4:

```bash
python -m rl.scripts.evaluate_models evaluate \
  --checkpoint rl/checkpoints/MODEL.zip \
  --architecture auto \
  --label MODEL \
  --episodes 100 \
  --seed 0 \
  --track figure8_gates \
  --dt 0.01 \
  --max-steps 3000 \
  --motor-tau 0.06 \
  --rotor-yaw-sign 1 \
  --with-vel --with-ang-vel --full-obs \
  --integration-method rk4 \
  --output rl/results/nominal/MODEL
```

The default gate opening is 1.5 m, while the manuscript describes 1 m.
The gate opening is part of the task definition and can be set with `--gate-size`.

The result bundle contains `metadata.json`, `episodes.csv`, `summary.json`,
`summary.csv`, `steps.npz`, and figures. Full-cycle success means eight
environment-reported gate crossings.

## Robustness sweeps

All robustness tests share one entry point and use paired seeded episodes. A
plant-mismatch sweep is:

```bash
python -m rl.scripts.evaluate_robustness \
  --checkpoint rl/checkpoints/MODEL.zip --architecture auto \
  --mode dynamics --stress-values 0 0.1 0.2 --episodes 100 --seed 0 \
  --track figure8_gates --dt 0.01 --max-steps 3000 \
  --integration-method rk4 --output rl/results/plant_mismatch/MODEL
```

Other paper modes use the same command:

```text
Controller timing:  --mode dt_matched --stress-values 0.005 0.01 0.02
Fixed model time:   --mode dt_fixed   --stress-values 0.005 0.01 0.02
Velocity impulse:  --mode perturbation --stress-values 0 1
                     --perturbation-kind velocity
                     --perturbation-vector 1 0 0
Rate noise:         --mode rate_noise --stress-values 0 0.1
```

Explicit body-rate bias and recurrent resets are evaluation interventions
of the nominal collector:

```bash
python -m rl.scripts.evaluate_models evaluate \
  --checkpoint rl/checkpoints/MODEL.zip --architecture auto \
  --episodes 100 --seed 0 --record-recurrent \
  --policy-observation-bias 0.1 --policy-observation-indices 9 10 11 \
  --output rl/results/rate_bias/MODEL
```

This example targets indices 9–11. The manuscript notes that the older five
quadrotor RL baselines were biased in gate-relative position, while the added
GRU/LSTM tests targeted body rates. Those conditions must remain distinct.

Replace the bias option with `--policy-observation-noise-std 0.1` for matched
noise, or with `--memory-reset-interval K` for a reset experiment. Confirm the
policy-observation indices from the saved metadata when evaluating a reduced
observation model.

## Internal-state analysis

Add `--record-recurrent --record-internals` to nominal or perturbed collection.
The resulting bundle can be analyzed with the commands in
[`../analysis/README.md`](../analysis/README.md). Causal liquid-signal freezing
uses a separately collected nominal bundle:

```bash
python -m rl.scripts.evaluate_models evaluate \
  --checkpoint rl/checkpoints/MODEL.zip --architecture auto \
  --episodes 100 --seed 0 --record-recurrent --record-internals \
  --output rl/results/liquid_nominal/MODEL

python -m rl.scripts.evaluate_models evaluate \
  --checkpoint rl/checkpoints/MODEL.zip --architecture auto \
  --episodes 100 --seed 0 --record-recurrent --record-internals \
  --freeze-liquid-from-result rl/results/liquid_nominal/MODEL \
  --output rl/results/liquid_frozen/MODEL
```

## Outputs

Checkpoints are stored under `rl/checkpoints/`, and run metadata and logs under
`rl/runs/`. Evaluation bundles contain episode metrics, recorded arrays and
settings. Keep the environment settings with the corresponding checkpoint.

## Checkpoint provenance

Place `<checkpoint-stem>.metadata.json` beside a checkpoint ZIP. The loader reads
that exact sidecar first, then a shared stem sidecar (for `_N_steps` checkpoints),
then `metadata.json` in the checkpoint directory, then local `rl/runs/` metadata.
Malformed sidecars fail explicitly. Save the full resolved training arguments
including `policy_type`, `seed`, observation flags, `dt`, `motor_tau`, solver,
gate size, recurrent critic settings and normalization. Without complete
metadata, unspecified values fall back to today's defaults.

Pass `--architecture` explicitly when no authoritative sidecar exists. See
[the checkpoint notes](checkpoints/README.md).
