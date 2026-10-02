# Liquid neural networks for direct quadrotor control

This repository contains the Bebop~2 direct state-to-motor control experiments
for behavioral cloning (BC) and reinforcement learning (RL). It compares MLP,
RNN, CT-RNN, CfC, and LTC controllers and provides common evaluation tools for
nominal performance, timing, plant mismatch, observation corruption,
perturbations, recurrent-state resets, and recurrent-state analysis.

The public interface is Python-based. Local shell campaigns, generated result
trees, training logs, and machine-specific checkpoint-selection utilities are
intentionally excluded from version control.

## Reproducibility scope

There are two distinct reproducibility targets:

1. **Retraining and reevaluation.** The source code, configuration templates,
   simulators, metrics, and unit tests in this repository are sufficient once
   the BC dataset has been downloaded.
2. **Exact paper numbers.** These additionally require the released BC dataset,
   the selected BC and RL checkpoints, and their resolved YAML/metadata files.
   These binary artifacts are too large for Git and should be distributed in a
   versioned release or archival record with checksums.

Extract the external artifact bundle into the repository so it has this layout:

```text
datasets/
  hover_dataset_correct_yaw_tau_006.npz
  hover_dataset_train_correct_yaw_tau_006.npz
  hover_dataset_val_correct_yaw_tau_006.npz
  hover_dataset_test_correct_yaw_tau_006.npz
checkpoints/
  <BC .ckpt files>
configs/
  <resolved YAML paired with each BC checkpoint>
rl/checkpoints/
  <RL .zip files>
```

The archive URL/DOI and its SHA-256 manifest should be added here before the
public release. Do not commit the binary artifacts directly.

## Installation

Python 3.12 is the tested version; Python 3.9 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a CUDA installation, install the appropriate PyTorch build for the target
system before installing the remaining dependencies.

Run all commands below from the repository root. Validate the installation with:

```bash
python -m pytest -q tests rl/tests
```

## Repository layout

```text
analysis/          Shared BC metrics, rollouts, interventions, and statistics
rl/                RL environments, policies, training, and evaluation
scripts/           Minimal BC evaluator and reported internal analyses
tests/, rl/tests/  Unit tests for metrics, timing, and interventions
utils/             BC models, data loading, and Bebop~2 dynamics
train.py           BC training entry point
test.py            Dataset-level BC evaluation entry point
Simulator_*.py     Standalone dataset, random-start, and race simulations
train_config.yaml  Portable BC training template
test_config.yaml   Standalone dataset-test configuration
simulator_config.yaml  Standalone simulator configuration
```

Generated datasets, checkpoints, results, logs, and videos are ignored. The
standalone test and simulator entry points remain available, while reproducible
paper evaluation uses `scripts/evaluate_bc.py` and the commands documented
below.

## Behavioral cloning

### Training

Edit `train_config.yaml`, then run:

```bash
python train.py --config train_config.yaml
```

The five paper families use the following key settings:

| Model | `frontend` | `model.type` | `dataset.dt_input` | batch size |
| --- | --- | --- | --- | ---: |
| MLP | `none` | `mlp` | `false` | 256 |
| RNN | `conv` | `simplernn` | `true` | 8 |
| CT-RNN | `conv` | `ctrnn` | `true` | 8 |
| CfC | `conv` | `cfc` | `true` | 8 |
| LTC | `conv` | `ltc` | `true` | 8 |

All recurrent models use 64 hidden units. The CT-RNN uses
`time_constant: 0.1`, `default_dt: 0.01`, and the physical consecutive-sample
spacing from the dataset. CfC and LTC use the original `ncps` implementations;
LTC uses six ODE unfolds. Training uses seed 42, 20 epochs, Adam with learning
rate `1e-3`, and the complete training split. Each trained checkpoint is saved
with its fully resolved YAML; keep these files paired.

### Nominal evaluation

The paper uses 100 closed-loop episodes, an 8 s horizon, a 10 ms controller
period, a maximum 2.5 ms physics substep, and first entry into the hover region
(`dwell-time=0`) as success:

```bash
python scripts/evaluate_bc.py \
  --checkpoint checkpoints/MODEL.ckpt \
  --config configs/MODEL.yaml \
  --label MODEL \
  --episodes 100 \
  --seed 42 \
  --duration 8 \
  --dt 0.01 \
  --integration-dt 0.0025 \
  --dwell-time 0 \
  --mode both \
  --output-dir results/bc_nominal
```

The output contains per-episode data, aggregate metrics, metadata, and saved
trajectories. MEC is computed from the applied motor-command fractions. Keep
failed trajectories when comparing conditions so effort is not conditioned on
success alone.

### Robustness interventions

The same evaluator produces every BC robustness condition. For example, the
matched 5 ms timing condition is:

```bash
python scripts/evaluate_bc.py \
  --checkpoint checkpoints/MODEL.ckpt --config configs/MODEL.yaml \
  --label MODEL --mode closed-loop --episodes 100 --seed 42 --duration 8 \
  --dt 0.005 \
  --integration-dt 0.0025 --model-timespan-mode matched \
  --dwell-time 0 --output-dir results/bc_timing/matched_5ms
```

Repeat with `--dt 0.01` and `--dt 0.02`; use
`--model-timespan-mode nominal --nominal-model-dt 0.01` for fixed model time.
A 10% plant-mismatch condition is generated with:

```bash
python scripts/evaluate_bc.py \
  --checkpoint checkpoints/MODEL.ckpt --config configs/MODEL.yaml \
  --label MODEL --mode closed-loop --dynamics-randomization 0.1 \
  --fixed-aerodynamics \
  --episodes 100 --seed 42 --duration 8 --integration-dt 0.0025 --dwell-time 0 \
  --output-dir results/bc_plant_mismatch/plant_10
```

Repeat with `--dynamics-randomization 0` and `0.2` for the nominal and 20%
conditions. Identical seeds give the same initial-condition set across calls.

The remaining interventions are options of the same nominal collector:

```text
Periodic reset:  --memory-reset-interval K
Rate bias:       --observation-bias 0.1 --bias-features p,q,r
Rate noise:      --observation-noise 0.1 --noise-features p,q,r
Velocity event:  --perturb-velocity 1,0,0 --perturb-after-hover
Record state:    --record-hidden --record-internal
```

Use a separate output directory for every condition and keep the seed,
duration, and integration settings fixed. `evaluate_bc.py` directly applies
the first-entry success rule when `--dwell-time 0` and records success and
full-trajectory MEC for every episode; no separate rescoring script is required
for newly generated results. Add `--plot` when figures are needed.

## Reinforcement learning

RL training and evaluation are documented in [`rl/README.md`](rl/README.md).
The public workflow uses `python -m rl.drone_ppo_bebop2` for training and
`python -m rl.scripts.evaluate_models` or
`python -m rl.scripts.evaluate_robustness` for evaluation.

## Recurrent and liquid analysis

See [`analysis/README.md`](analysis/README.md) for hidden-state recording,
linear probes, recovery alignment, local stability, liquid-signal freezing,
and matched reset/bias/noise interventions. These analyses consume the result
bundles produced by the BC and RL collectors; they do not modify controller
training or simulator dynamics.

## What belongs in the public repository

Keep source code, portable YAML templates, documentation, dependency files, and
unit tests. Publish large datasets and selected checkpoints separately with a
checksum manifest. Do not publish caches, full result trees, TensorBoard runs,
logs, exploratory checkpoints/configs, local shell launchers, or scripts whose
only purpose is assembling one machine's paper directory.
