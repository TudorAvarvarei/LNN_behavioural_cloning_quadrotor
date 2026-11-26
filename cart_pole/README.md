# Cart-pole: behavioral cloning and reinforcement learning

Matched BC/RL experiments with MLP, RNN, CT-RNN, CfC, LTC, GRU and LSTM cores.
Observation conditions include full state, partial/noisy state and two-frame
pixels, with convolutional and direct-input variants.

## Requirements

Run from `cart_pole/`:

```bash
python -m pip install -r requirements.txt
```

Alternatively, use the supplied environment configuration:

```bash
conda env create -f environment.yml
conda activate lnn
```

## Training and evaluation

Run commands from `cart_pole/`:

```bash
python scripts/collect_expert.py
python scripts/run_cell.py --config configs/bc_partial_direct_fcwiring.yaml --seed 0
python scripts/run_cell.py --config configs/rl_partial_direct_fcwiring.yaml --seed 0
```

Expert collection checks the LQR and creates training/validation datasets under
`results/expert_data/`. Each policy run writes metadata, checkpoint, training
history and evaluation metrics under `results/<configuration>/seed<seed>/`.

Inspect or run the available experiment grid:

```bash
python scripts/run_grid.py --dry-run --seeds 0 1 2 3
python scripts/run_grid.py --baseline-only --seeds 0 1 2 3
python scripts/run_grid.py --seeds 0 1 2 3 --only \
  bc_full_direct_fcwiring rl_full_direct_fcwiring \
  bc_partial_direct_fcwiring rl_partial_direct_fcwiring \
  bc_full_direct_ltc_fcwiring rl_full_direct_ltc_fcwiring \
  bc_partial_direct_ltc_fcwiring rl_partial_direct_ltc_fcwiring
python scripts/make_figures.py
```

The figure script summarizes the available run outputs. The grid also contains
NCP wiring, raw-pixel and MLP-frontend ablations.

## Models and task

| Core | Full state, direct | Partial/noisy, direct | Pixels, CNN |
| --- | --- | --- | --- |
| CfC / LTC, fully connected | BC + RL | BC + RL | BC + RL |
| CT-RNN / RNN / MLP | BC + RL | BC + RL | BC + RL |
| GRU / LSTM | BC + RL | BC + RL | BC + RL |

The standard recurrent width is 24, followed by four motor features and a linear
readout. GRU/LSTM retain that width and add gating parameters. The RNN, CT-RNN
and MLP baseline cores match trainable parameter counts.

The cart-pole CT-RNN learns one time constant per neuron, independent of input
and state. This differs from the quadrotor's fixed 0.1 s time constant.
`core.step(ts=1)` uses the nominal control interval as its time unit; converting
a recorded timescale to seconds requires the environment period.

The balance environment defaults to 20 ms and 500 steps. Training/evaluation
apply two 5 N, three-step impulses. Partial observation removes pole angular
velocity and adds noise to the remaining channels. The LQR sees true state;
the learner receives the selected observation stream. The PPO critic reads
detached recurrent features, so value loss does not update the recurrent
representation through that path.

## Metrics and internal analysis

`eval/rollout.py` sums episode rewards for return and records episode length,
RMS pole angle, cart position and action. The reward is one minus a quadratic
action penalty on nonterminal steps, with zero reward on a failure step.
A controller surviving all 500 steps can therefore have return below 500.

Per-controller summaries report mean and SD across evaluation episodes.
`make_figures.py` aggregates per-controller means across training seeds, keeping
that spread separate from episode variability. Training histories record elapsed
time; the expected-best statistic used in the paper's reliability analysis is
not calculated by the retained scripts.

`interpret/` provides probes, saliency and temporal diagnostics.
`liquid_interventions.py` provides state resets, CfC gate freezing and LTC
time-constant freezing. These fix internal quantities while hidden state can
continue evolving. The cart-pole LTC helper preserves the instantaneous drive
while fixing relaxation time. See the [analysis notes](../analysis/README.md)
for the conceptual correspondence with the paper.

## Layout

| Path | Contents |
| --- | --- |
| `src/cartpole_lnn/envs/` | Physics, observations and perturbations |
| `src/cartpole_lnn/experts/` | LQR and dataset generation |
| `src/cartpole_lnn/models/` | Frontends, liquid and baseline cores, policy |
| `src/cartpole_lnn/training/` | BC and recurrent PPO |
| `src/cartpole_lnn/eval/` | Rollouts and robustness sweeps |
| `src/cartpole_lnn/interpret/` | Temporal diagnostics, probes, saliency and wiring |
| `configs/` | Experiment settings |
| `analysis/stability/` | Local equilibrium/Jacobian diagnostics |
