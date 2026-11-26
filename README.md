# When Do Liquid Neural Networks Help Direct Control?

Behavioral cloning (BC) and reinforcement learning (RL) experiments for direct
control of a Bebop 2 quadrotor and a continuous-action cart-pole. The code
compares feedforward, recurrent and liquid controllers and includes tools for
performance, timing, robustness and internal-state analysis.

## Requirements

Install the dependencies in the repository root:

```bash
python -m pip install -r requirements.txt
```

The cart-pole benchmark has its own requirements and environment configuration;
see [cart_pole/README.md](cart_pole/README.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `train.py`, `utils/` | Quadrotor BC training, models, preprocessing and simulation |
| `scripts/evaluate_bc.py`, `analysis/` | BC evaluation, metrics and recurrent-state analysis |
| `rl/` | Quadrotor RL policies, environments and evaluation |
| `cart_pole/` | Matched BC/RL benchmark with state and visual observations |
| `configs/`, `checkpoints/` | Saved BC configurations and weights |
| `datasets/` | BC trajectory datasets |

Quadrotor BC and cart-pole contain MLP, RNN, CT-RNN, CfC, LTC, GRU and LSTM
implementations. The current quadrotor RL training entry point exposes MLP,
RNN, CT-RNN, CfC and LTC. Its `legacy_ppo` package contains policy classes used
by the active trainer.

## Behavioral cloning

Set dataset paths and model settings in `train_config.yaml`, then run:

```bash
python train.py --config train_config.yaml
```

| Family | `frontend` | `model.type` |
| --- | --- | --- |
| MLP | `none` | `mlp` |
| RNN | `conv` | `simplernn` |
| CT-RNN | `conv` | `ctrnn` |
| CfC | `conv` | `cfc` |
| LTC | `conv` | `ltc` |
| GRU | `conv` | `gru` |
| LSTM | `conv` | `lstm` |

The recurrent models use a common elapsed-time interface. CT-RNN, CfC and LTC
use elapsed time in their updates; RNN, GRU and LSTM ignore it. The local
quadrotor CT-RNN integrates the tanh state equation with explicit Euler and a
fixed 0.1 s time constant. MLP can disable the appended time channel with
`dataset.dt_input: false`.

Evaluate a checkpoint with its saved YAML:

```bash
python scripts/evaluate_bc.py \
  --checkpoint checkpoints/MODEL.ckpt --config configs/MODEL.yaml --label MODEL \
  --mode closed-loop --episodes 100 --seed 42 --duration 8 \
  --dt 0.01 --integration-method rk4 --integration-dt 0.0025 --dwell-time 0 \
  --output-dir results/bc_nominal
```

`--mode both` also evaluates open-loop prediction errors on the configured
dataset. The example above uses first-entry hover success; the distinction
from final-state success is described below.

Timing and robustness options can be added to that command:

| Condition | Options |
| --- | --- |
| Matched controller period | `--dt 0.005 --model-timespan-mode matched` |
| Fixed model period | `--dt 0.02 --model-timespan-mode nominal --nominal-model-dt 0.01` |
| Plant mismatch | `--dynamics-randomization 0.1 --fixed-aerodynamics` |
| Body-rate bias | `--observation-bias 0.1 --bias-features p,q,r` |
| Body-rate noise | `--observation-noise 0.1 --noise-features p,q,r` |
| Velocity impulse | `--perturb-velocity 1,0,0 --perturb-after-hover` |
| Recurrent-state reset | `--memory-reset-interval 25` |
| Record internal state | `--record-hidden --record-internal` |

Use separate output directories for different conditions. Reusing seeds makes
initial-condition comparisons consistent.

## Metrics and calculations

The definitions below describe the existing calculations and their relationship
to the paper. They are a conceptual code review; no retraining is required.

| Quantity | Existing calculation | Relationship to the paper |
| --- | --- | --- |
| Open-loop MSE | Mean squared prediction error over samples and motor channels | Matches the stated MSE definition |
| Command smoothness | `sqrt(mean(sum((u[k] - u[k-1])**2)))` | Matches the stated vector RMS difference; it is not divided by the controller period |
| RL return | Sum of environment rewards over an episode | Matches episodic return |
| RL full-cycle success | At least eight environment-reported gate passages | Matches completion of one figure-eight cycle |
| Wilson intervals | Wilson score bounds for an episode success proportion | Matches the stated success error bars |
| LTC effective time constant | Membrane capacitance divided by leak plus sensory and recurrent conductance | Matches the effective-time-constant equation, sampled at the incoming hidden state |

Three definitions need care when relating results to the paper:

- **BC success:** the position, velocity and roll/pitch tolerances match, but
  `episode_metrics` uses first entry (`dwell-time=0`) or a dwell interval. The
  paper describes checking the final state. Entering hover and later leaving
  it can therefore count differently.
- **BC effort/MEC:** `mec_action_sum_dt` integrates the sum of applied motor
  command fractions over the collected trajectory. The generic summary
  averages all episodes, while the paper reports MEC over successful episodes.
  The paper refers to an earlier work for MEC's detailed definition, so this
  command integral alone does not establish the complete MEC convention.
- **Freezing interventions:** `--freeze-liquid-from-result` fixes the CfC gate
  or LTC effective time constant while hidden state continues to evolve. It
  does not implement the hidden-state freezing described in the paper.

The paper also distinguishes position-channel bias in the original quadrotor
RL comparisons from body-rate bias in the added GRU/LSTM comparisons. The
selected channels determine the meaning of that metric.

See [analysis/README.md](analysis/README.md) for implementation details and
analysis commands, [rl/README.md](rl/README.md) for quadrotor RL, and
[cart_pole/README.md](cart_pole/README.md) for the matched benchmark.
