# Evaluation and recurrent-state analysis

The `analysis` packages operate on saved BC or RL rollout bundles. They do not
change rewards, dynamics, policy equations, or training defaults. A result
bundle records its checkpoint, environment, integration settings, evaluation
seed, per-episode metrics, and step arrays in `metadata.json`, `summary.json`,
`episodes.csv`, and `steps.npz`.

Run commands from the repository root.

## Collect recurrent data

BC:

```bash
python scripts/evaluate_bc.py \
  --checkpoint checkpoints/MODEL.ckpt --config configs/MODEL.yaml \
  --label MODEL --mode closed-loop --episodes 100 --duration 8 --dwell-time 0 \
  --integration-method rk4 --integration-dt 0.0025 \
  --record-hidden --record-internal \
  --output-dir results/bc_recurrent
```

RL:

```bash
python -m rl.scripts.evaluate_models evaluate \
  --checkpoint rl/checkpoints/MODEL.zip --architecture auto \
  --episodes 100 --seed 0 --record-recurrent --record-internals \
  --output rl/results/recurrent/MODEL
```

## Linear probes and event summaries

BC recurrent summaries, probes, optional lag sensitivity, and plots:

```bash
python scripts/analyze_recurrent.py \
  results/bc_recurrent/MODEL/closed_loop --max-lag 50 --plot
```

RL linear probe and gate-aligned summary:

```bash
python -m rl.scripts.analyze_recurrent probe \
  --result rl/results/recurrent/MODEL --alpha 1

python -m rl.scripts.analyze_recurrent summary \
  --result rl/results/recurrent/MODEL \
  --event gate_crossing --pre 0.5 --post 1.0
```

Probe train/test splits are made by episode, not by individual timestep.
Decodability establishes that information is linearly accessible in recurrent
state; it does not establish that the action head uses that information.

## Perturbation and recovery

Collect an RL velocity-impulse sweep and align recurrent signals to the event:

```bash
python -m rl.scripts.evaluate_robustness \
  --checkpoint rl/checkpoints/MODEL.zip --architecture auto \
  --mode perturbation --stress-values 0 1 --episodes 100 \
  --perturbation-kind velocity --perturbation-vector 1 0 0 \
  --record-recurrent --output rl/results/velocity_impulse/MODEL

python -m rl.scripts.analyze_recurrent recovery \
  --result rl/results/velocity_impulse/MODEL/stress_001_1 \
  --event perturbation_onset
```

Use the same evaluation seeds and initial conditions for nominal and perturbed
runs. Recovery definitions and event times are stored in the result metadata.

## Memory and liquid interventions

Periodic recurrent-state reset is a collector option:

```text
BC: --memory-reset-interval K
RL: --memory-reset-interval K
```

Evaluate each of `K = 0, 1, 5, 10, 25, 50` into a separate directory. `K=0`
is the unreset baseline.

For CfC or LTC, first collect a nominal rollout with internal recording, then
freeze the per-neuron nominal liquid quantity in a second rollout:

```bash
python -m rl.scripts.evaluate_models evaluate \
  --checkpoint rl/checkpoints/MODEL.zip --architecture auto \
  --episodes 100 --record-recurrent --record-internals \
  --output rl/results/liquid_nominal/MODEL

python -m rl.scripts.evaluate_models evaluate \
  --checkpoint rl/checkpoints/MODEL.zip --architecture auto \
  --episodes 100 --record-recurrent --record-internals \
  --freeze-liquid-from-result rl/results/liquid_nominal/MODEL \
  --output rl/results/liquid_frozen/MODEL
```

This option freezes a liquid quantity, while hidden state continues to update.
The manuscript also describes hidden-state freezing; these are distinct interventions
and answer different questions about controller memory and adaptation.
For CfC this freezes the interpolation gate. For LTC it freezes the effective
`cm / total_conductance` quantity while the synaptic numerator remains dynamic.

## Sensitivity, memory decay, and stability

```bash
python -m rl.scripts.analyze_sensitivity history \
  --result rl/results/recurrent/MODEL --history 50 --samples 16

python scripts/analyze_memory_timescales.py \
  --domain rl --result rl/results/recurrent/MODEL \
  --output rl/results/recurrent/MODEL/local_memory

python -m rl.scripts.analyze_stability recurrent \
  --result rl/results/recurrent/MODEL --sample-index 100

python -m rl.scripts.analyze_stability closed-loop \
  --result rl/results/recurrent/MODEL --sample-index 100 \
  --epsilon 1e-4 1e-5 1e-6
```

These Jacobian and spectral-radius results are local diagnostics, not global
stability certificates. Closed-loop analysis rejects samples that do not meet
its stationarity and event-boundary checks.

## Result interpretation

- Full-cycle RL success requires eight reported gate crossings.
- BC success uses the configured hover criteria and dwell time; `dwell-time=0`
  gives a first-entry criterion. The manuscript describes final-state success;
  this is a different success definition.
- Bias and noise are applied in policy-observation coordinates after any
  environment normalization.
- Hidden-state norms and drift are comparable across conditions within one
  architecture, but not directly across differently parameterized state spaces.
- Success-conditioned quantities must be reported with success rate; retain
  failed trajectories for all-episode/censored comparisons.

Cart-pole mechanism analysis is documented in [its README](../cart_pole/README.md).


## Metric definitions and conceptual correspondence

| Quantity in the paper | Existing calculation | Assessment |
| --- | --- | --- |
| Motor-command MSE | `open_loop.open_loop_metrics`: mean squared prediction error over motor commands | Matches the MSE definition; clipped-action error is reported separately |
| Command smoothness | `metrics.rms_action_delta` and RL `action_metrics`: square root of the mean squared vector norm of consecutive command differences | Matches the stated formula; no division by the controller period |
| Quadrotor RL return | `rl/analysis/metrics.py`: sum of rewards in the episode | Matches episodic return |
| Quadrotor full-cycle success | `full_cycle_success`: at least eight reported gate passages | Matches the figure-eight success definition; use this field for gate tasks |
| BC hover tolerances | Position and velocity norms below 0.25 and roll/pitch norm below 0.3; yaw excluded | Thresholds match; the collector uses first entry/dwell rather than requiring the final state to qualify |
| BC command effort | `mec_action_sum_dt`: sum of applied motor-command fractions weighted by their held durations | Implements the command-integral proxy; the generic aggregate includes failed episodes, while the paper specifies successful episodes |
| LTC effective time constant | Capacitance divided by leak plus sensory and recurrent conductance | Matches the membrane-time-constant expression, evaluated at the incoming hidden state |
| CfC interpolation gate | `sigmoid(a(x,h) * dt + b(x,h))` | Matches the gate equation; the default CfC gate is dimensionless, not itself a time constant |
| Success uncertainty | Wilson interval on episode successes | Matches the interval used for reset experiments |
| Local stability | Eigenvalues of a local discrete closed-loop Jacobian | Spectral radius below one establishes local linear stability at the evaluated equilibrium |

For smoothness, compare the same action coordinates: the RL collector saves
policy actions and applied motor-command fractions as separate arrays.
`motor_command_01_delta_rms` is the smoothness of applied normalized commands.

The standalone BC simulators use different collection windows from the generic
collector. `Simulator_random_start.py` stops at first target entry but averages
its effort list over all runs. `Simulator_start_dataset.py` adds energy results
only for trajectories that reach the target and integrates up to target entry.
Thus a successful-only command-integral calculation already exists; the result
selected for reporting determines the success filter and integration window.
The supplied paper refers to MEC from an earlier work without giving its full
formula, so dimensional energy in joules is not established by this command
integral alone.

`--freeze-liquid-from-result` fixes a gate or an effective time constant while
hidden state continues to evolve. This differs from holding hidden state
constant. The quadrotor LTC intervention changes total conductance while keeping
the current numerator dynamic, so it changes both relaxation time and the
instantaneous equilibrium drive. The cart-pole LTC helper instead preserves the
drive while fixing relaxation time; these interventions are not equivalent.

Cart-pole `eval/rollout.py` reports mean and population SD across evaluation
episodes for one controller. `scripts/make_figures.py` groups the per-controller
means by configuration and computes sample SD across training seeds. This keeps
episode variability distinct from the between-seed variability in the paper.
The reliability sweep's expected-best calculation is not present in the retained
scripts; the existing training and rollout code does not compute that statistic.
