# Fixed-hover behavioural-cloning evaluation

The analysis package evaluates the task implemented by this repository: each
episode starts from a randomized state and the policy must converge to the
fixed hover equilibrium at the map centre. It never constructs or scores a
time-parameterized reference trajectory.

## Repository findings encoded in the defaults

- `dx,dy,dz` are target-relative coordinates. The existing random-start and
  dataset-start simulators treat zero as the target, and the existing plot marks
  `(0,0,0)` as the target. World-frame results therefore use target position
  `(0,0,0)`.
- The existing success predicate requires position norm `< 0.25`, velocity norm
  `< 0.25`, and roll/pitch norm `< 0.3`. It does not use yaw or angular-rate
  thresholds. Analysis reuses these tolerances.
- The old predicate stopped at first entry. Analysis adds a clearly labeled,
  evaluation-only `0.5 s` dwell default. Set `--dwell-time 0` to reproduce
  first-entry behavior.
- The broad approach/neighborhood band defaults to `2x` those final tolerances
  and is explicitly configurable with `--near-target-scale`.
- The nominal random-start distribution is the implementation in
  `utils.quadrotor_sim.generate_starting_conditions`: signed horizontal offset
  magnitudes `[1,5]`, vertical offset `[-1,1]`, velocity `[-0.5,0.5]`,
  roll/pitch `[-2*pi/9,2*pi/9]`, yaw `[-pi,pi]`, angular rates `[-1,1]`, and
  external moments `[-0.01,0.01]`. Robustness scaling leaves yaw unchanged.
- Closed-loop dynamics are selected from the saved training dataset metadata.
  Bebop 1 uses the original reduced model; datasets declaring
  `bebop2_quadrotor_sim_matlab` use the corrected Bebop 2 aerodynamic model.
  Scalar mass, inertia, actuator, geometry and atmosphere values present in
  the dataset are checked against the selected implementation before rollout.
- Motor targets/actions are dimensionless command fractions. `get_data` does
  not normalize `u`; simulator application clips it to `[0,1]`, then maps it to
  target rotor speed between 5000 and 10000 RPM. Open-loop results include raw
  training-loss-space error, clipped applied-command error, and equivalent RPM
  error.

## Output contract

Every open- or closed-loop result directory contains:

```text
metadata.json
episodes.csv
summary.csv
summary.json
steps.npz
figures/
```

Closed-loop `steps.npz` contains episode/time indices, physical body/world
state, physical and normalized policy observations, the exact model input
window, applied motor action, target-error signals, phase/event codes,
termination/truncation/failure information, terminal states, and optional
hidden/internal arrays. Hidden and internal recording are off by default.

Open-loop `steps.npz` stores test episode IDs, predictions, and targets unless
`--no-save-predictions` is used. Plots can be recreated with
`scripts/plot_results.py` or `scripts/plot_comparison.py` without rerunning the
simulator.

## Main evaluation

Open-loop test-set imitation only:

```bash
python3 scripts/evaluate_bc.py \
  --checkpoint checkpoints/conv_cfc_default_n64_bebop2_baseline_correct_dataset.ckpt \
  --mode open-loop --dataset-split test \
  --output-dir results/paper_open_loop
```

Nominal randomized closed-loop hover evaluation:

```bash
python3 scripts/evaluate_bc.py \
  --checkpoint checkpoints/conv_cfc_default_n64_bebop2_baseline_correct_dataset.ckpt \
  --mode closed-loop --episodes 100 --seed 42 \
  --dt 0.01 --duration 4 --dwell-time 0.5 \
  --output-dir results/paper_closed_loop --plot
```

Multiple checkpoints can be passed by repeating `--checkpoint` and `--label`.
`--mode both` also runs the controller-only latency benchmark. The benchmark
uses batch size one, warm-up, inference mode, CUDA synchronization when
applicable, recurrent state propagation, and excludes loading/simulation time.

Dataset-initialized closed-loop MEC/MED at first hover entry:

```bash
python3 scripts/evaluate_bc_hover_energy.py \
  --dataset-path ../Simulation/datasets/hover_dataset_test_correct_yaw_tau_006.npz \
  --duration 4 --output-dir results/bc_hover_energy
```

With no `--checkpoint` arguments, this evaluates the six main architecture
checkpoints plus CT-RNN-v2. The model and recorded expert start from the same
dataset state. Success is the first sample satisfying the hover thresholds
(`dwell_time=0`); MEC and paired model-minus-expert MED stop at each
trajectory's own first entry. Horizon-censored metrics are also reported so
failed model rollouts are not silently excluded.

Recalculate success from stored rollouts under the same first-entry BC rule,
without rerunning any controller:

```bash
PYTHON_BIN=/home/schemin/miniconda3/envs/lnn/bin/python \
  ./scripts/recalculate_all_success_rates.sh
```

This scans the BC plant-mismatch, velocity-impulse, periodic-reset, bias/noise,
and timing campaigns. Success is the first entry inside the fixed-hover
thresholds (`dwell_time=0`); for the velocity impulse, the search begins at the
recorded perturbation onset. The script also integrates the applied four-motor
commands to report successful-arrival and horizon-censored MEC. It does not
read or modify RL results. The BC CT-RNN guard accepts only
`conv_ctrnn_n64_bebop2_20260921t152123z_epoch=19_val_loss=0.000099.ckpt`.
Use `scripts/recalculate_success_rates.py --help` to change the rule or scan
additional result roots. Outputs are written to
`results/recalculated_success_rates/`.

Re-run the selected full-observation RL table experiments with 100 fresh
episodes per condition (seed 0), without overwriting the earlier 10/20-episode
results:

```bash
./rl/run_selected_table_evaluations_100.sh all
```

The resumable runner covers nominal performance, rigid-body/actuator plant
mismatch at 10% and 20% (aerodynamic coefficients fixed), the +1 m/s velocity
impulse, matched/nominal policy timing at 5/10/20 ms, periodic recurrent-state
reset, and the paired position-channel bias/noise experiment. Results go to
`rl/results/figure8_selected_100ep/`. It compiles CSV, Markdown, and LaTeX
tables at the end. To compile again without rerunning evaluations:

```bash
./rl/run_selected_table_evaluations_100.sh compile
```

Aggregate checkpoint/seed results:

```bash
python3 scripts/aggregate_bc.py \
  results/seed1/closed_loop results/seed2/closed_loop results/seed3/closed_loop \
  --output-dir results/seed_aggregate
```

Wilson intervals describe episode-level success uncertainty within a
checkpoint. Student-t intervals are calculated across training-seed means, not
across pooled episodes.

## Sample efficiency

Training fractions are opt-in and select complete trajectories before any
sequence-window construction. Set `sample_efficiency.enabled`, `fraction`, and
`seed` in `train_config.yaml`, then run `python3 train.py`.

```yaml
experiment_id: cfc_frac25_seed42
sample_efficiency:
  enabled: true
  fraction: 0.25
  seed: 42
```

The 100% selector returns the original arrays unchanged. Saved configs record
requested/actual fractions, trajectory/transition counts, selection seed and
an index hash. Evaluate validation (`--dataset-split val`), test and closed loop
with `evaluate_bc.py`, then summarize bundles:

```bash
python3 scripts/evaluate_sample_efficiency.py results/frac25 results/frac50 results/frac100 \
  --output-dir results/sample_efficiency
python3 scripts/plot_comparison.py results/sample_efficiency/sample_efficiency.csv \
  --kind sample_efficiency --output-dir results/sample_efficiency/figures
```

## Robustness and recovery

Initial-condition scales use paired nominal samples across levels:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT --mode initial_conditions \
  --levels 1,1.5,2,3 --episodes 100 --output-dir results/ic_sweep --plot
```

Scale one component with `--scale-component position`, `velocity`, `attitude`,
or `angular_rates`. These are empirical recovery-region curves, not formal
regions of attraction.

Physical-observation noise and rate-only noise:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT --mode observation_noise \
  --levels 0,0.001,0.003 --features p,q,r --output-dir results/pqr_noise
```

Temporary full-state policy dropout is applied in physical observation space,
before normalization, without changing input size:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT --mode dropout \
  --levels 0,0.1,0.2,0.5 --features vx,vy,vz --dropout-mode freeze \
  --dropout-trigger settled_hover --output-dir results/velocity_dropout
```

Control-period robustness preserves physical episode duration. `matched` sends
the actual evaluation dt to explicit-time models; `nominal` changes environment
dt while retaining nominal model dt. A fixed smaller integration substep keeps
the controller-rate sweep separate from numerical integration:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT --mode dt \
  --levels 0.005,0.01,0.02 --model-timespan-mode nominal --nominal-model-dt 0.01 \
  --integration-dt 0.0025 \
  --output-dir results/dt_mismatch
```

Sweep numerical integration while keeping the controller and model period at
0.01 s:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT \
  --mode integration_dt --levels 0.01,0.005,0.0025,0.001 --dt 0.01 \
  --output-dir results/integration_sweep --plot
```

Test a real actuator-command FIFO. `steps.npz` stores the applied command as
`action` and the policy output as `commanded_action`:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT \
  --mode actuator_delay --levels 0,1 --dt 0.01 --duration 8 --episodes 200 \
  --output-dir results/actuator_delay --plot
```

Test paired per-episode Bebop 2 parameter mismatch:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT \
  --mode dynamics --levels 0,0.1,0.2 --duration 8 --episodes 100 \
  --output-dir results/dynamics_mismatch --plot
```

Withhold the exact external moments from the policy while retaining them in
the simulated dynamics:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT \
  --mode external_moment_blanking --levels 0,1 --duration 8 --episodes 100 \
  --output-dir results/external_moment_blanking --plot
```

Controlled recovery begins only after dwell-confirmed hover:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT --mode perturbation \
  --levels 0,0.5,1,1.5 --perturb-position 1,0,0 --duration 8 \
  --output-dir results/hover_recovery
```

Sweep tables include nominal differences, percentage degradation, normalized
success AUC, and the first configured degradation threshold.

## Recurrent, probe, saliency, and gains

First collect detailed data:

```bash
python3 scripts/evaluate_bc.py --checkpoint CHECKPOINT --mode closed-loop \
  --episodes 100 --record-hidden --record-internal --output-dir results/recurrent
```

Then analyze it without simulation:

```bash
python3 scripts/analyze_recurrent.py results/recurrent/MODEL/closed_loop \
  --probe-test-fraction 0.25 --probe-alpha 1 \
  --saliency-samples-per-phase 20 --max-lag 50 --plot
```

The ridge probe split unit is always a complete episode; scalers are fit only
on probe-training episodes. It reports per-variable and grouped R2 for position,
velocity, attitude and angular rates, plus recovery/approach/hover phases.

Instantaneous sensitivity/local learned gain is `du/dx` in physical observation
coordinates with incoming hidden state fixed. Lag saliency differentiates
through an unbroken recurrent unroll and is stored separately. No global linear
controller interpretation is made.

For the installed ncps implementation, dense default/no-gate CfC records the
exact interpolation gate, pure CfC records the exact exponential decay rate and
its reciprocal, and LTC records `cm / total_conductance` at the incoming state
before ODE unfolds. Wired CfC/NCP dynamic gates are marked unsupported rather
than inferred from a dense-cell formula; NCP hidden activity and wiring groups
remain available. `internal_quantities_by_phase.csv` reports the mean, standard
deviation, median, interquartile range and extrema for each supported quantity.

## Local stability

```bash
python3 scripts/analyze_stability.py results/recurrent/MODEL/closed_loop --plot
```

The script first checks tail drift, action variation, position radius, velocity
and angular-rate oscillation. It refuses to call a drifting tail an equilibrium.
The finite-difference map includes physical state, four actuator rotor-speed
states, recurrent state, and any required observation history. It evaluates two
epsilon scales, saves Jacobians/eigenvalues, and labels spectral-radius results
as local evidence only. `analysis.stability` also provides recurrent-state
Jacobians, finite-time products, and an optional common-quadratic Lyapunov/LMI
helper when `cvxpy` is installed and a defensible local model family is supplied.
Adams-Bashforth/Moulton rollouts are rejected because legacy step files do not
record their previous-derivative memory; Euler, RK4 and implicit integration are
supported.

## Causal recurrent tests

These tests are evaluation-time interventions; checkpoints are never modified.
Periodic memory reset is available for every recurrent BC model. `K=0` is the
nominal control and `K=1` removes all across-step recurrent memory (an explicit
input sequence window, when configured, is deliberately retained):

```bash
for K in 0 1 5 10 25 50; do
  python3 scripts/evaluate_bc.py --checkpoint CHECKPOINT --mode closed-loop \
    --episodes 100 --seed 42 --record-hidden --memory-reset-interval "$K" \
    --output-dir "results/memory_k${K}"
done
```

Run that sweep separately for architecture-matched full-state and
partial-observation checkpoints. Do not force partial-observation labels onto a
full-state checkpoint, because its input dimension was fixed during training.

Event-aligned displacement, action, gate/time-constant, and recovery plots reuse
the existing detailed rollout:

```bash
python3 scripts/evaluate_bc.py --checkpoint CHECKPOINT --mode closed-loop \
  --episodes 100 --seed 42 --duration 8 --perturb-after-hover \
  --perturb-velocity 1,0,0 --record-hidden --record-internal \
  --output-dir results/event_nominal
python3 scripts/analyze_recurrent.py results/event_nominal/MODEL/closed_loop \
  --event-window=-0.5,1.5 --plot
```

`hidden_displacement` is measured from the last saved hidden state before each
event. Dense default/no-gate CfC and dense LTC internals are supported. Wired
NCP-CfC is deliberately rejected because it has several layer-local gates; pure
CfC is rejected by gate freezing because its liquid quantity is a decay rate,
not an interpolation gate.

Freeze a dense liquid model to the per-neuron mean measured in a nominal run:

```bash
python3 scripts/evaluate_bc.py --checkpoint CHECKPOINT --mode closed-loop \
  --episodes 100 --seed 42 --record-hidden --record-internal \
  --output-dir results/liquid_nominal
python3 scripts/evaluate_bc.py --checkpoint CHECKPOINT --mode closed-loop \
  --episodes 100 --seed 42 --record-hidden --record-internal \
  --freeze-liquid-from-result results/liquid_nominal/MODEL/closed_loop \
  --output-dir results/liquid_frozen
```

For LTC this holds `cm / total_conductance` fixed per neuron but retains the
dynamic synaptic reversal-potential numerator; it isolates time-scale adaptation
without freezing the whole cell.

Paired bias/noise drift requires three runs with the same checkpoint, episode
count, and seed:

```bash
python3 scripts/evaluate_bc.py --checkpoint CHECKPOINT --mode closed-loop --episodes 100 --seed 42 \
  --record-hidden --output-dir results/drift_nominal
python3 scripts/evaluate_bc.py --checkpoint CHECKPOINT --mode closed-loop --episodes 100 --seed 42 \
  --record-hidden --observation-bias .05 --bias-features p,q,r --output-dir results/drift_bias
python3 scripts/evaluate_bc.py --checkpoint CHECKPOINT --mode closed-loop --episodes 100 --seed 42 \
  --record-hidden --observation-noise .05 --noise-features p,q,r --output-dir results/drift_noise
python3 scripts/compare_latent_drift.py \
  --nominal results/drift_nominal/MODEL/closed_loop \
  --bias results/drift_bias/MODEL/closed_loop \
  --noise results/drift_noise/MODEL/closed_loop --output results/latent_drift
```

The comparison uses only exact shared `(episode_id, step)` pairs, so early
termination is not padded or compared against a different physical time.

## Paired model comparisons

Evaluations made with the same seed contain the same initial states. Compare
two closed-loop result directories with paired bootstrap intervals and an exact
McNemar test:

```bash
python3 scripts/compare_paired.py REFERENCE/closed_loop CANDIDATE/closed_loop \
  --output-dir results/paired/reference_vs_candidate
```

This measures evaluation-episode uncertainty and does not replace independently
trained seeds.

## Deliberately unsupported or limited items

- The simulator exposes no ground/map-boundary/excess-attitude termination
  events. Evaluation therefore does not invent them. It reports numerical
  failure, timeout after reaching a neighborhood without stabilization, or
  timeout without reaching the neighborhood.
- `dataset.with_delay` denotes supervised target alignment
  `x_t -> u_(t+delay)`. Training remains an action-prediction horizon rather
  than a simulated delay. Evaluation can separately add an actuator-command
  FIFO with `--mode actuator_delay`.
- An external-force injection API and a trustworthy instantaneous mapping from
  motor commands through actuator dynamics to virtual thrust/moments are not
  exposed. Recovery supports position, velocity, attitude and angular-rate
  state perturbations; local gains remain in motor-command coordinates.
- The optional LMI helper cleanly reports a skipped status if `cvxpy` or local
  model families are unavailable. Infeasibility is never interpreted as proof
  of nonlinear instability.
