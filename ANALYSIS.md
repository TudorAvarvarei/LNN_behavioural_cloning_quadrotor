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
sequence-window construction. The normal configuration remains unchanged.
These commands are examples; they do not run automatically:

```bash
python3 train.py --dataset-fraction 0.25 --subset-seed 42 --experiment-id cfc_frac25_seed42
python3 train.py --dataset-fraction 0.50 --subset-seed 42 --experiment-id cfc_frac50_seed42
python3 train.py --dataset-fraction 1.00 --subset-seed 42 --experiment-id cfc_frac100_seed42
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
  --levels 0.1,0.2,0.5 --features vx,vy,vz --dropout-mode freeze \
  --dropout-trigger settled_hover --output-dir results/velocity_dropout
```

Control-period robustness preserves physical episode duration. `matched` sends
the actual evaluation dt to explicit-time models; `nominal` changes environment
dt while retaining nominal model dt:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT --mode dt \
  --levels 0.005,0.01,0.02 --model-timespan-mode nominal --nominal-model-dt 0.01 \
  --output-dir results/dt_mismatch
```

Controlled recovery begins only after dwell-confirmed hover:

```bash
python3 scripts/evaluate_robustness.py --checkpoint CHECKPOINT --mode perturbation \
  --levels 0.5,1,1.5 --perturb-position 1,0,0 --duration 8 \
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
remain available.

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

## Deliberately unsupported or limited items

- The simulator exposes no ground/map-boundary/excess-attitude termination
  events. Evaluation therefore does not invent them. It reports numerical
  failure, timeout after reaching a neighborhood without stabilization, or
  timeout without reaching the neighborhood.
- Actuator-tau, aerodynamic and general parameter-randomization sweeps are not
  added because the simulator exposes those as module constants rather than a
  safe per-rollout configuration. Observation noise/dropout, initial-condition
  scaling, timing variation and state perturbations are supported.
- No Bebop-1-to-Bebop-2 fine-tuning implementation exists in this folder.
  Training/evaluation metadata and cross-checkpoint aggregation accept
  `transfer.initialization_source` and `fine_tuning_epochs`, enabling comparison
  when such checkpoints are provided, without inventing a transfer method.
- An external-force injection API and a trustworthy instantaneous mapping from
  motor commands through actuator dynamics to virtual thrust/moments are not
  exposed. Recovery supports position, velocity, attitude and angular-rate
  state perturbations; local gains remain in motor-command coordinates.
- The optional LMI helper cleanly reports a skipped status if `cvxpy` or local
  model families are unavailable. Infeasibility is never interpreted as proof
  of nonlinear instability.
