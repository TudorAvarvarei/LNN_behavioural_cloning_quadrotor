# Evaluation and recurrent-state analysis

The `analysis` packages operate on saved BC or RL rollout bundles. They do not
change rewards, dynamics, policy equations, or training defaults. A reproducible
bundle records its checkpoint, environment, integration settings, evaluation
seed, per-episode metrics, and step arrays in `metadata.json`, `summary.json`,
`episodes.csv`, and `steps.npz`.

Run commands from the repository root.

## Collect recurrent data

BC:

```bash
python scripts/evaluate_bc.py \
  --checkpoint checkpoints/MODEL.ckpt --config configs/MODEL.yaml \
  --mode closed-loop --episodes 100 --duration 8 --dwell-time 0 \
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
  gives the first-entry criterion used in the paper.
- Bias and noise are applied in policy-observation coordinates after any
  environment normalization.
- Hidden-state norms and drift are comparable across conditions within one
  architecture, but not directly across differently parameterized state spaces.
- Success-conditioned quantities must be reported with success rate; retain
  failed trajectories for all-episode/censored comparisons.
