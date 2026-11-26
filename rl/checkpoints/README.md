# Reinforcement-learning checkpoints

RL controllers use SB3 `.zip` checkpoints. Keep their training settings beside
the weights so that the observation layout, dynamics and policy can be restored.

The loader first looks for `<checkpoint-stem>.metadata.json`, then a shared
base-stem sidecar for `_N_steps` checkpoints, then directory `metadata.json`,
then metadata under `rl/runs/`. Malformed sidecars raise an error; unspecified
settings fall back to the current defaults.

Relevant settings include `policy_type`, training seed, observation flags,
normalization, controller period, motor dynamics, integration method, gate size,
recurrent critic and dynamics randomization. See [the RL README](../README.md).
New checkpoint outputs are ignored by Git.
