# Behavioral-cloning datasets

The quadrotor BC pipeline reads trajectory arrays from `.npz` files. Dataset
paths are configured in `train_config.yaml` and saved with each trained model.
The optimal-control dataset generator is maintained separately.

Each trajectory contains position, velocity, attitude, body rates, rotor speeds,
constant external moments and normalized motor-command targets. The loader
appends the trajectory's elapsed-time channel when enabled. Composite labels
`omega` and `u` each expand to four motor channels.

Normalization bounds are derived from the configured normalization dataset and
reused for training and evaluation. Preserve that reference when using an
existing checkpoint. Dataset binaries are ignored by Git.
