# Behavioral-cloning checkpoints

BC checkpoints use the `.ckpt` format. Pair each checkpoint with the same-stem
resolved YAML under `../configs/`, preserving its architecture, input order,
normalization reference and dynamics version.

Several older YAMLs omit `model.type`, and the older CT-RNN weights use a
different recurrent implementation from the current model. These settings
matter when loading existing controllers. Filenames alone do not define the
architecture or input preprocessing.

Existing tracked checkpoints remain in Git; new checkpoint outputs are ignored.
