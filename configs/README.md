# Behavioral-cloning configurations

`train.py` reads `../train_config.yaml` by default and writes the resolved
settings for each trained checkpoint into this directory.

Run training from the repository root:

```bash
python train.py --config train_config.yaml
```

The additional [BC template](publication_bc.yaml) uses repository-relative
`datasets/hover_dataset_{train,val,test}.npz` paths and the training split as
its normalization reference. It was copied from the current training settings;
using it is optional. The existing `train_config.yaml` keeps your local paths.

Saved checkpoint YAMLs specify model family, dimensions, frontend, input order,
dynamics version and normalization reference. Keep each checkpoint paired with
its original same-stem YAML. Replacing its configuration with a generic template
can change the meaning of the saved weights.
