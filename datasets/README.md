# Behavioral-cloning datasets

Dataset binaries are intentionally not stored in Git. Download the versioned
paper artifact and place the four `.npz` files listed in the root README here.
The training, validation, and test splits contain 90,000, 9,000, and 1,000
complete 199-step trajectories, respectively. Keep the accompanying checksum
manifest so that dataset identity can be verified before training.

The optimal-control dataset generator is not part of this controller repository;
retraining therefore requires the released dataset artifact rather than only the
Git checkout.
