# Final model comparison records

This directory is the tabulation-ready index for the corrected-axis retraining
experiments.

## Fixed comparison protocol

- Training cubes: 44
- Augmented training samples per epoch: 264
- Validation cubes: 19
- Independent test cubes: 5 (kept outside the repository)
- Training seed: 123
- Evaluation seed: 123
- Normalization: `legacy_standard`
- Patch size: `4 4 4`
- Mask ratio: `0.5`
- Metrics: masked valid-voxel MSE, signal-region MSE/MAE, PSNR, local
  slice-wise masked SSIM, and masked spectral-correlation MAE

Local experiment records retain:

1. Per-epoch validation-history JSON, including the complete run configuration.
2. Best-validation, best-signal, final, and periodic step checkpoints.
3. Standard-output and standard-error logs.
4. A separate independent-five-cube metrics JSON for the selected checkpoint.
5. A row in `results.csv`.

Only this summary, compact result tables, and their per-cube metric JSON files
are published in Git. The FITS data, checkpoints, detailed logs, and
machine-local paths remain excluded.

`results_tables.tex` contains publication-ready MSE-only and physics-loss
tables. Their sample standard deviations were regenerated from the five
per-cube fixed-mask evaluations stored in `*_table_metrics.json`.

## Device warning

PyTorch's seeded random mask is deterministic on a given device, but CPU and
CUDA random-number streams are not identical. Results evaluated on different
devices must not be treated as exact same-mask comparisons. The final table
will therefore re-evaluate all selected models with one device and preserve
the evaluation device in `results.csv`.
