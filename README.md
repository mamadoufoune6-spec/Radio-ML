# Radio Cube MAE

Masked autoencoders for reconstructing missing regions of three-dimensional
PHANGS-ALMA CO(2-1) spectral-line cubes. This repository compares a shared
transformer backbone with linear, Conv3D, and neural cellular automata (NCA)
reconstruction heads.

This is a reconstruction/inpainting study. It does **not** predict temporal
evolution, establish causality, or simulate the underlying astrophysics.

![Held-out NCA slice-loss reconstruction across five spectral slices](baseline_runs/physics_retrain_40ep/nca_slice_physics_epoch39_independent_sample.png)

*Example from an independent held-out cube using the selected 40-epoch NCA
slice-loss checkpoint. Columns show the target, masked evaluation target,
masked prediction, completed reconstruction, absolute evaluation error, and
mask across five spectral slices.*

## Experiment protocol

- Input cube after preprocessing: `1 x 64 x 128 x 128`
  (spectral, height, width).
- Patch size: `4 x 4 x 4`; random mask ratio: `0.5`.
- Training set: 44 independent cubes with six deterministic spatial
  augmentations per cube, giving 264 training samples per epoch.
- Validation set: 19 independent cubes.
- Final test set: five cubes held out from model development.
- Training and final masking seeds: `123`.
- Historical runs use `legacy_standard` normalization.
- Physics-labelled variants add slice-wise SSIM and positive-emission MSE to
  masked valid-voxel MSE. These are reconstruction priors, not a claim of
  physical simulation.

The five-cube test set is small, so the results below are exploratory rather
than a population-level estimate.

## Setup

Python 3.12 was used for the final runs.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

CUDA training requires a PyTorch build compatible with the local NVIDIA
driver. If necessary, install PyTorch using the command generated at
<https://pytorch.org/get-started/locally/> before installing the remaining
requirements. Exact versions from the tested environment are recorded in
[`config.json`](config.json); `requirements.txt` retains portable version
ranges rather than forcing one CUDA build.

## Data

FITS products are deliberately excluded from Git. The download utility queries
the public PHANGS-ALMA product index and pairs CO(2-1) moment-0 maps with
T-FITS cubes:

```powershell
python scripts\download_alma_cubes.py --max-pairs 69 --max-cube-size 1GB
python scripts\split_phangs_tfits.py --train-fraction 0.70
```

Review the archive terms and cite the PHANGS-ALMA data release appropriate to
the downloaded products. This repository does not grant redistribution rights
for those data.

The generic split command is a starting point, not the exact final split. The
reported experiments use the filename-only
[`manifests/final_split.csv`](manifests/final_split.csv), which contains no FITS
content or machine paths. Inspect it for target leakage before reusing it.

## Training

All experiment settings are command-line arguments and are stored in each
checkpoint as `run_metadata`. For example, the strongest tested configuration
was trained with:

```powershell
python train_mae.py `
  --model-architecture nca_physics `
  --train-root Data\phangs_alma_train `
  --val-root Data\phangs_alma_eval `
  --epochs 40 `
  --batch-size 4 `
  --val-batch-size 1 `
  --num-workers 0 `
  --seed 123 `
  --eval-seed 123 `
  --nca-hidden-channels 16 `
  --nca-update-channels 32 `
  --nca-steps 8 `
  --physics-ssim-weight 0.05 `
  --physics-moment0-weight 0 `
  --nca-positive-emission-mse-weight 0.05 `
  --best-checkpoint checkpoints\nca_slice_physics_best.pt `
  --best-signal-checkpoint checkpoints\nca_slice_physics_best_signal.pt `
  --final-checkpoint checkpoints\nca_slice_physics_final.pt `
  --eval-history-output baseline_runs\nca_slice_physics_history.json
```

See [TRAINING_RUNBOOK.md](TRAINING_RUNBOOK.md) for the plain-model commands,
checkpoint behaviour, and smoke tests.

## Evaluation

Final evaluation uses a fixed seed and the independent five-cube folder.
Current checkpoints contain enough metadata for the evaluator to infer the
architecture and model dimensions:

```powershell
python eval_mae.py `
  --checkpoint checkpoints\nca_slice_physics_best.pt `
  --data-root Data\phangs_independent_test_5 `
  --batch-size 1 `
  --eval-seed 123 `
  --quality-only `
  --metrics-output baseline_runs\heldout_metrics.json
```

`fit_creation.py` generates a qualitative masked-reconstruction panel from a
checkpoint. Generated PNGs are ignored because they can be regenerated.

## Held-out results

These are fixed-mask CUDA evaluations on the same five independent cubes.
Metrics are reported in normalized voxel units; PSNR and SSIM are computed by
the repository metric implementation.

| Model | Epochs | MSE | Signal MSE | PSNR (dB) | SSIM | Spectral corr. MAE |
|---|---:|---:|---:|---:|---:|---:|
| Linear | 20 | 27.0169 | 248.1986 | 24.7758 | 0.3742 | 0.4543 |
| Conv3D | 20 | 4.3480 | 38.6366 | 32.2846 | 0.7949 | 0.0499 |
| Conv3D | 40 | 3.0684 | 26.6829 | 33.6516 | 0.8170 | 0.0433 |
| Conv3D + slice loss | 20 | 3.8254 | 33.9356 | 32.7936 | 0.8229 | 0.0473 |
| Conv3D + slice loss | 40 | 2.8263 | 24.2311 | 33.9740 | 0.8212 | 0.0431 |
| NCA | 20 | 2.3004 | 20.2216 | 35.2868 | 0.8870 | 0.0339 |
| NCA | 40 | 1.3341 | 11.5158 | 37.4647 | **0.9204** | 0.0258 |
| NCA + slice loss | 20 | 1.9118 | 16.3270 | 35.9921 | 0.8818 | 0.0316 |
| NCA + slice loss | 40 | **1.0732** | **8.9857** | **38.2954** | 0.9186 | **0.0250** |

The complete machine-readable table, including checkpoint-selection criteria,
is in
[`baseline_runs/final_comparison/results.csv`](baseline_runs/final_comparison/results.csv).
The NCA slice-loss model has the best MSE and signal-region error in this
comparison, while plain NCA has a slightly higher SSIM. No uncertainty
intervals are claimed from only five test cubes.

### Same-mask qualitative comparison

The panels below use the same independent NGC4536 test cube, frequency slices
`[0, 15, 31, 47, 63]`, and seed-123 mask. Each model masks the same 8,192
patches. Linear MAE has no physics-loss counterpart because that variant was
not trained.

| Model | MSE-only loss | Slice-physics loss |
|---|---|---|
| Linear MAE | ![Linear MSE reconstruction](baseline_runs/pairwise_best_cube_figures/final_linear_mse_test_cube.png) | Not trained |
| Conv3D MAE | ![Conv3D MSE reconstruction](baseline_runs/pairwise_best_cube_figures/final_conv3d_mse_test_cube.png) | ![Conv3D physics-loss reconstruction](baseline_runs/pairwise_best_cube_figures/final_conv3d_physics_test_cube.png) |
| NCA H16/S8 | ![NCA MSE reconstruction](baseline_runs/pairwise_best_cube_figures/final_nca_mse_test_cube.png) | ![NCA physics-loss reconstruction](baseline_runs/pairwise_best_cube_figures/final_nca_physics_test_cube.png) |

## Repository contents

- `src/`: datasets, FITS loading, MAE core, model variants, and metrics.
- `train_mae.py`: reproducible training and checkpointing.
- `eval_mae.py`: fixed-mask quantitative evaluation.
- `fit_creation.py`: qualitative reconstruction panels.
- `scripts/`: download, split, noise-statistics, and baseline utilities.
- `tests/`: lightweight shape, round-trip, and loss checks.

Data, checkpoints, logs, local databases, manifests containing local paths,
and bulk generated outputs are intentionally ignored. Model weights should be
released separately only after data provenance and redistribution conditions
have been checked.

## AI assistance

AI tools assisted with iterative code review, debugging, repository cleanup,
and documentation. Scientific decisions, interpretation, verification, and
responsibility for the released work remain with the project author. Adapt
this statement to any institutional or publication policy that applies.

## License

No source-code license has yet been selected. Until the repository owner adds
a license, the code is not offered under an open-source licence. Data products
retain their original archive terms.
