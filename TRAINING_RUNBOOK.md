# Training runbook

Run commands from the repository root. Check `nvidia-smi` first and use a
validation batch size of one for the NCA physics model on limited-memory GPUs.

## Smoke test

This performs one optimizer step without validation:

```powershell
python train_mae.py `
  --model-architecture linear `
  --batch-size 1 `
  --num-workers 0 `
  --epochs 1 `
  --max-new-steps 1 `
  --skip-eval `
  --final-checkpoint checkpoints\smoke_test.pt
```

## Plain models

Change `MODEL` to `linear`, `conv3d`, or `nca`.

```powershell
$MODEL = "nca"
python train_mae.py `
  --model-architecture $MODEL `
  --epochs 40 `
  --batch-size 4 `
  --val-batch-size 1 `
  --num-workers 0 `
  --seed 123 `
  --eval-seed 123 `
  --nca-hidden-channels 16 `
  --nca-update-channels 32 `
  --nca-steps 8 `
  --best-checkpoint "checkpoints\${MODEL}_best.pt" `
  --best-signal-checkpoint "checkpoints\${MODEL}_best_signal.pt" `
  --final-checkpoint "checkpoints\${MODEL}_final.pt" `
  --eval-history-output "baseline_runs\${MODEL}_history.json"
```

NCA-only arguments are ignored by the linear and Conv3D builders.

## Slice-loss models

Use `conv3d_slice_physics` with
`--conv3d-positive-emission-mse-weight 0.05`, or `nca_physics` with
`--nca-positive-emission-mse-weight 0.05`. Both final experiments used
slice-wise SSIM weight `0.05` and moment-0 weight `0`.

## Resume

Set the new total epoch count and load the earlier checkpoint:

```powershell
python train_mae.py `
  --model-architecture nca `
  --epochs 40 `
  --resume-checkpoint checkpoints\nca_epoch20_final.pt `
  --best-checkpoint checkpoints\nca_epoch40_best.pt `
  --best-signal-checkpoint checkpoints\nca_epoch40_best_signal.pt `
  --final-checkpoint checkpoints\nca_epoch40_final.pt
```

The model, optimizer, global step, completed epoch, and original run metadata
are checkpointed. Random generators are seeded at process start, but their
exact internal states are not checkpointed; a resumed run is reproducibly
seeded but is not guaranteed to be bit-for-bit identical to one uninterrupted
run.

## Evaluation and records

Use `eval_mae.py --quality-only` for the final fixed-mask pass. Keep the compact
metrics JSON/CSV and the command configuration; do not commit checkpoints,
training logs, FITS data, or bulk figures to Git.
