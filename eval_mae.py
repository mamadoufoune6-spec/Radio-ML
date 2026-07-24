import argparse
import os
import time
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

import src.fits_dataset
import src.metric
import src.mae_model_conv3d
import src.mae_model_conv3d_physics
import src.mae_model_conv3d_slice_physics
import src.mae_model_linear
import src.mae_model_nca_concept
import src.mae_model_nca_physics
from src.mae_core import patchify_3d, masked_mse_loss as mae_loss


def save_ckpt(path, model, optim, step, epoch):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optim": optim.state_dict(),
            "step": step,
            "epoch": epoch,
        },
        path,
    )


@torch.no_grad()
def evaluate(
    model,
    dl,
    device,
    patch_size=(4, 4, 4),
    model_architecture: str = "conv3d",
    physics_ssim_weight: float = 0.05,
    physics_moment0_weight: float = 0.1,
    physics_emission_mse_weight: float = 0.25,
    physics_emission_threshold_k: float = 3.0,
    physics_per_sample_mse: bool = False,
):
    model.eval()
    losses = []

    for x, valid, _ in dl:
        x = x.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        with autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred, mask, _ = model(x, valid)
            if model_architecture in ("conv3d_physics", "conv3d_slice_physics", "nca_physics"):
                model_ops = (
                    src.mae_model_nca_physics
                    if model_architecture == "nca_physics"
                    else src.mae_model_conv3d_slice_physics
                    if model_architecture == "conv3d_slice_physics"
                    else src.mae_model_conv3d_physics
                )
                target = model_ops.patchify_3d(x, patch_size=patch_size)
                valid_target = model_ops.patchify_3d(valid, patch_size=patch_size)
                loss = model_ops.mae_loss(
                    pred,
                    target,
                    mask,
                    valid_target,
                    patch_size=patch_size,
                    ssim_weight=physics_ssim_weight,
                    moment0_weight=physics_moment0_weight,
                    **(
                        {
                            "emission_mse_weight": physics_emission_mse_weight,
                            "emission_signal_threshold_k": physics_emission_threshold_k,
                        }
                        if model_architecture in ("conv3d_physics", "conv3d_slice_physics")
                        else {
                            "per_sample_mse": physics_per_sample_mse,
                            "emission_mse_weight": physics_emission_mse_weight,
                            "emission_signal_threshold_k": physics_emission_threshold_k,
                        }
                    ),
                )
            else:
                target = patchify_3d(x, patch_size=patch_size)
                valid_target = patchify_3d(valid, patch_size=patch_size)
                loss = mae_loss(pred, target, mask, valid_target)

        losses.append(float(loss.item()))

    model.train()
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def compare_padded_and_valid_metrics(model, dl, device, patch_size=(4, 4, 4)):
    model.eval()
    sums = {
        "model_padded": 0.0,
        "zero_padded": 0.0,
        "model_valid": 0.0,
        "zero_valid": 0.0,
        "padded_count": 0.0,
        "valid_count": 0.0,
    }

    for x, valid, _ in dl:
        x = x.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        pred, mask, _ = model(x, valid)
        target = patchify_3d(x, patch_size=patch_size)
        valid_target = patchify_3d(valid, patch_size=patch_size)
        zero = torch.zeros_like(target)

        model_voxels = (pred - target) ** 2
        zero_voxels = (zero - target) ** 2
        model_patch = model_voxels.mean(dim=-1)
        zero_patch = zero_voxels.mean(dim=-1)
        mask_patch = mask.float()
        mask_voxels = mask_patch.unsqueeze(-1) * valid_target.float()

        sums["model_padded"] += (model_patch * mask_patch).sum().item()
        sums["zero_padded"] += (zero_patch * mask_patch).sum().item()
        sums["padded_count"] += mask_patch.sum().item()

        sums["model_valid"] += (model_voxels * mask_voxels).sum().item()
        sums["zero_valid"] += (zero_voxels * mask_voxels).sum().item()
        sums["valid_count"] += mask_voxels.sum().item()

    model.train()
    return {
        "model_padded": sums["model_padded"] / max(sums["padded_count"], 1.0),
        "zero_padded": sums["zero_padded"] / max(sums["padded_count"], 1.0),
        "model_valid": sums["model_valid"] / max(sums["valid_count"], 1.0),
        "zero_valid": sums["zero_valid"] / max(sums["valid_count"], 1.0),
        "masked_patches": sums["padded_count"],
        "valid_masked_voxels": sums["valid_count"],
    }


@torch.no_grad()
def evaluate_quality_metrics(model, dl, device, output_path="baseline_runs/latest_eval_metrics.json", patch_size=(4, 4, 4)):
    model.eval()
    accumulator = src.metric.MetricAccumulator(cube_size=(64, 128, 128), patch_size=patch_size)

    for x, valid, _ in dl:
        x = x.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        pred, mask, _ = model(x, valid)
        accumulator.update(x, valid, pred, mask)

    metrics = accumulator.compute()
    src.metric.save_metrics(metrics, output_path)
    model.train()
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate an MAE radio cube checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/mae_best.pt")
    parser.add_argument("--metrics-output", default="baseline_runs/latest_eval_metrics.json")
    parser.add_argument("--data-root", default="Data/phangs_alma_eval")
    parser.add_argument(
        "--normalization",
        choices=src.fits_dataset.NORMALIZATION_MODES,
        default="legacy_standard",
    )
    parser.add_argument("--normalization-stats", default=None)
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        default=None,
        metavar=("PF", "PH", "PW"),
        help="Override checkpoint metadata. Older checkpoints default to 4 4 4.",
    )
    parser.add_argument(
        "--model-architecture",
        choices=("linear", "conv3d", "conv3d_physics", "conv3d_slice_physics", "nca", "nca_physics"),
        default=None,
        help="Override checkpoint metadata. Older checkpoints without metadata default to conv3d.",
    )
    parser.add_argument("--mask-ratio", type=float, default=None, help="Override the checkpoint mask ratio.")
    parser.add_argument("--eval-seed", type=int, default=123)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--quality-only",
        action="store_true",
        help="Run one fixed-mask quality-metric pass and skip redundant diagnostic passes.",
    )
    parser.add_argument("--nca-hidden-channels", type=int, default=None)
    parser.add_argument("--nca-update-channels", type=int, default=None)
    parser.add_argument("--nca-steps", type=int, default=None)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    metadata = ckpt.get("run_metadata", {})
    patch_size = tuple(args.patch_size or metadata.get("patch_size", (4, 4, 4)))

    val_ds = src.fits_dataset.FITSCubeDataset(
        root=args.data_root,
        out_f=64,
        out_h=128,
        out_w=128,
        deterministic=True,
        normalization=args.normalization,
        normalization_stats=args.normalization_stats,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    print("val files:", len(val_ds))
    print("val batches:", len(val_dl))

    architecture = args.model_architecture or metadata.get("model_architecture", "conv3d")
    mask_ratio = args.mask_ratio if args.mask_ratio is not None else metadata.get("mask_ratio", 0.5)
    common = {
        "patch_size": patch_size,
        "mask_ratio": mask_ratio,
        "enc_dim": metadata.get("enc_dim", 192),
        "dec_dim": metadata.get("dec_dim", 256),
        "dec_depth": metadata.get("dec_depth", 4),
        "dec_heads": metadata.get("dec_heads", 8),
    }
    if architecture == "linear":
        model = src.mae_model_linear.build_model(device, **common)
    elif architecture in ("nca", "nca_physics"):
        model = src.mae_model_nca_concept.build_model(
            device,
            **common,
            nca_hidden_channels=(
                args.nca_hidden_channels
                if args.nca_hidden_channels is not None
                else metadata.get("nca_hidden_channels", 8)
            ),
            nca_update_channels=(
                args.nca_update_channels
                if args.nca_update_channels is not None
                else metadata.get("nca_update_channels", 32)
            ),
            nca_steps=args.nca_steps if args.nca_steps is not None else metadata.get("nca_steps", 4),
            clamp_visible=metadata.get("nca_clamp_visible", True),
        )
    else:
        model = src.mae_model_conv3d.build_model(
            device,
            **common,
            refine_channels=metadata.get("refine_channels", 16),
        )

    missing, unexpected = model.load_state_dict(ckpt["model"], strict=True)
    print("loaded checkpoint:", args.checkpoint)
    print("model architecture:", architecture)
    print("missing keys:", missing)
    print("unexpected keys:", unexpected)

    if args.quality_only:
        torch.manual_seed(args.eval_seed)
        quality_metrics = evaluate_quality_metrics(
            model,
            val_dl,
            device,
            output_path=args.metrics_output,
            patch_size=patch_size,
        )
        print("QUALITY metrics:", quality_metrics)
        print("saved quality metrics:", args.metrics_output)
        return

    torch.manual_seed(args.eval_seed)
    val_loss = evaluate(
        model,
        val_dl,
        device,
        patch_size=patch_size,
        model_architecture=architecture,
        physics_ssim_weight=metadata.get("physics_ssim_weight", 0.05),
        physics_moment0_weight=metadata.get("physics_moment0_weight", 0.1),
        physics_emission_mse_weight=(
            metadata.get("nca_positive_emission_mse_weight", 0.0)
            if architecture == "nca_physics"
            else metadata.get("conv3d_positive_emission_mse_weight", 0.0)
            if architecture == "conv3d_slice_physics"
            else metadata.get("physics_emission_mse_weight", 0.25)
        ),
        physics_emission_threshold_k=metadata.get("physics_emission_threshold_k", 3.0),
        physics_per_sample_mse=metadata.get("physics_per_sample_mse", False),
    )
    print("VAL loss:", val_loss)
    

    torch.manual_seed(args.eval_seed)
    with torch.no_grad():
        x, valid, _ = next(iter(val_dl))
        x = x.to(device)
        valid = valid.to(device)

        pred, mask, _ = model(x, valid)
        target = patchify_3d(x, patch_size)
        valid_target = patchify_3d(valid, patch_size)

        mse_model = ((pred-target)**2).mean(dim=-1)
        zero = torch.zeros_like(target)
        mse_zero = ((zero-target)**2).mean(dim=-1)

        mse_model = (mse_model*mask).sum()/mask.sum()
        mse_zero = (mse_zero*mask).sum()/mask.sum()

        mask_voxels = mask.unsqueeze(-1) * valid_target
        mse_model_valid = (((pred-target)**2)*mask_voxels).sum()/mask_voxels.sum().clamp(min=1)
        mse_zero_valid = (((zero-target)**2)*mask_voxels).sum()/mask_voxels.sum().clamp(min=1)

        print("BATCH padded model:", mse_model.item(), "zero:", mse_zero.item())
        print("BATCH valid model:", mse_model_valid.item(), "zero:", mse_zero_valid.item())

    torch.manual_seed(args.eval_seed)
    metrics = compare_padded_and_valid_metrics(model, val_dl, device, patch_size=patch_size)
    print("VAL padded model:", metrics["model_padded"], "zero:", metrics["zero_padded"])
    print("VAL valid model:", metrics["model_valid"], "zero:", metrics["zero_valid"])
    print("masked patches:", metrics["masked_patches"], "valid masked voxels:", metrics["valid_masked_voxels"])

    torch.manual_seed(args.eval_seed)
    quality_metrics = evaluate_quality_metrics(model, val_dl, device, output_path=args.metrics_output, patch_size=patch_size)
    print("QUALITY MSE:", quality_metrics["mse"])
    print("QUALITY signal region MSE:", quality_metrics["signal_region_mse"])
    print("QUALITY signal region MAE:", quality_metrics["signal_region_mae"])
    print("QUALITY PSNR:", quality_metrics["psnr"])
    print("QUALITY SSIM:", quality_metrics["ssim"])
    print("QUALITY spectral correlation MAE:", quality_metrics["spectral_correlation_mae"])
    print("saved quality metrics:", args.metrics_output)



if __name__ == "__main__":
    main()
