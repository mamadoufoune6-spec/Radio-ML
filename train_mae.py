import argparse
import json
import os
import random
import sys
import time

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

import src.fits_dataset
import src.mae_model
import src.mae_model_conv3d
import src.mae_model_conv3d_physics
import src.mae_model_conv3d_slice_physics
import src.mae_model_linear
import src.mae_model_nca_concept
import src.mae_model_nca_physics
import src.metric

# Default experiment sizes.
BATCH_SIZE = 16
NUM_WORKERS = 4
EPOCHS = 50
CUBE_SIZE = (64, 128, 128)

def parse_args(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    config_args, _ = config_parser.parse_known_args(argv)

    parser = argparse.ArgumentParser(description="Train the MAE radio cube model.")
    parser.add_argument(
        "--config",
        default=None,
        help="JSON file containing parser option names and values. Explicit CLI options override it.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--val-batch-size",
        type=int,
        default=None,
        help="Validation batch size. Defaults to --batch-size; lower it when quality metrics need more memory.",
    )
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=123, help="Seed for model, masking, crops, and shuffling.")
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=123,
        help="Fixed seed for validation masks so every checkpoint is evaluated on the same masked voxels.",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after this many optimizer steps.")
    parser.add_argument("--max-new-steps", type=int, default=None, help="Stop after this many optimizer steps in this run.")
    parser.add_argument("--eval-every-epochs", type=int, default=1, help="Run validation every N epochs; final epoch is always validated.")
    parser.add_argument("--log-every", type=int, default=100, help="Print/log training loss every N steps after warm-up.")
    parser.add_argument("--warmup-log-steps", type=int, default=20, help="Use frequent logging for the first N new steps.")
    parser.add_argument("--warmup-log-every", type=int, default=2, help="Print/log every N steps during warm-up logging.")
    parser.add_argument("--train-root", default="Data/phangs_alma_train")
    parser.add_argument("--val-root", default="Data/phangs_alma_eval")
    parser.add_argument(
        "--normalization",
        choices=src.fits_dataset.NORMALIZATION_MODES,
        default="legacy_standard",
        help="Cube normalization. legacy_standard preserves all previous runs; noise_mad uses raw FITS median/MAD.",
    )
    parser.add_argument("--normalization-stats", default=None, help="Precomputed JSON statistics required by noise_mad.")
    parser.add_argument(
        "--physics-per-sample-mse",
        action="store_true",
        help="Average masked MSE per cube before averaging the batch; opt-in to preserve historical losses.",
    )
    parser.add_argument("--best-checkpoint", default="checkpoints/mae_best.pt")
    parser.add_argument("--best-signal-checkpoint", default="checkpoints/mae_best_signal.pt")
    parser.add_argument("--final-checkpoint", default="checkpoints/mae_final.pt")
    parser.add_argument("--step-checkpoint-template", default="checkpoints/mae_step{step}.pt")
    parser.add_argument("--eval-checkpoint-template", default=None, help="Optional checkpoint path template containing {epoch} and/or {step}; saved after every evaluation.")
    parser.add_argument("--eval-history-output", default=None, help="Optional JSON file updated after every evaluation.")
    parser.add_argument("--resume-checkpoint", default=None, help="Checkpoint to resume model and optimizer state from.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip validation before saving final checkpoint.")
    parser.add_argument("--patch-size", type=int, nargs=3, default=(4, 4, 4), metavar=("PF", "PH", "PW"))
    parser.add_argument("--mask-ratio", type=float, default=0.5, help="Fraction of patches to mask.")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--enc-dim", type=int, default=192, help="Encoder token embedding dimension.")
    parser.add_argument("--dec-dim", type=int, default=256, help="Decoder token embedding dimension.")
    parser.add_argument("--dec-depth", type=int, default=4)
    parser.add_argument("--dec-heads", type=int, default=8)
    parser.add_argument(
        "--model-architecture",
        choices=("linear", "conv3d", "conv3d_physics", "conv3d_slice_physics", "nca", "nca_physics"),
        default="conv3d",
    )
    parser.add_argument(
        "--no-conv-refiner",
        action="store_false",
        dest="use_conv_refiner",
        help="Legacy alias for selecting the Linear architecture with --model-architecture conv3d.",
    )
    parser.add_argument("--refine-channels", type=int, default=16)
    parser.add_argument(
        "--physics-ssim-weight",
        type=float,
        default=0.05,
        help="SSIM loss weight for --model-architecture conv3d_physics.",
    )
    parser.add_argument(
        "--physics-moment0-weight",
        type=float,
        default=0.1,
        help="Masked moment-0 loss weight for --model-architecture conv3d_physics.",
    )
    parser.add_argument(
        "--physics-emission-mse-weight",
        type=float,
        default=0.25,
        help="Masked emission-focused MSE weight for physics-aware architectures.",
    )
    parser.add_argument(
        "--physics-emission-threshold-k",
        type=float,
        default=3.0,
        help="Robust sigma threshold for emission-focused MSE in physics-aware architectures.",
    )
    parser.add_argument(
        "--nca-positive-emission-mse-weight",
        type=float,
        default=0.0,
        help="Opt-in positive-only emission MSE weight for --model-architecture nca_physics.",
    )
    parser.add_argument(
        "--conv3d-positive-emission-mse-weight",
        type=float,
        default=0.0,
        help="Opt-in positive-only emission MSE weight for conv3d_slice_physics.",
    )
    parser.add_argument("--nca-hidden-channels", type=int, default=8)
    parser.add_argument("--nca-update-channels", type=int, default=32)
    parser.add_argument("--nca-steps", type=int, default=4)
    parser.add_argument("--nca-no-clamp-visible", action="store_false", dest="nca_clamp_visible")
    parser.add_argument(
        "--freeze-mae-backbone",
        action="store_true",
        help="Train only the NCA refiner parameters; intended for NCA ablations.",
    )
    parser.set_defaults(use_conv_refiner=True)
    parser.set_defaults(nca_clamp_visible=True)

    if config_args.config:
        with open(config_args.config, encoding="utf-8") as file:
            config = json.load(file)
        if not isinstance(config, dict):
            raise ValueError("Training config must be a JSON object")
        valid_options = {action.dest for action in parser._actions}
        unknown_options = sorted(set(config) - valid_options)
        if unknown_options:
            raise ValueError(
                "Unknown training config option(s): " + ", ".join(unknown_options)
            )
        parser.set_defaults(**config)

    return parser.parse_args(argv)


def save_ckpt(path, model, optim, step, epoch, metadata=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    checkpoint = {
        "model": model.state_dict(),
        "optim": optim.state_dict(),
        "step": step,
        "epoch": epoch,
    }

    if metadata is not None:
        checkpoint["run_metadata"] = metadata

    temporary_path = path + ".tmp"
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def save_eval_history(path, run_metadata, evaluations):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    history = {
        "run": run_metadata,
        "evaluations": evaluations,
    }

    temporary_path = path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    os.replace(temporary_path, path)


@torch.no_grad()  # Disable gradient calculations during evaluation.
def evaluate_signal_metrics(model, data_loader, device, patch_size=(4, 4, 4)):
    was_training = model.training
    model.eval()
    accumulator = src.metric.MetricAccumulator(cube_size=CUBE_SIZE, patch_size=patch_size)

    for x, valid, _ in data_loader:
        x = x.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        with autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred, mask, _ = model(x, valid)
        accumulator.update(x, valid, pred, mask)

    model.train(was_training)
    return accumulator.compute()


def build_training_model(args, device, patch_size):
    """Build the selected model and return the module that owns its loss."""
    common_options = {
        "patch_size": patch_size,
        "enc_dim": args.enc_dim,
        "dec_dim": args.dec_dim,
        "dec_depth": args.dec_depth,
        "dec_heads": args.dec_heads,
        "mask_ratio": args.mask_ratio,
    }

    if args.model_architecture in ("nca", "nca_physics"):
        model_module = (
            src.mae_model_nca_physics
            if args.model_architecture == "nca_physics"
            else src.mae_model_nca_concept
        )
        model = model_module.build_model(
            device,
            **common_options,
            nca_hidden_channels=args.nca_hidden_channels,
            nca_update_channels=args.nca_update_channels,
            nca_steps=args.nca_steps,
            clamp_visible=args.nca_clamp_visible,
        )
        loss_module = model_module if args.model_architecture == "nca_physics" else src.mae_model_linear

    elif args.model_architecture in ("conv3d_physics", "conv3d_slice_physics"):
        model_module = (
            src.mae_model_conv3d_slice_physics
            if args.model_architecture == "conv3d_slice_physics"
            else src.mae_model_conv3d_physics
        )
        model = model_module.build_model(
            device,
            **common_options,
            use_conv_refiner=args.use_conv_refiner,
            refine_channels=args.refine_channels,
        )
        loss_module = model_module

    elif args.model_architecture == "linear" or not args.use_conv_refiner:
        if args.model_architecture != "linear":
            print("--no-conv-refiner is deprecated; use --model-architecture linear")
        model = src.mae_model_linear.build_model(
            device,
            **common_options,
        )
        loss_module = src.mae_model_linear

    else:
        model = src.mae_model_conv3d.build_model(
            device,
            **common_options,
            refine_channels=args.refine_channels,
        )
        loss_module = src.mae_model_linear

    return model, loss_module


def compute_loss(args, loss_module, pred, target, mask, valid_target, patch_size):
    """Compute the loss configured for the selected model architecture."""
    if args.model_architecture not in ("conv3d_physics", "conv3d_slice_physics", "nca_physics"):
        return loss_module.mae_loss(pred, target, mask, valid_target)

    loss_options = {
        "patch_size": patch_size,
        "ssim_weight": args.physics_ssim_weight,
        "emission_signal_threshold_k": args.physics_emission_threshold_k,
    }

    if args.model_architecture == "conv3d_physics":
        loss_options["moment0_weight"] = args.physics_moment0_weight
        loss_options["emission_mse_weight"] = args.physics_emission_mse_weight
    elif args.model_architecture == "conv3d_slice_physics":
        loss_options["moment0_weight"] = 0.0
        loss_options["emission_mse_weight"] = args.conv3d_positive_emission_mse_weight
    else:
        loss_options["moment0_weight"] = args.physics_moment0_weight
        loss_options["per_sample_mse"] = args.physics_per_sample_mse
        loss_options["emission_mse_weight"] = args.nca_positive_emission_mse_weight

    return loss_module.mae_loss(pred, target, mask, valid_target, **loss_options)


@torch.no_grad()
def evaluate_model(args, model, data_loader, device, loss_module, patch_size):
    """Compute validation loss and quality metrics from one set of predictions."""
    was_training = model.training
    model.eval()
    accumulator = src.metric.MetricAccumulator(cube_size=CUBE_SIZE, patch_size=patch_size)
    loss_sum = 0.0
    sample_count = 0

    rng_devices = []
    if device.type == "cuda":
        rng_devices.append(device.index if device.index is not None else torch.cuda.current_device())

    # Preserve the training RNG state while making every validation mask identical.
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(args.eval_seed)
        for x, valid, _ in data_loader:
            x = x.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)

            with autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred, mask, _ = model(x, valid)
                target = loss_module.patchify_3d(x, patch_size=patch_size)
                valid_target = loss_module.patchify_3d(valid, patch_size=patch_size)
                loss = compute_loss(
                    args,
                    loss_module,
                    pred,
                    target,
                    mask,
                    valid_target,
                    patch_size,
                )

            batch_size = x.shape[0]
            loss_sum += float(loss.item()) * batch_size
            sample_count += batch_size
            accumulator.update(x, valid, pred, mask)

    model.train(was_training)
    if sample_count == 0:
        raise ValueError("Validation data loader produced no batches")

    return loss_sum / sample_count, accumulator.compute()


def train(args=None):
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    args = parse_args() if args is None else args
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    patch_size = tuple(args.patch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    run_metadata = vars(args).copy()
    run_metadata["patch_size"] = list(patch_size)
    evaluation_history = []

    try:
        print("starting training setup...", flush=True)

        print("building train dataset...", flush=True)
        train_ds = src.fits_dataset.FITSCubeDataset(
            root=args.train_root,
            out_f=CUBE_SIZE[0],
            out_h=CUBE_SIZE[1],
            out_w=CUBE_SIZE[2],

            spatial_augmentation_enabled=True,
            normalization=args.normalization,
            normalization_stats=args.normalization_stats,
        )
        print("building validation dataset...", flush=True)
        val_ds = src.fits_dataset.FITSCubeDataset(
            root=args.val_root,
            out_f=CUBE_SIZE[0],
            out_h=CUBE_SIZE[1],
            out_w=CUBE_SIZE[2],
            deterministic=True,
            normalization=args.normalization,
            normalization_stats=args.normalization_stats,
        )

        print("building data loaders...", flush=True)
        train_dl = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )
        val_dl = DataLoader(
            val_ds,
            batch_size=args.val_batch_size or args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )

        print("device:", device)
        print("train dataset samples:", len(train_ds))
        print("raw train cubes:", len(train_ds.files))
        print("validation cubes:", len(val_ds.files))
        print("train batches per epoch:", len(train_dl))
        print("validation batches:", len(val_dl))

        model, loss_module = build_training_model(args, device, patch_size)
        step = 0
        start_epoch = 0
        if args.resume_checkpoint:
            ckpt = torch.load(args.resume_checkpoint, map_location=device)
            model.load_state_dict(ckpt["model"], strict=True)
            step = int(ckpt.get("step", 0))
            resume_epoch = int(ckpt.get("epoch", -1))
            start_epoch = resume_epoch + 1
            print(f"resumed checkpoint: {args.resume_checkpoint}")
            print(f"resume epoch: {resume_epoch} next epoch: {start_epoch} step: {step}")

        if args.freeze_mae_backbone:
            if args.model_architecture not in ("nca", "nca_physics"):
                raise ValueError("--freeze-mae-backbone is only implemented for NCA architectures")
            for name, param in model.named_parameters():
                param.requires_grad = name.startswith("nca_refiner.")
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
            print(f"frozen MAE backbone parameters: {frozen}")
            print(f"trainable NCA refiner parameters: {trainable}")

        model.train()
        trainable_parameters = [p for p in model.parameters() if p.requires_grad]
        if not trainable_parameters:
            raise ValueError("No trainable parameters remain after applying freeze options.")
        optim = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
        scaler = GradScaler(device="cuda", enabled=(device.type == "cuda"))

        if args.resume_checkpoint:
            try:
                optim.load_state_dict(ckpt["optim"])
            except (KeyError, ValueError) as exc:
                print(f"optimizer state was not resumed: {exc}")
                print("continuing with a fresh optimizer; this is expected when changing trainable refiner parameters.")

        log_every = max(1, args.log_every)
        warmup_log_steps = max(0, args.warmup_log_steps)
        warmup_log_every = max(1, args.warmup_log_every)
        save_every = 200
        best_val = float("inf")
        best_signal = float("inf")
        t0 = time.time()

        stop_training = False
        last_epoch = -1
        new_steps = 0
        for epoch in range(start_epoch, args.epochs):
            last_epoch = epoch
            print(f"starting epoch {epoch} at global step {step}", flush=True)
            for x, valid, _ in train_dl:
                x = x.to(device, non_blocking=True)
                valid = valid.to(device, non_blocking=True)

                with autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred, mask, _ = model(x, valid)
                    target = loss_module.patchify_3d(x, patch_size=patch_size)
                    valid_target = loss_module.patchify_3d(valid, patch_size=patch_size)
                    loss = compute_loss(
                        args,
                        loss_module,
                        pred,
                        target,
                        mask,
                        valid_target,
                        patch_size,
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss at epoch {epoch}, step {step}: {loss.item()}"
                    )

                optim.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
                in_warmup_logging = new_steps < warmup_log_steps
                should_log_step = (
                    (in_warmup_logging and new_steps % warmup_log_every == 0)
                    or (not in_warmup_logging and step % log_every == 0)
                )
                if should_log_step:
                    dt = time.time() - t0
                    print(
                        f"[epoch {epoch} step {step} new_step {new_steps}] "
                        f"loss={loss.item():.6f} time={dt:.1f}s",
                        flush=True,
                    )
                    t0 = time.time()

                if step % save_every == 0 and step > 0:
                    checkpoint_path = args.step_checkpoint_template.format(step=step)
                    save_ckpt(checkpoint_path, model, optim, step, epoch, run_metadata)
                    print(f"saved checkpoint at step {step}")

                step += 1
                new_steps += 1
                if args.max_steps is not None and step >= args.max_steps:
                    stop_training = True
                    break
                if args.max_new_steps is not None and new_steps >= args.max_new_steps:
                    stop_training = True
                    break

            # The loop variables retain the final full training batch. NCA
            # physics runs are close to the GPU limit, so release those
            # tensors and gradient buffers before allocating validation
            # workspaces.
            optim.zero_grad(set_to_none=True)
            del x, valid, pred, mask, target, valid_target, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()

            should_eval = (
                not args.skip_eval
                and (
                    (epoch + 1) % max(1, args.eval_every_epochs) == 0
                    or stop_training
                    or epoch == args.epochs - 1
                )
            )
            if should_eval:
                val_loss, quality_metrics = evaluate_model(
                    args,
                    model,
                    val_dl,
                    device,
                    loss_module,
                    patch_size,
                )
                signal_mse = quality_metrics["signal_region_mse"]
                previous = evaluation_history[-1] if evaluation_history else None
                evaluation_record = {
                    "epoch": epoch,
                    "step": step,
                    "val_loss": float(val_loss),
                    **quality_metrics,
                    "decrease_vs_previous": {
                        "val_loss": None if previous is None else previous["val_loss"] - float(val_loss),
                        "signal_region_mse": (
                            None
                            if previous is None or previous["signal_region_mse"] is None or signal_mse is None
                            else previous["signal_region_mse"] - signal_mse
                        ),
                    },
                }
                evaluation_history.append(evaluation_record)
                if args.eval_history_output:
                    save_eval_history(args.eval_history_output, run_metadata, evaluation_history)
                    print(f"saved evaluation history: {args.eval_history_output}")
                if args.eval_checkpoint_template:
                    eval_checkpoint = args.eval_checkpoint_template.format(epoch=epoch, step=step)
                    save_ckpt(eval_checkpoint, model, optim, step, epoch, run_metadata)
                    print(f"saved evaluation checkpoint: {eval_checkpoint}")
                signal_text = "not available" if signal_mse is None else f"{signal_mse:.6f}"
                print(f"[epoch {epoch}] val_loss={val_loss:.6f} signal_region_mse={signal_text}")
                if val_loss < best_val:
                    best_val = val_loss
                    save_ckpt(args.best_checkpoint, model, optim, step, epoch, run_metadata)
                    print(f"saved new best checkpoint at step {step} with val loss {val_loss:.6f}")
                if signal_mse is not None and signal_mse < best_signal:
                    best_signal = signal_mse
                    save_ckpt(args.best_signal_checkpoint, model, optim, step, epoch, run_metadata)
                    print(f"saved new best signal checkpoint at step {step} with signal MSE {signal_mse:.6f}")
                if device.type == "cuda":
                    # Quality metrics temporarily allocate large full-cube
                    # workspaces. Return their cached blocks before the next
                    # training epoch to avoid allocator fragmentation.
                    torch.cuda.empty_cache()

            if stop_training:
                print(f"stopped early after {step} steps")
                break

        save_ckpt(args.final_checkpoint, model, optim, step, last_epoch, run_metadata)
        print("training done.")

        model.eval()
        with torch.no_grad():
            x, valid, _ = next(iter(train_dl))
            x = x.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            pred, mask, _ = model(x, valid)
            target = loss_module.patchify_3d(x, patch_size=patch_size)
            valid_target = loss_module.patchify_3d(valid, patch_size=patch_size)
            zero_pred = torch.zeros_like(target)

            mse_model = ((pred - target) ** 2).mean(dim=-1)
            mse_zero = ((zero_pred - target) ** 2).mean(dim=-1)
            mse_model = (mse_model * mask).sum() / (mask.sum() + 1e-6)
            mse_zero = (mse_zero * mask).sum() / (mask.sum() + 1e-6)

            mask_voxels = mask.unsqueeze(-1) * valid_target
            mse_model_valid = (((pred - target) ** 2) * mask_voxels).sum() / mask_voxels.sum().clamp(min=1)
            mse_zero_valid = (((zero_pred - target) ** 2) * mask_voxels).sum() / mask_voxels.sum().clamp(min=1)

            print(f"Final MSE on masked patches - model: {mse_model.item():.6f}, zero baseline: {mse_zero.item():.6f}")
            print(
                "Final valid-voxel MSE on masked patches - "
                f"model: {mse_model_valid.item():.6f}, zero baseline: {mse_zero_valid.item():.6f}"
            )
        return {
            "best_val_loss": best_val,
            "best_signal_mse": best_signal,
            "final_step": step,
            "final_epoch": last_epoch,
            "final_masked_patch_mse_model": float(mse_model.item()),
            "final_valid_voxel_mse_model": float(mse_model_valid.item()),
        }
    except Exception:
        print("training failed; see the traceback for details", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    train()
