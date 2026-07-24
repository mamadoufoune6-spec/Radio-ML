import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import src.fits_dataset
import src.mae_model
import src.mae_model_linear
import src.mae_model_nca_concept


PATCH_SIZE = (4, 4, 4)
CUBE_SIZE = (64, 128, 128)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualise MAE radio cube predictions on a FITS evaluation cube."
    )
    parser.add_argument("--data-root", default="Data/phangs_alma_eval", help="Folder containing eval .fits cubes.")
    parser.add_argument("--checkpoint", default="checkpoints/mae_best.pt", help="MAE checkpoint to load.")
    parser.add_argument("--output", default="baseline_runs/fit_creation.png", help="PNG path for the visualisation.")
    parser.add_argument("--sample-index", type=int, default=0, help="Dataset sample index to visualise.")
    parser.add_argument("--freq-index", type=int, default=None, help="Frequency slice index. Defaults to the middle slice.")
    parser.add_argument("--num-slices", type=int, default=5, help="Number of frequency slices to show in the PNG.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the MAE mask used in the visualisation.")
    parser.add_argument("--patch-size", type=int, nargs=3, default=PATCH_SIZE, metavar=("PF", "PH", "PW"))
    parser.add_argument("--device", default=None, help="Override device, for example 'cpu' or 'cuda'.")
    return parser.parse_args()


def unpatchify_3d(patches, cube_size=CUBE_SIZE, patch_size=PATCH_SIZE, channels=1):
    """Invert src.mae_model.patchify_3d for patches shaped (B, N, patch_dim)."""
    p_f, p_h, p_w = patch_size
    f, h, w = cube_size
    n_f, n_h, n_w = f // p_f, h // p_h, w // p_w
    expected_patches = n_f * n_h * n_w
    expected_dim = channels * p_f * p_h * p_w

    if patches.shape[1] != expected_patches or patches.shape[2] != expected_dim:
        raise ValueError(
            "Patch tensor has incompatible shape "
            f"{tuple(patches.shape)} for cube_size={cube_size}, patch_size={patch_size}, channels={channels}."
        )

    x = patches.view(patches.shape[0], n_f, n_h, n_w, channels, p_f, p_h, p_w)
    x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return x.view(patches.shape[0], channels, f, h, w)


def load_model(checkpoint_path, device, patch_size=PATCH_SIZE):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    metadata = checkpoint.get("run_metadata", {}) if isinstance(checkpoint, dict) else {}
    architecture = metadata.get("model_architecture", "conv3d")
    common = {
        "patch_size": patch_size,
        "cube_size": CUBE_SIZE,
        "enc_dim": metadata.get("enc_dim", 192),
        "dec_dim": metadata.get("dec_dim", 256),
        "dec_depth": metadata.get("dec_depth", 4),
        "dec_heads": metadata.get("dec_heads", 8),
        "mask_ratio": metadata.get("mask_ratio", 0.5),
    }
    if architecture in ("nca", "nca_physics"):
        model = src.mae_model_nca_concept.build_model(
            device,
            **common,
            nca_hidden_channels=metadata.get("nca_hidden_channels", 8),
            nca_update_channels=metadata.get("nca_update_channels", 32),
            nca_steps=metadata.get("nca_steps", 4),
            clamp_visible=metadata.get("nca_clamp_visible", True),
        )
    elif architecture == "linear":
        model = src.mae_model_linear.build_model(device, **common)
    else:
        model = src.mae_model.build_model(
            device,
            **common,
            refine_channels=metadata.get("refine_channels", 16),
        )
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print("checkpoint architecture:", architecture)
    return model


def cube_from_mask(mask, cube_size=CUBE_SIZE, patch_size=PATCH_SIZE):
    patch_dim = int(np.prod(patch_size))
    patch_values = mask.float().unsqueeze(-1).expand(-1, -1, patch_dim)
    return unpatchify_3d(patch_values, cube_size=cube_size, patch_size=patch_size)


def assert_patch_roundtrip(x, patch_size=PATCH_SIZE, cube_size=CUBE_SIZE):
    patches = src.mae_model.patchify_3d(x, patch_size)
    restored = unpatchify_3d(patches, cube_size, patch_size, channels=x.shape[1])
    if not torch.equal(restored, x):
        max_diff = (restored - x).abs().max().item()
        raise RuntimeError(f"patchify/unpatchify order mismatch, max_abs_diff={max_diff}")


def robust_limits(*arrays):
    finite_arrays = [arr[np.isfinite(arr)].ravel() for arr in arrays]
    finite_arrays = [arr for arr in finite_arrays if arr.size]
    if not finite_arrays:
        return -1.0, 1.0
    values = np.concatenate(finite_arrays)
    if values.size == 0:
        return -1.0, 1.0
    lo, hi = np.percentile(values, [1, 99])
    if np.isclose(lo, hi):
        hi = lo + 1.0
    return float(lo), float(hi)


def choose_frequency_slices(total, freq_index=None, num_slices=5):
    if num_slices < 1:
        raise ValueError(f"num-slices must be at least 1, got {num_slices}.")
    if freq_index is not None:
        if freq_index < 0 or freq_index >= total:
            raise ValueError(f"freq-index must be between 0 and {total - 1}, got {freq_index}.")
        if num_slices == 1:
            return [freq_index]
        half = num_slices // 2
        start = max(0, min(freq_index - half, total - num_slices))
        stop = min(total, start + num_slices)
        return list(range(start, stop))
    if num_slices == 1:
        return [total // 2]
    return np.linspace(0, total - 1, min(num_slices, total), dtype=int).tolist()


def save_visualisation(source_path, x, pred_cube, recon_cube, eval_mask_cube, output_path, freq_index, num_slices):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return save_visualisation_with_pillow(
            source_path, x, pred_cube, recon_cube, eval_mask_cube, output_path, freq_index, num_slices
        )

    target = x[0, 0].detach().cpu().numpy()
    pred = pred_cube[0, 0].detach().cpu().numpy()
    recon = recon_cube[0, 0].detach().cpu().numpy()
    eval_mask = eval_mask_cube[0, 0].detach().cpu().numpy().astype(bool)
    masked_target = np.where(eval_mask, target, np.nan)
    masked_pred = np.where(eval_mask, pred, np.nan)
    error = np.where(eval_mask, np.abs(recon - target), np.nan)

    freq_slices = choose_frequency_slices(target.shape[0], freq_index, num_slices)
    vmin, vmax = robust_limits(masked_target[freq_slices], masked_pred[freq_slices], recon[freq_slices])
    err_vmin, err_vmax = robust_limits(error[freq_slices])
    columns = ["Target", "Eval target", "Eval prediction", "Reconstruction", "Eval error", "Eval mask"]

    fig, axes = plt.subplots(len(freq_slices), len(columns), figsize=(21, 3.4 * len(freq_slices)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    fig.suptitle(f"{Path(source_path).name} | frequency slices {freq_slices}", fontsize=12)

    for row, freq in enumerate(freq_slices):
        panels = [
            (target[freq], "magma", vmin, vmax),
            (masked_target[freq], "magma", vmin, vmax),
            (masked_pred[freq], "magma", vmin, vmax),
            (recon[freq], "magma", vmin, vmax),
            (error[freq], "viridis", err_vmin, err_vmax),
            (eval_mask[freq].astype(float), "gray", 0.0, 1.0),
        ]
        for col, (image, cmap, lo, hi) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(image, origin="lower", cmap=cmap, vmin=lo, vmax=hi)
            if row == 0:
                ax.set_title(columns[col])
            if col == 0:
                ax.set_ylabel(f"freq {freq}")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path, freq_slices


def normalise_to_uint8(image, vmin, vmax):
    scaled = (image - vmin) / max(vmax - vmin, 1e-6)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0)
    return (np.clip(scaled, 0.0, 1.0) * 255).astype(np.uint8)


def colourise_gray(image):
    return np.stack([image, image, image], axis=-1)


def colourise_heat(image):
    x = image.astype(np.float32) / 255.0
    red = np.clip(1.8 * x, 0.0, 1.0)
    green = np.clip(1.8 * (1.0 - np.abs(x - 0.55) * 1.8), 0.0, 1.0)
    blue = np.clip(1.4 * (1.0 - x), 0.0, 1.0)
    return (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)


def make_pillow_panel(title, image, vmin, vmax, heat=True):
    from PIL import Image, ImageDraw

    pixels = normalise_to_uint8(image, vmin, vmax)
    rgb = colourise_heat(pixels) if heat else colourise_gray(pixels)
    panel = Image.fromarray(rgb).resize((320, 320), resample=Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (320, 354), "white")
    canvas.paste(panel, (0, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 9), title, fill=(20, 20, 20))
    return canvas


def save_visualisation_with_pillow(source_path, x, pred_cube, recon_cube, eval_mask_cube, output_path, freq_index, num_slices):
    from PIL import Image, ImageDraw

    target = x[0, 0].detach().cpu().numpy()
    pred = pred_cube[0, 0].detach().cpu().numpy()
    recon = recon_cube[0, 0].detach().cpu().numpy()
    eval_mask = eval_mask_cube[0, 0].detach().cpu().numpy().astype(bool)
    masked_target = np.where(eval_mask, target, np.nan)
    masked_pred = np.where(eval_mask, pred, np.nan)
    error = np.where(eval_mask, np.abs(recon - target), np.nan)

    freq_slices = choose_frequency_slices(target.shape[0], freq_index, num_slices)
    vmin, vmax = robust_limits(masked_target[freq_slices], masked_pred[freq_slices], recon[freq_slices])
    err_vmin, err_vmax = robust_limits(error[freq_slices])
    rows = []
    for freq in freq_slices:
        rows.append(
            [
                make_pillow_panel(f"Target f{freq}", target[freq], vmin, vmax, heat=True),
                make_pillow_panel(f"Eval target f{freq}", masked_target[freq], vmin, vmax, heat=True),
                make_pillow_panel(f"Eval prediction f{freq}", masked_pred[freq], vmin, vmax, heat=True),
                make_pillow_panel(f"Reconstruction f{freq}", recon[freq], vmin, vmax, heat=True),
                make_pillow_panel(f"Eval error f{freq}", error[freq], err_vmin, err_vmax, heat=True),
                make_pillow_panel(f"Eval mask f{freq}", eval_mask[freq].astype(float), 0.0, 1.0, heat=False),
            ]
        )

    width = sum(panel.width for panel in rows[0])
    row_height = rows[0][0].height
    header_h = 34
    canvas = Image.new("RGB", (width, row_height * len(rows) + header_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 9), f"{Path(source_path).name} | frequency slices {freq_slices}", fill=(20, 20, 20))

    y_offset = header_h
    for row in rows:
        x_offset = 0
        for panel in row:
            canvas.paste(panel, (x_offset, y_offset))
            x_offset += panel.width
        y_offset += row_height

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return output_path, freq_slices


@torch.no_grad()
def main():
    args = parse_args()
    patch_size = tuple(args.patch_size)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    dataset = src.fits_dataset.FITSCubeDataset(
        root=args.data_root,
        out_f=CUBE_SIZE[0],
        out_h=CUBE_SIZE[1],
        out_w=CUBE_SIZE[2],
        deterministic=True,
    )
    if args.sample_index < 0 or args.sample_index >= len(dataset):
        raise ValueError(f"sample-index must be between 0 and {len(dataset) - 1}, got {args.sample_index}.")

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    x = valid = source_path = None
    for idx, batch in enumerate(loader):
        if idx == args.sample_index:
            x, valid, paths = batch
            source_path = paths[0]
            break

    x = x.to(device)
    valid = valid.to(device)
    assert_patch_roundtrip(x, patch_size, CUBE_SIZE)

    model = load_model(args.checkpoint, device, patch_size=patch_size)
    # Model construction consumes random numbers. Reset immediately before
    # masking so different architectures use the same evaluation mask.
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    pred, mask, _ = model(x)
    target = src.mae_model.patchify_3d(x, patch_size)
    valid_target = src.mae_model.patchify_3d(valid, patch_size)

    pred_cube = unpatchify_3d(pred, CUBE_SIZE, patch_size)
    recon_patches = torch.where(mask.bool().unsqueeze(-1), pred, target)
    recon_cube = unpatchify_3d(recon_patches, CUBE_SIZE, patch_size)

    eval_mask = mask.unsqueeze(-1) * valid_target
    mse = (((pred - target) ** 2) * eval_mask).sum() / eval_mask.sum().clamp(min=1)
    mae = ((pred - target).abs() * eval_mask).sum() / eval_mask.sum().clamp(min=1)
    eval_mask_cube = unpatchify_3d(eval_mask, CUBE_SIZE, patch_size)

    output_path, freq_slices = save_visualisation(
        source_path,
        x,
        pred_cube,
        recon_cube,
        eval_mask_cube,
        args.output,
        args.freq_index,
        args.num_slices,
    )

    print("source:", source_path)
    print("checkpoint:", args.checkpoint)
    print("device:", device)
    print("frequency slices:", freq_slices)
    print("masked valid MSE:", float(mse.item()))
    print("masked valid MAE:", float(mae.item()))
    print("saved visualisation:", output_path)


if __name__ == "__main__":
    main()
