"""Physics-aware loss for the NCA-refined radio-cube MAE.

The network architecture is intentionally inherited unchanged from
``mae_model_nca_concept``.  This keeps NCA checkpoints architecture-compatible
while giving this experiment its own loss implementation.
"""

import torch
import torch.nn.functional as F

from src.mae_core import patchify_3d, unpatchify_3d
from src.mae_model_nca_concept import (
    MAE_BlockA_NCA,
    SeparableLaplacianNCARefiner,
    SeparableLaplacianPerception,
    build_model,
)


def _masked_cube(pred, target, mask, valid, patch_size, cube_size):
    """Return cube-shaped predictions, targets, and masked-valid weights."""
    mask_voxels = mask.float().unsqueeze(-1).expand_as(target)
    if valid is not None:
        mask_voxels = mask_voxels * valid.float()

    kwargs = {
        "cube_size": cube_size,
        "patch_size": patch_size,
        "channels": 1,
    }
    return (
        unpatchify_3d(pred.float(), **kwargs),
        unpatchify_3d(target.float(), **kwargs),
        unpatchify_3d(mask_voxels.float(), **kwargs),
        mask_voxels,
    )


def _slice_wise_ssim_loss(
    pred_cube,
    target_cube,
    weight_cube,
    window_size: int = 7,
    eps: float = 1e-6,
):
    """Windowed 2D SSIM, evaluated independently on every spectral slice."""
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")

    batch, channels, spectral, height, width = pred_cube.shape
    if channels != 1:
        raise ValueError("Slice-wise SSIM currently expects one intensity channel")

    pred_2d = pred_cube.permute(0, 2, 1, 3, 4).reshape(batch * spectral, 1, height, width)
    target_2d = target_cube.permute(0, 2, 1, 3, 4).reshape(batch * spectral, 1, height, width)
    weight_2d = weight_cube.permute(0, 2, 1, 3, 4).reshape(batch * spectral, 1, height, width)

    padding = window_size // 2
    support = F.avg_pool2d(weight_2d, window_size, stride=1, padding=padding)
    support_safe = support.clamp(min=eps)

    def weighted_mean(values):
        return F.avg_pool2d(values * weight_2d, window_size, stride=1, padding=padding) / support_safe

    mu_pred = weighted_mean(pred_2d)
    mu_target = weighted_mean(target_2d)
    var_pred = (weighted_mean(pred_2d.square()) - mu_pred.square()).clamp(min=0)
    var_target = (weighted_mean(target_2d.square()) - mu_target.square()).clamp(min=0)
    covariance = weighted_mean(pred_2d * target_2d) - mu_pred * mu_target

    # A stable per-cube range avoids making SSIM depend on a single slice outlier.
    masked_target = target_cube.masked_fill(~weight_cube.bool(), float("nan"))
    flat = masked_target.flatten(1)
    data_min = torch.nan_to_num(flat.nanquantile(0.01, dim=1), nan=0.0)
    data_max = torch.nan_to_num(flat.nanquantile(0.99, dim=1), nan=1.0)
    data_range = (data_max - data_min).clamp(min=eps)
    data_range = data_range.repeat_interleave(spectral).view(-1, 1, 1, 1)
    c1 = (0.01 * data_range).square()
    c2 = (0.03 * data_range).square()

    numerator = (2 * mu_pred * mu_target + c1) * (2 * covariance + c2)
    denominator = (mu_pred.square() + mu_target.square() + c1) * (var_pred + var_target + c2)
    ssim_map = (numerator / denominator.clamp(min=eps)).clamp(-1, 1)

    # Score only windows whose centres are masked-valid. Each populated slice
    # contributes equally, preventing large masks from dominating the batch.
    centre_mask = weight_2d.bool() & (support > 0)
    values = (1 - ssim_map) * centre_mask
    slice_counts = centre_mask.flatten(1).sum(dim=1)
    slice_losses = values.flatten(1).sum(dim=1) / slice_counts.clamp(min=1)
    populated = slice_counts > 0
    return slice_losses[populated].mean() if populated.any() else pred_cube.new_zeros(())


def _masked_moment0_loss(pred_cube, target_cube, weight_cube):
    """Match masked-region integrated intensity along the spectral axis."""
    pred_moment0 = (pred_cube * weight_cube).sum(dim=2)
    target_moment0 = (target_cube * weight_cube).sum(dim=2)
    spatial_weight = weight_cube.sum(dim=2) > 0
    squared_error = (pred_moment0 - target_moment0).square()
    return squared_error[spatial_weight].mean() if spatial_weight.any() else pred_cube.new_zeros(())


def _robust_noise_std(values: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Estimate a robust per-cube noise scale from masked valid targets."""
    median = values.median()
    mad = (values - median).abs().median()
    std = 1.4826 * mad
    if std <= eps:
        std = values.std(unbiased=False)
    return std.clamp(min=eps)


def _masked_positive_emission_mse_loss(
    pred,
    target,
    mask_voxels,
    signal_threshold_k: float = 3.0,
):
    """MSE on positive target emission above a robust per-sample threshold."""
    losses = []
    for pred_i, target_i, mask_i in zip(pred, target, mask_voxels.bool()):
        target_values = target_i[mask_i]
        pred_values = pred_i[mask_i]
        if target_values.numel() == 0:
            continue

        noise_std = _robust_noise_std(target_values)
        positive_emission = target_values >= signal_threshold_k * noise_std
        if positive_emission.any():
            losses.append(
                (pred_values[positive_emission] - target_values[positive_emission]).square().mean()
            )

    return torch.stack(losses).mean() if losses else pred.new_zeros(())


def mae_loss(
    pred,
    target,
    mask,
    valid=None,
    patch_size=(4, 4, 4),
    cube_size=(64, 128, 128),
    ssim_weight: float = 0.05,
    moment0_weight: float = 0.1,
    emission_mse_weight: float = 0.0,
    emission_signal_threshold_k: float = 3.0,
    ssim_window_size: int = 7,
    per_sample_mse: bool = False,
):
    """Masked MSE plus optional slice-wise SSIM, moment-0, and positive-emission MSE."""
    pred_cube, target_cube, weight_cube, mask_voxels = _masked_cube(
        pred, target, mask, valid, patch_size, cube_size
    )
    squared_error = (pred.float() - target.float()).square() * mask_voxels
    if per_sample_mse:
        reduce_dims = tuple(range(1, squared_error.ndim))
        sample_error = squared_error.sum(dim=reduce_dims)
        sample_count = mask_voxels.sum(dim=reduce_dims).clamp(min=1)
        mse = (sample_error / sample_count).mean()
    else:
        mse = squared_error.sum() / mask_voxels.sum().clamp(min=1)
    slice_ssim = _slice_wise_ssim_loss(
        pred_cube, target_cube, weight_cube, window_size=ssim_window_size
    )
    moment0 = _masked_moment0_loss(pred_cube, target_cube, weight_cube)
    emission_mse = _masked_positive_emission_mse_loss(
        pred.float(),
        target.float(),
        mask_voxels,
        signal_threshold_k=emission_signal_threshold_k,
    )
    return (
        mse
        + ssim_weight * slice_ssim
        + moment0_weight * moment0
        + emission_mse_weight * emission_mse
    )
