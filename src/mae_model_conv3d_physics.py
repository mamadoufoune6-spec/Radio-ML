"""Conv3D MAE with emission, SSIM, and moment-0 loss terms."""

import torch

from src.mae_core import patchify_3d, take_indexes, unpatchify_3d
from src.mae_model_conv3d import (
    Conv3DMAE as MAE_BlockA,
    Conv3DResidualRefiner,
    build_model,
)


def _masked_ssim_loss(pred, target, mask, eps: float = 1e-8):
    losses = []
    for pred_i, target_i, mask_i in zip(pred, target, mask.bool()):
        pred_values = pred_i[mask_i]
        target_values = target_i[mask_i]
        if pred_values.numel() == 0:
            continue

        data_range = (target_values.max() - target_values.min()).clamp(min=eps)
        c1 = (0.01 * data_range).square()
        c2 = (0.03 * data_range).square()
        mu_pred = pred_values.mean()
        mu_target = target_values.mean()
        pred_centered = pred_values - mu_pred
        target_centered = target_values - mu_target
        var_pred = pred_centered.square().mean()
        var_target = target_centered.square().mean()
        covariance = (pred_centered * target_centered).mean()
        numerator = (2 * mu_pred * mu_target + c1) * (2 * covariance + c2)
        denominator = (
            (mu_pred.square() + mu_target.square() + c1)
            * (var_pred + var_target + c2)
        )
        ssim = numerator / denominator.clamp(min=eps)
        losses.append(1.0 - ssim.clamp(-1.0, 1.0))

    return torch.stack(losses).mean() if losses else pred.new_zeros(())


def _robust_noise_std(values: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    median = values.median()
    mad = (values - median).abs().median()
    std = 1.4826 * mad
    if std <= eps:
        std = values.std(unbiased=False)
    return std.clamp(min=eps)


def _masked_moment0_loss(
    pred,
    target,
    mask,
    valid=None,
    patch_size=(4, 4, 4),
    cube_size=(64, 128, 128),
):
    mask_voxels = mask.float().unsqueeze(-1)
    if valid is None:
        mask_voxels = mask_voxels.expand_as(target)
    else:
        mask_voxels = mask_voxels * valid.float()

    kwargs = {"cube_size": cube_size, "patch_size": patch_size, "channels": 1}
    pred_cube = unpatchify_3d(pred * mask_voxels, **kwargs)
    target_cube = unpatchify_3d(target * mask_voxels, **kwargs)
    weight_cube = unpatchify_3d(mask_voxels, **kwargs)
    pred_moment0 = pred_cube.sum(dim=2)
    target_moment0 = target_cube.sum(dim=2)
    moment0_weight = (weight_cube.sum(dim=2) > 0).float()
    loss = (pred_moment0 - target_moment0).square() * moment0_weight
    return loss.sum() / moment0_weight.sum().clamp(min=1)


def _masked_emission_mse_loss(
    pred,
    target,
    mask_voxels,
    signal_threshold_k: float = 3.0,
):
    losses = []
    for pred_i, target_i, mask_i in zip(pred, target, mask_voxels.bool()):
        target_values = target_i[mask_i]
        pred_values = pred_i[mask_i]
        if target_values.numel() == 0:
            continue

        noise_std = _robust_noise_std(target_values)
        signal = target_values.abs() >= signal_threshold_k * noise_std
        if signal.any():
            losses.append((pred_values[signal] - target_values[signal]).square().mean())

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
    emission_mse_weight: float = 0.25,
    emission_signal_threshold_k: float = 3.0,
):
    """Masked MSE plus emission, global SSIM, and masked moment-0 losses."""
    mask_voxels = mask.float().unsqueeze(-1)
    if valid is None:
        mask_voxels = mask_voxels.expand_as(target)
    else:
        valid = valid.float()
        mask_voxels = mask_voxels * valid

    mse = ((pred - target).square() * mask_voxels).sum() / mask_voxels.sum().clamp(min=1)
    emission_mse = _masked_emission_mse_loss(
        pred,
        target,
        mask_voxels,
        signal_threshold_k=emission_signal_threshold_k,
    )
    ssim = _masked_ssim_loss(pred, target, mask_voxels.bool())
    moment0 = _masked_moment0_loss(
        pred,
        target,
        mask,
        valid=valid,
        patch_size=patch_size,
        cube_size=cube_size,
    )
    return (
        mse
        + emission_mse_weight * emission_mse
        + ssim_weight * ssim
        + moment0_weight * moment0
    )
