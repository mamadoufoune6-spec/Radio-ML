from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from src.mae_core import patchify_3d, unpatchify_3d


def masked_reconstruction(
    x: torch.Tensor,
    valid: torch.Tensor,
    pred: torch.Tensor,
    mask: torch.Tensor,
    cube_size=(64, 128, 128),
    patch_size=(4, 4, 4),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a display volume and the masks needed for masked-only evaluation."""
    target_patches = patchify_3d(x, patch_size=patch_size)
    valid_patches = patchify_3d(valid, patch_size=patch_size).float()
    mask_patches = mask.float().unsqueeze(-1)

    recon_patches = target_patches * (1.0 - mask_patches) + pred.float() * mask_patches
    masked_valid_patches = valid_patches * mask_patches
    channels = x.shape[1]

    recon = unpatchify_3d(recon_patches, cube_size, patch_size, channels)
    target = unpatchify_3d(target_patches, cube_size, patch_size, channels)
    valid_volume = unpatchify_3d(valid_patches, cube_size, patch_size, channels)
    masked_valid = unpatchify_3d(masked_valid_patches, cube_size, patch_size, channels)
    return recon, target, valid_volume, masked_valid


def _masked_values(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x[mask.bool()]


def _nan_like(x: torch.Tensor) -> torch.Tensor:
    return x.new_full((), float("nan"))


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    values = _masked_values((pred - target).square(), mask)
    return values.mean() if values.numel() else _nan_like(pred)


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    values = _masked_values((pred - target).abs(), mask)
    return values.mean() if values.numel() else _nan_like(pred)


def psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
    data_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """PSNR on ``mask``, using ``data_mask`` to determine the target range."""
    target_values = _masked_values(target, mask if data_mask is None else data_mask)
    error = masked_mse(pred, target, mask)
    if target_values.numel() == 0 or not torch.isfinite(error):
        return _nan_like(pred)
    data_range = (target_values.max() - target_values.min()).clamp(min=eps)
    return 20.0 * torch.log10(data_range) - 10.0 * torch.log10(error.clamp(min=eps))


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
    window_size: int = 7,
) -> torch.Tensor:
    """Masked local 2-D SSIM, averaged over populated spectral slices.

    Local statistics are measured within each spatial slice. This avoids treating
    a flattened radio cube as one image and respects the square spatial axes.
    """
    if pred.ndim != 5 or target.shape != pred.shape or mask.shape != pred.shape:
        raise ValueError("pred, target, and mask must have the same (B, C, F, H, W) shape")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")

    sample_scores = []
    padding = window_size // 2
    for pred_i, target_i, mask_i in zip(pred, target, mask.bool()):
        # Treat channels and spectral planes as independent 2-D images.
        p = pred_i.permute(1, 0, 2, 3).reshape(-1, 1, *pred_i.shape[-2:])
        t = target_i.permute(1, 0, 2, 3).reshape_as(p)
        m = mask_i.permute(1, 0, 2, 3).reshape_as(p).to(p.dtype)
        count = F.avg_pool2d(m, window_size, stride=1, padding=padding)
        denom = count.clamp(min=eps)
        mu_p = F.avg_pool2d(p * m, window_size, 1, padding) / denom
        mu_t = F.avg_pool2d(t * m, window_size, 1, padding) / denom
        var_p = F.avg_pool2d(p.square() * m, window_size, 1, padding) / denom - mu_p.square()
        var_t = F.avg_pool2d(t.square() * m, window_size, 1, padding) / denom - mu_t.square()
        cov = F.avg_pool2d(p * t * m, window_size, 1, padding) / denom - mu_p * mu_t
        var_p = var_p.clamp(min=0.0)
        var_t = var_t.clamp(min=0.0)

        target_values = target_i[mask_i]
        if target_values.numel() == 0:
            continue
        data_range = (target_values.max() - target_values.min()).clamp(min=eps)
        c1 = (0.01 * data_range).square()
        c2 = (0.03 * data_range).square()
        score = ((2 * mu_p * mu_t + c1) * (2 * cov + c2)) / (
            ((mu_p.square() + mu_t.square() + c1) * (var_p + var_t + c2)).clamp(min=eps)
        )
        score_mask = (m.bool() & (count > eps))
        if score_mask.any():
            sample_scores.append(score[score_mask].mean())
    return torch.stack(sample_scores).mean() if sample_scores else _nan_like(pred)


def signal_region_mask(target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Detect coherent emission using robust background and noise estimates."""
    if target.shape != valid.shape or target.ndim != 5:
        raise ValueError("target and valid must have the same (B, C, F, H, W) shape")
    signal = torch.zeros_like(valid, dtype=torch.bool)
    for i in range(target.shape[0]):
        valid_i = valid[i].bool()
        values = target[i][valid_i]
        if values.numel() == 0:
            continue
        background = values.median()
        residual = target[i] - background
        mad = residual[valid_i].abs().median()
        noise = 1.4826 * mad
        if not torch.isfinite(noise) or noise <= 1e-6:
            noise = residual[valid_i].std(unbiased=False)
        noise = noise.clamp(min=1e-6)

        voxel_signal = valid_i & (residual.abs() >= 3.0 * noise)
        channel_signal = voxel_signal.flatten(start_dim=2)
        channel_residual = residual.abs().flatten(start_dim=2)
        counts = channel_signal.sum(dim=2)
        integrated_snr = (channel_residual * channel_signal).sum(dim=2) / (
            noise * counts.clamp(min=1).sqrt()
        )
        real_channels = (counts >= 8) & (integrated_snr >= 20.0)
        signal[i] = voxel_signal & real_channels.unsqueeze(-1).unsqueeze(-1)
    return signal


def spectral_correlation_matrix(
    cube: torch.Tensor,
    valid: torch.Tensor,
    eps: float = 1e-8,
    return_support: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Average pairwise spectral-channel correlations using pairwise-valid pixels."""
    if cube.shape != valid.shape or cube.ndim != 5 or cube.shape[1] != 1:
        raise ValueError("cube and valid must have shape (B, 1, F, H, W)")
    matrices = []
    supports = []
    for sample, valid_sample in zip(cube[:, 0], valid[:, 0].bool()):
        x = sample.reshape(sample.shape[0], -1)
        w = valid_sample.reshape(sample.shape[0], -1).to(x.dtype)
        xw = x * w
        count = w @ w.T
        sum_row = xw @ w.T
        sum_col = sum_row.T
        sum_product = xw @ xw.T
        sum_square_row = (x.square() * w) @ w.T
        sum_square_col = sum_square_row.T
        safe_count = count.clamp(min=1.0)
        covariance = sum_product - (sum_row * sum_col / safe_count)
        variance_row = (sum_square_row - sum_row.square() / safe_count).clamp(min=0.0)
        variance_col = (sum_square_col - sum_col.square() / safe_count).clamp(min=0.0)
        denominator = (variance_row * variance_col).sqrt()
        support = (count >= 2) & (denominator > eps)
        corr = torch.zeros_like(covariance)
        corr[support] = (covariance[support] / denominator[support]).clamp(-1.0, 1.0)
        matrices.append(corr)
        supports.append(support)

    stacked = torch.stack(matrices)
    support_stack = torch.stack(supports)
    support_count = support_stack.sum(dim=0)
    mean = (stacked * support_stack).sum(dim=0) / support_count.clamp(min=1)
    supported = support_count > 0
    return (mean, supported) if return_support else mean


class MetricAccumulator:
    def __init__(
        self,
        cube_size=(64, 128, 128),
        patch_size=(4, 4, 4),
        include_correlation_matrices: bool = False,
    ):
        self.cube_size = cube_size
        self.patch_size = patch_size
        self.include_correlation_matrices = include_correlation_matrices
        self.samples = 0
        self.signal_samples = 0
        self.masked_valid_voxels = 0
        self.signal_voxels = 0
        self.sums = {
            name: 0.0
            for name in (
                "mse",
                "mae",
                "signal_region_mse",
                "signal_region_mae",
                "psnr",
                "ssim",
            )
        }
        self.per_sample = []
        self.spectral_correlation_sum = 0.0
        self.spectral_correlation_samples = 0
        self.recon_corr_sum = None
        self.target_corr_sum = None
        self.corr_support_count = None

    @torch.no_grad()
    def update(self, x: torch.Tensor, valid: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> None:
        recon, target, valid_volume, masked_valid = masked_reconstruction(
            x, valid, pred, mask, cube_size=self.cube_size, patch_size=self.patch_size
        )
        signal = signal_region_mask(target, valid_volume)

        for i in range(x.shape[0]):
            eval_i = masked_valid[i : i + 1].bool()
            signal_i = signal[i : i + 1] & eval_i
            valid_i = valid_volume[i : i + 1].bool()
            recon_i = recon[i : i + 1]
            target_i = target[i : i + 1]
            voxel_count = int(eval_i.sum().item())
            if voxel_count == 0:
                continue

            self.samples += 1
            self.masked_valid_voxels += voxel_count
            sample = {
                "mse": float(masked_mse(recon_i, target_i, eval_i)),
                "mae": float(masked_mae(recon_i, target_i, eval_i)),
                "signal_region_mse": None,
                "signal_region_mae": None,
                "psnr": float(psnr(recon_i, target_i, eval_i, data_mask=valid_i)),
                "ssim": float(ssim(recon_i, target_i, eval_i)),
                "spectral_correlation_mae": None,
            }
            for name in ("mse", "mae", "psnr", "ssim"):
                self.sums[name] += sample[name]

            signal_count = int(signal_i.sum().item())
            if signal_count:
                self.signal_samples += 1
                self.signal_voxels += signal_count
                sample["signal_region_mse"] = float(masked_mse(recon_i, target_i, signal_i))
                sample["signal_region_mae"] = float(masked_mae(recon_i, target_i, signal_i))
                self.sums["signal_region_mse"] += sample["signal_region_mse"]
                self.sums["signal_region_mae"] += sample["signal_region_mae"]

            recon_corr, recon_support = spectral_correlation_matrix(recon_i.float(), eval_i, return_support=True)
            target_corr, target_support = spectral_correlation_matrix(target_i.float(), eval_i, return_support=True)
            common_support = recon_support & target_support
            if common_support.any():
                corr_mae = (recon_corr - target_corr).abs()[common_support].mean()
                sample["spectral_correlation_mae"] = float(corr_mae)
                self.spectral_correlation_sum += sample["spectral_correlation_mae"]
                self.spectral_correlation_samples += 1
                if self.include_correlation_matrices:
                    weight = common_support.to(recon_corr.dtype)
                    recon_weighted = recon_corr * weight
                    target_weighted = target_corr * weight
                    self.recon_corr_sum = recon_weighted if self.recon_corr_sum is None else self.recon_corr_sum + recon_weighted
                    self.target_corr_sum = target_weighted if self.target_corr_sum is None else self.target_corr_sum + target_weighted
                    self.corr_support_count = weight if self.corr_support_count is None else self.corr_support_count + weight
            self.per_sample.append(sample)

    def compute(self) -> dict[str, object]:
        if self.samples == 0:
            raise ValueError("No samples with masked valid voxels were added to MetricAccumulator")

        metrics: dict[str, object] = {
            "mse": self.sums["mse"] / self.samples,
            "mae": self.sums["mae"] / self.samples,
            "signal_region_mse": self.sums["signal_region_mse"] / self.signal_samples if self.signal_samples else None,
            "signal_region_mae": self.sums["signal_region_mae"] / self.signal_samples if self.signal_samples else None,
            "psnr": self.sums["psnr"] / self.samples,
            "ssim": self.sums["ssim"] / self.samples,
            "spectral_correlation_mae": (
                self.spectral_correlation_sum / self.spectral_correlation_samples
                if self.spectral_correlation_samples
                else None
            ),
            "samples": self.samples,
            "signal_samples": self.signal_samples,
            "spectral_correlation_samples": self.spectral_correlation_samples,
            "masked_valid_voxels": self.masked_valid_voxels,
            "signal_voxels": self.signal_voxels,
        }
        metric_names = (
            "mse",
            "mae",
            "signal_region_mse",
            "signal_region_mae",
            "psnr",
            "ssim",
            "spectral_correlation_mae",
        )
        metrics["sample_standard_deviation"] = {
            name: (
                statistics.stdev(values)
                if len(values := [row[name] for row in self.per_sample if row[name] is not None]) > 1
                else 0.0
            )
            for name in metric_names
        }
        metrics["per_sample"] = self.per_sample
        if self.include_correlation_matrices and self.corr_support_count is not None:
            denominator = self.corr_support_count.clamp(min=1)
            metrics["spectral_correlation_matrix"] = (self.recon_corr_sum / denominator).cpu().tolist()
            metrics["target_spectral_correlation_matrix"] = (self.target_corr_sum / denominator).cpu().tolist()
        return metrics


def save_metrics(metrics: dict[str, object], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
