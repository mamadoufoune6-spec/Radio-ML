from pathlib import Path
import json
import torch
from torch.utils.data import Dataset
import src.fits_io


NORMALIZATION_MODES = ("legacy_standard", "noise_mad")


def path_key(path) -> str:
    return str(Path(path).resolve()).casefold()


def load_normalization_stats(path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    cubes = payload.get("cubes", payload)
    return {path_key(key): value for key, value in cubes.items()}


def compute_noise_stats(x: torch.Tensor, eps: float = 1e-6, max_samples: int = 1_000_000) -> dict:
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")

    flat = x.reshape(-1)
    if flat.numel() > max_samples:
        stride = (flat.numel() + max_samples - 1) // max_samples
        flat = flat[::stride]
    finite = flat[torch.isfinite(flat)]
    if finite.numel() == 0:
        return {
            "median": 0.0,
            "mad": 0.0,
            "noise_sigma": 1.0,
            "p01": 0.0,
            "p50": 0.0,
            "p99": 0.0,
            "p999": 0.0,
            "max_abs_snr": 0.0,
            "sample_count": 0,
            "voxel_count": int(x.numel()),
        }
    background = finite.median()
    mad = (finite - background).abs().median()
    noise_sigma = 1.4826 * mad
    if not torch.isfinite(noise_sigma) or noise_sigma <= eps:
        noise_sigma = finite.std(unbiased=False)
    noise_sigma = noise_sigma.clamp(min=eps)
    quantiles = torch.quantile(finite, finite.new_tensor([0.01, 0.5, 0.99, 0.999]))
    max_abs_snr = ((finite - background).abs() / noise_sigma).max()
    return {
        "median": float(background.item()),
        "mad": float(mad.item()),
        "noise_sigma": float(noise_sigma.item()),
        "p01": float(quantiles[0].item()),
        "p50": float(quantiles[1].item()),
        "p99": float(quantiles[2].item()),
        "p999": float(quantiles[3].item()),
        "max_abs_snr": float(max_abs_snr.item()),
        "sample_count": int(finite.numel()),
        "voxel_count": int(x.numel()),
    }


def normalize_cube(
    x: torch.Tensor,
    mode: str = "legacy_standard",
    eps: float = 1e-6,
    noise_stats: dict | None = None,
) -> torch.Tensor:
    """Normalize one cube using the selected normalization strategy.

    ``legacy_standard`` performs one mean/std transform on raw FITS values.
    ``noise_mad`` expects raw FITS values and expresses intensities relative to
    a robust background median and Gaussian-equivalent MAD noise estimate.
    """
    if mode == "legacy_standard":
        return (x - x.mean()) / (x.std() + eps)
    if mode != "noise_mad":
        raise ValueError(f"Unknown normalization mode {mode!r}; choose from {NORMALIZATION_MODES}")

    stats = compute_noise_stats(x, eps=eps) if noise_stats is None else noise_stats
    background = x.new_tensor(float(stats["median"]))
    noise_sigma = x.new_tensor(float(stats["noise_sigma"])).clamp(min=eps)
    return torch.nan_to_num((x - background) / noise_sigma)


def spatial_augmentation(x: torch.Tensor, valid: torch.Tensor, mode_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one of several spatial augmentations after the raw split."""
    mode = mode_idx % 6
    if mode == 0:
        return x, valid
    if mode == 1:
        return torch.rot90(x, k=1, dims=(-2, -1)), torch.rot90(valid, k=1, dims=(-2, -1))
    if mode == 2:
        return torch.rot90(x, k=2, dims=(-2, -1)), torch.rot90(valid, k=2, dims=(-2, -1))
    if mode == 3:
        return torch.rot90(x, k=3, dims=(-2, -1)), torch.rot90(valid, k=3, dims=(-2, -1))
    if mode == 4:
        return torch.flip(x, dims=(-1,)), torch.flip(valid, dims=(-1,))
    return torch.flip(x, dims=(-2,)), torch.flip(valid, dims=(-2,))


def _random_start(size: int, out_size: int) -> int:
    if size <= out_size:
        return 0
    return torch.randint(0, size - out_size + 1, (1,)).item()


def _center_start(size: int, out_size: int) -> int:
    if size <= out_size:
        return 0
    return (size - out_size) // 2


def _start_with_center(center: int, size: int, out_size: int) -> int:
    if size <= out_size:
        return 0

    low = max(0, center - out_size + 1)
    high = min(center, size - out_size)
    if low > high:
        return _random_start(size, out_size)
    return torch.randint(low, high + 1, (1,)).item()


def _sample_signal_center(x: torch.Tensor, candidates: int = 8192, top_k: int = 128) -> tuple[int, int, int] | None:
    if candidates <= 0 or top_k <= 0:
        raise ValueError("candidates and top_k must be positive")

    flat = x.abs().reshape(-1)
    n = flat.numel()
    if n == 0:
        return None

    sample_n = min(candidates, n)
    idx = torch.randint(0, n, (sample_n,), device=flat.device)
    scores = flat[idx]
    if torch.isclose(scores.max(), scores.new_zeros(())):
        return None

    keep = min(top_k, sample_n)
    top_scores, top_pos = torch.topk(scores, keep)
    weights = top_scores + 1e-6
    picked = torch.multinomial(weights, 1).item()
    flat_idx = idx[top_pos[picked]].item()

    F, H, W = x.shape
    f = flat_idx // (H * W)
    rem = flat_idx % (H * W)
    h = rem // W
    w = rem % W
    return int(f), int(h), int(w)


def crop_or_pad_3d(
    x: torch.Tensor,
    out_f: int,
    out_h: int,
    out_w: int,
    signal_crop_prob: float = 0.7,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 3:
        raise ValueError(f"Expected a 3D cube, got shape={tuple(x.shape)}")
    if min(out_f, out_h, out_w) <= 0:
        raise ValueError("Output dimensions must be positive")
    if not 0.0 <= signal_crop_prob <= 1.0:
        raise ValueError("signal_crop_prob must be between 0 and 1")

    F, H, W = x.shape
    valid = torch.ones_like(x, dtype=torch.float32)
    use_signal_crop = (not deterministic) and torch.rand(1).item() < signal_crop_prob
    signal_center = _sample_signal_center(x) if use_signal_crop else None

    pad_f = max(0, out_f - F)
    pad_h = max(0, out_h - H)
    pad_w = max(0, out_w - W)
    pad_f_before = pad_f // 2
    pad_h_before = pad_h // 2
    pad_w_before = pad_w // 2
    pad_f_after = pad_f - pad_f_before
    pad_h_after = pad_h - pad_h_before
    pad_w_after = pad_w - pad_w_before

    if pad_f or pad_h or pad_w:
        padding = (
            pad_w_before,
            pad_w_after,
            pad_h_before,
            pad_h_after,
            pad_f_before,
            pad_f_after,
        )
        x = torch.nn.functional.pad(
            x,
            padding,
            mode="constant",
            value=0.0,
        )
        valid = torch.nn.functional.pad(
            valid,
            padding,
            mode="constant",
            value=0.0,
        )

    F, H, W = x.shape

    if deterministic:
        f0 = _center_start(F, out_f)
        h0 = _center_start(H, out_h)
        w0 = _center_start(W, out_w)
    elif signal_center is None:
        f0 = _random_start(F, out_f)
        h0 = _random_start(H, out_h)
        w0 = _random_start(W, out_w)
    else:
        f, h, w = signal_center
        f += pad_f_before
        h += pad_h_before
        w += pad_w_before
        f0 = _start_with_center(f, F, out_f)
        h0 = _start_with_center(h, H, out_h)
        w0 = _start_with_center(w, W, out_w)

    return (
        x[f0:f0+out_f, h0:h0+out_h, w0:w0+out_w],
        valid[f0:f0+out_f, h0:h0+out_h, w0:w0+out_w],
    )


class FITSCubeDataset(Dataset):
    def __init__(
        self,
        root="Data/alma_train_70",
        out_f=64,
        out_h=128,
        out_w=128,
        signal_crop_prob=0.7,
        spatial_augmentation_enabled=False,
        augmentation_multiplier=None,
        deterministic=False,
        normalization="legacy_standard",
        normalization_stats=None,
    ):
        self.root = Path(root)
        if min(out_f, out_h, out_w) <= 0:
            raise ValueError("Output dimensions must be positive")
        if not 0.0 <= signal_crop_prob <= 1.0:
            raise ValueError("signal_crop_prob must be between 0 and 1")
        if normalization not in NORMALIZATION_MODES:
            raise ValueError(f"normalization must be one of {NORMALIZATION_MODES}, got {normalization!r}")

        if augmentation_multiplier is None:
            augmentation_multiplier = 6 if spatial_augmentation_enabled else 1
        if not 1 <= augmentation_multiplier <= 6:
            raise ValueError("augmentation_multiplier must be between 1 and 6")

        all_files = sorted(self.root.glob("*.fits"))
        self.files = []

        for fp in all_files:
            try:
                shape = src.fits_io.inspect_cube_shape(fp)
                if len(shape) == 3:
                    self.files.append(fp)
                else:
                    print(f"Skipping {fp.name}: shape={shape}")
            except Exception as exc:
                print(f"Skipping {fp.name}: {exc}")

        if not self.files:
            raise FileNotFoundError(f"No 3D .fits cubes found in {self.root}")

        self.out_f = out_f
        self.out_h = out_h
        self.out_w = out_w
        self.signal_crop_prob = signal_crop_prob
        self.spatial_augmentation_enabled = spatial_augmentation_enabled
        self.augmentation_multiplier = augmentation_multiplier
        self.deterministic = deterministic
        self.normalization = normalization
        self.normalization_stats_path = normalization_stats
        self.normalization_stats = (
            load_normalization_stats(normalization_stats) if normalization_stats is not None else None
        )
        if self.normalization == "noise_mad" and self.normalization_stats is None:
            raise ValueError("noise_mad training/evaluation requires a precomputed normalization_stats manifest")

    def __len__(self):
        multiplier = self.augmentation_multiplier if self.spatial_augmentation_enabled else 1
        return len(self.files) * multiplier

    def __getitem__(self, idx):
        if self.spatial_augmentation_enabled:
            fp = self.files[idx // self.augmentation_multiplier]
            augmentation_idx = idx % self.augmentation_multiplier
        else:
            fp = self.files[idx]
            augmentation_idx = 0

        x = src.fits_io.load_cube(str(fp), normalization="none")  # (F,H,W)
        noise_stats = None
        if self.normalization == "noise_mad":
            key = path_key(fp)
            if key not in self.normalization_stats:
                raise KeyError(f"No cached normalization statistics for {fp}")
            noise_stats = self.normalization_stats[key]
        x = normalize_cube(x, mode=self.normalization, noise_stats=noise_stats)
        x, valid = crop_or_pad_3d(
            x,
            self.out_f,
            self.out_h,
            self.out_w,
            self.signal_crop_prob,
            deterministic=self.deterministic,
        )
        x, valid = spatial_augmentation(x, valid, augmentation_idx)
        x = x.unsqueeze(0)  # (1,F,H,W)
        valid = valid.unsqueeze(0)  # (1,F,H,W)
        return x, valid, str(fp)
