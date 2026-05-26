from pathlib import Path
import torch
from torch.utils.data import Dataset
import src.fits_io


def ablation(x: torch.Tensor, valid: torch.Tensor, rotation_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate spatial axes by 0, 90, 180, or 270 degrees."""
    k = rotation_idx % 4
    if k == 0:
        return x, valid
    return torch.rot90(x, k=k, dims=(-2, -1)), torch.rot90(valid, k=k, dims=(-2, -1))


def _random_start(size: int, out_size: int) -> int:
    if size <= out_size:
        return 0
    return torch.randint(0, size - out_size + 1, (1,)).item()


def _start_with_center(center: int, size: int, out_size: int) -> int:
    if size <= out_size:
        return 0

    low = max(0, center - out_size + 1)
    high = min(center, size - out_size)
    if low > high:
        return _random_start(size, out_size)
    return torch.randint(low, high + 1, (1,)).item()


def _sample_signal_center(x: torch.Tensor, candidates: int = 8192, top_k: int = 128) -> tuple[int, int, int] | None:
    flat = x.abs().flatten()
    n = flat.numel()
    if n == 0:
        return None

    sample_n = min(candidates, n)
    idx = torch.randint(0, n, (sample_n,))
    scores = flat[idx]
    if torch.isclose(scores.max(), torch.tensor(0.0, dtype=scores.dtype)):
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
) -> tuple[torch.Tensor, torch.Tensor]:
    F, H, W = x.shape
    valid = torch.ones_like(x, dtype=torch.float32)
    use_signal_crop = torch.rand(1).item() < signal_crop_prob
    signal_center = _sample_signal_center(x) if use_signal_crop else None

    pad_f = max(0, out_f - F)
    pad_h = max(0, out_h - H)
    pad_w = max(0, out_w - W)

    if pad_f or pad_h or pad_w:
        x = torch.nn.functional.pad(
            x,
            (0, pad_w, 0, pad_h, 0, pad_f),
            mode="constant",
            value=0.0,
        )
        valid = torch.nn.functional.pad(
            valid,
            (0, pad_w, 0, pad_h, 0, pad_f),
            mode="constant",
            value=0.0,
        )

    F, H, W = x.shape

    if signal_center is None:
        f0 = _random_start(F, out_f)
        h0 = _random_start(H, out_h)
        w0 = _random_start(W, out_w)
    else:
        f, h, w = signal_center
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
        root="Data/processed_train",
        out_f=64,
        out_h=128,
        out_w=128,
        signal_crop_prob=0.7,
        rotation_ablation=False,
    ):
        self.root = Path(root)

        all_files = sorted(self.root.glob("*.fits"))
        self.files = []

        for fp in all_files:
            try:
                x = src.fits_io.load_cube(str(fp))
                if x.ndim == 3:
                    self.files.append(fp)
                else:
                    print(f"Skipping {fp.name}: shape={tuple(x.shape)}")
            except Exception as e:
                print(f"Skipping {fp.name}: {e}")

        if not self.files:
            raise FileNotFoundError(f"No 3D .fits cubes found in {self.root}")

        self.out_f = out_f
        self.out_h = out_h
        self.out_w = out_w
        self.signal_crop_prob = signal_crop_prob
        self.rotation_ablation = rotation_ablation

    def __len__(self):
        multiplier = 4 if self.rotation_ablation else 1
        return len(self.files) * multiplier

    def __getitem__(self, idx):
        if self.rotation_ablation:
            fp = self.files[idx // 4]
            rotation_idx = idx % 4
        else:
            fp = self.files[idx]
            rotation_idx = 0

        x = src.fits_io.load_cube(str(fp))  # (F,H,W)

        x = (x - x.mean()) / (x.std() + 1e-6)
        x, valid = crop_or_pad_3d(x, self.out_f, self.out_h, self.out_w, self.signal_crop_prob)
        x, valid = ablation(x, valid, rotation_idx)
        x = x.unsqueeze(0)  # (1,F,H,W)
        valid = valid.unsqueeze(0)  # (1,F,H,W)
        
        
        print("Get ITEM", x.shape)
        

        return x, valid, str(fp)
