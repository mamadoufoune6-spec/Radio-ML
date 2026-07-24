"""3D patch embedding and random MAE masking."""

import torch
from torch import nn


def random_indexes(batch_size: int, patch_count: int, device):
    """Return independent random patch permutations and their inverses."""
    if batch_size <= 0 or patch_count <= 0:
        raise ValueError("batch_size and patch_count must be positive")
    forward_indexes = torch.stack(
        [torch.randperm(patch_count, device=device) for _ in range(batch_size)],
        dim=0,
    )
    backward_indexes = torch.argsort(forward_indexes, dim=1)
    return forward_indexes, backward_indexes


def take_indexes(sequences: torch.Tensor, indexes: torch.Tensor) -> torch.Tensor:
    """Gather ``(B, N, C)`` token sequences using ``(B, K)`` indexes."""
    if sequences.ndim != 3:
        raise ValueError(f"Expected token sequence (B, N, C), got {tuple(sequences.shape)}")
    if indexes.ndim != 2 or indexes.shape[0] != sequences.shape[0]:
        raise ValueError(
            f"Indexes must have shape (B, K) with B={sequences.shape[0]}, "
            f"got {tuple(indexes.shape)}"
        )
    channels = sequences.shape[-1]
    expanded = indexes.unsqueeze(-1).expand(-1, -1, channels)
    return torch.gather(sequences, dim=1, index=expanded)


class PatchShuffle(nn.Module):
    """Randomly permute patches and retain the requested visible fraction."""

    def __init__(self, ratio: float) -> None:
        super().__init__()
        if not 0.0 < ratio < 1.0:
            raise ValueError(f"Mask ratio must be strictly between 0 and 1, got {ratio}")
        self.ratio = float(ratio)

    def forward(self, patches: torch.Tensor):
        if patches.ndim != 3:
            raise ValueError(f"Expected patches with shape (B, N, C), got {tuple(patches.shape)}")
        batch, patch_count, _ = patches.shape
        visible_count = int(patch_count * (1.0 - self.ratio))
        if visible_count == 0 or visible_count == patch_count:
            raise ValueError(
                f"Mask ratio {self.ratio} leaves {visible_count} visible patches out of {patch_count}"
            )

        forward_indexes, backward_indexes = random_indexes(
            batch,
            patch_count,
            patches.device,
        )
        shuffled = take_indexes(patches, forward_indexes)
        return shuffled[:, :visible_count], forward_indexes, backward_indexes


# Historical spelling retained for old imports and checkpoint scripts.
patchShuffle = PatchShuffle


class Tokeniser(nn.Module):
    """Project non-overlapping 3D cube patches into transformer tokens."""

    def __init__(self, emb_dim=192, patch_size=(4, 4, 4)):
        super().__init__()
        if emb_dim <= 0:
            raise ValueError("emb_dim must be positive")
        if len(patch_size) != 3 or min(patch_size) <= 0:
            raise ValueError(f"patch_size must contain three positive dimensions, got {patch_size}")

        self.emb_dim = int(emb_dim)
        self.patch_size = tuple(int(size) for size in patch_size)
        self.patchify = nn.Conv3d(
            in_channels=1,
            out_channels=self.emb_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected cube input (B, 1, F, H, W), got {tuple(x.shape)}")
        if x.shape[1] != 1:
            raise ValueError(f"Tokeniser expects one intensity channel, got {x.shape[1]}")

        cube_size = tuple(x.shape[2:])
        if any(size % patch for size, patch in zip(cube_size, self.patch_size)):
            raise ValueError(
                f"Cube dimensions {cube_size} must be divisible by patch_size {self.patch_size}"
            )

        embedded = self.patchify(x)
        return embedded.flatten(2).transpose(1, 2)
