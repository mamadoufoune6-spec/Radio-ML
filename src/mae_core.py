"""Shared masked-autoencoder backbone for all radio-cube MAE variants.

Architecture modules subclass :class:`MAECore` and override only
``refine_prediction``. Keeping the backbone attributes directly on each model
preserves the parameter names used by existing checkpoints.
"""

import torch
import torch.nn as nn

import src.tokeniser
from src.positional_embedding import build_3d_sincos_pos_embed


def take_indexes(sequences: torch.Tensor, indexes: torch.Tensor) -> torch.Tensor:
    """Gather token sequences or two-dimensional masks by patch index."""
    if sequences.ndim == 2:
        return torch.gather(sequences, dim=1, index=indexes)
    return src.tokeniser.take_indexes(sequences, indexes)


def patchify_3d(x: torch.Tensor, patch_size=(4, 4, 4)) -> torch.Tensor:
    """Convert ``(B, C, F, H, W)`` cubes into flattened non-overlapping patches."""
    if x.ndim != 5:
        raise ValueError(f"Expected cube tensor with shape (B, C, F, H, W), got {tuple(x.shape)}")

    p_f, p_h, p_w = patch_size
    if min(p_f, p_h, p_w) <= 0:
        raise ValueError("Patch dimensions must be positive")

    batch, channels, spectral, height, width = x.shape
    if spectral % p_f or height % p_h or width % p_w:
        raise ValueError(
            f"Cube dimensions {(spectral, height, width)} must be divisible by "
            f"patch_size {patch_size}"
        )

    n_f, n_h, n_w = spectral // p_f, height // p_h, width // p_w
    patches = x.unfold(2, p_f, p_f).unfold(3, p_h, p_h).unfold(4, p_w, p_w)
    patches = patches.permute(0, 2, 3, 4, 1, 5, 6, 7).contiguous()
    return patches.view(batch, n_f * n_h * n_w, channels * p_f * p_h * p_w)


def unpatchify_3d(
    patches: torch.Tensor,
    cube_size=(64, 128, 128),
    patch_size=(4, 4, 4),
    channels=1,
) -> torch.Tensor:
    """Invert :func:`patchify_3d`."""
    if patches.ndim != 3:
        raise ValueError(f"Expected patches with shape (B, N, patch_dim), got {tuple(patches.shape)}")

    p_f, p_h, p_w = patch_size
    spectral, height, width = cube_size
    if min(p_f, p_h, p_w, spectral, height, width, channels) <= 0:
        raise ValueError("Patch, cube, and channel dimensions must be positive")
    if spectral % p_f or height % p_h or width % p_w:
        raise ValueError(f"cube_size {cube_size} must be divisible by patch_size {patch_size}")

    batch, patch_count, patch_dim = patches.shape
    n_f, n_h, n_w = spectral // p_f, height // p_h, width // p_w
    expected_count = n_f * n_h * n_w
    expected_dim = channels * p_f * p_h * p_w
    if patch_count != expected_count or patch_dim != expected_dim:
        raise ValueError(
            f"Cannot unpatchify shape={tuple(patches.shape)} for cube_size={cube_size}, "
            f"patch_size={patch_size}, channels={channels}"
        )

    cube = patches.view(batch, n_f, n_h, n_w, channels, p_f, p_h, p_w)
    cube = cube.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return cube.view(batch, channels, spectral, height, width)


def build_components(enc_dim: int, patch_size, mask_ratio: float):
    """Construct the shared patch embedder and random mask generator."""
    if not 0.0 < mask_ratio < 1.0:
        raise ValueError(f"mask_ratio must be strictly between 0 and 1, got {mask_ratio}")
    return (
        src.tokeniser.Tokeniser(emb_dim=enc_dim, patch_size=patch_size),
        src.tokeniser.PatchShuffle(ratio=mask_ratio),
    )


class MAECore(nn.Module):
    """Shared tokeniser, transformer encoder/decoder, masking, and patch head."""

    def __init__(
        self,
        tokeniser: nn.Module,
        patchshuffle: nn.Module,
        enc_dim: int = 192,
        dec_dim: int = 256,
        dec_depth: int = 4,
        dec_heads: int = 8,
        mlp_ratio: float = 4.0,
        patch_size=(4, 4, 4),
        cube_size=(64, 128, 128),
        in_chans: int = 1,
        vit_block_cls=None,
    ):
        super().__init__()
        if vit_block_cls is None:
            raise ValueError("Pass a transformer block class via vit_block_cls")
        if min(enc_dim, dec_dim, dec_depth, dec_heads, in_chans) <= 0:
            raise ValueError("Model dimensions, depth, heads, and channels must be positive")
        if enc_dim % dec_heads or dec_dim % dec_heads:
            raise ValueError(
                f"dec_heads={dec_heads} must divide both enc_dim={enc_dim} and dec_dim={dec_dim}"
            )

        self.encoder = nn.Sequential(
            *[vit_block_cls(dim=enc_dim, num_heads=dec_heads) for _ in range(dec_depth)]
        )
        self.tokeniser = tokeniser
        self.patchshuffle = patchshuffle
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim
        self.patch_size = tuple(patch_size)
        self.cube_size = tuple(cube_size)
        self.in_chans = in_chans

        p_f, p_h, p_w = self.patch_size
        spectral, height, width = self.cube_size
        if min(p_f, p_h, p_w, spectral, height, width) <= 0:
            raise ValueError("Patch and cube dimensions must be positive")
        if spectral % p_f or height % p_h or width % p_w:
            raise ValueError(f"cube_size {cube_size} must be divisible by patch_size {patch_size}")

        self.patch_grid = (spectral // p_f, height // p_h, width // p_w)
        self.num_patches = self.patch_grid[0] * self.patch_grid[1] * self.patch_grid[2]
        self.patch_dim = p_f * p_h * p_w * in_chans
        self.register_buffer("enc_pos", build_3d_sincos_pos_embed(self.patch_grid, enc_dim))
        self.register_buffer("dec_pos", build_3d_sincos_pos_embed(self.patch_grid, dec_dim))

        self.enc_to_dec = nn.Linear(enc_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder = nn.Sequential(
            *[
                vit_block_cls(dim=dec_dim, num_heads=dec_heads, mlp_ratio=mlp_ratio)
                for _ in range(dec_depth)
            ]
        )
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.pred_head = nn.Linear(dec_dim, self.patch_dim)

    def refine_prediction(
        self,
        x: torch.Tensor,
        valid: torch.Tensor | None,
        pred: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Architecture hook; the Linear model returns decoder patches unchanged."""
        return pred

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None):
        patches = self.tokeniser(x)
        batch, patch_count, _ = patches.shape
        if patch_count != self.num_patches:
            raise ValueError(
                f"Expected {self.num_patches} patches for grid {self.patch_grid}, got {patch_count}"
            )

        patches = patches + self.enc_pos.to(device=patches.device, dtype=patches.dtype)
        visible, _, backward_indexes = self.patchshuffle(patches)
        latent = self.enc_to_dec(self.encoder(visible))

        visible_count = latent.shape[1]
        masked_count = patch_count - visible_count
        mask_tokens = self.mask_token.expand(batch, masked_count, self.dec_dim)
        decoder_tokens = torch.cat([latent, mask_tokens], dim=1)
        decoder_tokens = take_indexes(decoder_tokens, backward_indexes)
        decoder_tokens = decoder_tokens + self.dec_pos.to(
            device=decoder_tokens.device,
            dtype=decoder_tokens.dtype,
        )
        decoder_tokens = self.dec_norm(self.decoder(decoder_tokens))
        pred = self.pred_head(decoder_tokens)

        shuffled_mask = torch.cat(
            [
                torch.zeros(batch, visible_count, device=pred.device),
                torch.ones(batch, masked_count, device=pred.device),
            ],
            dim=1,
        )
        mask = take_indexes(shuffled_mask, backward_indexes)
        pred = self.refine_prediction(x, valid, pred, mask)
        return pred, mask, backward_indexes


def masked_mse_loss(pred, target, mask, valid=None):
    """Mean squared error over masked, valid voxels only."""
    mask_voxels = mask.float().unsqueeze(-1)
    if valid is None:
        mask_voxels = mask_voxels.expand_as(target)
    else:
        mask_voxels = mask_voxels * valid.float()
    squared_error = (pred - target).square()
    return (squared_error * mask_voxels).sum() / mask_voxels.sum().clamp(min=1)
