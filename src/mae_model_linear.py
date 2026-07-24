"""Linear-head MAE: shared transformer backbone with no reconstruction refiner."""

from timm.models.vision_transformer import Block

from src.mae_core import (
    MAECore,
    build_components,
    masked_mse_loss,
    patchify_3d,
    take_indexes,
    unpatchify_3d,
)


class LinearMAE(MAECore):
    """Predict flattened patches directly from decoder tokens."""


# Historical class and loss names remain valid for older scripts.
MAE_BlockA_Linear = LinearMAE
mae_loss = masked_mse_loss


def build_model(
    device,
    patch_size=(4, 4, 4),
    cube_size=(64, 128, 128),
    enc_dim: int = 192,
    dec_dim: int = 256,
    dec_depth: int = 4,
    dec_heads: int = 8,
    mask_ratio: float = 0.5,
):
    tokeniser, patchshuffle = build_components(enc_dim, patch_size, mask_ratio)
    return LinearMAE(
        tokeniser=tokeniser,
        patchshuffle=patchshuffle,
        enc_dim=enc_dim,
        dec_dim=dec_dim,
        dec_depth=dec_depth,
        dec_heads=dec_heads,
        patch_size=patch_size,
        cube_size=cube_size,
        in_chans=1,
        vit_block_cls=Block,
    ).to(device)
