"""Compatibility facade for the original configurable MAE module.

New code should import ``mae_model_linear`` or ``mae_model_conv3d`` directly.
This module keeps historical scripts and checkpoints working.
"""

from src.mae_core import (
    MAECore,
    masked_mse_loss,
    patchify_3d,
    take_indexes,
    unpatchify_3d,
)
from src.mae_model_conv3d import Conv3DMAE, Conv3DResidualRefiner


# Historical public names.
MAE_BlockA = Conv3DMAE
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
    use_conv_refiner: bool = True,
    refine_channels: int = 16,
):
    if use_conv_refiner:
        from src.mae_model_conv3d import build_model as build_conv3d_model

        return build_conv3d_model(
            device,
            patch_size=patch_size,
            cube_size=cube_size,
            enc_dim=enc_dim,
            dec_dim=dec_dim,
            dec_depth=dec_depth,
            dec_heads=dec_heads,
            mask_ratio=mask_ratio,
            refine_channels=refine_channels,
        )

    from src.mae_model_linear import build_model as build_linear_model

    return build_linear_model(
        device,
        patch_size=patch_size,
        cube_size=cube_size,
        enc_dim=enc_dim,
        dec_dim=dec_dim,
        dec_depth=dec_depth,
        dec_heads=dec_heads,
        mask_ratio=mask_ratio,
    )
