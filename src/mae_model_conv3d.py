"""MAE with a local residual Conv3D reconstruction refiner."""

import torch
import torch.nn as nn
from timm.models.vision_transformer import Block

from src.mae_core import MAECore, build_components, patchify_3d, unpatchify_3d


class Conv3DResidualRefiner(nn.Module):
    """Learn a local residual correction after transformer reconstruction."""

    def __init__(self, channels=1, hidden_channels=16):
        super().__init__()
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        self.net = nn.Sequential(
            nn.Conv3d(channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_channels, channels, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class Conv3DMAE(MAECore):
    """Shared MAE backbone followed by :class:`Conv3DResidualRefiner`."""

    def __init__(self, *args, refine_channels: int = 16, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_conv_refiner = True
        self.conv_refiner = Conv3DResidualRefiner(
            channels=self.in_chans,
            hidden_channels=refine_channels,
        )
        self.register_load_state_dict_pre_hook(self._fill_missing_refiner_state)

    def _fill_missing_refiner_state(
        self,
        module,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        own_state = self.state_dict()
        for key, value in own_state.items():
            if key.startswith("conv_refiner.") and prefix + key not in state_dict:
                state_dict[prefix + key] = value.detach().clone()

    def refine_prediction(self, x, valid, pred, mask):
        target_patches = patchify_3d(x, patch_size=self.patch_size)
        reconstruction = torch.where(mask.bool().unsqueeze(-1), pred, target_patches)
        reconstruction = unpatchify_3d(
            reconstruction,
            cube_size=self.cube_size,
            patch_size=self.patch_size,
            channels=self.in_chans,
        )
        return patchify_3d(self.conv_refiner(reconstruction), patch_size=self.patch_size)


# Historical class name retained for checkpoint-loading scripts.
MAE_BlockA = Conv3DMAE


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
    """Build Conv3D MAE; ``use_conv_refiner=False`` is legacy compatibility."""
    if not use_conv_refiner:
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

    tokeniser, patchshuffle = build_components(enc_dim, patch_size, mask_ratio)
    return Conv3DMAE(
        tokeniser=tokeniser,
        patchshuffle=patchshuffle,
        enc_dim=enc_dim,
        dec_dim=dec_dim,
        dec_depth=dec_depth,
        dec_heads=dec_heads,
        patch_size=patch_size,
        cube_size=cube_size,
        in_chans=1,
        refine_channels=refine_channels,
        vit_block_cls=Block,
    ).to(device)
