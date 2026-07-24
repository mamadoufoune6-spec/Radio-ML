"""MAE with a separable spectral/spatial neural cellular automata refiner."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Block

from src.mae_core import MAECore, build_components, patchify_3d, unpatchify_3d


class SeparableLaplacianPerception(nn.Module):
    """Fixed spatial 2D and spectral 1D Laplacian perception per state channel."""

    def __init__(self, state_channels: int):
        super().__init__()
        self.state_channels = state_channels

        spatial = torch.zeros(state_channels, 1, 3, 3, 3)
        spatial[:, 0, 1, 1, 1] = -4.0
        spatial[:, 0, 1, 0, 1] = 1.0
        spatial[:, 0, 1, 2, 1] = 1.0
        spatial[:, 0, 1, 1, 0] = 1.0
        spatial[:, 0, 1, 1, 2] = 1.0

        spectral = torch.zeros(state_channels, 1, 3, 3, 3)
        spectral[:, 0, 1, 1, 1] = -2.0
        spectral[:, 0, 0, 1, 1] = 1.0
        spectral[:, 0, 2, 1, 1] = 1.0
        self.register_buffer("spatial_kernel", spatial)
        self.register_buffer("spectral_kernel", spectral)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        spatial_laplacian = F.conv3d(
            state,
            self.spatial_kernel.to(dtype=state.dtype),
            padding=1,
            groups=self.state_channels,
        )
        spectral_laplacian = F.conv3d(
            state,
            self.spectral_kernel.to(dtype=state.dtype),
            padding=1,
            groups=self.state_channels,
        )
        return torch.cat([state, spatial_laplacian, spectral_laplacian], dim=1)


class SeparableLaplacianNCARefiner(nn.Module):
    """Iteratively refine a cube using distinct spectral and spatial perception."""

    INTENSITY = 0
    VISIBLE = 1
    MASKED = 2
    VALID = 3

    def __init__(
        self,
        in_chans: int = 1,
        hidden_state_channels: int = 8,
        update_hidden_channels: int = 32,
        steps: int = 4,
        clamp_visible: bool = True,
    ):
        super().__init__()
        if in_chans != 1:
            raise ValueError("The NCA refiner currently assumes one intensity channel")
        if hidden_state_channels < 1 or update_hidden_channels < 1:
            raise ValueError("NCA hidden and update channel counts must be positive")
        if steps < 1:
            raise ValueError("NCA steps must be positive")

        self.hidden_state_channels = hidden_state_channels
        self.state_channels = 4 + hidden_state_channels
        self.steps = steps
        self.clamp_visible = clamp_visible
        self.perception = SeparableLaplacianPerception(self.state_channels)
        self.update = nn.Sequential(
            nn.Conv3d(self.state_channels * 3, update_hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(update_hidden_channels, self.state_channels, kernel_size=1),
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(
        self,
        recon_cube: torch.Tensor,
        visible_mask: torch.Tensor,
        masked_mask: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if valid_mask is None:
            valid_mask = torch.ones_like(recon_cube)

        hidden = torch.zeros(
            recon_cube.shape[0],
            self.hidden_state_channels,
            *recon_cube.shape[2:],
            device=recon_cube.device,
            dtype=recon_cube.dtype,
        )
        state = torch.cat([recon_cube, visible_mask, masked_mask, valid_mask, hidden], dim=1)
        observed = recon_cube

        for _ in range(self.steps):
            state = state + self.update(self.perception(state))
            state[:, self.VISIBLE : self.VISIBLE + 1] = visible_mask
            state[:, self.MASKED : self.MASKED + 1] = masked_mask
            state[:, self.VALID : self.VALID + 1] = valid_mask
            if self.clamp_visible:
                intensity = state[:, self.INTENSITY : self.INTENSITY + 1]
                state[:, self.INTENSITY : self.INTENSITY + 1] = torch.where(
                    visible_mask.bool(),
                    observed,
                    intensity,
                )

        return state[:, self.INTENSITY : self.INTENSITY + 1] * valid_mask


class NCAMAE(MAECore):
    """Shared MAE backbone followed by NCA refinement."""

    def __init__(
        self,
        *args,
        nca_hidden_channels: int = 8,
        nca_update_channels: int = 32,
        nca_steps: int = 4,
        clamp_visible: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.nca_refiner = SeparableLaplacianNCARefiner(
            in_chans=self.in_chans,
            hidden_state_channels=nca_hidden_channels,
            update_hidden_channels=nca_update_channels,
            steps=nca_steps,
            clamp_visible=clamp_visible,
        )
        self.register_load_state_dict_pre_hook(self._fill_missing_nca_state)

    def _fill_missing_nca_state(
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
            if key.startswith("nca_refiner.") and prefix + key not in state_dict:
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
        visible_mask = unpatchify_3d(
            (1.0 - mask).unsqueeze(-1).expand_as(target_patches),
            cube_size=self.cube_size,
            patch_size=self.patch_size,
            channels=self.in_chans,
        )
        masked_mask = unpatchify_3d(
            mask.unsqueeze(-1).expand_as(target_patches),
            cube_size=self.cube_size,
            patch_size=self.patch_size,
            channels=self.in_chans,
        )
        valid_mask = None if valid is None else valid.to(device=x.device, dtype=x.dtype)
        refined = self.nca_refiner(
            reconstruction,
            visible_mask=visible_mask,
            masked_mask=masked_mask,
            valid_mask=valid_mask,
        )
        return patchify_3d(refined, patch_size=self.patch_size)


# Historical name retained for existing imports and checkpoints.
MAE_BlockA_NCA = NCAMAE


def build_model(
    device,
    patch_size=(4, 4, 4),
    cube_size=(64, 128, 128),
    enc_dim: int = 192,
    dec_dim: int = 256,
    dec_depth: int = 4,
    dec_heads: int = 8,
    mask_ratio: float = 0.5,
    nca_hidden_channels: int = 8,
    nca_update_channels: int = 32,
    nca_steps: int = 4,
    clamp_visible: bool = True,
):
    tokeniser, patchshuffle = build_components(enc_dim, patch_size, mask_ratio)
    return NCAMAE(
        tokeniser=tokeniser,
        patchshuffle=patchshuffle,
        enc_dim=enc_dim,
        dec_dim=dec_dim,
        dec_depth=dec_depth,
        dec_heads=dec_heads,
        patch_size=patch_size,
        cube_size=cube_size,
        in_chans=1,
        nca_hidden_channels=nca_hidden_channels,
        nca_update_channels=nca_update_channels,
        nca_steps=nca_steps,
        clamp_visible=clamp_visible,
        vit_block_cls=Block,
    ).to(device)
