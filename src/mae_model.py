import torch
import torch.nn as nn
from einops import repeat
import src.tokeniser
from src.positional_embedding import build_3d_sincos_pos_embed
from timm.models.vision_transformer import Block
# --- helper: gather along token dimension (dim=1) for (B,N,C) sequences
def take_indexes(sequences: torch.Tensor, indexes: torch.Tensor) -> torch.Tensor:
    """
    sequences: (B, N, C) or (B, N)
    indexes:   (B, N)
    returns:   (B, N, C) or (B, N)
    """
    if sequences.dim() == 2:
        # (B, N)
        return torch.gather(sequences, dim=1, index=indexes)
    elif sequences.dim() == 3:
        B, N, C = sequences.shape
        idx = indexes.unsqueeze(-1).expand(B, indexes.shape[1], C)
        return torch.gather(sequences, dim=1, index=idx)
    else:
        raise ValueError(f"Unsupported sequences dim={sequences.dim()}")


class MAE_BlockA(nn.Module):
    """
    Block A: build MAE forward pass with decoder wiring.

    Expects:
      tokeniser(x) -> tokens (B, N, enc_dim)
      patchshuffle(tokens) -> visible (B, N_keep, enc_dim), forward_idx (B, N), backward_idx (B, N)
    """

    def __init__(
        self,
        tokeniser: nn.Module,
        patchshuffle: nn.Module,                 # should accept (B, N_keep, enc_dim) and return same shape
        enc_dim: int = 192,
        dec_dim: int = 256,
        dec_depth: int = 4,
        dec_heads: int = 8,
        mlp_ratio: float = 4.0,
        patch_size=(4, 8, 8),
        cube_size=(64, 128, 128),
        in_chans: int = 1,
        vit_block_cls=None,                  # e.g. from timm.models.vision_transformer import Block
    ):

        super().__init__()
        assert vit_block_cls is not None, "Pass timm Block class via vit_block_cls"
        self.encoder = nn.Sequential(*[
            vit_block_cls(dim=enc_dim, num_heads=dec_heads)
            for _ in range(dec_depth)
        ])
        self.tokeniser = tokeniser
        self.patchshuffle = patchshuffle



        self.enc_dim = enc_dim
        self.dec_dim = dec_dim

        pF, pH, pW = patch_size
        F, H, W = cube_size
        if F % pF != 0 or H % pH != 0 or W % pW != 0:
            raise ValueError(f"cube_size {cube_size} must be divisible by patch_size {patch_size}")

        self.patch_grid = (F // pF, H // pH, W // pW)
        self.num_patches = self.patch_grid[0] * self.patch_grid[1] * self.patch_grid[2]
        self.patch_dim = pF * pH * pW * in_chans  # 256 for (4,8,8) with 1 channel

        self.register_buffer("enc_pos", build_3d_sincos_pos_embed(self.patch_grid, enc_dim))
        self.register_buffer("dec_pos", build_3d_sincos_pos_embed(self.patch_grid, dec_dim))

        # encoder -> decoder projection
        self.enc_to_dec = nn.Linear(enc_dim, dec_dim)

        # mask token in decoder space
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        # decoder transformer
        self.decoder = nn.Sequential(*[
            vit_block_cls(dim=dec_dim, num_heads=dec_heads, mlp_ratio=mlp_ratio)
            for _ in range(dec_depth)
        ])
        self.dec_norm = nn.LayerNorm(dec_dim)

        # prediction head: token -> flattened patch voxels
        self.pred_head = nn.Linear(dec_dim, self.patch_dim)

    @torch.no_grad()
    def _compute_keep(self, N: int) -> int:
        # your patchShuffle uses remain_N = int(N*(1-ratio))
        ratio = getattr(self.patchshuffle, "ratio", None)
        if ratio is None:
            # fall back: infer by running once (but that would not be no_grad-safe here)
            raise AttributeError("patchshuffle must have .ratio attribute to compute N_keep")
        return int(N * (1.0 - float(ratio)))

    def forward(self, x: torch.Tensor):
        """
        x: (B, 1, F, H, W)
        returns:
          pred: (B, N, patch_dim)  in ORIGINAL patch order
          mask: (B, N)             1 = masked, 0 = visible in ORIGINAL patch order
          backward_indexes: (B, N) restore map (shuffled -> original)
        """
        # 1) tokenise
        patches = self.tokeniser(x)  # (B, N, enc_dim)
        B, N, C = patches.shape
        if N != self.num_patches:
            raise ValueError(
                f"Expected {self.num_patches} patches for cube_size/patch_size grid "
                f"{self.patch_grid}, got {N}. Pass matching cube_size to build_model."
            )

        patches = patches + self.enc_pos.to(device=patches.device, dtype=patches.dtype)

        # 2) shuffle + keep visible
        visible, forward_indexes, backward_indexes = self.patchshuffle(patches)
        # visible: (B, N_keep, enc_dim), forward/backward: (B, N)
        enc_out = self.encoder(visible)  # (B, N_keep, enc_dim)
        if isinstance(enc_out, tuple):
            latent = enc_out[1]  # in case encoder returns (back_idx, latent, fwd_idx)
        else: latent = enc_out
        latent = self.enc_to_dec(latent)  # (B, N_keep, dec_dim)

        # 5) append mask tokens to reach length N (still in SHUFFLED order)
        N_keep = latent.shape[1]
        N_mask = N - N_keep
        mask_tokens = self.mask_token.expand(B, N_mask, self.dec_dim)  # (B, N_mask, dec_dim)

        dec_tokens_shuf = torch.cat([latent, mask_tokens], dim=1)  # (B, N, dec_dim)

        # 6) restore to ORIGINAL order
        dec_tokens = take_indexes(dec_tokens_shuf, backward_indexes)  # (B, N, dec_dim)

        # 7) add decoder pos + decode
        dec_tokens = dec_tokens + self.dec_pos.to(device=dec_tokens.device, dtype=dec_tokens.dtype)
        dec_tokens = self.decoder(dec_tokens)
        dec_tokens = self.dec_norm(dec_tokens)

        # 8) predict patch contents
        pred = self.pred_head(dec_tokens)  # (B, N, patch_dim)

        # 9) build mask (for Block B later): 0 for visible, 1 for masked, then restore
        # mask is built in SHUFFLED order then restored with backward_indexes
        mask_shuf = torch.cat(
            [
                torch.zeros(B, N_keep, device=pred.device),
                torch.ones(B, N_mask, device=pred.device),
            ],
            dim=1
        )  # (B, N) shuffled order
        mask = take_indexes(mask_shuf, backward_indexes)  # (B, N) original order

        return pred, mask, backward_indexes
def patchify_3d(x, patch_size=(4, 8, 8)):
    """
    x: (B, C, F, H, W)
    returns:
      patches: (B, N, patch_dim) where patch_dim = C*pF*pH*pW
    """
    pF, pH, pW = patch_size
    B, C, F, H, W = x.shape
    assert F % pF == 0 and H % pH == 0 and W % pW == 0, "Dimensions must be divisible by patch size"

    Nf = F // pF
    Nh = H // pH
    Nw = W // pW

    x = x.unfold(2, pF, pF).unfold(3, pH, pH).unfold(4, pW, pW)  # (B, C, Nf, Nh, Nw, pF, pH, pW)
    x = x.contiguous().view(B, C * pF * pH * pW, Nf * Nh * Nw)  # (B, patch_dim, N)
    return x.transpose(1, 2)  # (B, N, patch_dim)
def mae_loss(pred, target, mask, valid=None):
    """
    pred: (B, N, patch_dim) predicted patch contents
    target: (B, N, patch_dim) original patch contents
    mask: (B, N) 1 for masked patches, 0 for visible patches
    valid: optional (B, N, patch_dim) valid-voxel mask, 1 for real data and 0 for padding
    returns:
      loss: scalar MAE loss computed only on masked patches
    """
    mask = mask.float()

    if valid is None:
        loss_patch = ((pred-target)**2).mean(dim=-1)  # (B, N) MSE per patch
        return (loss_patch * mask).sum() / mask.sum().clamp(min=1)

    valid = valid.float()
    mask_voxels = mask.unsqueeze(-1) * valid
    loss_voxels = (pred - target) ** 2
    return (loss_voxels * mask_voxels).sum() / mask_voxels.sum().clamp(min=1)
def build_model(
    device,
    patch_size=(4, 8, 8),\
    cube_size=(64, 128, 128),
    enc_dim: int = 192,
    dec_dim: int = 256,
    dec_depth: int = 4,
    dec_heads: int = 8,
    mask_ratio: float = 0.5,
):
    tok = src.tokeniser.Tokeniser(emb_dim=enc_dim, patch_size=patch_size).to(device)
    shuf = src.tokeniser.patchShuffle(ratio=mask_ratio).to(device)
    model = MAE_BlockA(
        tokeniser=tok,
        patchshuffle=shuf,
        enc_dim=enc_dim,
        dec_dim=dec_dim,
        dec_depth=dec_depth,
        dec_heads=dec_heads,
        patch_size=patch_size,
        cube_size=cube_size,
        in_chans=1,
        vit_block_cls=Block,  # set this to your chosen transformer block class
    ).to(device)
    return model

























