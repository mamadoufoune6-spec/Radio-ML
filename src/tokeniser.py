# tokeniser.py  (FULL FILE with fixes)

import torch
from torch import nn
from timm.models.vision_transformer import Block as ViT_Block

# ----------------------------
# helpers
# ----------------------------

def random_indexes(B: int, N: int, device):
    forward_indexes = torch.stack(
        [torch.randperm(N, device=device) for _ in range(B)],
        dim=0
    )  # (B, N)
    backward_indexes = torch.argsort(forward_indexes, dim=1)  # (B, N)
    return forward_indexes, backward_indexes


def take_indexes(sequences: torch.Tensor, indexes: torch.Tensor):
    """
    sequences: (B, N, C)
    indexes:   (B, N) or (B, K)
    returns:   (B, N, C) or (B, K, C)
    """
    C = sequences.shape[-1]
    idx = indexes.unsqueeze(-1).expand(-1, -1, C)
    return torch.gather(sequences, dim=1, index=idx)


# ----------------------------
# patch shuffle (masking)
# ----------------------------

class patchShuffle(nn.Module):
    def __init__(self, ratio: float) -> None:
        super().__init__()
        self.ratio = ratio

    def forward(self, patches: torch.Tensor):
        """
        patches: (B, N, C)
        returns:
          visible_patches: (B, N_keep, C)
          forward_indexes: (B, N)
          backward_indexes:(B, N)
        """
        B, N, C = patches.shape
        remain_N = int(N * (1 - self.ratio))

        device = patches.device
        forward_indexes, backward_indexes = random_indexes(B, N, device)

        patches = take_indexes(patches, forward_indexes)   # shuffle tokens
        patches = patches[:, :remain_N, :]                 # keep visible
        assert patches.shape == (B, remain_N, C)

        return patches, forward_indexes, backward_indexes


# ----------------------------
# tokeniser (cube -> tokens)
# ----------------------------

class Tokeniser(nn.Module):
    def __init__(self, emb_dim=192, ratio=0.5, patch_size=(4, 8, 8)):
        super().__init__()
        self.emb_dim = emb_dim
        pF, pH, pW = patch_size

        self.patchify = nn.Conv3d(
            in_channels=1,
            out_channels=emb_dim,
            kernel_size=(pF, pH, pW),
            stride=(pF, pH, pW),
        )

        self.nF = self.nH = self.nW = None
        self.num_patches = None

    def forward(self, x: torch.Tensor):
        """
        Accepts cubes:
          (F,H,W) or (B,F,H,W) or (B,1,F,H,W)
        Returns tokens:
          (B, N, C)
        """

        # If tokens accidentally get passed in, fail loudly + clearly.
        if x.ndim == 3 and x.shape[-1] == self.emb_dim:
            raise ValueError(
                f"Tokeniser got tokens of shape {tuple(x.shape)} (B,N,C). "
                f"Pass cubes to Tokeniser (B,1,F,H,W) or (F,H,W). "
                f"If you already have tokens, skip Tokeniser."
            )

        # Normalise cube input to (B,1,F,H,W)
        if x.ndim == 3:          # (F,H,W)
            x = x.unsqueeze(0).unsqueeze(0)   # -> (1,1,F,H,W)
        elif x.ndim == 4:        # (B,F,H,W)
            x = x.unsqueeze(1)                # -> (B,1,F,H,W)
        elif x.ndim == 5:        # (B,1,F,H,W)
            pass
        else:
            raise ValueError(
                f"Expected cube input with 3/4/5 dims, got {x.ndim} dims: {tuple(x.shape)}"
            )

        B, C, F, H, W = x.shape
        y = self.patchify(x)                  # (B, emb_dim, Fp, Hp, Wp)
        B, C, Fp, Hp, Wp = y.shape

        self.nF, self.nH, self.nW = Fp, Hp, Wp
        self.num_patches = Fp * Hp * Wp

        patches = y.flatten(2).permute(0, 2, 1)   # (B, N, C)
        return patches


# ----------------------------
# MAE encoder
# ----------------------------

class MAE_encoder(nn.Module):
    def __init__(self, emb_dim=192, tokeniser=None, num_head=3, depth=12, mask_ratio=0.8):
        super().__init__()
        self.tokeniser = tokeniser if tokeniser is not None else Tokeniser(emb_dim=emb_dim)
        self.emb_dim = emb_dim

        self.pos_embedding = None  # created lazily when we know N
        self.layer_norm = nn.LayerNorm(emb_dim)

        self.shuffle = patchShuffle(mask_ratio)

        self.transformer = nn.Sequential(*[
            ViT_Block(dim=emb_dim, num_heads=num_head, mlp_ratio=4.0)
            for _ in range(depth)
        ])

    def _init_pos_if_needed(self, N, device):
        if self.pos_embedding is None or self.pos_embedding.shape[1] != N:
            self.pos_embedding = nn.Parameter(torch.zeros(1, N, self.emb_dim, device=device))

    def forward(self, x):
        """
        Accepts either:
          - cube input -> tokeniser runs
          - token input (B,N,C) -> tokeniser skipped
        Returns:
          backward_idx, latent, forward_idx
        """
        if x.ndim == 3:
            patches = x  # already tokens (B,N,C)
        else:
            patches = self.tokeniser(x)  # cube -> (B,N,C)

        B, N, C = patches.shape
        self._init_pos_if_needed(N, patches.device)

        patches = patches + self.pos_embedding
        #patches, forward_idx, backward_idx = self.shuffle(patches)
        latent = self.layer_norm(self.transformer(patches))
        return latent


# ----------------------------
# quick test
# ----------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # cube test (B,1,F,H,W)
    x = torch.randn(2, 1, 128, 32, 32).to(device)
    encoder = MAE_encoder().to(device)
    backward_indexes, latent, forward_indexes = encoder(x)
    print("cube -> latent:", latent.shape)

    # token test (B,N,C) should also work (skips tokeniser)
    tok = torch.randn(2, 100, 192).to(device)
    backward_indexes, latent, forward_indexes = encoder(tok)
    print("tokens -> latent:", latent.shape)