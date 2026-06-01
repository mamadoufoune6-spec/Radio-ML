import torch


def _axis_sincos_position(length: int, dim: int, device=None) -> torch.Tensor:
    if dim == 0:
        return torch.empty(length, 0, device=device)
    if dim % 2 != 0:
        raise ValueError(f"Sin/cos positional dimensions must be even, got {dim}")

    position = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1)
    omega = torch.arange(dim // 2, dtype=torch.float32, device=device)
    omega = 1.0 / (10000 ** (omega / max(dim // 2, 1)))
    angles = position * omega.unsqueeze(0)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


def _split_3d_pos_dims(dim: int) -> tuple[int, int, int]:
    dims = [max((dim // 3) // 2 * 2, 0) for _ in range(3)]
    remaining = dim - sum(dims)

    axis = 0
    while remaining >= 2:
        dims[axis % 3] += 2
        remaining -= 2
        axis += 1

    return dims[0], dims[1], dims[2]


def build_3d_sincos_pos_embed(grid_size: tuple[int, int, int], dim: int) -> torch.Tensor:
    """
    Returns deterministic 3D patch positions in raster patch order: F, then H, then W.
    Shape: (1, grid_f * grid_h * grid_w, dim)
    """
    grid_f, grid_h, grid_w = grid_size
    dim_f, dim_h, dim_w = _split_3d_pos_dims(dim)

    pos_f = _axis_sincos_position(grid_f, dim_f)
    pos_h = _axis_sincos_position(grid_h, dim_h)
    pos_w = _axis_sincos_position(grid_w, dim_w)

    f = pos_f[:, None, None, :].expand(grid_f, grid_h, grid_w, dim_f)
    h = pos_h[None, :, None, :].expand(grid_f, grid_h, grid_w, dim_h)
    w = pos_w[None, None, :, :].expand(grid_f, grid_h, grid_w, dim_w)
    pos = torch.cat([f, h, w], dim=-1).reshape(1, grid_f * grid_h * grid_w, -1)

    if pos.shape[-1] < dim:
        pad = torch.zeros(1, pos.shape[1], dim - pos.shape[-1])
        pos = torch.cat([pos, pad], dim=-1)

    return pos
