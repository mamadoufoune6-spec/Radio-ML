import torch


def _axis_sincos_position(length: int, dim: int, device=None) -> torch.Tensor:
    if length <= 0:
        raise ValueError(f"Axis length must be positive, got {length}")
    if dim < 2 or dim % 2 != 0:
        raise ValueError(f"Sin/cos axis dimensions must be positive and even, got {dim}")

    position = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1)
    omega = torch.arange(dim // 2, dtype=torch.float32, device=device)
    omega = 1.0 / (10000 ** (omega / max(dim // 2, 1)))
    angles = position * omega.unsqueeze(0)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


def _split_3d_pos_dims(dim: int) -> tuple[int, int, int]:
    if dim < 6 or dim % 2 != 0:
        raise ValueError(f"3D positional embedding dimension must be even and at least 6, got {dim}")

    axis_dim = (dim // 6) * 2
    dim_f = dim_h = dim_w = axis_dim
    remaining = dim - 3 * axis_dim

    # Preserve equal capacity for the square H/W axes. With two remaining
    # dimensions, spectral receives them; with four, H and W receive two each.
    if remaining == 2:
        dim_f += 2
    elif remaining == 4:
        dim_h += 2
        dim_w += 2

    return dim_f, dim_h, dim_w


def build_3d_sincos_pos_embed(grid_size: tuple[int, int, int], dim: int) -> torch.Tensor:
    """
    Returns deterministic 3D patch positions in raster patch order: F, then H, then W.
    Shape: (1, grid_f * grid_h * grid_w, dim)
    """
    if len(grid_size) != 3:
        raise ValueError(f"grid_size must contain (spectral, height, width), got {grid_size}")
    if any(not isinstance(size, int) or size <= 0 for size in grid_size):
        raise ValueError(f"All positional grid dimensions must be positive integers, got {grid_size}")

    grid_f, grid_h, grid_w = grid_size
    dim_f, dim_h, dim_w = _split_3d_pos_dims(dim)

    pos_f = _axis_sincos_position(grid_f, dim_f)
    pos_h = _axis_sincos_position(grid_h, dim_h)
    pos_w = _axis_sincos_position(grid_w, dim_w)

    f = pos_f[:, None, None, :].expand(grid_f, grid_h, grid_w, dim_f)
    h = pos_h[None, :, None, :].expand(grid_f, grid_h, grid_w, dim_h)
    w = pos_w[None, None, :, :].expand(grid_f, grid_h, grid_w, dim_w)
    pos = torch.cat([f, h, w], dim=-1).reshape(1, grid_f * grid_h * grid_w, -1)

    return pos
