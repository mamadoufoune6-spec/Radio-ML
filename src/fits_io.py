from astropy.io import fits
import numpy as np
import torch


SPECTRAL_CTYPE_PREFIXES = (
    "FREQ",
    "VELO",
    "VRAD",
    "VOPT",
    "WAVE",
    "AWAV",
    "FELO",
)
LONGITUDE_CTYPE_PREFIXES = ("RA", "GLON", "ELON", "HLON", "SLON")
LATITUDE_CTYPE_PREFIXES = ("DEC", "GLAT", "ELAT", "HLAT", "SLAT")
NORMALIZATION_MODES = ("none", "standard")


def _matching_axes(numpy_axes, prefixes):
    return [
        index
        for index, (_, ctype) in enumerate(numpy_axes)
        if ctype.startswith(prefixes)
    ]


def _cube_layout(header) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Return squeezed NumPy shape and canonical cube-axis order."""
    axis_count = int(header.get("NAXIS", 0))
    numpy_axes = []

    # FITS axis 1 is the last NumPy axis, so inspect the axes in reverse.
    for fits_axis in range(axis_count, 0, -1):
        size = int(header.get(f"NAXIS{fits_axis}", 0))
        if size == 1:
            continue
        ctype = str(header.get(f"CTYPE{fits_axis}", "")).strip().upper()
        numpy_axes.append((size, ctype))

    if len(numpy_axes) != 3:
        return None

    spectral_axes = _matching_axes(numpy_axes, SPECTRAL_CTYPE_PREFIXES)
    if len(spectral_axes) != 1:
        ctypes = [ctype or "<missing>" for _, ctype in numpy_axes]
        raise ValueError(
            "Expected exactly one spectral FITS CTYPE axis, "
            f"found {len(spectral_axes)} in {ctypes}"
        )

    spectral_axis = spectral_axes[0]
    longitude_axes = _matching_axes(numpy_axes, LONGITUDE_CTYPE_PREFIXES)
    latitude_axes = _matching_axes(numpy_axes, LATITUDE_CTYPE_PREFIXES)
    if len(longitude_axes) == len(latitude_axes) == 1:
        axis_order = (spectral_axis, latitude_axes[0], longitude_axes[0])
        if len(set(axis_order)) != 3:
            raise ValueError(f"FITS CTYPE axes do not identify three distinct cube axes: {numpy_axes}")
    elif longitude_axes or latitude_axes:
        raise ValueError(f"Incomplete or ambiguous celestial FITS CTYPE axes: {numpy_axes}")
    else:
        spatial_axes = tuple(index for index in range(3) if index != spectral_axis)
        axis_order = (spectral_axis, *spatial_axes)

    shape = tuple(size for size, _ in numpy_axes)
    return shape, axis_order


def _find_cube_hdu(hdul, path):
    """Find the first image HDU that becomes a 3D cube after squeezing."""
    for hdu in hdul:
        if not getattr(hdu, "is_image", False):
            continue
        layout = _cube_layout(hdu.header)
        if layout is not None:
            return hdu, layout
    raise ValueError(f"No 3D image cube found in FITS file: {path}")


def inspect_cube_shape(path) -> tuple[int, ...]:
    """Return canonical ``(spectral, y, x)`` shape without loading cube data."""
    with fits.open(
        path,
        mode="readonly",
        memmap=True,
        lazy_load_hdus=True,
        do_not_scale_image_data=True,
    ) as hdul:
        _, (shape, axis_order) = _find_cube_hdu(hdul, path)
        return tuple(shape[index] for index in axis_order)


def load_cube(path, normalization="none"):
    """Load one FITS cube in canonical ``(spectral, y, x)`` order."""
    if normalization not in NORMALIZATION_MODES:
        raise ValueError(
            f"Unknown FITS normalization mode {normalization!r}; "
            f"choose from {NORMALIZATION_MODES}"
        )

    with fits.open(path, mode="readonly", memmap=False) as hdul:
        hdu, (_, axis_order) = _find_cube_hdu(hdul, path)
        data = np.squeeze(hdu.data)

    if axis_order != (0, 1, 2):
        data = np.transpose(data, axis_order)
    data = np.ascontiguousarray(data, dtype=np.float32)
    np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    if normalization == "standard":
        mean = float(data.mean())
        std = float(data.std())
        data -= mean
        data /= std + 1e-6
    return torch.from_numpy(data)
