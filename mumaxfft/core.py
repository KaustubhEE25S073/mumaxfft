"""
mumaxfft.core
=============
Data extraction and preprocessing utilities.

Public API
----------
extract_probe(data, z_slice, component, x, y, remove_dc) -> ndarray
"""

from __future__ import annotations

import numpy as np


def extract_probe(
    data: np.ndarray,
    z_slice: int = 0,
    component: int = 2,
    x: tuple[int, int] | None = None,
    y: tuple[int, int] | None = None,
    remove_dc: bool = True,
) -> np.ndarray:
    """
    Extract a spatial probe region from full magnetisation data.

    Parameters
    ----------
    data : ndarray
        Accepted shapes:

        * ``(nt, nz, ny, nx, 3)`` – raw from :func:`~mumaxfft.io.load_ovf_directory`
        * ``(nt, ny, nx, 3)``     – already z-collapsed
        * ``(nt, ny, nx)``        – already component-extracted

    z_slice : int
        Which z-layer to use.  Pass ``-1`` to average over all z layers.
    component : int
        Magnetisation component: ``0`` = mx, ``1`` = my, ``2`` = mz.
        Ignored when *data* is already 3-D.
    x : (x_start, x_end) or None
        Spatial crop along x (grid indices, exclusive end).
    y : (y_start, y_end) or None
        Spatial crop along y (grid indices, exclusive end).
    remove_dc : bool
        Subtract the time-mean at each spatial point.  Recommended for FFT.

    Returns
    -------
    probe : ndarray, shape (nt, ny_crop, nx_crop)
    """
    if data.ndim == 5:
        if z_slice == -1:
            data = data[:, :, :, :, component].mean(axis=1)
        else:
            data = data[:, z_slice, :, :, component]
    elif data.ndim == 4:
        data = data[:, :, :, component]
    elif data.ndim == 3:
        pass
    else:
        raise ValueError(f"Unexpected data shape: {data.shape}")

    nt, ny, nx = data.shape
    xs, xe = (0, nx) if x is None else x
    ys, ye = (0, ny) if y is None else y

    if xe > nx or ye > ny or xs < 0 or ys < 0:
        raise ValueError(
            f"Probe region out of bounds! Grid is {nx}×{ny}, "
            f"requested x=[{xs}:{xe}], y=[{ys}:{ye}]"
        )

    probe = data[:, ys:ye, xs:xe]

    if remove_dc:
        probe = probe - probe.mean(axis=0, keepdims=True)

    return probe
