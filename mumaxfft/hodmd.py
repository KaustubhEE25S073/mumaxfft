"""
mumaxfft.hodmd
==============
Higher-Order Dynamic Mode Decomposition (HODMD) dispersion analysis.

Requires the *pydmd* package::

    pip install pydmd

Public API
----------
hodmd_dispersion(data, n_train, dt, dx, dy, ...) -> power, freq_ghz, kx_um
"""

from __future__ import annotations

import numpy as np

try:
    from pydmd import HODMD as _HODMD
    _PYDMD_AVAILABLE = True
except ImportError:
    _PYDMD_AVAILABLE = False


def hodmd_dispersion(
    data: np.ndarray,
    n_train: int,
    dt: float,
    dx: float,
    dy: float,
    svd_rank: int = 0,
    d: int = 100,
    exact: bool = True,
    opt: bool = True,
    sorted_eigs: str = "abs",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit HODMD on the first *n_train* snapshots, reconstruct the full
    time window, and compute the dispersion via 3-D FFT.

    Parameters
    ----------
    data    : ndarray, shape (nt, ny, nx)  – DC-removed probe data
    n_train : int    – snapshots used for HODMD training
    dt      : float  – time step (s)
    dx, dy  : float  – cell sizes (m)
    svd_rank : int   – SVD rank truncation (0 = automatic)
    d        : int   – HODMD window / delay embeddings
    exact    : bool  – use exact DMD formulation
    opt      : bool  – use optimised DMD
    sorted_eigs : str – eigenvalue sort order (``'abs'`` or ``'imag'``)

    Returns
    -------
    power    : ndarray  – linear power spectrum
    freq_ghz : ndarray  – frequencies (GHz)
    kx_um    : ndarray  – wave-vectors (rad µm⁻¹)

    Raises
    ------
    ImportError
        If *pydmd* is not installed.
    """
    if not _PYDMD_AVAILABLE:
        raise ImportError(
            "pydmd is required for HODMD analysis.\n"
            "Install it with:  pip install pydmd"
        )

    from .fft import fft_dispersion

    nt, ny, nx = data.shape

    X       = data.reshape(nt, -1).T       # (n_spatial, nt)
    X_train = X[:, :n_train]

    print(f"[HODMD] Training on {n_train}/{nt} snapshots | "
          f"spatial dim = {X_train.shape[0]} | d = {d}")

    hodmd = _HODMD(
        svd_rank=svd_rank,
        d=d,
        exact=exact,
        opt=opt,
        sorted_eigs=sorted_eigs,
    )
    hodmd.fit(X_train)

    # Reconstruct for the full simulation duration
    hodmd.dmd_time["t0"]   = 0
    hodmd.dmd_time["dt"]   = dt
    hodmd.dmd_time["tend"] = (nt - 1) * dt

    X_rec  = hodmd.reconstructed_data.real
    nt_rec = X_rec.shape[1]
    print(f"[HODMD] Reconstructed {nt_rec} timesteps.")

    data_rec = X_rec.T.reshape(nt_rec, ny, nx)

    return fft_dispersion(data_rec, dt, dx, dy)
