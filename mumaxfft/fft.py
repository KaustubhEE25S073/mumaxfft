"""
mumaxfft.fft
============
3-D FFT and dispersion-relation extraction.

Public API
----------
perform_3d_fft(data, dt, dx, dy)          -> fft_result, freq, kx, ky
extract_ky0_slice(fft_3d, freq, kx, ky)   -> power, freq_pos, kx_neg
fft_dispersion(data, dt, dx, dy)          -> power, freq_ghz, kx_um
"""

from __future__ import annotations

import numpy as np


def perform_3d_fft(
    data: np.ndarray,
    dt: float,
    dx: float,
    dy: float,
    window: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    3-D FFT of a time-space magnetisation probe.

    Parameters
    ----------
    data : ndarray, shape (nt, ny, nx)
    dt   : float  – time step between snapshots (s)
    dx   : float  – x cell size (m)
    dy   : float  – y cell size (m)
    window : bool – Hanning window in time to reduce spectral leakage

    Returns
    -------
    fft_result  : ndarray, shape (nt, ny, nx), complex  (zero-freq centred)
    frequencies : ndarray, shape (nt,)   – Hz
    kx_array    : ndarray, shape (nx,)   – rad m⁻¹
    ky_array    : ndarray, shape (ny,)   – rad m⁻¹
    """
    nt, ny, nx = data.shape

    if window:
        win  = np.hanning(nt)
        data = data * win[:, np.newaxis, np.newaxis]

    fft_result = np.fft.fftn(data, axes=(0, 1, 2))
    fft_result = np.fft.fftshift(fft_result)

    frequencies = np.fft.fftshift(np.fft.fftfreq(nt, dt))
    kx_array    = np.fft.fftshift(np.fft.fftfreq(nx, dx)) * 2 * np.pi
    ky_array    = np.fft.fftshift(np.fft.fftfreq(ny, dy)) * 2 * np.pi

    return fft_result, frequencies, kx_array, ky_array


def extract_ky0_slice(
    fft_3d: np.ndarray,
    freq_array: np.ndarray,
    kx_array: np.ndarray,
    ky_array: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract the dispersion relation at ky = 0.

    Keeps positive frequencies and negative kx (backward-volume geometry
    convention).

    Returns
    -------
    power    : ndarray, shape (n_freq_pos, n_kx_neg)
    freq_pos : ndarray  – positive frequencies (Hz)
    kx_neg   : ndarray  – negative kx values (rad m⁻¹)
    """
    ky0_idx = np.argmin(np.abs(ky_array))
    fft_2d  = fft_3d[:, ky0_idx, :]
    power   = np.abs(fft_2d) ** 2

    freq_mask = freq_array >= 0
    kx_mask   = kx_array   <= 0

    power    = power[freq_mask][:, kx_mask]
    freq_pos = freq_array[freq_mask]
    kx_neg   = kx_array[kx_mask]

    return power, freq_pos, kx_neg


def fft_dispersion(
    data: np.ndarray,
    dt: float,
    dx: float,
    dy: float,
    window: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience wrapper: full FFT pipeline in plot-ready units.

    Parameters
    ----------
    data   : ndarray, shape (nt, ny, nx)
    dt     : float  – time step (s)
    dx, dy : float  – cell sizes (m)
    window : bool   – Hanning window in time (default True)

    Returns
    -------
    power    : ndarray  – linear power spectrum
    freq_ghz : ndarray  – frequencies (GHz)
    kx_um    : ndarray  – wave-vectors (rad µm⁻¹)
    """
    fft_3d, freq, kx, ky = perform_3d_fft(data, dt, dx, dy, window=window)
    power, freq_pos, kx_neg = extract_ky0_slice(fft_3d, freq, kx, ky)

    return power, freq_pos / 1e9, kx_neg / 1e6
