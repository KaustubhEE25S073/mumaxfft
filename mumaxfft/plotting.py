"""
mumaxfft.plotting
=================
Dispersion plot helpers.

Public API
----------
plot_dispersion(power, freq_ghz, kx_um, ...)
plot_dispersion_comparison(results, ...)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _power_db(power: np.ndarray, floor: float = 1e-30) -> np.ndarray:
    return 10 * np.log10(power + floor)


def _style_axes(ax: plt.Axes, fontsize: int) -> None:
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", labelsize=fontsize - 1)


def _save(fig: plt.Figure, output_path, dpi: int) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    print(f"[mumaxfft] Saved → {output_path}")


def plot_dispersion(
    power: np.ndarray,
    freq_ghz: np.ndarray,
    kx_um: np.ndarray,
    *,
    title: str = "Spin Wave Dispersion Relation",
    output_path: str | Path | None = None,
    f_max: float | None = None,
    kx_min: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "inferno",
    figsize: tuple[float, float] = (8, 6),
    fontsize: int = 13,
    dpi: int = 300,
    show: bool = False,
) -> plt.Figure:
    """
    Plot a single spin-wave dispersion relation.

    Parameters
    ----------
    power    : ndarray, shape (n_freq, n_kx)  – linear power
    freq_ghz : ndarray  – frequency axis (GHz)
    kx_um    : ndarray  – wave-vector axis (rad µm⁻¹)
    title    : str
    output_path : str or Path, optional  – save destination
    f_max    : float, optional  – upper frequency limit (GHz)
    kx_min   : float, optional  – left kx limit (rad µm⁻¹), e.g. -300
    vmin, vmax : float, optional  – colour scale limits (dB)
    cmap     : str   – matplotlib colormap
    figsize  : (w, h) in inches
    fontsize : int
    dpi      : int
    show     : bool  – call plt.show()

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(
        _power_db(power),
        origin="lower",
        aspect="auto",
        extent=[kx_um[0], kx_um[-1], freq_ghz[0], freq_ghz[-1]],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    if kx_min is not None:
        ax.set_xlim(kx_min, 0)
    if f_max is not None:
        ax.set_ylim(0, f_max)

    _style_axes(ax, fontsize)
    ax.set_xlabel(r"$k_x$ (rad/µm)", fontsize=fontsize)
    ax.set_ylabel("Frequency (GHz)", fontsize=fontsize)
    ax.set_title(title, fontsize=fontsize + 1)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Power (dB)", fontsize=fontsize - 1)
    cbar.ax.tick_params(labelsize=fontsize - 1)

    plt.tight_layout()

    if output_path is not None:
        _save(fig, output_path, dpi)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_dispersion_comparison(
    results: list[dict],
    *,
    output_path: str | Path | None = None,
    f_max: float | None = None,
    kx_min: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "inferno",
    figsize_per_panel: tuple[float, float] = (6, 5),
    fontsize: int = 13,
    dpi: int = 300,
    show: bool = False,
) -> plt.Figure:
    """
    Side-by-side comparison of multiple dispersion plots.

    Parameters
    ----------
    results : list of dict
        Each dict must have keys:
        ``power`` (ndarray), ``freq_ghz`` (ndarray),
        ``kx_um`` (ndarray), ``title`` (str).

    All other parameters are the same as :func:`plot_dispersion` and are
    applied uniformly to every panel.

    Returns
    -------
    fig : matplotlib.figure.Figure

    Example
    -------
    >>> mf.plot_dispersion_comparison([
    ...     {"power": p_fft,   "freq_ghz": f, "kx_um": kx, "title": "FFT"},
    ...     {"power": p_hodmd, "freq_ghz": f, "kx_um": kx, "title": "HODMD"},
    ... ], f_max=50, kx_min=-300, vmin=-50, vmax=20)
    """
    n = len(results)
    if n == 0:
        raise ValueError("results list is empty")

    fig, axes = plt.subplots(
        1, n,
        figsize=(figsize_per_panel[0] * n, figsize_per_panel[1]),
        squeeze=False,
    )

    for ax, entry in zip(axes[0], results):
        im = ax.imshow(
            _power_db(entry["power"]),
            origin="lower",
            aspect="auto",
            extent=[
                entry["kx_um"][0],    entry["kx_um"][-1],
                entry["freq_ghz"][0], entry["freq_ghz"][-1],
            ],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

        if kx_min is not None:
            ax.set_xlim(kx_min, 0)
        if f_max is not None:
            ax.set_ylim(0, f_max)

        _style_axes(ax, fontsize)
        ax.set_xlabel(r"$k_x$ (rad/µm)", fontsize=fontsize)
        ax.set_ylabel("Frequency (GHz)", fontsize=fontsize)
        ax.set_title(entry.get("title", ""), fontsize=fontsize + 1)

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Power (dB)", fontsize=fontsize - 1)
        cbar.ax.tick_params(labelsize=fontsize - 1)

    plt.tight_layout()

    if output_path is not None:
        _save(fig, output_path, dpi)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
