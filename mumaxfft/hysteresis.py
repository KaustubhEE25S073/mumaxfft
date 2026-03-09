"""
mumaxfft.hysteresis
===================
Load and plot MuMax3 hysteresis loops from ``table.txt`` output files.

MuMax3 writes a tab-separated ``table.txt`` with one header row.  Column
layout depends on the quantities saved in the simulation script, but the
most common arrangement is::

    t   mx  my  mz  ...  Bx_ext  By_ext  Bz_ext  ...

The default column indices follow this convention and match the original
analysis script, but every parameter is overridable.

Public API
----------
load_hysteresis_table(table_path, ...)   -> dict
plot_hysteresis(table_path_or_data, ...) -> Figure
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_hysteresis_table(
    table_path: str | Path,
    m_col: int = 1,
    b_col: int = -3,
) -> dict:
    """
    Load a MuMax3 ``table.txt`` hysteresis file.

    Parameters
    ----------
    table_path : str or Path
        Path to ``table.txt``.
    m_col : int
        Column index for the magnetisation component to plot.
        Default ``1`` (mx).  Use ``2`` for my or ``3`` for mz.
    b_col : int
        Column index for the applied field (Tesla).
        Default ``-3`` (Bx in a typical MuMax3 table layout).

    Returns
    -------
    dict with keys:

    ``"m"``      – normalised magnetisation array
    ``"B_T"``    – applied field in Tesla
    ``"B_mT"``   – applied field in milli-Tesla
    ``"m_col"``  – column index used
    ``"b_col"``  – column index used
    """
    table_path = Path(table_path)
    if not table_path.exists():
        raise FileNotFoundError(f"Table file not found: {table_path}")

    data = np.loadtxt(table_path)

    m   = data[:, m_col]
    B_T = data[:, b_col]

    return {
        "m":     m,
        "B_T":   B_T,
        "B_mT":  B_T * 1e3,
        "m_col": m_col,
        "b_col": b_col,
    }


def plot_hysteresis(
    source: str | Path | dict,
    *,
    m_col: int = 1,
    b_col: int = -3,
    m_label: str | None = None,
    title: str = "Hysteresis Loop",
    color: str = "k",
    linewidth: float = 1.2,
    output_path: str | Path | None = None,
    figsize: tuple[float, float] = (6, 4),
    fontsize: int = 12,
    grid: bool = True,
    dpi: int = 300,
    show: bool = False,
) -> plt.Figure:
    """
    Plot a MuMax3 hysteresis loop.

    Parameters
    ----------
    source : str, Path, or dict
        Either a path to ``table.txt`` **or** a dict previously returned
        by :func:`load_hysteresis_table`.
    m_col : int
        Magnetisation column index (only used when *source* is a path).
        ``1`` = mx (default), ``2`` = my, ``3`` = mz.
    b_col : int
        Field column index (only used when *source* is a path).
    m_label : str, optional
        Y-axis label.  Auto-detected from *m_col* if not given
        (``"m_x"``, ``"m_y"``, or ``"m_z"``).
    title : str
        Plot title.
    color : str
        Line colour.
    linewidth : float
    output_path : str or Path, optional
        Save destination.  Parent directory is created automatically.
    figsize : (w, h) in inches.
    fontsize : int
    grid : bool
    dpi : int
    show : bool

    Returns
    -------
    fig : matplotlib.figure.Figure

    Examples
    --------
    >>> import mumaxfft as mf
    >>>
    >>> # Simplest usage – pass the table.txt path directly
    >>> mf.plot_hysteresis(
    ...     "/path/to/sim.out/table.txt",
    ...     output_path="results/hysteresis.png",
    ... )
    >>>
    >>> # Choose a different component and field column
    >>> mf.plot_hysteresis(
    ...     "/path/to/sim.out/table.txt",
    ...     m_col=3,        # mz
    ...     b_col=-1,       # last column for Bz
    ...     m_label="m_z",
    ...     title="mz Hysteresis",
    ... )
    >>>
    >>> # Re-use pre-loaded data
    >>> hydata = mf.load_hysteresis_table("/path/to/table.txt", m_col=1)
    >>> mf.plot_hysteresis(hydata, output_path="results/hysteresis.png")
    """
    # Accept either a path or a pre-loaded dict
    if isinstance(source, dict):
        hdata = source
    else:
        hdata = load_hysteresis_table(source, m_col=m_col, b_col=b_col)

    # Auto-detect y-axis label
    if m_label is None:
        _labels = {1: r"$m_x$", 2: r"$m_y$", 3: r"$m_z$"}
        m_label = _labels.get(hdata["m_col"], "m")

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(hdata["B_mT"], hdata["m"], color=color, linewidth=linewidth)

    ax.set_xlabel(r"$B_\mathrm{ext}$ (mT)", fontsize=fontsize)
    ax.set_ylabel(m_label, fontsize=fontsize)
    ax.set_title(title, fontsize=fontsize + 1)
    ax.tick_params(axis="both", labelsize=fontsize - 1)

    if grid:
        ax.grid(True, linewidth=0.5, alpha=0.6)

    plt.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        print(f"[mumaxfft] Saved → {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
