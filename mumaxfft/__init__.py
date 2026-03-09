"""
mumaxfft
========
A Python library for MuMax3 spin-wave analysis and visualisation.

Modules
-------
io         : OVF file reading and caching
core       : Probe extraction and preprocessing
fft        : 3-D FFT and dispersion extraction
hodmd      : Higher-Order DMD reconstruction
plotting   : Dispersion and power-spectrum plots
hysteresis : Hysteresis loop loading and plotting

Quick Start
-----------
>>> import mumaxfft as mf
>>>
>>> # ── Dispersion ────────────────────────────────────────────────────────
>>> data, info = mf.load_ovf_directory("/path/to/sim.out")
>>> probe = mf.extract_probe(data, z_slice=0, component=2,
...                          x=(559, 3961), y=(0, 100))
>>> power, freq, kx = mf.fft_dispersion(probe, dt=10e-12, dx=2e-9, dy=2e-9)
>>> mf.plot_dispersion(power, freq, kx, output_path="results/dispersion.png")
>>>
>>> # ── Hysteresis ────────────────────────────────────────────────────────
>>> mf.plot_hysteresis("/path/to/sim.out/table.txt",
...                    output_path="results/hysteresis.png")
"""

from .io          import load_ovf_directory, read_ovf_file, save_cache, load_cache
from .core        import extract_probe
from .fft         import fft_dispersion, perform_3d_fft, extract_ky0_slice
from .hodmd       import hodmd_dispersion
from .plotting    import plot_dispersion, plot_dispersion_comparison
from .hysteresis  import load_hysteresis_table, plot_hysteresis

__version__ = "0.1.0"
__author__  = "mumaxfft contributors"

__all__ = [
    # io
    "load_ovf_directory", "read_ovf_file", "save_cache", "load_cache",
    # core
    "extract_probe",
    # fft
    "fft_dispersion", "perform_3d_fft", "extract_ky0_slice",
    # hodmd
    "hodmd_dispersion",
    # plotting
    "plot_dispersion", "plot_dispersion_comparison",
    # hysteresis
    "load_hysteresis_table", "plot_hysteresis",
]
