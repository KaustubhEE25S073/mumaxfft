#!/usr/bin/env python3
"""
examples/run_analysis.py
========================
Full mumaxfft workflow: cache loading, FFT dispersion,
HODMD dispersion, and hysteresis loop.

Run this from your GPU server:

    python run_analysis.py
"""

import mumaxfft as mf

# ── Physical parameters ───────────────────────────────────────────────────
DT = 10e-12     # time step between OVF snapshots (s)
DX = 2e-9       # x cell size (m)
DY = 2e-9       # y cell size (m)

# ── Paths ─────────────────────────────────────────────────────────────────
OVF_DIR    = "/home/ee24e005/NIFEdynamicwg.out"
TABLE_FILE = "/home/ee24e005/NIFEhysteresis.out/table.txt"
OUTPUT_DIR = "results"


# ==========================================================================
# 1. Load / cache OVF data
# ==========================================================================
data, info = mf.load_ovf_directory(OVF_DIR)
# cache is saved automatically as <OVF_DIR>/magnetization_cache.pkl
# subsequent runs load from cache — no need to pass cache_file manually
print(f"Data shape: {data.shape}  (nt, nz, ny, nx, 3)")


# ==========================================================================
# 2. Extract probe region
# ==========================================================================
probe = mf.extract_probe(
    data,
    z_slice   = 0,              # bottom layer
    component = 2,              # mz
    x         = (559, 3961),
    y         = (0, 100),
    remove_dc = True,           # subtract time-mean before FFT
)
print(f"Probe shape: {probe.shape}  (nt, ny, nx)")


# ==========================================================================
# 3. FFT dispersion (ground truth)
# ==========================================================================
power_fft, freq, kx = mf.fft_dispersion(probe, dt=DT, dx=DX, dy=DY)

mf.plot_dispersion(
    power_fft, freq, kx,
    title       = "FFT Dispersion",
    output_path = f"{OUTPUT_DIR}/dispersion_fft.png",
    f_max       = 50,
    kx_min      = -300,
    vmin        = -50,
    vmax        = 20,
)


# ==========================================================================
# 4. HODMD dispersion
# ==========================================================================
N_TRAIN = 241   # number of training snapshots

power_hodmd, freq_h, kx_h = mf.hodmd_dispersion(
    probe,
    n_train = N_TRAIN,
    dt      = DT,
    dx      = DX,
    dy      = DY,
    d       = 100,
)

mf.plot_dispersion(
    power_hodmd, freq_h, kx_h,
    title       = "HODMD Dispersion",
    output_path = f"{OUTPUT_DIR}/dispersion_hodmd.png",
    f_max       = 50,
    kx_min      = -300,
    vmin        = -50,
    vmax        = 20,
)


# ==========================================================================
# 5. Side-by-side comparison
# ==========================================================================
mf.plot_dispersion_comparison(
    [
        {"power": power_fft,   "freq_ghz": freq,   "kx_um": kx,   "title": "FFT (Ground Truth)"},
        {"power": power_hodmd, "freq_ghz": freq_h, "kx_um": kx_h, "title": "HODMD Reconstruction"},
    ],
    f_max       = 50,
    kx_min      = -300,
    vmin        = -50,
    vmax        = 20,
    output_path = f"{OUTPUT_DIR}/comparison.png",
)


# ==========================================================================
# 6. Hysteresis loop
# ==========================================================================
mf.plot_hysteresis(
    TABLE_FILE,
    m_col       = 1,            # mx  (change to 2/3 for my/mz)
    b_col       = -3,           # Bx_ext column
    title       = "NiFe Hysteresis Loop",
    output_path = f"{OUTPUT_DIR}/hysteresis.png",
)

print(f"\n✓ Done.  All results saved to: {OUTPUT_DIR}/")
