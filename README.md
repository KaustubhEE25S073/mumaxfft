# mumaxfft

A Python library for MuMax3 spin-wave FFT analysis, HODMD-based dispersion reconstruction, and hysteresis plotting.

## Features

| Module | What it does |
|---|---|
| `io` | Reads MuMax3 ASCII `.ovf` files; auto-caches the time series as a pickle |
| `core` | Extracts a spatial probe region (z-slice, component, crop, DC removal) |
| `fft` | Windowed 3-D FFT → ky = 0 dispersion relation |
| `hodmd` | HODMD reconstruction on short training window → FFT dispersion |
| `plotting` | Single and side-by-side dispersion plots (publication quality) |
| `hysteresis` | Loads `table.txt` and plots hysteresis loops |

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/mumaxfft.git
cd mumaxfft

# Core install (FFT + hysteresis, no HODMD)
pip install .

# With HODMD support
pip install ".[hodmd]"
```

## Quick start

```python
import mumaxfft as mf

# ── Dispersion ────────────────────────────────────────────────────────────
data, info = mf.load_ovf_directory("/path/to/sim.out")

probe = mf.extract_probe(data, z_slice=0, component=2,
                          x=(559, 3961), y=(0, 100))

power, freq, kx = mf.fft_dispersion(probe, dt=10e-12, dx=2e-9, dy=2e-9)
mf.plot_dispersion(power, freq, kx,
                   f_max=50, kx_min=-300, vmin=-50, vmax=20,
                   output_path="results/dispersion.png")

# ── HODMD ─────────────────────────────────────────────────────────────────
power_h, freq_h, kx_h = mf.hodmd_dispersion(probe, n_train=241,
                                              dt=10e-12, dx=2e-9, dy=2e-9)

mf.plot_dispersion_comparison([
    {"power": power,   "freq_ghz": freq,   "kx_um": kx,   "title": "FFT"},
    {"power": power_h, "freq_ghz": freq_h, "kx_um": kx_h, "title": "HODMD"},
], f_max=50, kx_min=-300, output_path="results/comparison.png")

# ── Hysteresis ────────────────────────────────────────────────────────────
mf.plot_hysteresis("/path/to/sim.out/table.txt",
                   m_col=1, b_col=-3,
                   output_path="results/hysteresis.png")
```

See [`examples/run_analysis.py`](examples/run_analysis.py) for a complete annotated script.

## API reference

### I/O
| Function | Description |
|---|---|
| `load_ovf_directory(ovf_dir, cache_file, force_reload)` | Load all OVF files; cache auto-saved on first run |
| `read_ovf_file(filepath)` | Read a single OVF file → `(data, nx, ny, nz)` |
| `load_cache(cache_file)` | Load existing pickle cache |
| `save_cache(data, info, cache_file)` | Manually save cache |

### Core
| Function | Description |
|---|---|
| `extract_probe(data, z_slice, component, x, y, remove_dc)` | Crop z-slice, component, and spatial region |

### FFT
| Function | Description |
|---|---|
| `fft_dispersion(data, dt, dx, dy)` | Full pipeline → `(power, freq_GHz, kx_um)` |
| `perform_3d_fft(data, dt, dx, dy)` | Raw 3-D FFT with frequency/k axes |
| `extract_ky0_slice(fft_3d, freq, kx, ky)` | Extract ky = 0 slice + positive-freq filter |

### HODMD
| Function | Description |
|---|---|
| `hodmd_dispersion(data, n_train, dt, dx, dy, ...)` | HODMD reconstruction + FFT dispersion |

### Plotting
| Function | Description |
|---|---|
| `plot_dispersion(power, freq, kx, ...)` | Single dispersion plot |
| `plot_dispersion_comparison(results, ...)` | Side-by-side panel comparison |

### Hysteresis
| Function | Description |
|---|---|
| `load_hysteresis_table(table_path, m_col, b_col)` | Load `table.txt` → dict |
| `plot_hysteresis(source, m_col, b_col, ...)` | Plot hysteresis loop |

## GitHub setup

```bash
git init
git add .
git commit -m "initial release: mumaxfft v0.1.0"
git remote add origin https://github.com/YOUR_USERNAME/mumaxfft.git
git push -u origin main
```

For a citable DOI, link your repo to [Zenodo](https://zenodo.org/), then create a GitHub release — Zenodo will auto-generate a DOI badge.

## Citing

```bibtex
@software{mumaxfft,
  author  = {YOUR NAME},
  title   = {mumaxfft: MuMax3 spin-wave FFT analysis library},
  url     = {https://github.com/YOUR_USERNAME/mumaxfft},
  version = {0.1.0},
  year    = {2025},
}
```

## Requirements

- Python ≥ 3.9
- `numpy`, `matplotlib`
- [`pydmd`](https://github.com/mathLab/PyDMD) *(optional, for HODMD)*

## License

MIT
