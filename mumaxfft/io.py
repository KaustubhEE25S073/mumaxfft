"""
mumaxfft.io
===========
OVF file I/O and caching utilities for MuMax3 output data.

Public API
----------
load_ovf_directory(ovf_dir, cache_file, ...)  -> (data, info)
read_ovf_file(filepath)                        -> (data, nx, ny, nz)
save_cache(data, info, cache_file)
load_cache(cache_file)                         -> (data, info)
"""

from __future__ import annotations

import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _log(message: str) -> None:
    """Print a timestamped progress message."""
    time_str = datetime.now().strftime("%H:%M:%S")
    print(f"[{time_str}] {message}")
    sys.stdout.flush()


def _parse_ovf_header(filepath: str | Path) -> tuple[int, int, int, int]:
    """
    Read OVF header and return grid dimensions plus header line count.

    Returns
    -------
    nx, ny, nz, num_header_lines
    """
    nx = ny = nz = None
    header_lines = []

    with open(filepath, "r", encoding="latin-1") as f:
        for line in f:
            header_lines.append(line)
            if "xnodes:" in line:
                nx = int(line.split(":")[1].strip())
            elif "ynodes:" in line:
                ny = int(line.split(":")[1].strip())
            elif "znodes:" in line:
                nz = int(line.split(":")[1].strip())
            if "# Begin: Data" in line:
                break

    if None in (nx, ny, nz):
        raise ValueError(f"Could not parse grid dimensions from {filepath}")

    return nx, ny, nz, len(header_lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def read_ovf_file(filepath: str | Path) -> tuple[np.ndarray, int, int, int]:
    """
    Read a single OVF (ASCII) file.

    Parameters
    ----------
    filepath : str or Path

    Returns
    -------
    data : ndarray, shape (nz, ny, nx, 3), dtype float32
    nx, ny, nz : int
    """
    filepath = Path(filepath)
    nx, ny, nz, num_header_lines = _parse_ovf_header(filepath)

    with open(filepath, "r", encoding="latin-1") as f:
        for _ in range(num_header_lines):
            f.readline()

        data_lines = [
            line.strip()
            for line in f
            if line.strip() and not line.startswith("#")
        ]

    data_flat = np.fromstring(" ".join(data_lines), sep=" ", dtype=np.float32)
    data = data_flat.reshape((nz, ny, nx, 3))

    return data, nx, ny, nz


def save_cache(
    data: np.ndarray,
    info: dict,
    cache_file: str | Path,
) -> None:
    """
    Save magnetisation data and metadata to a pickle cache.

    Parameters
    ----------
    data : ndarray, shape (nt, nz, ny, nx, 3)
    info : dict
        Metadata to store alongside the data (e.g. nx, ny, nz, nt).
    cache_file : str or Path
    """
    cache_file = Path(cache_file)
    _log(f"Saving cache to {cache_file} …")
    with open(cache_file, "wb") as f:
        pickle.dump({"data": data, **info}, f, protocol=4)
    _log("Cache saved.")


def load_cache(cache_file: str | Path) -> tuple[np.ndarray, dict]:
    """
    Load magnetisation data from a pickle cache.

    Parameters
    ----------
    cache_file : str or Path

    Returns
    -------
    data : ndarray, shape (nt, nz, ny, nx, 3)
    info : dict
        Metadata stored when the cache was created.
    """
    cache_file = Path(cache_file)
    if not cache_file.exists():
        raise FileNotFoundError(f"Cache file not found: {cache_file}")

    _log(f"Loading cache from {cache_file} …")
    with open(cache_file, "rb") as f:
        cache = pickle.load(f)

    data = cache.pop("data")
    _log(f"Loaded {data.shape[0]} timesteps from cache.")
    return data, cache


def load_ovf_directory(
    ovf_dir: str | Path,
    cache_file: str | Path | None = None,
    glob_pattern: str = "m*.ovf",
    force_reload: bool = False,
) -> tuple[np.ndarray, dict]:
    """
    Load all OVF files from a MuMax3 output directory.

    Caching is automatic: on first run the parsed data is saved to
    *cache_file*; subsequent calls load from cache unless *force_reload*
    is True.

    Parameters
    ----------
    ovf_dir : str or Path
        Directory containing .ovf files (e.g. ``sim.out/``).
    cache_file : str or Path, optional
        Where to store / read the cache.  Defaults to
        ``<ovf_dir>/magnetization_cache.pkl``.
    glob_pattern : str
        Glob pattern used to find OVF files (default ``"m*.ovf"``).
    force_reload : bool
        If True, ignore existing cache and re-read all OVF files.

    Returns
    -------
    data : ndarray, shape (nt, nz, ny, nx, 3), dtype float32
    info : dict with keys ``nx``, ``ny``, ``nz``, ``nt``
    """
    ovf_dir = Path(ovf_dir)

    if cache_file is None:
        cache_file = ovf_dir / "magnetization_cache.pkl"
    cache_file = Path(cache_file)

    if cache_file.exists() and not force_reload:
        return load_cache(cache_file)

    _log("No cache found – reading OVF files …")
    ovf_files = sorted(ovf_dir.glob(glob_pattern))

    if not ovf_files:
        raise FileNotFoundError(
            f"No files matching '{glob_pattern}' found in {ovf_dir}"
        )

    _log(f"Found {len(ovf_files)} OVF files.")

    first_data, nx, ny, nz = read_ovf_file(ovf_files[0])
    nt = len(ovf_files)
    _log(f"Grid: nx={nx}, ny={ny}, nz={nz}, nt={nt}")

    all_data = np.zeros((nt, nz, ny, nx, 3), dtype=np.float32)
    all_data[0] = first_data

    for i, filepath in enumerate(ovf_files[1:], start=1):
        frame, *_ = read_ovf_file(filepath)
        all_data[i] = frame
        if (i + 1) % 50 == 0:
            _log(f"  Loaded {i + 1}/{nt} files …")

    info = {"nx": nx, "ny": ny, "nz": nz, "nt": nt}
    save_cache(all_data, info, cache_file)

    return all_data, info
