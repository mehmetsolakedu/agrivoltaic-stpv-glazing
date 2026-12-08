"""
Open optical-constant and reference-spectrum loader with strict zero-extrapolation checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"

H_PLANCK = 6.62607015e-34  # J s
C_LIGHT = 2.99792458e8     # m s^-1
Q_ELEM = 1.602176634e-19   # C
HC_EV_NM = H_PLANCK * C_LIGHT / Q_ELEM * 1e9  # 1239.841984... eV nm


@dataclass(frozen=True)
class ReferenceSpectra:
    wl_nm: np.ndarray                 # (N,) wavelength grid in nm
    am15g_irrad: np.ndarray           # (N,) W m^-2 nm^-1
    am15g_photon: np.ndarray          # (N,) photons s^-1 m^-2 nm^-1
    cie_x: np.ndarray                 # (N,) CIE 1931 2-deg x_bar
    cie_y: np.ndarray                 # (N,) CIE 1931 2-deg y_bar = V(lambda)
    cie_z: np.ndarray                 # (N,) CIE 1931 2-deg z_bar
    mccree_field: np.ndarray          # (N,) McCree 1972 Table IV field mean (0 outside 350-725)
    mccree_chamber: np.ndarray        # (N,) McCree 1972 Table III chamber mean
    mccree_lettuce: np.ndarray        # (N,) McCree 1972 lettuce action spectrum
    am15g_total_W_m2: float           # exact 280-4000 nm integral (~1000.37 W/m^2)


def load_nk(material_key: str, wl_nm: np.ndarray, allow_extrapolation: bool = False) -> np.ndarray:
    """
    Load complex refractive index n(wl) + 1j * k(wl) interpolated onto wl_nm (nm).
    Raises ValueError if wl_nm extends outside the tabulated dataset unless explicitly allowed.
    """
    path = PROC_DIR / f"nk_{material_key}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Processed optical dataset not found: {path}")
    df = pd.read_csv(path)
    src_wl = df["wavelength_nm"].to_numpy(dtype=float)
    src_n = df["n"].to_numpy(dtype=float)
    src_k = df["k"].to_numpy(dtype=float)

    if not allow_extrapolation:
        eps = 1e-6
        if wl_nm[0] < src_wl[0] - eps or wl_nm[-1] > src_wl[-1] + eps:
            raise ValueError(
                f"Zero-extrapolation violation for '{material_key}': requested "
                f"[{wl_nm[0]:.2f}, {wl_nm[-1]:.2f}] nm exceeds raw range "
                f"[{src_wl[0]:.2f}, {src_wl[-1]:.2f}] nm."
            )

    n_interp = np.interp(wl_nm, src_wl, src_n)
    k_interp = np.maximum(np.interp(wl_nm, src_wl, src_k), 0.0)
    return n_interp + 1j * k_interp


def _bin_average_spectrum(src_wl: np.ndarray, src_val: np.ndarray, dst_wl: np.ndarray) -> np.ndarray:
    """
    Flux-conserving bin average of a high-resolution spectrum (e.g. ASTM G173 at 0.5-1 nm)
    onto dst_wl, eliminating narrow Fraunhofer/atmospheric line aliasing.
    """
    # Exact cumulative trapezoidal integral on the raw high-resolution grid
    cum = np.zeros_like(src_wl)
    cum[1:] = np.cumsum(0.5 * (src_val[:-1] + src_val[1:]) * np.diff(src_wl))

    edges = np.empty(len(dst_wl) + 1, dtype=float)
    edges[1:-1] = 0.5 * (dst_wl[:-1] + dst_wl[1:])
    edges[0] = dst_wl[0] - 0.5 * (dst_wl[1] - dst_wl[0])
    edges[-1] = dst_wl[-1] + 0.5 * (dst_wl[-1] - dst_wl[-2])

    # Clamp edges within [dst_wl[0], dst_wl[-1]] for endpoint half-bins matching trapezoidal weights
    edges[0] = dst_wl[0]
    edges[-1] = dst_wl[-1]

    cum_edges = np.interp(edges, src_wl, cum)
    widths = np.diff(edges)
    return (cum_edges[1:] - cum_edges[:-1]) / np.maximum(widths, 1e-12)


def load_reference_spectra(wl_min: float = 305.0, wl_max: float = 1600.0, step: float = 2.5) -> ReferenceSpectra:
    """Load ASTM G173-03 AM1.5G, CIE 1931 2-deg CMFs, and McCree (1972) action spectra onto wl_nm."""
    n_pts = int(round((wl_max - wl_min) / step)) + 1
    wl_nm = np.linspace(wl_min, wl_max, n_pts)

    am15_df = pd.read_csv(PROC_DIR / "astm_g173_am15g.csv")
    am15_wl = am15_df["wavelength_nm"].to_numpy(dtype=float)
    am15_g = am15_df["global_tilt_W_m2_nm"].to_numpy(dtype=float)
    total_W_m2 = float(np.trapezoid(am15_g, am15_wl))

    irrad = _bin_average_spectrum(am15_wl, am15_g, wl_nm)
    # Photon flux density: Phi(lam) = I(lam) * lam / (h * c)  [photons s^-1 m^-2 nm^-1]
    photon = irrad * (wl_nm * 1e-9) / (H_PLANCK * C_LIGHT)

    cie_df = pd.read_csv(PROC_DIR / "cie_1931_2deg.csv")
    c_wl = cie_df["wavelength_nm"].to_numpy(dtype=float)
    cie_x = np.interp(wl_nm, c_wl, cie_df["x_bar"].to_numpy(dtype=float), left=0.0, right=0.0)
    cie_y = np.interp(wl_nm, c_wl, cie_df["y_bar"].to_numpy(dtype=float), left=0.0, right=0.0)
    cie_z = np.interp(wl_nm, c_wl, cie_df["z_bar"].to_numpy(dtype=float), left=0.0, right=0.0)

    mc_df = pd.read_csv(PROC_DIR / "mccree_1972_mean.csv")
    m_wl = mc_df["wavelength_nm"].to_numpy(dtype=float)
    mc_field = np.interp(wl_nm, m_wl, mc_df["mccree_field_mean"].to_numpy(dtype=float), left=0.0, right=0.0)
    mc_chamber = np.interp(wl_nm, m_wl, mc_df["mccree_chamber_mean"].to_numpy(dtype=float), left=0.0, right=0.0)

    let_df = pd.read_csv(PROC_DIR / "mccree_1972_lettuce.csv")
    mc_lettuce = np.interp(
        wl_nm,
        let_df["wavelength_nm"].to_numpy(dtype=float),
        let_df["mccree_lettuce"].to_numpy(dtype=float),
        left=0.0,
        right=0.0,
    )

    return ReferenceSpectra(
        wl_nm=wl_nm,
        am15g_irrad=irrad,
        am15g_photon=photon,
        cie_x=cie_x,
        cie_y=cie_y,
        cie_z=cie_z,
        mccree_field=mc_field,
        mccree_chamber=mc_chamber,
        mccree_lettuce=mc_lettuce,
        am15g_total_W_m2=total_W_m2,
    )
