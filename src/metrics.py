"""
Spectral photopic, agronomic, thermal, and optical photocurrent figures of merit.
All integration limits and weighting conventions follow RESEARCH_SPEC.md Section 5.2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data_loader import Q_ELEM, ReferenceSpectra
from .tmm_hybrid import OpticalResult


@dataclass(frozen=True)
class SpectralMetrics:
    avt: float                # Photon-flux weighted AVT (380-740 nm, CIE 1931 2-deg)
    avt_energy: float         # Energy-weighted ISO-9050-style AVT (380-740 nm, diagnostic)
    cpf_field: float          # McCree (1972) Table IV field-mean weighted CPF (400-700 nm)
    cpf_chamber: float        # McCree (1972) Table III chamber-mean CPF (400-700 nm)
    cpf_lettuce: float        # McCree (1972) lettuce CPF (400-700 nm)
    t_par: float              # Unweighted PPFD transmittance (400-700 nm, Stallknecht 2023)
    r_nir: float              # Energy-weighted NIR solar reflectance (750-1600 nm)
    t_nir: float              # Energy-weighted NIR solar transmittance (750-1600 nm)
    a_nir: float              # Energy-weighted parasitic NIR absorption (750-1600 nm)
    br_ratio: float           # Transmitted Blue (400-500) / Red (600-700) photon ratio
    br_ratio_rel: float       # br_ratio / AM1.5G bare sunlight B:R ratio
    r_fr_ratio: float         # Transmitted Red (655-665) / Far-Red (725-735) photon ratio
    cie_x: float              # CIE 1931 transmitted chromaticity x
    cie_y: float              # CIE 1931 transmitted chromaticity y
    j_ph_active_mA_cm2: float # Active-layer optical photocurrent density (mA/cm^2, <= wl_cutoff)
    j_ph_parasitic_mA_cm2: float  # Parasitic absorption equivalent current (305..wl_cutoff)


class SpectralEvaluator:
    """Precomputes integration weights on a fixed wavelength grid for fast vectorized metrics."""

    def __init__(self, spec: ReferenceSpectra) -> None:
        self.spec = spec
        wl = spec.wl_nm
        self.wl = wl

        # Trapezoidal quadrature weights (exact equivalent of np.trapezoid on uniform/nonuniform grid)
        dw = np.zeros_like(wl)
        dw[0] = 0.5 * (wl[1] - wl[0])
        dw[-1] = 0.5 * (wl[-1] - wl[-2])
        dw[1:-1] = 0.5 * (wl[2:] - wl[:-2])
        self.dw = dw

        def _norm_weights(mask: np.ndarray, curve: np.ndarray) -> np.ndarray:
            w = np.where(mask, curve * dw, 0.0)
            s = float(np.sum(w))
            if s <= 0.0:
                return w
            return w / s

        mask_vis = (wl >= 380.0) & (wl <= 740.0)
        mask_par = (wl >= 400.0) & (wl <= 700.0)
        mask_nir = (wl >= 750.0) & (wl <= 1600.0)
        mask_blue = (wl >= 400.0) & (wl <= 500.0)
        mask_red = (wl >= 600.0) & (wl <= 700.0)
        mask_r660 = (wl >= 655.0) & (wl <= 665.0)
        mask_fr730 = (wl >= 725.0) & (wl <= 735.0)

        self.w_avt_ph = _norm_weights(mask_vis, spec.cie_y * spec.am15g_photon)
        self.w_avt_en = _norm_weights(mask_vis, spec.cie_y * spec.am15g_irrad)
        self.w_cpf_field = _norm_weights(mask_par, spec.mccree_field * spec.am15g_photon)
        self.w_cpf_chamber = _norm_weights(mask_par, spec.mccree_chamber * spec.am15g_photon)
        self.w_cpf_lettuce = _norm_weights(mask_par, spec.mccree_lettuce * spec.am15g_photon)
        self.w_tpar = _norm_weights(mask_par, spec.am15g_photon)

        self.w_nir = _norm_weights(mask_nir, spec.am15g_irrad) if np.any(mask_nir) else np.zeros_like(wl)

        self.w_blue = np.where(mask_blue, spec.am15g_photon * dw, 0.0)
        self.w_red = np.where(mask_red, spec.am15g_photon * dw, 0.0)
        self.w_r660 = np.where(mask_r660, spec.am15g_photon * dw, 0.0)
        self.w_fr730 = np.where(mask_fr730, spec.am15g_photon * dw, 0.0)
        self.bare_br = float(np.sum(self.w_blue) / np.sum(self.w_red))
        self.bare_rfr = float(np.sum(self.w_r660) / np.sum(self.w_fr730))

        self.w_cie_x = np.where(mask_vis, spec.cie_x * spec.am15g_irrad * dw, 0.0)
        self.w_cie_y = np.where(mask_vis, spec.cie_y * spec.am15g_irrad * dw, 0.0)
        self.w_cie_z = np.where(mask_vis, spec.cie_z * spec.am15g_irrad * dw, 0.0)

        # Photon flux * q converted to mA cm^-2:
        # Phi [s^-1 m^-2 nm^-1] * q [C] = A m^-2 nm^-1; * 0.1 -> mA cm^-2 nm^-1
        self.j_factor = spec.am15g_photon * Q_ELEM * 0.1 * dw  # (N_wl,)

    def evaluate(
        self,
        opt: OpticalResult,
        active_idx: int,
        wl_cutoff_nm: float,
    ) -> SpectralMetrics:
        T = opt.T
        R = opt.R
        A_act = opt.A_layers[active_idx]
        A_tot = opt.A_glass + np.sum(opt.A_layers, axis=0)
        A_par = A_tot - A_act

        avt = float(np.dot(self.w_avt_ph, T))
        avt_en = float(np.dot(self.w_avt_en, T))
        cpf_f = float(np.dot(self.w_cpf_field, T))
        cpf_c = float(np.dot(self.w_cpf_chamber, T))
        cpf_l = float(np.dot(self.w_cpf_lettuce, T))
        t_par = float(np.dot(self.w_tpar, T))

        r_nir = float(np.dot(self.w_nir, R))
        t_nir = float(np.dot(self.w_nir, T))
        a_nir = float(np.dot(self.w_nir, A_tot))

        blue_flux = float(np.dot(self.w_blue, T))
        red_flux = float(np.dot(self.w_red, T))
        br = blue_flux / max(red_flux, 1e-30)
        br_rel = br / self.bare_br

        r660 = float(np.dot(self.w_r660, T))
        fr730 = float(np.dot(self.w_fr730, T))
        r_fr = r660 / max(fr730, 1e-30)

        X = float(np.dot(self.w_cie_x, T))
        Y = float(np.dot(self.w_cie_y, T))
        Z = float(np.dot(self.w_cie_z, T))
        xyz_sum = max(X + Y + Z, 1e-30)
        cie_x, cie_y = X / xyz_sum, Y / xyz_sum

        mask_eg = self.wl <= wl_cutoff_nm
        j_act = float(np.sum(self.j_factor[mask_eg] * A_act[mask_eg]))
        j_par = float(np.sum(self.j_factor[mask_eg] * A_par[mask_eg]))

        return SpectralMetrics(
            avt=avt,
            avt_energy=avt_en,
            cpf_field=cpf_f,
            cpf_chamber=cpf_c,
            cpf_lettuce=cpf_l,
            t_par=t_par,
            r_nir=r_nir,
            t_nir=t_nir,
            a_nir=a_nir,
            br_ratio=br,
            br_ratio_rel=br_rel,
            r_fr_ratio=r_fr,
            cie_x=cie_x,
            cie_y=cie_y,
            j_ph_active_mA_cm2=j_act,
            j_ph_parasitic_mA_cm2=j_par,
        )
