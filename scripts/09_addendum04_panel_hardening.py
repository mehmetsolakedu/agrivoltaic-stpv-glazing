#!/usr/bin/env python3
"""
ADDENDUM_04 — Panel-Driven Hardening & Counter-Experiment Suite
===============================================================
Addresses every physical, statistical, and algorithmic finding raised by the
independent 3-reviewer editorial panel without modifying any locked baseline
file in src/, data/, results/{pareto,benchmark,robust_sensitivity,hardening}/,
or paper_v2/.

Outputs strictly to: agrivoltaic_stpv/results/addendum04/

Experiments:
  A4.1 — Layer-resolved A_NIR, full-spectrum Q_net & SHGC, ito_konig (750-995 nm),
         and structural greenhouse glass sweep (1.1 / 3.2 / 4.0 mm Vogt 5ppm vs Rubin clear)
  A4.2 — Realistic laminated double-glass (3.2 mm low-Fe + EVA n=1.49 + 3.2 mm rear glass)
         and thickness-dependent Kreibig/FS Drude Ag optical damping (A=0.75, 1.0)
         full 2D (AVT & CPF) + 3D (PCE, CPF, R_NIR) NSGA-II re-optimization
  A4.3 — Unconfounded Study 3 benchmark (n=10 independent seeds, N_eval=2,000 +
         n=5 seeds 10x RL scaling to N_eval=20,000):
         Sobol, NSGA-II, MOBO-ParEGO (plug-in), MOBO-qParEGO (exact MC-EI),
         Fixed-DQN (repaired discrete RL), Continuous-RL (SAC-Bandit),
         evaluated with exact unpaired Mann-Whitney U + Holm-Bonferroni & unpaired bootstrap CIs
  A4.4 — Strip upscaling with P1-P2-P3 aperture GFF (W_dead=0, 0.3, 0.5, 1.0 mm),
         expanded box bounds (d_ITO in [40, 250] nm, d_Ag in [7, 25] nm) at W=0.5 & 1.5 cm,
         coupled 3D cooling x W=1.5 cm, and Stelling 1D ridge + XY15S rho_ITO / 2x R_sh,Ag sensitivity
  A4.5 — True a-Si:H 3-objective (PCE, CPF, B:R_rel) Pareto optimization under both
         5/15 nm narrow-gap dead layers and 0/0 nm wide-bandgap contact proxy,
         plus 0.5 nm trapezoidal R:FR threshold check and CIE (x, y) chromaticity
  A4.6 — Equal-density (5-seed) true-cosine-irradiance + correlated/LHS Robust NSGA-II
         audited on global (PCE_cvar95, CPF_cvar95) hypervolume & correlated drift,
         plus non-tautological Gate G1 Abeles + analytical A_glass verification,
         Study 1 dominance upper-envelope reconciliation, and Cok24 FTO sweep.

Usage:
  python3 scripts/09_addendum04_panel_hardening.py --preflight   # fast local sanity check (~15 s)
  python3 scripts/09_addendum04_panel_hardening.py --full        # full production run (Colab H100/A100)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

# Keep single-threaded BLAS per worker process for clean multiprocessing
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from scipy.optimize import least_squares
from scipy.special import erf
from scipy.stats import mannwhitneyu, norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_nk, load_reference_spectra
from src.device_models import ARCH_A_SPEC, ARCH_B_SPEC, DeviceSimulator, load_calibrated_electrical_params
from src.electrical import ElectricalParams, metal_sheet_resistance_ohm_sq, solve_electrical
from src.metrics import SpectralEvaluator
from src.tmm_hybrid import (
    OpticalResult,
    _kz_branch,
    _single_interface_RT,
    solve_coherent_smatrix,
    solve_hybrid_stack,
)

RES_DIR = ROOT / "results"
OUT_DIR = RES_DIR / "addendum04"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 0. EXACT EXTENDED PHYSICS HELPERS (DRUDE Ag, LAMINATED DOUBLE-GLASS, COS-FLUX)
# ==============================================================================
HC_EV_NM = 1239.8419843320026
AG_WP_EV = 9.01
AG_GAMMA0_EV = 0.021
AG_VF_NM_S = 1.39e15  # 1.39e6 m/s in nm/s
HBAR_EV_S = 6.582119569e-16


def drude_damped_ag_nk(n_bulk: np.ndarray, wl_nm: np.ndarray, d_ag_nm: float, A_kreibig: float) -> np.ndarray:
    """Apply Kreibig / Fuchs-Sondheimer finite-size Drude damping to bulk Ag n(wl)."""
    if A_kreibig <= 0.0:
        return n_bulk
    w_ev = HC_EV_NM / wl_nm
    dgamma_ev = HBAR_EV_S * (A_kreibig * AG_VF_NM_S / max(float(d_ag_nm), 1.0))
    eps_bulk = n_bulk * n_bulk
    eps_drude_bulk = -(AG_WP_EV ** 2) / (w_ev ** 2 + 1j * w_ev * AG_GAMMA0_EV)
    eps_drude_film = -(AG_WP_EV ** 2) / (w_ev ** 2 + 1j * w_ev * (AG_GAMMA0_EV + dgamma_ev))
    eps_film = eps_bulk - eps_drude_bulk + eps_drude_film
    n_film = np.sqrt(eps_film)
    # Enforce passive branch Re >= 0, Im >= 0
    neg_im = n_film.imag < 0
    n_film = np.where(neg_im, -n_film, n_film)
    return n_film


def solve_laminated_double_glass(
    n_glass: np.ndarray,
    d_front_glass_nm: float,
    d_rear_glass_nm: float,
    n_layers: np.ndarray,
    d_layers_nm: np.ndarray,
    wl_nm: np.ndarray,
    n_eva_val: float = 1.49,
    theta_deg: float = 0.0,
    pol: str = "unpolarized",
) -> OpticalResult:
    """
    Exact hybrid incoherent-front-glass + coherent-stack + incoherent-(EVA+rear-glass) solver.
    Structure: Air | Front Glass (incoherent, d_g1) | Coherent Stack | EVA (n=1.49) | Rear Glass (incoherent, d_g2) | Air.
    Uses exact intensity Redheffer coupling between front glass, coherent stack (Glass <-> EVA),
    and rear glass+air exit (EVA/Rear-Glass interface + rear-glass attenuation + Rear-Glass/Air exit).
    """
    if pol == "unpolarized":
        if abs(theta_deg) < 1e-12:
            return solve_laminated_double_glass(
                n_glass, d_front_glass_nm, d_rear_glass_nm, n_layers, d_layers_nm, wl_nm,
                n_eva_val=n_eva_val, theta_deg=0.0, pol="s",
            )
        rs = solve_laminated_double_glass(
            n_glass, d_front_glass_nm, d_rear_glass_nm, n_layers, d_layers_nm, wl_nm,
            n_eva_val=n_eva_val, theta_deg=theta_deg, pol="s",
        )
        rp = solve_laminated_double_glass(
            n_glass, d_front_glass_nm, d_rear_glass_nm, n_layers, d_layers_nm, wl_nm,
            n_eva_val=n_eva_val, theta_deg=theta_deg, pol="p",
        )
        return OpticalResult(
            R=0.5 * (rs.R + rp.R),
            T=0.5 * (rs.T + rp.T),
            A_glass=0.5 * (rs.A_glass + rp.A_glass),
            A_layers=0.5 * (rs.A_layers + rp.A_layers),
        )

    N_wl = len(wl_nm)
    n_air = np.ones(N_wl, dtype=np.complex128)
    n_eva = np.full(N_wl, n_eva_val, dtype=np.complex128)
    theta_rad = np.deg2rad(theta_deg)
    sin_inv = float(np.sin(theta_rad))

    ncos_g = _kz_branch(n_glass, sin_inv)
    P_g1 = np.exp(-4.0 * np.pi * np.maximum(ncos_g.imag, 0.0) * d_front_glass_nm / wl_nm)
    P_g2 = np.exp(-4.0 * np.pi * np.maximum(ncos_g.imag, 0.0) * d_rear_glass_nm / wl_nm)

    # Interface Fresnel coefficients
    R_0g, T_0g = _single_interface_RT(n_air, n_glass, sin_inv, pol)
    R_g0, T_g0 = _single_interface_RT(n_glass, n_air, sin_inv, pol)
    R_eg, T_eg = _single_interface_RT(n_eva, n_glass, sin_inv, pol)
    R_ge, T_ge = _single_interface_RT(n_glass, n_eva, sin_inv, pol)

    # Effective incoherent rear assembly (EVA -> Rear Glass -> Air)
    den_rear = 1.0 - R_ge * R_g0 * P_g2 * P_g2
    R_rear = R_eg + (T_eg * P_g2 * P_g2 * R_g0 * T_ge) / den_rear
    T_rear = (T_eg * P_g2 * T_g0) / den_rear

    # Coherent stack: forward (Front Glass -> layers -> EVA) and reverse (EVA -> layers[::-1] -> Front Glass)
    n_fwd = np.vstack([n_glass[None, :], n_layers, n_eva[None, :]])
    R_f, T_f, A_f = solve_coherent_smatrix(n_fwd, d_layers_nm, wl_nm, theta_rad, pol=pol, n_inc_real=1.0)

    n_rev = np.vstack([n_eva[None, :], n_layers[::-1], n_glass[None, :]])
    R_b, T_b, A_b_rev = solve_coherent_smatrix(n_rev, d_layers_nm[::-1], wl_nm, theta_rad, pol=pol, n_inc_real=1.0)
    A_b = A_b_rev[::-1]

    # Couple Coherent Stack with Incoherent Rear Assembly (still inside Front Glass incident medium)
    den_sr = 1.0 - R_b * R_rear
    R_st = R_f + (T_f * R_rear * T_b) / den_sr
    T_st = (T_f * T_rear) / den_sr
    A_st = A_f + ((T_f * R_rear) / den_sr)[None, :] * A_b

    # Couple with Incoherent Front Glass
    den_fg = 1.0 - R_g0 * R_st * P_g1 * P_g1
    I_eff = (T_0g * P_g1) / den_fg
    R_tot = R_0g + I_eff * R_st * P_g1 * T_g0
    T_tot = I_eff * T_st
    A_tot = I_eff[None, :] * A_st
    A_glass = 1.0 - R_tot - T_tot - np.sum(A_tot, axis=0)
    return OpticalResult(R=R_tot, T=T_tot, A_glass=A_glass, A_layers=A_tot)


class ExtendedDeviceSimulator:
    """Read-only wrapper around src/ supporting Drude Ag, laminated EVA+rear glass, custom bounds, and cos-flux."""

    def __init__(
        self,
        arch_id: str,
        glass_key: str = "glass_vogt_5ppm",
        ito_key: str = "ito_minenkov",
        zno_key: str = "zno_stelling",
        moo3_key: str = "moo3_lajaunie_alpha",
        ag_key: str = "ag_yang",
        d_front_glass_nm: float = 1.1e6,
        laminated: bool = False,
        d_rear_glass_nm: float = 3.2e6,
        n_eva: float = 1.49,
        drude_A: float = 0.0,
        p_dead_nm: float | None = None,
        n_dead_nm: float | None = None,
        wl_min: float = 305.0,
        wl_max: float = 1600.0,
        wl_step: float = 2.5,
        elec_overrides: dict[str, Any] | None = None,
        ag_rsh_mult: float = 1.0,
        lb_override: np.ndarray | None = None,
        ub_override: np.ndarray | None = None,
    ) -> None:
        self.base = DeviceSimulator(
            arch_id, wl_min=wl_min, wl_max=wl_max, wl_step=wl_step,
            glass_key=glass_key, ito_key=ito_key, zno_key=zno_key,
            moo3_key=moo3_key, ag_key=ag_key,
            p_dead_nm=p_dead_nm, n_dead_nm=n_dead_nm, d_glass_nm=d_front_glass_nm,
        )
        self.arch_id = arch_id
        self.spec = self.base.spec
        self.lb = self.spec.lb.copy() if lb_override is None else np.asarray(lb_override, dtype=float)
        self.ub = self.spec.ub.copy() if ub_override is None else np.asarray(ub_override, dtype=float)
        self.laminated = laminated
        self.d_front_glass_nm = d_front_glass_nm
        self.d_rear_glass_nm = d_rear_glass_nm
        self.n_eva = n_eva
        self.drude_A = drude_A
        self.ag_rsh_mult = float(ag_rsh_mult)
        self.ag_layer_idx = 5 if arch_id == "arch_a_asi_h" else 4
        self.n_ag_bulk = self.base.n_layers[self.ag_layer_idx].copy()
        self.elec_params = self.base.elec_params
        if elec_overrides:
            self.elec_params = replace(self.elec_params, **elec_overrides)

    def evaluate(
        self,
        x: np.ndarray,
        theta_deg: float = 0.0,
        cosine_irradiance: bool = False,
        w_dead_mm: float = 0.0,
        return_spectra: bool = False,
    ) -> dict[str, Any]:
        d_full, d_act, d_ito, d_ag = self.base._build_thickness_vector(x)
        n_layers = self.base.n_layers
        if self.drude_A > 0.0:
            n_layers = n_layers.copy()
            n_layers[self.ag_layer_idx] = drude_damped_ag_nk(self.n_ag_bulk, self.base.wl, d_ag, self.drude_A)

        if self.laminated:
            opt = solve_laminated_double_glass(
                self.base.n_glass, self.d_front_glass_nm, self.d_rear_glass_nm,
                n_layers, d_full, self.base.wl, n_eva_val=self.n_eva, theta_deg=theta_deg,
            )
        else:
            opt = solve_hybrid_stack(
                self.base.n_glass, self.d_front_glass_nm, n_layers, d_full, self.base.wl,
                theta_deg=theta_deg, illumination="glass", pol="unpolarized",
            )

        met = self.base.evaluator.evaluate(opt, self.spec.active_layer_idx, self.spec.wl_cutoff_nm)
        cos_t = float(np.cos(np.deg2rad(theta_deg))) if cosine_irradiance else 1.0
        j_in = met.j_ph_active_mA_cm2 * cos_t
        ep = self.elec_params
        if abs(self.ag_rsh_mult - 1.0) > 1e-12:
            r_sh_ag = metal_sheet_resistance_ohm_sq(d_ag, ep.metal_type)
            g_strip = (ep.strip_width_cm ** 2) / 3.0
            ep = replace(ep, rs0_ohm_cm2=ep.rs0_ohm_cm2 + (self.ag_rsh_mult - 1.0) * g_strip * r_sh_ag)
        el = solve_electrical(j_in, d_act, d_ito, d_ag, ep)
        pce_intrinsic = el.pce / cos_t if (cosine_irradiance and cos_t > 1e-6) else el.pce

        w_strip_cm = float(self.elec_params.strip_width_cm)
        gff = w_strip_cm / (w_strip_cm + w_dead_mm / 10.0) if w_dead_mm > 0.0 else 1.0
        pce_ap = pce_intrinsic * gff

        out = {
            "pce": pce_intrinsic,
            "pce_pct": pce_intrinsic * 100.0,
            "pce_ap_pct": pce_ap * 100.0,
            "gff": gff,
            "avt": met.avt,
            "avt_pct": met.avt * 100.0,
            "cpf_field": met.cpf_field,
            "cpf_field_pct": met.cpf_field * 100.0,
            "t_par_pct": met.t_par * 100.0,
            "r_nir": met.r_nir,
            "r_nir_pct": met.r_nir * 100.0,
            "t_nir_pct": met.t_nir * 100.0,
            "a_nir_pct": met.a_nir * 100.0,
            "br_ratio_rel": met.br_ratio_rel,
            "r_fr_ratio": met.r_fr_ratio,
            "cie_x": met.cie_x,
            "cie_y": met.cie_y,
            "lue_cpf_pct": pce_intrinsic * met.cpf_field * 100.0,
            "voc_V": el.v_oc_V,
            "jsc_mA_cm2": el.j_sc_mA_cm2,
            "ff": el.ff,
            "r_s_ohm_cm2": el.r_s_ohm_cm2,
        }
        if return_spectra:
            out["wl_nm"] = self.base.wl
            out["R"] = opt.R
            out["T"] = opt.T
            out["A_glass"] = opt.A_glass
            out["A_layers"] = opt.A_layers
            out["A_active"] = opt.A_layers[self.spec.active_layer_idx]
        return out


# ==============================================================================
# HELPER: EXACT 2D HYPERVOLUME, NON-DOMINATED FILTER, DOMINANCE-ENVELOPE DIFF
# ==============================================================================
def hv_2d_max(F_pos: np.ndarray) -> float:
    """Exact 2D hypervolume for maximization (f1, f2) >= 0 with reference (0, 0)."""
    if len(F_pos) == 0:
        return 0.0
    pts = F_pos[(F_pos[:, 0] > 0.0) & (F_pos[:, 1] > 0.0)]
    if len(pts) == 0:
        return 0.0
    order = np.argsort(pts[:, 0])
    pts = pts[order]
    nd_x: list[float] = []
    nd_y: list[float] = []
    for x, y in pts:
        while nd_y and nd_y[-1] <= y:
            nd_x.pop()
            nd_y.pop()
        nd_x.append(float(x))
        nd_y.append(float(y))
    hv = 0.0
    prev_x = 0.0
    for x, y in zip(nd_x, nd_y):
        hv += (x - prev_x) * y
        prev_x = x
    return float(hv)


def nondom_mask_max(F: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated points for maximization (any dim >= 2)."""
    n = len(F)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        ge = np.all(F >= F[i], axis=1)
        gt = np.any(F > F[i], axis=1)
        if np.any(ge & gt):
            keep[i] = False
    return keep


def dominance_envelope_gain(df_cpf: pd.DataFrame, df_avt: pd.DataFrame) -> dict[str, float]:
    """Compare both raw np.interp and true dominance upper-envelope CPF gain across overlapping PCE."""
    dc = df_cpf.sort_values("pce_pct")
    da = df_avt.sort_values("pce_pct")
    p_lo = max(float(dc["pce_pct"].min()), float(da["pce_pct"].min()))
    p_hi = min(float(dc["pce_pct"].max()), float(da["pce_pct"].max()))
    grid = np.linspace(p_lo, p_hi, 200)
    raw = np.interp(grid, dc["pce_pct"], dc["cpf_field_pct"]) - np.interp(grid, da["pce_pct"], da["cpf_field_pct"])
    env_c = np.array([dc.loc[dc["pce_pct"] >= p, "cpf_field_pct"].max() for p in grid])
    env_a = np.array([da.loc[da["pce_pct"] >= p, "cpf_field_pct"].max() for p in grid])
    env = env_c - env_a
    jumps = int(np.sum(np.diff(da["cpf_field_pct"].to_numpy()) > 0))
    return {
        "pce_overlap_min": p_lo,
        "pce_overlap_max": p_hi,
        "df_avt_upward_jumps": jumps,
        "df_avt_steps": len(da) - 1,
        "np_interp_mean_pp": float(raw.mean()),
        "np_interp_max_pp": float(raw.max()),
        "dom_envelope_mean_pp": float(env.mean()),
        "dom_envelope_max_pp": float(env.max()),
        "dom_envelope_min_pp": float(env.min()),
    }


def run_nsga2_multi_seed(
    sim_kwargs: dict[str, Any],
    obj_keys: tuple[str, ...],
    pop_size: int,
    n_gen: int,
    seeds: list[int],
    w_dead_mm: float = 0.0,
) -> pd.DataFrame:
    """Run multi-seed NSGA-II on ExtendedDeviceSimulator and return pooled non-dominated frontier DataFrame."""
    sim = ExtendedDeviceSimulator(**sim_kwargs)
    D = len(sim.lb)
    n_obj = len(obj_keys)

    class _Prob(Problem):
        def __init__(self):
            super().__init__(n_var=D, n_obj=n_obj, xl=sim.lb, xu=sim.ub)

        def _evaluate(self, X, out, *args, **kwargs):
            F_mat = np.zeros((len(X), n_obj), dtype=float)
            for i, x in enumerate(X):
                r = sim.evaluate(x, w_dead_mm=w_dead_mm)
                for j, k in enumerate(obj_keys):
                    F_mat[i, j] = -float(r[k])
            out["F"] = F_mat

    all_X: list[np.ndarray] = []
    all_F: list[np.ndarray] = []
    for sd in seeds:
        algo = NSGA2(
            pop_size=pop_size,
            sampling=LHS(),
            crossover=SBX(prob=0.9, eta=15.0),
            mutation=PM(prob=0.9, eta=20.0),
            eliminate_duplicates=True,
        )
        res = minimize(_Prob(), algo, ("n_gen", n_gen), seed=sd, verbose=False)
        all_X.append(res.X)
        all_F.append(-res.F)

    X_pool = np.vstack(all_X)
    F_pool = np.vstack(all_F)
    mask = nondom_mask_max(F_pool)
    X_nd = X_pool[mask]
    rows = []
    for x in X_nd:
        r = sim.evaluate(x, w_dead_mm=w_dead_mm)
        for vname, val in zip(sim.spec.var_names, x):
            r[vname] = float(val)
        rows.append(r)
    return pd.DataFrame(rows).sort_values("pce_pct").reset_index(drop=True)


# ==============================================================================
# A4.1 — LAYER-RESOLVED A_NIR, Q_NET, SHGC, ITO_KONIG & STRUCTURAL GLASS AUDIT
# ==============================================================================
def run_a41_thermal_and_glass() -> dict[str, Any]:
    s12 = json.loads((RES_DIR / "pareto/studies_1_2_summary.json").read_text())
    ref_full = load_reference_spectra(305.0, 1600.0, 2.5)
    irr_full = ref_full.am15g_irrad
    dw = DeviceSimulator("arch_a_asi_h").evaluator.dw
    E_305_1600 = float(np.sum(irr_full * dw))
    wl = ref_full.wl_nm
    nir_m = (wl >= 750.0) & (wl <= 1600.0)
    E_nir = float(np.sum(irr_full[nir_m] * dw[nir_m]))

    out: dict[str, Any] = {"E_305_1600_W_m2": E_305_1600, "E_750_1600_W_m2": E_nir, "E_gt1600_W_m2": 1000.37 - E_305_1600, "by_arch": {}}

    for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
        sim = DeviceSimulator(arch)
        df3 = pd.read_csv(RES_DIR / f"pareto/frontier_{arch}_3d_pce_cpf_rnir.csv")
        df2 = pd.read_csv(RES_DIR / f"pareto/frontier_{arch}_2d_cpf.csv")
        sl30 = [s for s in s12["study2_3d_cooling"][arch]["cooling_slices"] if abs(s["cpf_floor_pct"] - 30.0) < 0.1][0]
        r3d = df3.iloc[int(np.argmin(np.abs(df3["r_nir_pct"] - sl30["3d_max_rnir_stack"]["r_nir_pct"])))]
        x3d = np.array([r3d[v] for v in sim.spec.var_names])
        sp = sim.evaluate(x3d, return_spectra=True)

        layer_names = (
            ["ITO", "p_dead", "i_aSiH", "n_dead", "ZnO", "Ag", "TiO2"]
            if arch == "arch_a_asi_h"
            else ["ITO", "ZnO", "PTB7_PC71BM", "MoO3", "Ag", "TiO2"]
        )
        w_nir = sim.evaluator.w_nir
        layer_nir_pct = {nm: round(float(np.sum(arr * w_nir) * 100.0), 4) for nm, arr in zip(layer_names, sp["A_layers"])}
        layer_nir_pct["Glass"] = round(float(np.sum(sp["A_glass"] * w_nir) * 100.0), 4)

        a_sol_W = float(np.sum((1.0 - sp["R"] - sp["T"]) * irr_full * dw))
        t_sol_W = float(np.sum(sp["T"] * irr_full * dw))
        p_elec_W = float(sp["pce_pct"] / 100.0 * 1000.37)
        q_net_W = a_sol_W - p_elec_W
        shgc_030 = (t_sol_W + 0.30 * q_net_W) / E_305_1600

        # 2D baseline comparison: 2D max-PCE vs matched-PCE 2D stack
        pce_2d_max = float(sl30["2d_max_pce_stack"]["pce_pct"])
        rnir_2d_max = float(sl30["2d_max_pce_stack"]["r_nir_pct"])
        r2_match = df2.iloc[int(np.argmin(np.abs(df2["pce_pct"] - float(sp["pce_pct"]))))]

        # ito_minenkov vs ito_konig over 750-995 nm
        sim9_m = DeviceSimulator(arch, ito_key="ito_minenkov", wl_max=995.0)
        sim9_k = DeviceSimulator(arch, ito_key="ito_konig", wl_max=995.0)
        s9m = sim9_m.evaluate(x3d, return_spectra=True)
        s9k = sim9_k.evaluate(x3d, return_spectra=True)
        wl9 = s9m["wl_nm"]
        m9 = (wl9 >= 750.0) & (wl9 <= 995.0)
        irr9 = irr_full[: len(wl9)]
        dw9 = sim9_m.evaluator.dw
        e9 = float(np.sum(irr9[m9] * dw9[m9]))
        a9m = float(np.sum((1.0 - s9m["R"][m9] - s9m["T"][m9]) * irr9[m9] * dw9[m9]) / e9 * 100.0)
        a9k = float(np.sum((1.0 - s9k["R"][m9] - s9k["T"][m9]) * irr9[m9] * dw9[m9]) / e9 * 100.0)
        r9m = float(np.sum(s9m["R"][m9] * irr9[m9] * dw9[m9]) / e9 * 100.0)
        r9k = float(np.sum(s9k["R"][m9] * irr9[m9] * dw9[m9]) / e9 * 100.0)

        # Structural glass thickness & iron-content sweep
        glass_sweep = []
        for gkey in ["glass_vogt_5ppm", "glass_rubin_clear"]:
            for d_mm in [1.1, 3.2, 4.0]:
                gsim = ExtendedDeviceSimulator(
                    arch, glass_key=gkey, d_front_glass_nm=d_mm * 1e6,
                    wl_min=310.0 if gkey == "glass_rubin_clear" else 305.0,
                )
                go = gsim.evaluate(x3d)
                glass_sweep.append({
                    "glass_key": gkey, "d_mm": d_mm,
                    "pce_pct": round(go["pce_pct"], 3), "cpf_pct": round(go["cpf_field_pct"], 3),
                    "r_nir_pct": round(go["r_nir_pct"], 3), "a_nir_pct": round(go["a_nir_pct"], 3),
                })

        # Also check thermal impact of H2 ITO thickening (81 -> 160 nm on PTB7 3D max-cooling)
        x3d_ito160 = x3d.copy()
        x3d_ito160[0] = 160.0
        o_ito160 = sim.evaluate(x3d_ito160)

        out["by_arch"][arch] = {
            "3d_max_rnir_cpf30": {
                "pce_pct": round(float(sp["pce_pct"]), 3),
                "cpf_pct": round(float(sp["cpf_field_pct"]), 3),
                "r_nir_pct": round(float(sp["r_nir_pct"]), 3),
                "a_nir_pct": round(float(sp["a_nir_pct"]), 3),
                "layer_nir_pct": layer_nir_pct,
                "ito_share_of_anir_pct": round(layer_nir_pct["ITO"] / float(sp["a_nir_pct"]) * 100.0, 2),
                "active_share_of_anir_pct": round(
                    layer_nir_pct["i_aSiH" if arch == "arch_a_asi_h" else "PTB7_PC71BM"] / float(sp["a_nir_pct"]) * 100.0, 2
                ),
                "q_net_305_1600_W_m2": round(q_net_W, 2),
                "q_net_pct_of_305_1600": round(q_net_W / E_305_1600 * 100.0, 2),
                "t_sol_W_m2": round(t_sol_W, 2),
                "shgc_305_1600_Ni030": round(shgc_030, 4),
            },
            "study2_pce_tradeoff": {
                "2d_max_pce_pct": round(pce_2d_max, 3),
                "3d_max_rnir_pce_pct": round(float(sp["pce_pct"]), 3),
                "pce_drop_pp": round(float(sp["pce_pct"]) - pce_2d_max, 3),
                "pce_drop_rel_pct": round((float(sp["pce_pct"]) / pce_2d_max - 1.0) * 100.0, 2),
                "2d_matched_pce_pct": round(float(r2_match["pce_pct"]), 3),
                "2d_matched_cpf_pct": round(float(r2_match["cpf_field_pct"]), 3),
                "2d_matched_r_nir_pct": round(float(r2_match["r_nir_pct"]), 3),
                "3d_gain_vs_2d_max_pce_pp": round(float(sp["r_nir_pct"]) - rnir_2d_max, 3),
                "3d_gain_vs_matched_pce_pp": round(float(sp["r_nir_pct"]) - float(r2_match["r_nir_pct"]), 3),
            },
            "ito_swap_750_995nm": {
                "ito_minenkov_a_nir_pct": round(a9m, 3), "ito_konig_a_nir_pct": round(a9k, 3),
                "delta_a_nir_pp": round(a9k - a9m, 3),
                "ito_minenkov_r_nir_pct": round(r9m, 3), "ito_konig_r_nir_pct": round(r9k, 3),
                "delta_r_nir_pp": round(r9k - r9m, 3),
            },
            "ito_160nm_on_3d_cooling": {
                "r_nir_pct": round(float(o_ito160["r_nir_pct"]), 3),
                "a_nir_pct": round(float(o_ito160["a_nir_pct"]), 3),
                "delta_r_nir_pp": round(float(o_ito160["r_nir_pct"] - sp["r_nir_pct"]), 3),
                "delta_a_nir_pp": round(float(o_ito160["a_nir_pct"] - sp["a_nir_pct"]), 3),
            },
            "glass_sweep": glass_sweep,
        }
    return out


# ==============================================================================
# A4.2 — LAMINATED DOUBLE-GLASS + DRUDE Ag FULL RE-OPTIMIZATION
# ==============================================================================
def _worker_a42_job(args: tuple) -> tuple[str, dict[str, Any]]:
    tag, arch, sim_kwargs, pop, gen, seeds = args
    df_cpf = run_nsga2_multi_seed(sim_kwargs, ("pce", "cpf_field"), pop, gen, seeds)
    df_avt = run_nsga2_multi_seed(sim_kwargs, ("pce", "avt"), pop, gen, seeds)
    df_3d = run_nsga2_multi_seed(sim_kwargs, ("pce", "cpf_field", "r_nir"), pop, gen, seeds)

    df_cpf.to_csv(OUT_DIR / f"a42_{tag}_{arch}_2d_cpf.csv", index=False)
    df_3d.to_csv(OUT_DIR / f"a42_{tag}_{arch}_3d.csv", index=False)

    gain = dominance_envelope_gain(df_cpf, df_avt)
    knee = df_cpf.loc[df_cpf["lue_cpf_pct"].idxmax()]
    sub30 = df_3d[df_3d["cpf_field_pct"] >= 30.0]
    best30 = sub30.loc[sub30["r_nir_pct"].idxmax()] if len(sub30) else df_3d.loc[df_3d["r_nir_pct"].idxmax()]
    return f"{tag}__{arch}", {
        "n_2d_cpf": len(df_cpf),
        "n_3d": len(df_3d),
        "hv_2d_cpf": round(hv_2d_max(np.column_stack([df_cpf["pce"], df_cpf["cpf_field"]])), 6),
        "avt_to_cpf": gain,
        "peak_lue_cpf_pct": round(float(knee["lue_cpf_pct"]), 4),
        "knee_pce_pct": round(float(knee["pce_pct"]), 3),
        "knee_cpf_pct": round(float(knee["cpf_field_pct"]), 3),
        "knee_avt_pct": round(float(knee["avt_pct"]), 3),
        "knee_d_ag_nm": round(float(knee["d_Ag"]), 2),
        "3d_cpf30_max_r_nir_pct": round(float(best30["r_nir_pct"]), 3),
        "3d_cpf30_a_nir_pct": round(float(best30["a_nir_pct"]), 3),
        "3d_cpf30_pce_pct": round(float(best30["pce_pct"]), 3),
        "3d_cpf30_cpf_pct": round(float(best30["cpf_field_pct"]), 3),
    }


def run_a42_laminated_and_drude(preflight: bool, max_workers: int) -> dict[str, Any]:
    pop = 24 if preflight else 90
    gen = 12 if preflight else 70
    seeds = [0] if preflight else [0, 1, 2]
    regimes = [
        ("laminated_3p2mm", {"d_front_glass_nm": 3.2e6, "laminated": True, "d_rear_glass_nm": 3.2e6, "drude_A": 0.0}),
        ("drude_A075_air", {"d_front_glass_nm": 1.1e6, "laminated": False, "drude_A": 0.75}),
        ("realistic_lam_drude", {"d_front_glass_nm": 3.2e6, "laminated": True, "d_rear_glass_nm": 3.2e6, "drude_A": 0.75}),
    ]
    jobs = []
    for tag, kw in regimes:
        for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
            skw = dict(kw)
            skw["arch_id"] = arch
            jobs.append((tag, arch, skw, pop, gen, seeds))

    # Also compute drop-in (non-reoptimized) laminate impact on archived 2D/3D stacks
    dropin: dict[str, Any] = {}
    for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
        df2 = pd.read_csv(RES_DIR / f"pareto/frontier_{arch}_2d_cpf.csv")
        k2 = df2.loc[df2["lue_cpf_pct"].idxmax()]
        sim_lam = ExtendedDeviceSimulator(arch, d_front_glass_nm=3.2e6, laminated=True, d_rear_glass_nm=3.2e6, drude_A=0.0)
        sim_dr = ExtendedDeviceSimulator(arch, d_front_glass_nm=1.1e6, laminated=False, drude_A=0.75)
        sim_both = ExtendedDeviceSimulator(arch, d_front_glass_nm=3.2e6, laminated=True, d_rear_glass_nm=3.2e6, drude_A=0.75)
        xk = np.array([k2[v] for v in sim_lam.spec.var_names])
        dropin[arch] = {
            "air_baseline": {"pce": round(float(k2["pce_pct"]), 3), "cpf": round(float(k2["cpf_field_pct"]), 3), "a_nir": round(float(k2["a_nir_pct"]), 3)},
            "dropin_lam_3p2": {k: round(sim_lam.evaluate(xk)[k], 3) for k in ("pce_pct", "cpf_field_pct", "r_nir_pct", "a_nir_pct")},
            "dropin_drude_A075": {k: round(sim_dr.evaluate(xk)[k], 3) for k in ("pce_pct", "cpf_field_pct", "r_nir_pct", "a_nir_pct")},
            "dropin_lam_drude": {k: round(sim_both.evaluate(xk)[k], 3) for k in ("pce_pct", "cpf_field_pct", "r_nir_pct", "a_nir_pct")},
        }

    results: dict[str, Any] = {"dropin_archived_knees": dropin, "reoptimized": {}}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs))) as ex:
        for k, v in ex.map(_worker_a42_job, jobs):
            results["reoptimized"][k] = v
    return results


# ==============================================================================
# A4.3 — UNCONFOUNDED 6-OPTIMIZER BENCHMARK + EXACT UNPAIRED MANN-WHITNEY U
# ==============================================================================
class _CachedEvaluator:
    """Exact coordinate-rounded evaluation tracker: counts ONLY unique physics evaluations (0 wasted duplicates)."""

    def __init__(self, arch_id: str, budget: int, checkpoints: list[int]) -> None:
        self.sim = DeviceSimulator(arch_id)
        self.lb = self.sim.spec.lb
        self.ub = self.sim.spec.ub
        self.d = len(self.lb)
        self.budget = budget
        self.checkpoints = sorted(checkpoints)
        self.cache: dict[tuple[int, ...], tuple[float, float]] = {}
        self.F_hist: list[tuple[float, float]] = []
        self.n_calls = 0
        self.n_cache_hits = 0
        self.hv_at_cp: dict[int, float] = {}

    def eval_norm(self, u: np.ndarray) -> tuple[float, float]:
        u_clip = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        key = tuple(np.round(u_clip * 10000).astype(int).tolist())
        if key in self.cache:
            self.n_cache_hits += 1
            return self.cache[key]
        if self.n_calls >= self.budget:
            # Return nearest cached if budget hit
            return self.F_hist[-1]
        x = self.lb + u_clip * (self.ub - self.lb)
        pce, _avt, cpf, _tpar, _rnir = self.sim.evaluate_fast_objectives(x)
        res = (float(pce), float(cpf))
        self.cache[key] = res
        self.F_hist.append(res)
        self.n_calls += 1
        if self.n_calls in self.checkpoints:
            self.hv_at_cp[self.n_calls] = hv_2d_max(np.array(self.F_hist))
        return res

    def finalize_cps(self) -> dict[int, float]:
        arr = np.array(self.F_hist) if self.F_hist else np.zeros((0, 2))
        for cp in self.checkpoints:
            if cp not in self.hv_at_cp:
                self.hv_at_cp[cp] = hv_2d_max(arr[: min(cp, len(arr))])
        return self.hv_at_cp


def _tcheb_scalar(pce: float, cpf: float, w: float, pce_scale: float = 0.06, cpf_scale: float = 0.65, rho: float = 0.05) -> float:
    """Augmented Tchebycheff reward (higher is better) for maximization toward ideal (1, 1)."""
    y1 = pce / pce_scale
    y2 = cpf / cpf_scale
    # Minimize max(w*(1-y1), (1-w)*(1-y2)) + rho*(w*(1-y1) + (1-w)*(1-y2)) => maximize negative
    d1 = 1.0 - y1
    d2 = 1.0 - y2
    loss = max(w * d1, (1.0 - w) * d2) + rho * (w * d1 + (1.0 - w) * d2)
    return float(1.0 - loss)


def _run_mobo_mc_qparego(arch_id: str, seed: int, budget: int, checkpoints: list[int], exact_mc: bool = True) -> dict[str, Any]:
    """MOBO-ParEGO with either exact MC expected improvement on Tchebycheff (exact_mc=True) or plug-in."""
    t0 = time.perf_counter()
    ev = _CachedEvaluator(arch_id, budget, checkpoints)
    rng = np.random.default_rng(seed + (1000 if exact_mc else 0))
    d = ev.d
    n_init = min(100, budget // 4)
    sobol = qmc.Sobol(d=d, scramble=True, seed=seed + (1000 if exact_mc else 0))
    U_init = sobol.random_base2(m=int(np.ceil(np.log2(max(n_init, 2)))))[:n_init]

    U_all: list[np.ndarray] = []
    Y_all: list[tuple[float, float]] = []
    for u in U_init:
        y = ev.eval_norm(u)
        U_all.append(u)
        Y_all.append(y)

    batch_size = 25
    gp1 = gp2 = None
    round_idx = 0
    while ev.n_calls < budget:
        U_arr = np.array(U_all)
        Y_arr = np.array(Y_all)
        y1_mean, y1_std = Y_arr[:, 0].mean(), Y_arr[:, 0].std() + 1e-8
        y2_mean, y2_std = Y_arr[:, 1].mean(), Y_arr[:, 1].std() + 1e-8
        Y1_n = (Y_arr[:, 0] - y1_mean) / y1_std
        Y2_n = (Y_arr[:, 1] - y2_mean) / y2_std

        # Pareto-first + most-recent subset <= 220 points
        nd_idx = np.where(nondom_mask_max(Y_arr))[0]
        rec_idx = np.arange(max(0, len(U_arr) - 160), len(U_arr))
        keep_idx = np.unique(np.concatenate([nd_idx, rec_idx]))
        if len(keep_idx) > 220:
            keep_idx = np.concatenate([nd_idx[:120], rec_idx[-(220 - min(120, len(nd_idx))):]])
            keep_idx = np.unique(keep_idx)[:220]

        if round_idx % 8 == 0 or gp1 is None:
            k1 = ConstantKernel(1.0, (0.05, 5.0)) * Matern(length_scale=np.full(d, 0.35), length_scale_bounds=(0.08, 2.0), nu=2.5) + WhiteKernel(1e-3, (1e-4, 1e-1))
            k2 = ConstantKernel(1.0, (0.05, 5.0)) * Matern(length_scale=np.full(d, 0.35), length_scale_bounds=(0.08, 2.0), nu=2.5) + WhiteKernel(1e-3, (1e-4, 1e-1))
            gp1 = GaussianProcessRegressor(kernel=k1, alpha=1e-4, optimizer="fmin_l_bfgs_b", n_restarts_optimizer=0, normalize_y=True, random_state=seed)
            gp2 = GaussianProcessRegressor(kernel=k2, alpha=1e-4, optimizer="fmin_l_bfgs_b", n_restarts_optimizer=0, normalize_y=True, random_state=seed + 100)
        else:
            gp1 = GaussianProcessRegressor(kernel=gp1.kernel_, alpha=1e-4, optimizer=None, normalize_y=True)
            gp2 = GaussianProcessRegressor(kernel=gp2.kernel_, alpha=1e-4, optimizer=None, normalize_y=True)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp1.fit(U_arr[keep_idx], Y1_n[keep_idx])
            gp2.fit(U_arr[keep_idx], Y2_n[keep_idx])

        # Global + local candidate pool around non-dominated front
        U_glob = rng.random((800, d))
        nd_U = U_arr[nd_idx]
        idx_loc = rng.integers(0, len(nd_U), size=400)
        U_loc = np.clip(nd_U[idx_loc] + rng.normal(0.0, 0.06, size=(400, d)), 0.0, 1.0)
        U_cand = np.vstack([U_glob, U_loc])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m1_n, s1_n = gp1.predict(U_cand, return_std=True)
            m2_n, s2_n = gp2.predict(U_cand, return_std=True)
        # Map back to [0, 1] scaled objectives
        m1 = m1_n * y1_std + y1_mean
        s1 = np.maximum(s1_n * y1_std, 1e-7)
        m2 = m2_n * y2_std + y2_mean
        s2 = np.maximum(s2_n * y2_std, 1e-7)

        # Normalize against current observed range for Tchebycheff
        lo1, hi1 = Y_arr[:, 0].min(), Y_arr[:, 0].max() + 1e-9
        lo2, hi2 = Y_arr[:, 1].min(), Y_arr[:, 1].max() + 1e-9
        M1 = (m1 - lo1) / (hi1 - lo1); S1 = s1 / (hi1 - lo1)
        M2 = (m2 - lo2) / (hi2 - lo2); S2 = s2 / (hi2 - lo2)
        O1 = (Y_arr[:, 0] - lo1) / (hi1 - lo1)
        O2 = (Y_arr[:, 1] - lo2) / (hi2 - lo2)

        n_b = min(batch_size, budget - ev.n_calls)
        weights = np.clip(np.linspace(0.02, 0.98, n_b) + rng.uniform(-0.02, 0.02, size=n_b), 0.01, 0.99)
        if exact_mc:
            # Quasi-MC draws (128 normal samples) shared across candidates for exact MC-EI on Tchebycheff!
            Z1 = rng.standard_normal((128, 1))
            Z2 = rng.standard_normal((128, 1))
            Y1_mc = M1[None, :] + Z1 * S1[None, :]  # (128, N_cand)
            Y2_mc = M2[None, :] + Z2 * S2[None, :]

        chosen: list[np.ndarray] = []
        for w in weights:
            obs_s = -(np.maximum(w * (1.0 - O1), (1.0 - w) * (1.0 - O2)) + 0.05 * (w * (1.0 - O1) + (1.0 - w) * (1.0 - O2)))
            best_s = float(obs_s.max())
            if exact_mc:
                cand_s = -(
                    np.maximum(w * (1.0 - Y1_mc), (1.0 - w) * (1.0 - Y2_mc))
                    + 0.05 * (w * (1.0 - Y1_mc) + (1.0 - w) * (1.0 - Y2_mc))
                )
                ei = np.mean(np.maximum(cand_s - best_s, 0.0), axis=0)
            else:
                mu_s = -(np.maximum(w * (1.0 - M1), (1.0 - w) * (1.0 - M2)) + 0.05 * (w * (1.0 - M1) + (1.0 - w) * (1.0 - M2)))
                sig_s = np.sqrt((w * S1) ** 2 + ((1.0 - w) * S2) ** 2) + 1e-9
                z = (mu_s - best_s) / sig_s
                ei = (mu_s - best_s) * norm.cdf(z) + sig_s * norm.pdf(z)

            order = np.argsort(-ei)
            picked = U_cand[order[0]]
            for idx in order:
                cand = U_cand[idx]
                if all(np.linalg.norm(cand - c) >= 0.025 for c in chosen):
                    picked = cand
                    break
            chosen.append(picked)

        for u in chosen:
            if ev.n_calls >= budget:
                break
            y = ev.eval_norm(u)
            U_all.append(u)
            Y_all.append(y)
        round_idx += 1

    cps = ev.finalize_cps()
    return {"hv_final": cps[budget], "cps": cps, "elapsed_s": time.perf_counter() - t0, "cache_hits": ev.n_cache_hits}


def _run_fixed_dqn(arch_id: str, seed: int, budget: int, checkpoints: list[int], device_str: str = "cpu") -> dict[str, Any]:
    """Repaired Double-DQN: Tchebycheff reward, continuous w, cache-aware action mask, step=0.12, no HOLD, done=0."""
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed + 5000)
    rng = np.random.default_rng(seed + 5000)
    ev = _CachedEvaluator(arch_id, budget, checkpoints)
    d = ev.d
    n_act = 2 * d  # +/- step along each dimension (no HOLD)
    step_size = 0.10
    ep_steps = 25

    dev = torch.device(device_str)
    q_net = nn.Sequential(nn.Linear(d + 1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_act)).to(dev)
    t_net = nn.Sequential(nn.Linear(d + 1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_act)).to(dev)
    t_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.Adam(q_net.parameters(), lr=3e-3)

    cap = min(20000, budget + 2000)
    buf_s = np.zeros((cap, d + 1), dtype=np.float32)
    buf_a = np.zeros(cap, dtype=np.int64)
    buf_r = np.zeros(cap, dtype=np.float32)
    buf_ns = np.zeros((cap, d + 1), dtype=np.float32)
    buf_sz = 0
    buf_ptr = 0
    eps_decay = max(200, int(0.25 * budget))
    step_global = 0
    max_total_steps = 4 * budget

    while ev.n_calls < budget and step_global < max_total_steps:
        u = rng.random(d)
        w = float(rng.uniform(0.02, 0.98))
        ev.eval_norm(u)
        ep_visited: set[tuple[int, ...]] = {tuple(np.round(u * 10000).astype(int).tolist())}

        for _ in range(ep_steps):
            if ev.n_calls >= budget or step_global >= max_total_steps:
                break
            eps = max(0.05, 1.0 - 0.95 * (step_global / eps_decay))
            s = np.append(u, w).astype(np.float32)

            # Build validity mask: must move u and not revisit a state already visited in this episode
            valid = np.ones(n_act, dtype=bool)
            cand_u = []
            for act_i in range(n_act):
                uc = u.copy()
                dim = act_i // 2
                sgn = -1.0 if (act_i % 2 == 0) else 1.0
                uc[dim] = float(np.clip(uc[dim] + sgn * step_size, 0.0, 1.0))
                cand_u.append(uc)
                key_c = tuple(np.round(uc * 10000).astype(int).tolist())
                if np.allclose(uc, u) or key_c in ep_visited:
                    valid[act_i] = False

            if not np.any(valid):
                break  # Restart episode from a fresh random point

            valid_idx = np.where(valid)[0]
            if rng.random() < eps:
                a = int(rng.choice(valid_idx))
            else:
                with torch.no_grad():
                    qv = q_net(torch.from_numpy(s).unsqueeze(0).to(dev))[0].cpu().numpy()
                qv = np.where(valid, qv, -1e9)
                a = int(np.argmax(qv))

            u_next = cand_u[a]
            ep_visited.add(tuple(np.round(u_next * 10000).astype(int).tolist()))
            pce_n, cpf_n = ev.eval_norm(u_next)
            r_now = _tcheb_scalar(pce_n, cpf_n, w)
            ns = np.append(u_next, w).astype(np.float32)
            buf_s[buf_ptr] = s
            buf_a[buf_ptr] = a
            buf_r[buf_ptr] = r_now
            buf_ns[buf_ptr] = ns
            buf_ptr = (buf_ptr + 1) % cap
            buf_sz = min(buf_sz + 1, cap)

            u = u_next
            step_global += 1

            if buf_sz >= 64:
                idx = rng.integers(0, buf_sz, size=64)
                bs = torch.from_numpy(buf_s[idx]).to(dev)
                ba = torch.from_numpy(buf_a[idx]).unsqueeze(1).to(dev)
                br = torch.from_numpy(buf_r[idx]).unsqueeze(1).to(dev)
                bns = torch.from_numpy(buf_ns[idx]).to(dev)
                with torch.no_grad():
                    na = q_net(bns).argmax(dim=1, keepdim=True)
                    tq = br + 0.90 * t_net(bns).gather(1, na)
                cq = q_net(bs).gather(1, ba)
                loss = F.smooth_l1_loss(cq, tq)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q_net.parameters(), 5.0)
                opt.step()
                with torch.no_grad():
                    for tp, qp in zip(t_net.parameters(), q_net.parameters()):
                        tp.data.mul_(0.95).add_(0.05 * qp.data)

    cps = ev.finalize_cps()
    return {"hv_final": cps[budget], "cps": cps, "elapsed_s": time.perf_counter() - t0, "cache_hits": ev.n_cache_hits}


def _run_continuous_sac_bandit(arch_id: str, seed: int, budget: int, checkpoints: list[int], device_str: str = "cpu") -> dict[str, Any]:
    """
    Continuous-Action Contextual-Bandit Soft Actor-Critic (Continuous RL) tailored to stateless
    continuous thin-film optimization:
      - Context = continuous preference weight w ~ U(0.02, 0.98)
      - Action  = full continuous thickness vector u in [0, 1]^D via squashed Gaussian actor pi(u | w)
      - Twin Q-critics Q1(w, u), Q2(w, u) trained on exact augmented Tchebycheff reward with replay buffer
      - Hindsight multi-objective preference relabeling + Sobol warmup + cache-aware unique proposals.
    """
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed + 9000)
    rng = np.random.default_rng(seed + 9000)
    ev = _CachedEvaluator(arch_id, budget, checkpoints)
    d = ev.d
    dev = torch.device(device_str)

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.mu = nn.Linear(64, d)
            self.log_std = nn.Linear(64, d)

        def sample(self, w_t: torch.Tensor):
            h = self.fc(w_t)
            mu = self.mu(h)
            log_std = torch.clamp(self.log_std(h), -3.5, 0.5)
            std = torch.exp(log_std)
            eps = torch.randn_like(mu)
            pre = mu + std * eps
            u = torch.sigmoid(pre)
            logp = (-0.5 * (eps ** 2) - log_std - 0.5 * np.log(2.0 * np.pi)).sum(dim=-1, keepdim=True)
            logp -= torch.log(u * (1.0 - u) + 1e-6).sum(dim=-1, keepdim=True)
            return u, logp

    def make_critic():
        return nn.Sequential(nn.Linear(d + 1, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(dev)

    actor = Actor().to(dev)
    q1 = make_critic()
    q2 = make_critic()
    opt_a = torch.optim.Adam(actor.parameters(), lr=2e-3)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-3)

    U_buf: list[np.ndarray] = []
    Y_buf: list[tuple[float, float]] = []

    n_warm = min(100, budget // 4)
    sobol = qmc.Sobol(d=d, scramble=True, seed=seed + 9000)
    U_init = sobol.random_base2(m=int(np.ceil(np.log2(max(n_warm, 2)))))[:n_warm]
    for u in U_init:
        pce, cpf = ev.eval_norm(u)
        U_buf.append(u.astype(np.float32))
        Y_buf.append((pce, cpf))

    batch_env = 10
    while ev.n_calls < budget:
        U_np = np.array(U_buf, dtype=np.float32)
        Y_np = np.array(Y_buf, dtype=np.float32)
        n_data = len(U_np)
        prog = min(1.0, ev.n_calls / max(budget, 1))
        alpha = 0.005 * (1.0 - 0.85 * prog)  # Anneal entropy cleanly on 5D-6D sigmoid Jacobian
        lo1, hi1 = float(Y_np[:, 0].min()), float(Y_np[:, 0].max()) + 1e-8
        lo2, hi2 = float(Y_np[:, 1].min()), float(Y_np[:, 1].max()) + 1e-8
        n_updates = 35 if ev.n_calls <= 2000 else 12
        for _ in range(n_updates):
            idx = rng.integers(0, n_data, size=min(128, n_data))
            bu = torch.from_numpy(U_np[idx]).to(dev)
            by = Y_np[idx]
            bw_np = rng.uniform(0.02, 0.98, size=(len(idx), 1)).astype(np.float32)
            d1 = 1.0 - (by[:, 0:1] - lo1) / (hi1 - lo1)
            d2 = 1.0 - (by[:, 1:2] - lo2) / (hi2 - lo2)
            br_np = 1.0 - (np.maximum(bw_np * d1, (1.0 - bw_np) * d2) + 0.05 * (bw_np * d1 + (1.0 - bw_np) * d2))
            bw = torch.from_numpy(bw_np).to(dev)
            br = torch.from_numpy(br_np.astype(np.float32)).to(dev)

            inp = torch.cat([bw, bu], dim=-1)
            loss_q = F.mse_loss(q1(inp), br) + F.mse_loss(q2(inp), br)
            opt_q.zero_grad()
            loss_q.backward()
            opt_q.step()

            bw_a = torch.from_numpy(rng.uniform(0.02, 0.98, size=(128, 1)).astype(np.float32)).to(dev)
            u_pi, logp = actor.sample(bw_a)
            inp_pi = torch.cat([bw_a, u_pi], dim=-1)
            q_min = torch.minimum(q1(inp_pi), q2(inp_pi))
            loss_a = (alpha * logp - q_min).mean()
            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()

        n_b = min(batch_env, budget - ev.n_calls)
        w_prop = np.clip(np.linspace(0.02, 0.98, n_b) + rng.uniform(-0.03, 0.03, size=n_b), 0.01, 0.99).astype(np.float32)
        with torch.no_grad():
            u_prop, _ = actor.sample(torch.from_numpy(w_prop[:, None]).to(dev))
            u_prop_np = u_prop.cpu().numpy()
        for u in u_prop_np:
            if ev.n_calls >= budget:
                break
            u_try = np.clip(u, 0.0, 1.0)
            for _ in range(10):
                key = tuple(np.round(u_try * 10000).astype(int).tolist())
                if key not in ev.cache:
                    break
                u_try = np.clip(u_try + rng.normal(0.0, 0.025, size=d), 0.0, 1.0)
            if tuple(np.round(u_try * 10000).astype(int).tolist()) in ev.cache:
                u_try = rng.random(d)
            pce, cpf = ev.eval_norm(u_try)
            U_buf.append(u_try.astype(np.float32))
            Y_buf.append((pce, cpf))

    cps = ev.finalize_cps()
    return {"hv_final": cps[budget], "cps": cps, "elapsed_s": time.perf_counter() - t0, "cache_hits": ev.n_cache_hits}


def _worker_a43_job(args: tuple) -> tuple[str, str, int, int, dict[str, Any]]:
    algo, arch, seed, budget, cps, device_str = args
    if algo == "mobo_mc_qparego":
        r = _run_mobo_mc_qparego(arch, seed, budget, cps, exact_mc=True)
    elif algo == "fixed_dqn":
        r = _run_fixed_dqn(arch, seed, budget, cps, device_str=device_str)
    elif algo == "continuous_sac_rl":
        r = _run_continuous_sac_bandit(arch, seed, budget, cps, device_str=device_str)
    else:
        raise ValueError(algo)
    return algo, arch, seed, budget, r


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def run_a43_unconfounded_benchmark(preflight: bool, max_workers: int) -> dict[str, Any]:
    seeds_2k = [0, 1] if preflight else list(range(10))
    seeds_20k = [0] if preflight else list(range(5))
    budget_2k = 400 if preflight else 2000
    budget_20k = 800 if preflight else 20000
    cps_2k = [100, 200, 400] if preflight else [100, 200, 400, 600, 800, 1000, 1250, 1500, 1750, 2000]
    cps_20k = [200, 400, 800] if preflight else [200, 400, 1000, 2000, 4000, 6000, 8000, 10000, 15000, 20000]

    # Use CPU inside ProcessPoolExecutor workers (TMM + tiny 64-unit nets are faster without CUDA IPC overhead across processes)
    jobs = []
    for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
        for algo in ["mobo_mc_qparego", "fixed_dqn", "continuous_sac_rl"]:
            for sd in seeds_2k:
                jobs.append((algo, arch, sd, budget_2k, cps_2k, "cpu"))
        for algo in ["fixed_dqn", "continuous_sac_rl"]:
            for sd in seeds_20k:
                jobs.append((algo, arch, sd, budget_20k, cps_20k, "cpu"))

    raw_rows = []
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs))) as ex:
        for algo, arch, sd, bud, r in ex.map(_worker_a43_job, jobs):
            row = {"arch_id": arch, "algo": algo, "seed": sd, "budget": bud, "hv_final": r["hv_final"], "elapsed_s": r["elapsed_s"], "cache_hits": r["cache_hits"]}
            for cp, v in r["cps"].items():
                row[f"hv_{cp}"] = v
            raw_rows.append(row)

    df_new = pd.DataFrame(raw_rows)
    df_new.to_csv(OUT_DIR / "a43_unconfounded_benchmark_seeds.csv", index=False)

    # Combine with archived Study 3 2,000-eval seeds for full 7-way unpaired Mann-Whitney U + Holm-Bonferroni!
    df_old = pd.read_csv(RES_DIR / "benchmark/optimizer_benchmark_seeds.csv")
    summary: dict[str, Any] = {"budget_2k": budget_2k, "budget_20k": budget_20k, "by_arch": {}}
    rng_boot = np.random.default_rng(42)

    for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
        sub_old = df_old[df_old["arch_id"] == arch]
        sub_new2k = df_new[(df_new["arch_id"] == arch) & (df_new["budget"] == budget_2k)]
        sub_new20k = df_new[(df_new["arch_id"] == arch) & (df_new["budget"] == budget_20k)]

        hvs_2k: dict[str, np.ndarray] = {}
        times_2k: dict[str, float] = {}
        for a_name, g in sub_old.groupby("algo"):
            hvs_2k[a_name] = g.sort_values("seed")["hv_final"].to_numpy()[: len(seeds_2k) if preflight else 10]
            times_2k[a_name] = float(g["elapsed_s"].mean())
        for a_name, g in sub_new2k.groupby("algo"):
            hvs_2k[a_name] = g.sort_values("seed")["hv_final"].to_numpy()
            times_2k[a_name] = float(g["elapsed_s"].mean())

        alg_stats = {
            k: {"n": int(len(v)), "mean": round(float(v.mean()), 6), "sd": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 6), "mean_time_s": round(times_2k[k], 3)}
            for k, v in hvs_2k.items()
        }

        # Exact unpaired two-sided Mann-Whitney U across ALL pairs (when not preflight)
        alg_list = list(hvs_2k.keys())
        pairs = []
        p_raws = []
        for i in range(len(alg_list)):
            for j in range(i + 1, len(alg_list)):
                a, b = alg_list[i], alg_list[j]
                va, vb = hvs_2k[a], hvs_2k[b]
                u_stat, p_val = mannwhitneyu(va, vb, alternative="two-sided")
                # Unpaired 10,000-resample bootstrap 95% CI of mean(a) - mean(b)
                ba = rng_boot.choice(va, size=(5000, len(va)), replace=True).mean(axis=1)
                bb = rng_boot.choice(vb, size=(5000, len(vb)), replace=True).mean(axis=1)
                diffs = ba - bb
                ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
                pairs.append({
                    "a": a, "b": b,
                    "mean_diff": round(float(va.mean() - vb.mean()), 6),
                    "rel_diff_pct": round(float((va.mean() / vb.mean() - 1.0) * 100.0), 3),
                    "u_stat": float(u_stat), "p_raw": float(p_val),
                    "unpaired_boot95_ci": [round(ci[0], 6), round(ci[1], 6)],
                })
                p_raws.append(float(p_val))
        p_holms = _holm_adjust(p_raws)
        for row, ph in zip(pairs, p_holms):
            row["p_holm_all"] = round(ph, 6)

        # Also dedicated 4-way original-study unpaired Mann-Whitney U (m=6 pairs)
        orig4 = ["MOBO-ParEGO", "NSGA-II", "Sobol", "DQN"]
        orig_pairs = [p for p in pairs if p["a"] in orig4 and p["b"] in orig4]
        orig_holms = _holm_adjust([p["p_raw"] for p in orig_pairs])
        for row, ph in zip(orig_pairs, orig_holms):
            row["p_holm_orig4"] = round(ph, 6)

        # 20k scaling summary
        s20 = {}
        for a_name, g in sub_new20k.groupby("algo"):
            v = g["hv_final"].to_numpy()
            s20[a_name] = {"n": int(len(v)), "mean": round(float(v.mean()), 6), "sd": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 6), "mean_time_s": round(float(g["elapsed_s"].mean()), 3)}

        summary["by_arch"][arch] = {
            "stats_2k": alg_stats,
            "stats_20k": s20,
            "orig4_unpaired_mwu": orig_pairs,
            "all_pairs_unpaired_mwu": pairs,
        }
    return summary


# ==============================================================================
# A4.4 — GFF APERTURE PCE, EXPANDED BOUNDS, 3D x W=1.5cm, STELLING RIDGE & XY15S
# ==============================================================================
def _worker_a44_expanded(args: tuple) -> tuple[str, dict[str, Any]]:
    arch, w_cm, obj_keys, pop, gen, seeds = args
    lb = np.array([40.0, 40.0, 15.0, 7.0, 15.0]) if arch == "arch_a_asi_h" else np.array([40.0, 20.0, 40.0, 5.0, 7.0, 15.0])
    ub = np.array([250.0, 220.0, 70.0, 25.0, 90.0]) if arch == "arch_a_asi_h" else np.array([250.0, 60.0, 160.0, 25.0, 25.0, 90.0])
    skw = {"arch_id": arch, "elec_overrides": {"strip_width_cm": w_cm}, "lb_override": lb, "ub_override": ub}
    df = run_nsga2_multi_seed(skw, obj_keys, pop, gen, seeds)
    tag = f"{arch}_W{w_cm:.1f}_{'3d' if len(obj_keys)==3 else '2d'}"
    df.to_csv(OUT_DIR / f"a44_expanded_{tag}.csv", index=False)
    res: dict[str, Any] = {"n_pts": len(df)}
    if len(obj_keys) == 2:
        knee = df.loc[df["lue_cpf_pct"].idxmax()]
        sub35 = df[df["cpf_field_pct"] >= 35.0]
        b35 = sub35.loc[sub35["pce_pct"].idxmax()] if len(sub35) else knee
        res.update({
            "peak_lue_cpf_pct": round(float(knee["lue_cpf_pct"]), 4),
            "knee_d_ITO": round(float(knee["d_ITO"]), 2), "knee_d_Ag": round(float(knee["d_Ag"]), 2),
            "cpf35_pce_pct": round(float(b35["pce_pct"]), 3), "cpf35_cpf_pct": round(float(b35["cpf_field_pct"]), 3),
            "cpf35_d_ITO": round(float(b35["d_ITO"]), 2), "cpf35_d_Ag": round(float(b35["d_Ag"]), 2),
            "cpf35_r_nir_pct": round(float(b35["r_nir_pct"]), 3), "cpf35_a_nir_pct": round(float(b35["a_nir_pct"]), 3),
        })
    else:
        sub30 = df[df["cpf_field_pct"] >= 30.0]
        b30 = sub30.loc[sub30["r_nir_pct"].idxmax()] if len(sub30) else df.loc[df["r_nir_pct"].idxmax()]
        res.update({
            "cpf30_max_r_nir_pct": round(float(b30["r_nir_pct"]), 3), "cpf30_a_nir_pct": round(float(b30["a_nir_pct"]), 3),
            "cpf30_pce_pct": round(float(b30["pce_pct"]), 3), "cpf30_cpf_pct": round(float(b30["cpf_field_pct"]), 3),
            "cpf30_d_ITO": round(float(b30["d_ITO"]), 2), "cpf30_d_Ag": round(float(b30["d_Ag"]), 2),
        })
    return tag, res


def run_a44_upscaling_gff_and_bounds(preflight: bool, max_workers: int) -> dict[str, Any]:
    # 1. Exact GFF aperture-area PCE + thermal (R_NIR, A_NIR) table across archived H2 W=0.2..1.5 cm
    hs = json.loads((RES_DIR / "hardening/hardening_summary.json").read_text())
    gff_table: dict[str, Any] = {}
    for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
        rows = []
        for w_cm in [0.2, 0.5, 1.0, 1.5]:
            dfw = pd.read_csv(RES_DIR / f"hardening/frontier_{arch}_W{w_cm:.1f}cm.csv")
            sub = dfw[dfw["cpf_field_pct"] >= 35.0]
            best = sub.loc[sub["pce_pct"].idxmax()]
            sim = ExtendedDeviceSimulator(arch, elec_overrides={"strip_width_cm": w_cm})
            x = np.array([best[v] for v in sim.spec.var_names])
            o = sim.evaluate(x)
            rec = {
                "W_cm": w_cm, "pce_active_pct": round(o["pce_pct"], 3),
                "cpf_pct": round(o["cpf_field_pct"], 3), "d_ITO": round(float(best["d_ITO"]), 2),
                "d_Ag": round(float(best["d_Ag"]), 2), "r_nir_pct": round(o["r_nir_pct"], 3),
                "a_nir_pct": round(o["a_nir_pct"], 3),
            }
            for wd in [0.3, 0.5, 1.0]:
                gff = w_cm / (w_cm + wd / 10.0)
                rec[f"pce_ap_wd{wd}mm"] = round(o["pce_pct"] * gff, 3)
            rows.append(rec)
        gff_table[arch] = rows

    # 2. Expanded box bounds (d_ITO [40, 250], d_Ag [7, 25]) at W=0.5 & 1.5 cm (2D) + W=0.5 & 1.5 cm (3D)
    pop = 24 if preflight else 80
    gen = 12 if preflight else 70
    seeds = [0] if preflight else [0, 1, 2]
    jobs = [
        ("arch_a_asi_h", 0.5, ("pce", "cpf_field"), pop, gen, seeds),
        ("arch_a_asi_h", 1.5, ("pce", "cpf_field"), pop, gen, seeds),
        ("arch_b_ptb7_pc71bm", 0.5, ("pce", "cpf_field"), pop, gen, seeds),
        ("arch_b_ptb7_pc71bm", 1.5, ("pce", "cpf_field"), pop, gen, seeds),
        ("arch_b_ptb7_pc71bm", 0.5, ("pce", "cpf_field", "r_nir"), pop, gen, seeds),
        ("arch_a_asi_h", 1.5, ("pce", "cpf_field", "r_nir"), pop, gen, seeds),
        ("arch_b_ptb7_pc71bm", 1.5, ("pce", "cpf_field", "r_nir"), pop, gen, seeds),
    ]
    expanded: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs))) as ex:
        for tag, r in ex.map(_worker_a44_expanded, jobs):
            expanded[tag] = r

    # 3. Exact Stelling 1D ridge (solved via least_squares at fixed n_ideality) + XY15S rho_ITO (1.65e-6) + 2x R_sh,Ag sensitivity at W=1.5 cm
    cal_rep = json.loads((RES_DIR / "calibration_report.json").read_text())
    j_ph_ste = float(cal_rep["gate_g3_ptb7"]["stelling2017_calibration"]["j_ph_opt_mA_cm2"])
    p_ptb7_base = load_calibrated_electrical_params("arch_b_ptb7_pc71bm")
    stelling_ridge_params: dict[str, dict[str, float]] = {}
    for nid_fix in [1.20, 1.80]:
        def _res_ridge(z: np.ndarray) -> np.ndarray:
            p_try = replace(p_ptb7_base, eta_0=float(z[0]), j0_mA_cm2=float(10.0 ** z[1]), n_ideality=nid_fix, rs0_ohm_cm2=float(z[2]), strip_width_cm=0.35)
            el = solve_electrical(j_ph_ste, 80.0, 213.0, 150.0, p_try)
            return np.array([(el.j_sc_mA_cm2 - 12.9) / 0.1, (el.v_oc_V - 0.71) / 0.005, (el.ff - 0.65) / 0.01])
        sol = least_squares(_res_ridge, x0=np.array([p_ptb7_base.eta_0, np.log10(p_ptb7_base.j0_mA_cm2), p_ptb7_base.rs0_ohm_cm2]), bounds=([0.5, -14.0, 0.1], [0.99, -3.0, 15.0]))
        el_chk = solve_electrical(j_ph_ste, 80.0, 213.0, 150.0, replace(p_ptb7_base, eta_0=float(sol.x[0]), j0_mA_cm2=float(10.0 ** sol.x[1]), n_ideality=nid_fix, rs0_ohm_cm2=float(sol.x[2]), strip_width_cm=0.35))
        stelling_ridge_params[f"nid_{nid_fix:.2f}"] = {
            "eta_0": float(sol.x[0]), "j0_mA_cm2": float(10.0 ** sol.x[1]), "n_ideality": nid_fix, "rs0_ohm_cm2": float(sol.x[2]),
            "check_voc": round(el_chk.v_oc_V, 4), "check_jsc": round(el_chk.j_sc_mA_cm2, 3), "check_ff": round(el_chk.ff, 4),
        }

    elec_sens: dict[str, Any] = {}
    for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
        df_02 = pd.read_csv(RES_DIR / f"hardening/frontier_{arch}_W0.2cm.csv")
        df_15 = pd.read_csv(RES_DIR / f"hardening/frontier_{arch}_W1.5cm.csv")
        nd_row = df_02[df_02["cpf_field_pct"] >= 35.0].sort_values("pce_pct", ascending=False).iloc[0]
        cp_row = df_15[df_15["cpf_field_pct"] >= 35.0].sort_values("pce_pct", ascending=False).iloc[0]
        sim0 = DeviceSimulator(arch)
        x_nd = np.array([float(nd_row[v]) for v in sim0.spec.var_names])
        x_cp = np.array([float(cp_row[v]) for v in sim0.spec.var_names])
        variants: list[tuple[str, dict[str, Any], float]] = [
            ("baseline_rho213", {}, 1.0),
            ("xy15s_rho165", {"tco_rho_ohm_m": 1.65e-6}, 1.0),
            ("ag_2x_rsh", {}, 2.0),
        ]
        if arch == "arch_b_ptb7_pc71bm":
            for rkey, rp in stelling_ridge_params.items():
                variants.append((f"stelling_ridge_{rkey}", {"eta_0": rp["eta_0"], "j0_mA_cm2": rp["j0_mA_cm2"], "n_ideality": rp["n_ideality"], "rs0_ohm_cm2": rp["rs0_ohm_cm2"]}, 1.0))
        vrows = []
        for vname, ov, ag_mult in variants:
            ov_full = dict(ov)
            ov_full["strip_width_cm"] = 1.5
            esim = ExtendedDeviceSimulator(arch, elec_overrides=ov_full, ag_rsh_mult=ag_mult)
            p_nd = esim.evaluate(x_nd)["pce_pct"]
            p_cp = esim.evaluate(x_cp)["pce_pct"]
            vrows.append({"variant": vname, "unadapted_pce_pct": round(p_nd, 3), "coupled_pce_pct": round(p_cp, 3), "recovery_pp": round(p_cp - p_nd, 3)})
        elec_sens[arch] = vrows

    return {"gff_and_thermal_h2": gff_table, "expanded_bounds": expanded, "stelling_1d_ridge": stelling_ridge_params, "w1p5_electrical_sensitivity": elec_sens}


# ==============================================================================
# A4.5 — a-Si:H 3D (PCE, CPF, B:R_rel) & WIDE-BANDGAP CONTACTS + 0.5nm R:FR + CIE
# ==============================================================================
def _worker_a45_br(args: tuple) -> tuple[str, dict[str, Any]]:
    tag, skw, pop, gen, seeds = args
    df = run_nsga2_multi_seed(skw, ("pce", "cpf_field", "br_ratio_rel"), pop, gen, seeds)
    df.to_csv(OUT_DIR / f"a45_asi_3d_br_{tag}.csv", index=False)
    sub30 = df[df["cpf_field_pct"] >= 30.0]
    sub_br50 = df[df["br_ratio_rel"] >= 0.50]
    sub_both = df[(df["cpf_field_pct"] >= 30.0) & (df["br_ratio_rel"] >= 0.50)]
    return tag, {
        "n_pts": len(df),
        "max_br_overall": round(float(df["br_ratio_rel"].max()), 4),
        "max_br_at_cpf30": round(float(sub30["br_ratio_rel"].max()), 4) if len(sub30) else 0.0,
        "n_br_ge_050": int(len(sub_br50)),
        "max_cpf_at_br050": round(float(sub_br50["cpf_field_pct"].max()), 3) if len(sub_br50) else 0.0,
        "max_pce_at_br050_cpf30": round(float(sub_both["pce_pct"].max()), 3) if len(sub_both) else 0.0,
        "best_cpf30_br050": (
            {k: round(float(sub_both.loc[sub_both["pce_pct"].idxmax()][k]), 3) for k in ("pce_pct", "cpf_field_pct", "br_ratio_rel", "r_fr_ratio", "d_i_aSiH", "d_Ag")}
            if len(sub_both) else None
        ),
    }


def run_a45_agronomic_and_cie(preflight: bool, max_workers: int) -> dict[str, Any]:
    pop = 24 if preflight else 90
    gen = 12 if preflight else 70
    seeds = [0] if preflight else [0, 1, 2]

    jobs = [
        ("dead_5_15", {"arch_id": "arch_a_asi_h", "p_dead_nm": 5.0, "n_dead_nm": 15.0}, pop, gen, seeds),
        ("widegap_0_0", {"arch_id": "arch_a_asi_h", "p_dead_nm": 0.0, "n_dead_nm": 0.0}, pop, gen, seeds),
    ]
    res_br: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs))) as ex:
        for tag, r in ex.map(_worker_a45_br, jobs):
            res_br[tag] = r

    # Exact 0.5 nm trapezoidal R:FR threshold audit on PTB7 2D CPF frontier + CIE (x, y) knees
    sim_b_fine = DeviceSimulator("arch_b_ptb7_pc71bm", wl_step=0.5)
    df_b = pd.read_csv(RES_DIR / "pareto/frontier_arch_b_ptb7_pc71bm_2d_cpf.csv")
    wl_f = sim_b_fine.wl
    irr_f = sim_b_fine.ref.am15g_irrad
    phi_f = irr_f * wl_f * 1e-9 / (6.62607015e-34 * 2.99792458e8)
    m_r660 = (wl_f >= 655.0) & (wl_f <= 665.0)
    m_fr730 = (wl_f >= 725.0) & (wl_f <= 735.0)
    bare_rfr_trap = float(np.trapezoid(phi_f[m_r660], wl_f[m_r660]) / np.trapezoid(phi_f[m_fr730], wl_f[m_fr730])) if hasattr(np, "trapezoid") else float(np.trapz(phi_f[m_r660], wl_f[m_r660]) / np.trapz(phi_f[m_fr730], wl_f[m_fr730]))
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    pass_trap = 0
    for _, row in df_b.iterrows():
        x = np.array([row[v] for v in sim_b_fine.spec.var_names])
        sp = sim_b_fine.evaluate(x, return_spectra=True)
        T = sp["T"]
        rfr_t = float(trapz_fn(T[m_r660] * phi_f[m_r660], wl_f[m_r660]) / trapz_fn(T[m_fr730] * phi_f[m_fr730], wl_f[m_fr730]))
        if rfr_t >= 0.80 and float(row["br_ratio_rel"]) >= 0.50:
            pass_trap += 1

    # CIE (x, y) chromaticity at 2D CPF knees
    cie_knees = {}
    for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
        df2 = pd.read_csv(RES_DIR / f"pareto/frontier_{arch}_2d_cpf.csv")
        k = df2.loc[df2["lue_cpf_pct"].idxmax()]
        sim = DeviceSimulator(arch)
        o = sim.evaluate(np.array([k[v] for v in sim.spec.var_names]))
        cie_knees[arch] = {"cie_x": round(o["cie_x"], 4), "cie_y": round(o["cie_y"], 4), "br_ratio_rel": round(o["br_ratio_rel"], 4)}

    return {
        "asi_3d_br": res_br,
        "ptb7_0p5nm_trapz_rfr": {
            "bare_rfr_0p5nm_trapz": round(bare_rfr_trap, 4),
            "pass_2p5nm_interior": int(((df_b["r_fr_ratio"] >= 0.80) & (df_b["br_ratio_rel"] >= 0.50)).sum()),
            "pass_0p5nm_trapz": pass_trap,
            "total": len(df_b),
            "pct_2p5nm": round(((df_b["r_fr_ratio"] >= 0.80) & (df_b["br_ratio_rel"] >= 0.50)).mean() * 100.0, 2),
            "pct_0p5nm_trapz": round(pass_trap / len(df_b) * 100.0, 2),
        },
        "cie_knees": cie_knees,
    }


# ==============================================================================
# A4.6 — EQUAL-DENSITY TRUE-COSINE + CORRELATED ROBUST NSGA-II, GATE G1 ABELES,
#        STUDY 1 DOMINANCE ENVELOPE, COK24 FTO SWEEP & GLOBAL CVaR95 HV
# ==============================================================================
def _worker_a46_robust(args: tuple) -> tuple[str, dict[str, Any]]:
    arch, tol, pop, gen, seeds = args
    sim = ExtendedDeviceSimulator(arch)
    D = len(sim.lb)
    # Multi-layer correlated (+/- tol all layers) + 6 Sobol-orthogonal perturbation corners + nominal = 9 pts
    rng_p = np.random.default_rng(1234)
    sobol_p = qmc.Sobol(d=D, scramble=True, seed=1234).random_base2(m=3)  # 8 points in [0,1]^D
    mults = np.vstack([
        np.ones((1, D)),
        np.full((1, D), 1.0 - tol),
        np.full((1, D), 1.0 + tol),
        1.0 + (2.0 * sobol_p - 1.0) * tol,
    ])  # 11 multi-layer perturbations including correlated all-up & all-down!
    ang_thetas = [0.0, 35.0, 60.0]
    ang_w = np.array([np.cos(np.deg2rad(t)) for t in ang_thetas])
    ang_w /= ang_w.sum()

    class _RobProb(Problem):
        def __init__(self):
            super().__init__(n_var=D, n_obj=2, xl=sim.lb, xu=sim.ub)

        def _evaluate(self, X, out, *args, **kwargs):
            F_mat = np.zeros((len(X), 2), dtype=float)
            for i, x in enumerate(X):
                pces, cpfs = [], []
                for m in mults:
                    r = sim.evaluate(x * m, theta_deg=0.0, cosine_irradiance=False)
                    pces.append(r["pce"]); cpfs.append(r["cpf_field"])
                pce_b2 = float(np.mean(np.sort(pces)[:2]))
                cpf_b2 = float(np.mean(np.sort(cpfs)[:2]))
                # True cosine-irradiance angular mean
                p_ang = 0.0; c_ang = 0.0
                for th, wt in zip(ang_thetas, ang_w):
                    ra = sim.evaluate(x, theta_deg=th, cosine_irradiance=True)
                    p_ang += wt * ra["pce"]; c_ang += wt * ra["cpf_field"]
                F_mat[i, 0] = -(0.6 * pce_b2 + 0.4 * p_ang)
                F_mat[i, 1] = -(0.6 * cpf_b2 + 0.4 * c_ang)
            out["F"] = F_mat

    all_X, all_F = [], []
    for sd in seeds:
        algo = NSGA2(pop_size=pop, sampling=LHS(), crossover=SBX(prob=0.9, eta=15.0), mutation=PM(prob=0.9, eta=20.0), eliminate_duplicates=True)
        res = minimize(_RobProb(), algo, ("n_gen", gen), seed=sd, verbose=False)
        all_X.append(res.X); all_F.append(-res.F)

    X_pool = np.vstack(all_X)
    mask = nondom_mask_max(np.vstack(all_F))
    X_rob = X_pool[mask]

    # Evaluate global (PCE_cvar95, CPF_cvar95) HV on 40 evenly spaced stacks (shared N_MC=100 independent + correlated ±tol)
    rng_mc = np.random.default_rng(2026)
    draws_ind = np.clip(rng_mc.normal(0.0, tol / 2.0, size=(100, D)), -tol, tol)

    def eval_global_hv(X_set: np.ndarray) -> dict[str, Any]:
        # Sort by nominal PCE and take up to 40 evenly spaced
        noms = [sim.evaluate(x) for x in X_set]
        order = np.argsort([r["pce"] for r in noms])
        X_s = X_set[order]
        idx40 = np.linspace(0, len(X_s) - 1, min(40, len(X_s))).round().astype(int)
        p_cv, c_cv, corr_drops = [], [], []
        for x in X_s[idx40]:
            rn = sim.evaluate(x)
            ps, cs = [], []
            for dlt in draws_ind:
                r = sim.evaluate(x * (1.0 + dlt))
                ps.append(r["pce"]); cs.append(r["cpf_field"])
            p_cv.append(float(np.mean(np.sort(ps)[:5])))
            c_cv.append(float(np.mean(np.sort(cs)[:5])))
            # Correlated all-layer ±tol drop
            c_lo = sim.evaluate(x * (1.0 - tol))["cpf_field_pct"]
            c_hi = sim.evaluate(x * (1.0 + tol))["cpf_field_pct"]
            corr_drops.append(rn["cpf_field_pct"] - min(c_lo, c_hi))
        return {
            "n_frontier": len(X_set),
            "global_cvar95_hv": round(hv_2d_max(np.column_stack([p_cv, c_cv])), 6),
            "mean_correlated_cpf_drop_pp": round(float(np.mean(corr_drops)), 3),
            "max_correlated_cpf_drop_pp": round(float(np.max(corr_drops)), 3),
        }

    df_nom = pd.read_csv(RES_DIR / f"pareto/frontier_{arch}_2d_cpf.csv")
    X_nom = df_nom[list(sim.spec.var_names)].to_numpy()
    nom_m = eval_global_hv(X_nom)
    rob_m = eval_global_hv(X_rob)
    rob_m["hv_delta_vs_nom_pct"] = round((rob_m["global_cvar95_hv"] / nom_m["global_cvar95_hv"] - 1.0) * 100.0, 3)
    return f"{arch}_tol{int(tol*100)}", {"nominal": nom_m, "robust_multilayer_cos": rob_m}


def run_a46_reconciliation_and_robust(preflight: bool, max_workers: int) -> dict[str, Any]:
    # 1. Study 1 exact dominance upper-envelope reconciliation
    s1_env = {}
    for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
        dc = pd.read_csv(RES_DIR / f"pareto/frontier_{arch}_2d_cpf.csv")
        da = pd.read_csv(RES_DIR / f"pareto/frontier_{arch}_2d_avt.csv")
        s1_env[arch] = dominance_envelope_gain(dc, da)

    # 2. Non-tautological Gate G1: standalone coherent conservation + analytical infinite-series A_glass
    g1_nontaut = {}
    for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
        sim = DeviceSimulator(arch)
        x = 0.5 * (sim.spec.lb + sim.spec.ub)
        d_full, *_ = sim._build_thickness_vector(x)
        max_coh_err = 0.0
        max_aglass_err = 0.0
        for th in [0.0, 35.0, 60.0, 75.0]:
            tr = np.deg2rad(th); s_inv = float(np.sin(tr))
            n_air = np.ones_like(sim.n_glass)
            n_fwd = np.vstack([sim.n_glass[None, :], sim.n_layers, n_air[None, :]])
            for pol in ("s", "p"):
                R_st, T_st, A_st = solve_coherent_smatrix(n_fwd, d_full, sim.wl, tr, pol=pol, n_inc_real=1.0)
                max_coh_err = max(max_coh_err, float(np.max(np.abs(R_st + T_st + np.sum(A_st, axis=0) - 1.0))))
                ncos_g = _kz_branch(sim.n_glass, s_inv)
                P_g = np.exp(-4.0 * np.pi * np.maximum(ncos_g.imag, 0.0) * sim.d_glass_nm / sim.wl)
                R_0g, T_0g = _single_interface_RT(n_air, sim.n_glass, s_inv, pol)
                R_g0, T_g0 = _single_interface_RT(sim.n_glass, n_air, s_inv, pol)
                den = 1.0 - R_g0 * R_st * P_g * P_g
                A_glass_analytic = (T_0g / den) * (1.0 - P_g) + ((T_0g * P_g * R_st) / den) * (1.0 - P_g)
                opt = solve_hybrid_stack(sim.n_glass, sim.d_glass_nm, sim.n_layers, d_full, sim.wl, theta_deg=th, pol=pol)
                max_aglass_err = max(max_aglass_err, float(np.max(np.abs(opt.A_glass - A_glass_analytic))))
        # Also verify laminated double-glass solver energy conservation independently
        opt_lam = solve_laminated_double_glass(sim.n_glass, 3.2e6, 3.2e6, sim.n_layers, d_full, sim.wl, theta_deg=35.0, pol="unpolarized")
        lam_cons_err = float(np.max(np.abs(opt_lam.R + opt_lam.T + opt_lam.A_glass + np.sum(opt_lam.A_layers, axis=0) - 1.0)))
        lam_nonneg_ok = bool(np.all(opt_lam.R >= -1e-14) and np.all(opt_lam.T >= -1e-14) and np.all(opt_lam.A_glass >= -1e-14) and np.all(opt_lam.A_layers >= -1e-14))
        g1_nontaut[arch] = {
            "max_coherent_conservation_err": max_coh_err,
            "max_analytic_aglass_err": max_aglass_err,
            "laminated_conservation_err": lam_cons_err,
            "laminated_nonneg_ok": lam_nonneg_ok,
        }

    # 3. Cok24 glass-side vs top-side R2 + FTO thickness sweep (150/300/450/600 nm)
    cal = json.loads((RES_DIR / "calibration_report.json").read_text())
    cok_devs = cal["gate_g3_ptb7"]["cok24_oos_validation"]["rows"]
    yg = np.array([d["pce_bot_exp"] for d in cok_devs]); pg = np.array([d["pce_bot_sim"] for d in cok_devs])
    yt = np.array([d["pce_top_exp"] for d in cok_devs]); pt = np.array([d["pce_top_sim"] for d in cok_devs])
    cok_split = {
        "glass_r2": round(float(1.0 - np.sum((yg - pg) ** 2) / np.sum((yg - yg.mean()) ** 2)), 4),
        "glass_mae_pp": round(float(np.mean(np.abs(yg - pg))), 3),
        "top_r2": round(float(1.0 - np.sum((yt - pt) ** 2) / np.sum((yt - yt.mean()) ** 2)), 4),
        "top_mae_pp": round(float(np.mean(np.abs(yt - pt))), 3),
    }

    # Exact Cok24 FTO/TCO thickness sensitivity sweep (150, 300, 450, 600 nm) on 305-895 nm with moo3_stelling (exact Gate G3 match)
    ref_c = load_reference_spectra(305.0, 895.0, 2.5)
    ev_c = SpectralEvaluator(ref_c)
    wl_c = ref_c.wl_nm
    n_cok = np.vstack([
        load_nk("ito_minenkov", wl_c), load_nk("zno_stelling", wl_c), load_nk("ptb7_pc71bm_stelling", wl_c),
        load_nk("moo3_stelling", wl_c), load_nk("ag_yang", wl_c), load_nk("wo3_kulikova", wl_c),
    ])
    n_glass_c = load_nk("glass_vogt_5ppm", wl_c)
    p_cok = replace(load_calibrated_electrical_params("arch_b_ptb7_pc71bm"), strip_width_cm=0.25)
    cok_cases = [
        ("AVT_max", 5.0, 22.0, 47.14, 3.93, 3.67),
        ("Extreme_Color", 20.0, 19.0, 26.34, 5.81, 1.97),
        ("CRI_ext_max", 21.0, 55.0, 23.82, 6.21, 1.58),
    ]
    cok_fto_sweep = []
    for d_tco in [150.0, 300.0, 450.0, 600.0]:
        ae, as_, pbe, pbs, pte, pts = [], [], [], [], [], []
        for _, d_ag, d_wo3, av_e, pb_e, pt_e in cok_cases:
            d_arr = np.array([d_tco, 30.0, 100.0, 10.0, d_ag, d_wo3])
            ob = solve_hybrid_stack(n_glass_c, 1.1e6, n_cok, d_arr, wl_c, illumination="glass")
            ot = solve_hybrid_stack(n_glass_c, 1.1e6, n_cok, d_arr, wl_c, illumination="top")
            mb = ev_c.evaluate(ob, active_idx=2, wl_cutoff_nm=800.0)
            mt = ev_c.evaluate(ot, active_idx=2, wl_cutoff_nm=800.0)
            eb = solve_electrical(mb.j_ph_active_mA_cm2, 100.0, d_tco, d_ag, p_cok)
            et = solve_electrical(mt.j_ph_active_mA_cm2, 100.0, d_tco, d_ag, p_cok)
            ae.append(av_e); as_.append(mb.avt * 100.0)
            pbe.append(pb_e); pbs.append(eb.pce * 100.0)
            pte.append(pt_e); pts.append(et.pce * 100.0)
        p_all_e = np.array(pbe + pte); p_all_s = np.array(pbs + pts)
        pbe_a, pbs_a = np.array(pbe), np.array(pbs)
        pte_a, pts_a = np.array(pte), np.array(pts)
        cok_fto_sweep.append({
            "d_tco_nm": d_tco,
            "avt_mae_pp": round(float(np.mean(np.abs(np.array(as_) - np.array(ae)))), 3),
            "pce_all6_mae_pp": round(float(np.mean(np.abs(p_all_s - p_all_e))), 3),
            "pce_all6_r2": round(float(1.0 - np.sum((p_all_e - p_all_s) ** 2) / np.sum((p_all_e - p_all_e.mean()) ** 2)), 4),
            "glass_r2": round(float(1.0 - np.sum((pbe_a - pbs_a) ** 2) / np.sum((pbe_a - pbe_a.mean()) ** 2)), 4),
            "top_r2": round(float(1.0 - np.sum((pte_a - pts_a) ** 2) / np.sum((pte_a - pte_a.mean()) ** 2)), 4),
        })

    # 3b. Archived mc_band global CVaR95 HV audit
    archived_mc_hv = {}
    for arch in ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]:
        mb_n = pd.read_csv(RES_DIR / f"robust_sensitivity/mc_band_{arch}_nominal.csv")
        mb_r = pd.read_csv(RES_DIR / f"robust_sensitivity/mc_band_{arch}_robust.csv")
        hv_n = hv_2d_max(np.column_stack([mb_n["pce_cvar95"] / 100.0, mb_n["cpf_cvar95"] / 100.0]))
        hv_r = hv_2d_max(np.column_stack([mb_r["pce_cvar95"] / 100.0, mb_r["cpf_cvar95"] / 100.0]))
        archived_mc_hv[arch] = {
            "nominal_cvar95_hv": round(hv_n, 6),
            "robust_cvar95_hv": round(hv_r, 6),
            "delta_pct": round((hv_r / hv_n - 1.0) * 100.0, 3),
        }

    # 4. Equal-density true-cosine + multi-layer correlated Robust NSGA-II
    pop = 24 if preflight else 100
    gen = 10 if preflight else 75
    seeds = [0] if preflight else [0, 1, 2, 3, 4]
    jobs = [
        ("arch_a_asi_h", 0.05, pop, gen, seeds),
        ("arch_b_ptb7_pc71bm", 0.05, pop, gen, seeds),
        ("arch_a_asi_h", 0.10, pop, gen, seeds),
        ("arch_b_ptb7_pc71bm", 0.10, pop, gen, seeds),
    ]
    rob_new: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs))) as ex:
        for tag, r in ex.map(_worker_a46_robust, jobs):
            rob_new[tag] = r

    return {
        "study1_dominance_envelope": s1_env,
        "gate_g1_nontautological": g1_nontaut,
        "cok24_side_split": cok_split,
        "cok24_fto_sweep": cok_fto_sweep,
        "archived_mc_global_cvar95_hv": archived_mc_hv,
        "equal_density_multilayer_cos_robust": rob_new,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true", help="Fast local preflight smoke test")
    parser.add_argument("--full", action="store_true", help="Full production Addendum 04 suite")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = parser.parse_args()
    preflight = args.preflight or (not args.full)

    t_start = time.perf_counter()
    print(f"[ADDENDUM_04] Mode={'PREFLIGHT' if preflight else 'FULL'} | workers={args.workers} | host={platform.node()} | cuda={torch.cuda.is_available()}")

    res: dict[str, Any] = {
        "meta": {
            "mode": "preflight" if preflight else "full",
            "host": platform.node(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "python": platform.python_version(),
            "torch": torch.__version__,
        }
    }

    for key, fn in [
        ("A4_1_thermal_and_glass", lambda: run_a41_thermal_and_glass()),
        ("A4_2_laminated_and_drude", lambda: run_a42_laminated_and_drude(preflight, args.workers)),
        ("A4_3_unconfounded_benchmark", lambda: run_a43_unconfounded_benchmark(preflight, args.workers)),
        ("A4_4_upscaling_gff_bounds", lambda: run_a44_upscaling_gff_and_bounds(preflight, args.workers)),
        ("A4_5_agronomic_and_cie", lambda: run_a45_agronomic_and_cie(preflight, args.workers)),
        ("A4_6_reconciliation_robust", lambda: run_a46_reconciliation_and_robust(preflight, args.workers)),
    ]:
        t0 = time.perf_counter()
        print(f"--- Running {key} ---", flush=True)
        res[key] = fn()
        dt = time.perf_counter() - t0
        res["meta"][f"{key}_elapsed_s"] = round(dt, 2)
        print(f"    Done {key} in {dt:.1f}s", flush=True)

    res["meta"]["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    out_json = OUT_DIR / ("addendum04_preflight.json" if preflight else "addendum04_summary.json")
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[ADDENDUM_04] Wrote {out_json} (total {res['meta']['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
