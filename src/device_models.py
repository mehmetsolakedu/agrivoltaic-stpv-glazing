"""
Single-source-of-truth device wrappers for Architecture A (a-Si:H p-i-n + ZnO/Ag/TiO2 DMD)
and Architecture B (PTB7:PC71BM inverted ST-OSC + MoO3/Ag/TiO2 DMD).

Loads locked calibrated electrical parameters from results/calibrated_params.json and
zero-extrapolation CC0 optical datasets on 305-1600 nm (2.5 nm flux-conserving grid).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .data_loader import load_nk, load_reference_spectra
from .electrical import ElectricalParams, solve_electrical
from .metrics import SpectralEvaluator
from .tmm_hybrid import solve_hybrid_stack

ROOT = Path(__file__).resolve().parents[1]
CAL_PARAMS_PATH = ROOT / "results" / "calibrated_params.json"


@dataclass(frozen=True)
class ArchitectureSpec:
    arch_id: str
    display_name: str
    var_names: tuple[str, ...]
    lb: np.ndarray
    ub: np.ndarray
    active_layer_idx: int
    wl_cutoff_nm: float
    p_dead_nm: float = 0.0
    n_dead_nm: float = 0.0


ARCH_A_SPEC = ArchitectureSpec(
    arch_id="arch_a_asi_h",
    display_name="a-Si:H p-i-n + ZnO/Ag/TiO2 DMD",
    var_names=("d_ITO", "d_i_aSiH", "d_ZnO", "d_Ag", "d_TiO2"),
    lb=np.array([80.0, 40.0, 15.0, 7.0, 15.0], dtype=float),
    ub=np.array([160.0, 220.0, 70.0, 18.0, 90.0], dtype=float),
    active_layer_idx=2,   # [ITO, p-dead, i-active, n-dead, ZnO, Ag, TiO2]
    wl_cutoff_nm=750.0,
    p_dead_nm=5.0,
    n_dead_nm=15.0,
)

ARCH_B_SPEC = ArchitectureSpec(
    arch_id="arch_b_ptb7_pc71bm",
    display_name="PTB7:PC71BM + MoO3/Ag/TiO2 DMD",
    var_names=("d_ITO", "d_ZnO", "d_PTB7", "d_MoO3", "d_Ag", "d_TiO2"),
    lb=np.array([80.0, 20.0, 40.0, 5.0, 7.0, 15.0], dtype=float),
    ub=np.array([160.0, 60.0, 160.0, 25.0, 18.0, 90.0], dtype=float),
    active_layer_idx=2,   # [ITO, ZnO, PTB7:PC71BM, MoO3, Ag, TiO2]
    wl_cutoff_nm=800.0,
)


def load_calibrated_electrical_params(arch_id: str) -> ElectricalParams:
    raw = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
    return ElectricalParams(**raw[arch_id])


class DeviceSimulator:
    """Fast coupled hybrid optical + electrical simulator for Arch A or Arch B."""

    def __init__(
        self,
        arch_id: str,
        wl_min: float = 305.0,
        wl_max: float = 1600.0,
        wl_step: float = 2.5,
        glass_key: str = "glass_vogt_5ppm",
        ito_key: str = "ito_minenkov",
        zno_key: str = "zno_stelling",
        moo3_key: str = "moo3_lajaunie_alpha",
        ag_key: str = "ag_yang",
        outer_key: str = "tio2_siefke",
        p_dead_nm: float | None = None,
        n_dead_nm: float | None = None,
        d_glass_nm: float = 1.1e6,
    ) -> None:
        self.arch_id = arch_id
        self.spec = ARCH_A_SPEC if arch_id == "arch_a_asi_h" else ARCH_B_SPEC
        self.elec_params = load_calibrated_electrical_params(arch_id)
        self.d_glass_nm = d_glass_nm
        self.p_dead_nm = self.spec.p_dead_nm if p_dead_nm is None else p_dead_nm
        self.n_dead_nm = self.spec.n_dead_nm if n_dead_nm is None else n_dead_nm

        self.ref = load_reference_spectra(wl_min, wl_max, wl_step)
        self.wl = self.ref.wl_nm
        self.evaluator = SpectralEvaluator(self.ref)

        self.n_glass = load_nk(glass_key, self.wl)
        n_ito = load_nk(ito_key, self.wl)
        n_zno = load_nk(zno_key, self.wl)
        n_ag = load_nk(ag_key, self.wl)
        n_outer = load_nk(outer_key, self.wl)

        if arch_id == "arch_a_asi_h":
            n_asi = load_nk("asi_h_franta", self.wl)
            self.n_layers = np.vstack([n_ito, n_asi, n_asi, n_asi, n_zno, n_ag, n_outer])
        elif arch_id == "arch_b_ptb7_pc71bm":
            n_ptb7 = load_nk("ptb7_pc71bm_stelling", self.wl)
            n_moo3 = load_nk(moo3_key, self.wl)
            self.n_layers = np.vstack([n_ito, n_zno, n_ptb7, n_moo3, n_ag, n_outer])
        else:
            raise ValueError(f"Unknown arch_id: {arch_id}")

    def _build_thickness_vector(self, x: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        """Map design vector x -> (full thin-layer thickness array, d_act, d_ito, d_ag)."""
        if self.arch_id == "arch_a_asi_h":
            d_ito, d_i, d_zno, d_ag, d_outer = [float(v) for v in x]
            d_full = np.array([d_ito, self.p_dead_nm, d_i, self.n_dead_nm, d_zno, d_ag, d_outer], dtype=float)
            return d_full, d_i, d_ito, d_ag
        else:
            d_ito, d_zno, d_ptb7, d_moo3, d_ag, d_outer = [float(v) for v in x]
            d_full = np.array([d_ito, d_zno, d_ptb7, d_moo3, d_ag, d_outer], dtype=float)
            return d_full, d_ptb7, d_ito, d_ag

    def evaluate(
        self,
        x: np.ndarray,
        theta_deg: float = 0.0,
        illumination: str = "glass",
        return_spectra: bool = False,
    ) -> dict[str, Any]:
        d_full, d_act, d_ito, d_ag = self._build_thickness_vector(x)
        opt = solve_hybrid_stack(
            self.n_glass, self.d_glass_nm, self.n_layers, d_full, self.wl,
            theta_deg=theta_deg, illumination=illumination, pol="unpolarized",
        )
        met = self.evaluator.evaluate(opt, self.spec.active_layer_idx, self.spec.wl_cutoff_nm)
        # Note: for oblique incidence theta_deg, incident projected power density scales with cos(theta),
        # so PCE_eff(theta) = P_mpp(theta) / (P_AM15G * cos(theta)) (intrinsic angular conversion efficiency)
        # while J_ph_opt at oblique angle reflects exact Fresnel + interference transmission at theta!
        el = solve_electrical(met.j_ph_active_mA_cm2, d_act, d_ito, d_ag, self.elec_params)

        out: dict[str, Any] = {
            "pce": el.pce,
            "pce_pct": el.pce * 100.0,
            "avt": met.avt,
            "avt_pct": met.avt * 100.0,
            "avt_energy_pct": met.avt_energy * 100.0,
            "cpf_field": met.cpf_field,
            "cpf_field_pct": met.cpf_field * 100.0,
            "cpf_chamber_pct": met.cpf_chamber * 100.0,
            "cpf_lettuce_pct": met.cpf_lettuce * 100.0,
            "t_par": met.t_par,
            "t_par_pct": met.t_par * 100.0,
            "r_nir": met.r_nir,
            "r_nir_pct": met.r_nir * 100.0,
            "t_nir_pct": met.t_nir * 100.0,
            "a_nir_pct": met.a_nir * 100.0,
            "br_ratio": met.br_ratio,
            "br_ratio_rel": met.br_ratio_rel,
            "r_fr_ratio": met.r_fr_ratio,
            "cie_x": met.cie_x,
            "cie_y": met.cie_y,
            "lue_avt_pct": el.pce * met.avt * 100.0,
            "lue_cpf_pct": el.pce * met.cpf_field * 100.0,
            "lue_par_pct": el.pce * met.t_par * 100.0,
            "voc_V": el.v_oc_V,
            "jsc_mA_cm2": el.j_sc_mA_cm2,
            "ff": el.ff,
            "r_s_ohm_cm2": el.r_s_ohm_cm2,
            "r_sh_ag_ohm_sq": el.r_sh_metal_ohm_sq,
            "j_ph_active_mA_cm2": met.j_ph_active_mA_cm2,
            "j_ph_parasitic_mA_cm2": met.j_ph_parasitic_mA_cm2,
        }
        if return_spectra:
            out["wl_nm"] = self.wl
            out["R"] = opt.R
            out["T"] = opt.T
            out["A_glass"] = opt.A_glass
            out["A_layers"] = opt.A_layers
            out["A_active"] = opt.A_layers[self.spec.active_layer_idx]
        return out

    def evaluate_fast_objectives(self, x: np.ndarray, theta_deg: float = 0.0) -> tuple[float, float, float, float, float]:
        """Minimal-overhead evaluation returning (pce, avt, cpf_field, t_par, r_nir) in [0, 1]."""
        d_full, d_act, d_ito, d_ag = self._build_thickness_vector(x)
        opt = solve_hybrid_stack(
            self.n_glass, self.d_glass_nm, self.n_layers, d_full, self.wl,
            theta_deg=theta_deg, illumination="glass", pol="unpolarized",
        )
        met = self.evaluator.evaluate(opt, self.spec.active_layer_idx, self.spec.wl_cutoff_nm)
        el = solve_electrical(met.j_ph_active_mA_cm2, d_act, d_ito, d_ag, self.elec_params)
        return el.pce, met.avt, met.cpf_field, met.t_par, met.r_nir
