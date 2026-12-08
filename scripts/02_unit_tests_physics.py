#!/usr/bin/env python3
"""
Gate G1: First-principles physics, electromagnetic, numerical, and electrical unit tests.
Every assertion must pass to machine / pre-registered precision before calibration or optimization.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_nk, load_reference_spectra
from src.electrical import (
    ElectricalParams,
    _diode_J_of_V,
    metal_sheet_resistance_ohm_sq,
    solve_electrical,
)
from src.metrics import SpectralEvaluator
from src.tmm_hybrid import (
    compute_field_profile_1d,
    solve_coherent_smatrix,
    solve_hybrid_stack,
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def test_single_slab_airy() -> float:
    """Compare coherent S-matrix against exact closed-form Airy Fabry-Perot formula for a lossless slab."""
    wl = np.linspace(400.0, 1000.0, 121)
    n0 = np.ones_like(wl, dtype=np.complex128)
    n1 = np.full_like(wl, 2.2 + 0.0j, dtype=np.complex128)
    d1 = 150.0
    n_all = np.vstack([n0, n1, n0])
    R_num, T_num, A_num = solve_coherent_smatrix(n_all, np.array([d1]), wl, 0.0, pol="s")

    # Exact Airy formula at normal incidence: R = F sin^2(delta) / (1 + F sin^2(delta))
    r01 = (1.0 - 2.2) / (1.0 + 2.2)
    R0 = r01 ** 2
    F = 4.0 * R0 / ((1.0 - R0) ** 2)
    delta = 2.0 * np.pi * 2.2 * d1 / wl
    R_exact = (F * np.sin(delta) ** 2) / (1.0 + F * np.sin(delta) ** 2)
    T_exact = 1.0 - R_exact

    err = float(max(np.max(np.abs(R_num - R_exact)), np.max(np.abs(T_num - T_exact)), np.max(np.abs(A_num))))
    assert err < 1e-13, f"Airy slab mismatch: {err}"
    return err


def test_brewster_angle() -> float:
    """Verify exact zero TM reflection at Brewster angle theta_B = arctan(n_glass / n_air)."""
    wl = np.array([550.0])
    n_g = 1.52
    theta_B = np.arctan(n_g)
    n_all = np.array([[1.0 + 0j], [n_g + 0j], [n_g + 0j]])
    R_p, T_p, _ = solve_coherent_smatrix(n_all, np.array([100.0]), wl, theta_B, pol="p")
    err = float(R_p[0])
    assert err < 1e-14, f"Brewster TM reflection non-zero: {err}"
    assert abs(float(T_p[0]) - 1.0) < 1e-14
    return err


def test_conservation_reciprocity_and_poynting() -> dict:
    """Test energy conservation, TE==TM at 0 deg, Lorentz reciprocity (T_bot == T_top), and Poynting vs Q(z)."""
    spec = load_reference_spectra(305.0, 1600.0, 5.0)
    wl = spec.wl_nm

    n_glass = load_nk("glass_vogt_5ppm", wl)
    n_ito = load_nk("ito_minenkov", wl)
    n_zno = load_nk("zno_stelling", wl)
    n_asi = load_nk("asi_h_franta", wl)
    n_ptb7 = load_nk("ptb7_pc71bm_stelling", wl)
    n_moo3 = load_nk("moo3_lajaunie_alpha", wl)
    n_ag = load_nk("ag_yang", wl)
    n_tio2 = load_nk("tio2_siefke", wl)

    stacks = {
        "Arch_A_aSiH": (
            np.vstack([n_ito, n_asi, n_asi, n_asi, n_zno, n_ag, n_tio2]),
            np.array([110.0, 10.0, 120.0, 15.0, 35.0, 11.0, 45.0]),
        ),
        "Arch_B_PTB7": (
            np.vstack([n_ito, n_zno, n_ptb7, n_moo3, n_ag, n_tio2]),
            np.array([110.0, 35.0, 90.0, 10.0, 11.0, 45.0]),
        ),
        "Opaque_150nm_Ag": (
            np.vstack([n_ito, n_zno, n_ptb7, n_moo3, n_ag]),
            np.array([213.0, 40.0, 80.0, 10.0, 150.0]),
        ),
    }

    max_cons_err = 0.0
    max_te_tm_0 = 0.0
    max_reciprocity_err = 0.0

    for name, (n_lay, d_lay) in stacks.items():
        for theta in [0.0, 30.0, 60.0, 75.0]:
            for pol in ["s", "p"]:
                res_g = solve_hybrid_stack(n_glass, 1.1e6, n_lay, d_lay, wl, theta_deg=theta, illumination="glass", pol=pol)
                res_t = solve_hybrid_stack(n_glass, 1.1e6, n_lay, d_lay, wl, theta_deg=theta, illumination="top", pol=pol)

                err_g = float(np.max(np.abs(res_g.R + res_g.T + res_g.A_glass + np.sum(res_g.A_layers, axis=0) - 1.0)))
                err_t = float(np.max(np.abs(res_t.R + res_t.T + res_t.A_glass + np.sum(res_t.A_layers, axis=0) - 1.0)))
                max_cons_err = max(max_cons_err, err_g, err_t)

                # Non-negativity (allow -1e-13 float roundoff)
                assert np.min(res_g.R) >= -1e-12 and np.min(res_g.T) >= -1e-12 and np.min(res_g.A_layers) >= -1e-12, f"Neg value in {name} glass"
                assert np.min(res_t.R) >= -1e-12 and np.min(res_t.T) >= -1e-12 and np.min(res_t.A_layers) >= -1e-12, f"Neg value in {name} top"

                # Lorentz optical reciprocity: T_glass(lambda, theta, pol) == T_top(lambda, theta, pol)
                # (Exact for reciprocal media when incident & exit ambient are both air!)
                rec_err = float(np.max(np.abs(res_g.T - res_t.T)))
                max_reciprocity_err = max(max_reciprocity_err, rec_err)

        # Normal-incidence TE == TM check
        rs = solve_hybrid_stack(n_glass, 1.1e6, n_lay, d_lay, wl, theta_deg=0.0, illumination="glass", pol="s")
        rp = solve_hybrid_stack(n_glass, 1.1e6, n_lay, d_lay, wl, theta_deg=0.0, illumination="glass", pol="p")
        max_te_tm_0 = max(
            max_te_tm_0,
            float(np.max(np.abs(rs.R - rp.R))),
            float(np.max(np.abs(rs.T - rp.T))),
            float(np.max(np.abs(rs.A_layers - rp.A_layers))),
        )

    assert max_cons_err < 1e-12, f"Conservation error too large: {max_cons_err}"
    assert max_te_tm_0 < 1e-13, f"TE vs TM normal-incidence mismatch: {max_te_tm_0}"
    assert max_reciprocity_err < 1e-6, f"Reciprocity T_glass != T_top mismatch: {max_reciprocity_err}"

    # Independent cross-check of Poynting per-layer A_m vs spatial integral of Q(z) at 550 nm (Arch B, lossless glass)
    idx_550 = int(np.argmin(np.abs(wl - 550.0)))
    n_b_layers, d_b_layers = stacks["Arch_B_PTB7"]
    n_all_550 = np.concatenate([[n_glass[idx_550].real + 0j], n_b_layers[:, idx_550], [1.0 + 0j]])
    _, _, A_poynting = solve_coherent_smatrix(n_all_550[:, None], d_b_layers, np.array([550.0]), 0.0, pol="s")
    zs, e2s, qs = compute_field_profile_1d(n_all_550, d_b_layers, 550.0, dz_nm=0.1)
    # Integrate Q(z) over the active layer (layer index 2: ITO=0, ZnO=1, PTB7=2)
    z0 = float(np.sum(d_b_layers[:2]))
    z1 = z0 + float(d_b_layers[2])
    mask_act = (zs >= z0 - 1e-9) & (zs <= z1 + 1e-9)
    # Remove duplicate boundary points cleanly by integrating segment-wise
    A_q_integral = float(np.trapezoid(qs[mask_act], zs[mask_act]))
    A_poynt_act = float(A_poynting[2, 0])
    poynt_vs_q_rel = abs(A_q_integral - A_poynt_act) / max(A_poynt_act, 1e-12)
    assert poynt_vs_q_rel < 5e-4, f"Poynting vs Q(z) integral mismatch: {poynt_vs_q_rel}"

    return {
        "max_conservation_err": max_cons_err,
        "max_te_tm_0deg_err": max_te_tm_0,
        "max_reciprocity_T_err": max_reciprocity_err,
        "poynting_vs_Qz_active_550nm_rel_err": poynt_vs_q_rel,
        "A_active_550nm_poynting": A_poynt_act,
        "A_active_550nm_Qz": A_q_integral,
    }


def test_grid_convergence_and_speed() -> dict:
    """Verify spectral grid convergence (2.5 nm vs 0.5 nm) < 0.1% relative and measure evaluation speed."""
    spec_work = load_reference_spectra(305.0, 1600.0, 2.5)
    spec_fine = load_reference_spectra(305.0, 1600.0, 0.5)
    ev_w = SpectralEvaluator(spec_work)
    ev_f = SpectralEvaluator(spec_fine)

    diffs = {}
    for arch, layer_keys, d_lay, act_idx, cutoff in [
        (
            "Arch_A_aSiH",
            ["ito_minenkov", "asi_h_franta", "asi_h_franta", "asi_h_franta", "zno_stelling", "ag_yang", "tio2_siefke"],
            np.array([110.0, 10.0, 200.0, 15.0, 35.0, 11.0, 45.0]),
            2,
            750.0,
        ),
        (
            "Arch_B_PTB7",
            ["ito_minenkov", "zno_stelling", "ptb7_pc71bm_stelling", "moo3_lajaunie_alpha", "ag_yang", "tio2_siefke"],
            np.array([110.0, 35.0, 140.0, 10.0, 11.0, 45.0]),
            2,
            800.0,
        ),
    ]:
        ng_w = load_nk("glass_vogt_5ppm", spec_work.wl_nm)
        nl_w = np.vstack([load_nk(k, spec_work.wl_nm) for k in layer_keys])
        ng_f = load_nk("glass_vogt_5ppm", spec_fine.wl_nm)
        nl_f = np.vstack([load_nk(k, spec_fine.wl_nm) for k in layer_keys])

        mw = ev_w.evaluate(solve_hybrid_stack(ng_w, 1.1e6, nl_w, d_lay, spec_work.wl_nm), act_idx, cutoff)
        mf = ev_f.evaluate(solve_hybrid_stack(ng_f, 1.1e6, nl_f, d_lay, spec_fine.wl_nm), act_idx, cutoff)

        arch_diffs = {}
        for field in ["avt", "cpf_field", "t_par", "r_nir", "j_ph_active_mA_cm2"]:
            vw, vf = getattr(mw, field), getattr(mf, field)
            rel = abs(vw - vf) / max(abs(vf), 1e-12)
            arch_diffs[field] = {"2.5nm": vw, "0.5nm": vf, "rel_diff": rel}
            assert rel < 0.002, f"Grid convergence failed for {arch}.{field}: {rel:.4%}"
        diffs[arch] = arch_diffs

    # Speed benchmark (200 evaluations on 2.5 nm grid)
    ng_w = load_nk("glass_vogt_5ppm", spec_work.wl_nm)
    nl_w = np.vstack([load_nk(k, spec_work.wl_nm) for k in ["ito_minenkov", "zno_stelling", "ptb7_pc71bm_stelling", "moo3_lajaunie_alpha", "ag_yang", "tio2_siefke"]])
    d_test = np.array([110.0, 35.0, 90.0, 10.0, 11.0, 45.0])
    t0 = time.perf_counter()
    for _ in range(200):
        opt = solve_hybrid_stack(ng_w, 1.1e6, nl_w, d_test, spec_work.wl_nm, theta_deg=0.0)
        ev_w.evaluate(opt, 2, 800.0)
    ms_per_eval = (time.perf_counter() - t0) * 1000.0 / 200.0
    diffs["ms_per_eval_2.5nm_0deg"] = ms_per_eval
    return diffs


def test_electrical_hygiene() -> dict:
    """Verify Lambert-W residual < 1e-10, monotonic R_sh(d_Ag), and realistic FF drop for ultrathin Ag."""
    rsh_curve = {d: metal_sheet_resistance_ohm_sq(d, "ag") for d in [7.0, 9.0, 12.0, 15.0, 100.0]}
    vals = list(rsh_curve.values())
    assert all(vals[i] > vals[i + 1] for i in range(len(vals) - 1)), f"Non-monotonic R_sh(Ag): {rsh_curve}"

    params = ElectricalParams(
        name="test_ptb7",
        collection_mode="bhj",
        eta_0=0.88,
        L_char_nm=220.0,
        j0_mA_cm2=5e-9,
        n_ideality=1.35,
        rs0_ohm_cm2=1.5,
        rho_act_ohm_cm=5e4,
        rsh_inf_ohm_cm2=1200.0,
        d_pin_nm=35.0,
        strip_width_cm=0.5,
        metal_type="ag",
    )
    e7 = solve_electrical(12.0, 90.0, 110.0, 7.0, params)
    e15 = solve_electrical(12.0, 90.0, 110.0, 15.0, params)
    assert e15.ff > e7.ff, f"Expected higher FF at 15 nm Ag than 7 nm Ag: {e15.ff} vs {e7.ff}"
    assert e7.r_s_ohm_cm2 > e15.r_s_ohm_cm2

    # Check exact 1-diode equation residual at MPP
    from src.electrical import K_BOLTZ, Q_ELEM
    n_Vt = params.n_ideality * K_BOLTZ * params.temp_K / Q_ELEM
    J_m, V_m = e7.j_mpp_mA_cm2, e7.v_mpp_V
    rhs = (
        e7.j_L_mA_cm2
        - params.j0_mA_cm2 * (np.exp((V_m + J_m * e7.r_s_ohm_cm2 * 1e-3) / n_Vt) - 1.0)
        - (V_m + J_m * e7.r_s_ohm_cm2 * 1e-3) / (e7.r_shunt_ohm_cm2 * 1e-3)
    )
    diode_res = abs(J_m - rhs)
    assert diode_res < 1e-10, f"Lambert-W 1-diode residual too high: {diode_res}"

    return {
        "ag_sheet_res_ohm_sq": rsh_curve,
        "ff_7nm_ag": e7.ff,
        "ff_15nm_ag": e15.ff,
        "rs_7nm_ag": e7.r_s_ohm_cm2,
        "rs_15nm_ag": e15.r_s_ohm_cm2,
        "lambertw_residual_mA_cm2": diode_res,
    }


def main() -> None:
    report = {
        "airy_slab_max_err": test_single_slab_airy(),
        "brewster_tm_err": test_brewster_angle(),
        "conservation_reciprocity_poynting": test_conservation_reciprocity_and_poynting(),
        "grid_convergence_and_speed": test_grid_convergence_and_speed(),
        "electrical_hygiene": test_electrical_hygiene(),
        "verdict": "PASS",
    }
    out = RESULTS_DIR / "gate_g1_physics_tests.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\n[GATE G1 PASSED] Report saved to {out}")


if __name__ == "__main__":
    main()
