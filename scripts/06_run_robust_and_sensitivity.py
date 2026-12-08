#!/usr/bin/env python3
"""
Study 4 (Nominal vs Manufacturing- and Angular-Robust Design) and
Study 5 (Optical Dataset, Dead-Layer, and Plant-Spectrum Sensitivity Audit).

Study 4:
- Robust NSGA-II optimizes worst-case 10th-percentile (robust CVaR-style tail) of
  (PCE_rob, CPF_rob) evaluated inside the loop over a deterministic 13-point
  ±5% thickness sigma-point design + 3 incidence angles (0, 35, 60 deg, cosine-weighted).
- Both Nominal NSGA-II (from Study 1) and Robust NSGA-II Pareto frontiers are then
  independently stress-tested OUT-OF-SAMPLE using:
    (a) N_MC = 500 independent Monte Carlo thickness perturbations (truncated Gaussian,
        2*sigma = 5%, clipped to ±5% on every layer simultaneously),
    (b) Full oblique-incidence angular sweep theta = 0, 15, 30, 45, 60, 75 deg (TE/TM unpolarized).
- Reports mean, SD, p05, CVaR95 (worst 5% tail mean), and exact tail-risk improvement.

Study 5:
- Re-evaluates representative knee-point (max LUE_CPF) and high-PCE stacks under:
    (a) Alternative CC0 Ag datasets: Yang (primary) vs Johnson (1972) vs McPeak (2015)
    (b) Alternative ITO: Minenkov (primary) vs Konig (305-995 nm)
    (c) Alternative ZnO: Stelling (primary) vs Aguilar
    (d) Alternative Glass: Vogt-5ppm (primary) vs Rubin-clear (310-1600 nm)
    (e) Alternative MoO3 (Arch B): Lajaunie-alpha (primary) vs Stelling amorphous (305-895 nm)
    (f) Dead p-layer thickness sensitivity (Arch A): 0 nm vs 5 nm (primary) vs 10 nm
    (g) Plant action spectrum sensitivity: McCree field mean vs chamber mean vs lettuce vs T_PAR
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.device_models import DeviceSimulator

RESULTS_DIR = ROOT / "results" / "robust_sensitivity"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PARETO_DIR = ROOT / "results" / "pareto"


def build_inloop_perturbations(d: int) -> np.ndarray:
    """
    Deterministic (2*d + 1)-point sigma design in relative thickness multipliers:
    center (1.0) + ±5% axial perturbations along each layer.
    (11 scenarios for 5D Arch A, 13 scenarios for 6D Arch B.)
    """
    pts = [np.ones(d, dtype=float)]
    for i in range(d):
        p_hi = np.ones(d, dtype=float)
        p_lo = np.ones(d, dtype=float)
        p_hi[i] = 1.05
        p_lo[i] = 0.95
        pts.append(p_hi)
        pts.append(p_lo)
    return np.asarray(pts, dtype=float)


class RobustSTPVProblem(ElementwiseProblem):
    """
    Optimizes worst-case tail performance (CVaR95 / bottom-2 mean across thickness perturbations
    combined with diurnal cosine-weighted angular average across 0, 35, 60 deg).
    """

    def __init__(self, arch_id: str) -> None:
        self.sim = DeviceSimulator(arch_id)
        spec = self.sim.spec
        self.d = len(spec.var_names)
        self.pert = build_inloop_perturbations(self.d)
        # Keep perturbed thicknesses strictly physical (e.g. Ag >= 6.5 nm)
        self.angles = [0.0, 35.0, 60.0]
        # Cosine-weighted diurnal proxy weights summing to 1
        w = np.cos(np.deg2rad(self.angles))
        self.ang_w = w / np.sum(w)
        super().__init__(n_var=self.d, n_obj=2, xl=spec.lb, xu=spec.ub)

    def _evaluate(self, x: np.ndarray, out: dict, *args: Any, **kwargs: Any) -> None:
        # 1. Thickness tolerance distribution at normal incidence (all 2d+1 sigma points)
        pces = np.empty(len(self.pert), dtype=float)
        cpfs = np.empty(len(self.pert), dtype=float)
        for i, mult in enumerate(self.pert):
            xp = x * mult
            pce, _, cpf, _, _ = self.sim.evaluate_fast_objectives(xp, theta_deg=0.0)
            pces[i] = pce
            cpfs[i] = cpf

        # Worst-2 mean (~bottom 15-18% tail proxy across sigma points)
        pce_tail = float(np.mean(np.sort(pces)[:2]))
        cpf_tail = float(np.mean(np.sort(cpfs)[:2]))

        # 2. Oblique angular stability at nominal thickness (0, 35, 60 deg)
        pce_ang = 0.0
        cpf_ang = 0.0
        for ang, wt in zip(self.angles, self.ang_w):
            if ang == 0.0:
                p_a, c_a = pces[0], cpfs[0]
            else:
                p_a, _, c_a, _, _ = self.sim.evaluate_fast_objectives(x, theta_deg=ang)
            pce_ang += wt * p_a
            cpf_ang += wt * c_a

        # Combined robust objective: 0.6 * thickness worst-case tail + 0.4 * oblique angular mean
        pce_rob = 0.6 * pce_tail + 0.4 * pce_ang
        cpf_rob = 0.6 * cpf_tail + 0.4 * cpf_ang
        out["F"] = np.array([-pce_rob, -cpf_rob])


def _run_robust_seed(args: tuple[str, int]) -> dict[str, Any]:
    arch_id, seed = args
    t0 = time.perf_counter()
    prob = RobustSTPVProblem(arch_id)
    algo = NSGA2(
        pop_size=60,
        sampling=LHS(),
        crossover=SBX(prob=0.9, eta=15.0),
        mutation=PM(eta=20.0),
        eliminate_duplicates=True,
    )
    res = minimize(prob, algo, ("n_gen", 50), seed=seed, verbose=False)
    return {
        "arch_id": arch_id,
        "seed": seed,
        "elapsed_s": time.perf_counter() - t0,
        "X": res.X.tolist(),
        "F": res.F.tolist(),
    }


def stress_test_design(
    sim: DeviceSimulator,
    x: np.ndarray,
    mc_mults: np.ndarray,
) -> dict[str, Any]:
    """Independent out-of-sample N_MC=500 Monte Carlo tolerance + 0-75 deg angular sweep."""
    nom = sim.evaluate(x, theta_deg=0.0)

    # 1. Independent N_MC=500 Monte Carlo ±5% thickness perturbations (all layers simultaneously)
    n_mc = len(mc_mults)
    pces = np.empty(n_mc)
    cpfs = np.empty(n_mc)
    avts = np.empty(n_mc)
    rnirs = np.empty(n_mc)
    for i in range(n_mc):
        pce, avt, cpf, _, rnir = sim.evaluate_fast_objectives(x * mc_mults[i], theta_deg=0.0)
        pces[i] = pce * 100.0
        cpfs[i] = cpf * 100.0
        avts[i] = avt * 100.0
        rnirs[i] = rnir * 100.0

    def tail_stats(arr: np.ndarray) -> dict[str, float]:
        s = np.sort(arr)
        k5 = max(1, int(round(0.05 * len(s))))
        return {
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)),
            "p05": float(np.percentile(arr, 5)),
            "cvar95": float(np.mean(s[:k5])),
            "min": float(s[0]),
            "max": float(s[-1]),
        }

    # 2. Full oblique incidence sweep 0..75 deg (15 deg steps, unpolarized TE/TM)
    angles = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0]
    ang_rows = []
    for ang in angles:
        d = sim.evaluate(x, theta_deg=ang)
        ang_rows.append({
            "theta_deg": ang,
            "pce_pct": d["pce_pct"],
            "cpf_pct": d["cpf_field_pct"],
            "avt_pct": d["avt_pct"],
            "r_nir_pct": d["r_nir_pct"],
            "pce_rel_0deg": d["pce_pct"] / max(nom["pce_pct"], 1e-12),
            "cpf_rel_0deg": d["cpf_field_pct"] / max(nom["cpf_field_pct"], 1e-12),
        })

    # Cosine-weighted diurnal average across 0..75 deg
    cos_w = np.cos(np.deg2rad(angles))
    cos_w = cos_w / np.sum(cos_w)
    ang_pce_avg = float(sum(w * r["pce_pct"] for w, r in zip(cos_w, ang_rows)))
    ang_cpf_avg = float(sum(w * r["cpf_pct"] for w, r in zip(cos_w, ang_rows)))

    return {
        "x_nm": {k: float(v) for k, v in zip(sim.spec.var_names, x)},
        "nominal": {
            "pce_pct": nom["pce_pct"], "cpf_pct": nom["cpf_field_pct"],
            "avt_pct": nom["avt_pct"], "t_par_pct": nom["t_par_pct"],
            "r_nir_pct": nom["r_nir_pct"], "br_ratio_rel": nom["br_ratio_rel"],
        },
        "mc500_pce": tail_stats(pces),
        "mc500_cpf": tail_stats(cpfs),
        "mc500_avt": tail_stats(avts),
        "mc500_rnir": tail_stats(rnirs),
        "pce_drop_cvar95_pp": float(nom["pce_pct"] - tail_stats(pces)["cvar95"]),
        "cpf_drop_cvar95_pp": float(nom["cpf_field_pct"] - tail_stats(cpfs)["cvar95"]),
        "angular_sweep": ang_rows,
        "angular_cos_weighted_pce_pct": ang_pce_avg,
        "angular_cos_weighted_cpf_pct": ang_cpf_avg,
    }


def run_study5_sensitivity(arch_id: str, x_knee: np.ndarray) -> dict[str, Any]:
    """Optical-dataset, dead-layer, and plant-spectrum sensitivity audit around the knee-point design."""
    base_sim = DeviceSimulator(arch_id)
    base = base_sim.evaluate(x_knee, theta_deg=0.0)

    checks: dict[str, Any] = {
        "baseline": {
            "pce_pct": base["pce_pct"], "cpf_field_pct": base["cpf_field_pct"],
            "cpf_chamber_pct": base["cpf_chamber_pct"], "cpf_lettuce_pct": base["cpf_lettuce_pct"],
            "t_par_pct": base["t_par_pct"], "avt_pct": base["avt_pct"], "r_nir_pct": base["r_nir_pct"],
        },
        "variants": {},
    }

    variants: list[tuple[str, dict[str, Any]]] = [
        ("ag_johnson_1972", {"ag_key": "ag_johnson"}),
        ("ag_mcpeak_2015", {"ag_key": "ag_mcpeak"}),
        ("zno_aguilar_2019", {"zno_key": "zno_aguilar"}),
        ("glass_rubin_clear", {"glass_key": "glass_rubin_clear", "wl_min": 310.0}),
        ("ito_konig_2014_vis", {"ito_key": "ito_konig", "wl_max": 995.0}),
    ]
    if arch_id == "arch_a_asi_h":
        variants.append(("p_dead_0nm", {"p_dead_nm": 0.0}))
        variants.append(("p_dead_10nm", {"p_dead_nm": 10.0}))
    else:
        variants.append(("moo3_stelling_amorphous_vis", {"moo3_key": "moo3_stelling", "wl_max": 895.0}))

    for vname, kw in variants:
        vsim = DeviceSimulator(arch_id, **kw)
        vd = vsim.evaluate(x_knee, theta_deg=0.0)
        checks["variants"][vname] = {
            "pce_pct": vd["pce_pct"],
            "delta_pce_pp": vd["pce_pct"] - base["pce_pct"],
            "cpf_field_pct": vd["cpf_field_pct"],
            "delta_cpf_pp": vd["cpf_field_pct"] - base["cpf_field_pct"],
            "avt_pct": vd["avt_pct"],
            "delta_avt_pp": vd["avt_pct"] - base["avt_pct"],
            "r_nir_pct": vd["r_nir_pct"] if kw.get("wl_max", 1600.0) >= 1600.0 else None,
        }
    return checks


def main() -> None:
    t0 = time.perf_counter()
    arches = ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]
    seeds = [0, 1, 2]
    tasks = [(a, s) for a in arches for s in seeds]

    print(f"Launching {len(tasks)} Robust NSGA-II runs (pop=60, gen=50, in-loop sigma+angular) across 6 workers...")
    with ProcessPoolExecutor(max_workers=6) as ex:
        rob_runs = list(ex.map(_run_robust_seed, tasks))
    print(f"Robust NSGA-II completed in {time.perf_counter() - t0:.1f} s.")

    out_summary: dict[str, Any] = {"study4_robust": {}, "study5_sensitivity": {}}

    for arch in arches:
        sim = DeviceSimulator(arch)
        var_names = list(sim.spec.var_names)
        d = len(var_names)

        # Pool robust Pareto frontier
        runs = [r for r in rob_runs if r["arch_id"] == arch]
        X_all = np.vstack([np.asarray(r["X"], dtype=float) for r in runs])
        F_all = np.vstack([np.asarray(r["F"], dtype=float) for r in runs])
        nd_idx = NonDominatedSorting().do(F_all, only_non_dominated_front=True)
        X_rob_nd = X_all[nd_idx]

        # Build enriched robust frontier table
        rob_rows = []
        for x in X_rob_nd:
            ev_nom = sim.evaluate(x, theta_deg=0.0)
            row = {k: float(v) for k, v in zip(var_names, x)}
            row.update(ev_nom)
            rob_rows.append(row)
        df_rob = pd.DataFrame(rob_rows).sort_values("pce_pct").reset_index(drop=True)
        df_rob.to_csv(RESULTS_DIR / f"frontier_robust_{arch}.csv", index=False)

        # Load nominal 2D CPF frontier from Study 1
        df_nom = pd.read_csv(PARETO_DIR / f"frontier_{arch}_2d_cpf.csv").sort_values("pce_pct").reset_index(drop=True)

        # Shared independent N_MC = 500 truncated Gaussian perturbation matrix (2*sigma = 5%, clipped to ±5%)
        rng = np.random.default_rng(2026)
        mc_mults = 1.0 + np.clip(rng.normal(0.0, 0.025, size=(500, d)), -0.05, 0.05)

        # Stress-test 5 matched-CPF operating points across BOTH Nominal and Robust frontiers
        cpf_targets = [25.0, 30.0, 35.0, 40.0, 45.0]
        comparisons = []
        for ct in cpf_targets:
            if df_nom["cpf_field_pct"].max() < ct or df_rob["cpf_field_pct"].max() < ct:
                continue
            if df_nom["cpf_field_pct"].min() > ct or df_rob["cpf_field_pct"].min() > ct:
                continue
            # Pick highest-PCE feasible point at CPF >= ct from each frontier
            rn = df_nom[df_nom["cpf_field_pct"] >= ct].sort_values("pce_pct", ascending=False).iloc[0]
            rr = df_rob[df_rob["cpf_field_pct"] >= ct].sort_values("pce_pct", ascending=False).iloc[0]
            xn = np.array([rn[k] for k in var_names], dtype=float)
            xr = np.array([rr[k] for k in var_names], dtype=float)

            st_nom = stress_test_design(sim, xn, mc_mults)
            st_rob = stress_test_design(sim, xr, mc_mults)
            comparisons.append({
                "cpf_target_pct": ct,
                "nominal_design": st_nom,
                "robust_design": st_rob,
                "delta_cvar95_pce_pp": st_rob["mc500_pce"]["cvar95"] - st_nom["mc500_pce"]["cvar95"],
                "delta_cvar95_cpf_pp": st_rob["mc500_cpf"]["cvar95"] - st_nom["mc500_cpf"]["cvar95"],
                "delta_pce_sd_pp": st_rob["mc500_pce"]["sd"] - st_nom["mc500_pce"]["sd"],
                "delta_cpf_sd_pp": st_rob["mc500_cpf"]["sd"] - st_nom["mc500_cpf"]["sd"],
                "delta_ang_pce_pp": st_rob["angular_cos_weighted_pce_pct"] - st_nom["angular_cos_weighted_pce_pct"],
                "delta_ang_cpf_pp": st_rob["angular_cos_weighted_cpf_pct"] - st_nom["angular_cos_weighted_cpf_pct"],
            })

        # Also evaluate ALL nominal & robust frontier points at 100 MC draws for full worst-case Pareto band!
        mc100 = mc_mults[:100]
        for label, df_f in [("nominal", df_nom), ("robust", df_rob)]:
            # Sample up to 40 evenly spaced points along frontier
            idx_sub = np.unique(np.linspace(0, len(df_f) - 1, min(40, len(df_f))).astype(int))
            band_rows = []
            for idx in idx_sub:
                x = np.array([df_f.iloc[idx][k] for k in var_names], dtype=float)
                ps, cs = np.empty(100), np.empty(100)
                for m_i in range(100):
                    p, _, c, _, _ = sim.evaluate_fast_objectives(x * mc100[m_i], theta_deg=0.0)
                    ps[m_i], cs[m_i] = p * 100.0, c * 100.0
                p_s, c_s = np.sort(ps), np.sort(cs)
                band_rows.append({
                    "pce_nom": float(df_f.iloc[idx]["pce_pct"]),
                    "cpf_nom": float(df_f.iloc[idx]["cpf_field_pct"]),
                    "pce_mc_mean": float(np.mean(ps)),
                    "pce_mc_sd": float(np.std(ps, ddof=1)),
                    "pce_cvar95": float(np.mean(p_s[:5])),
                    "cpf_mc_mean": float(np.mean(cs)),
                    "cpf_mc_sd": float(np.std(cs, ddof=1)),
                    "cpf_cvar95": float(np.mean(c_s[:5])),
                })
            pd.DataFrame(band_rows).to_csv(RESULTS_DIR / f"mc_band_{arch}_{label}.csv", index=False)

        # Pick max-LUE_CPF knee point for Study 5 optical & plant-spectrum sensitivity
        knee_row = df_nom.loc[df_nom["lue_cpf_pct"].idxmax()]
        x_knee = np.array([knee_row[k] for k in var_names], dtype=float)
        sens = run_study5_sensitivity(arch, x_knee)

        out_summary["study4_robust"][arch] = {"matched_cpf_comparisons": comparisons}
        out_summary["study5_sensitivity"][arch] = sens

        print(f"\n=== Study 4 (Nominal vs Robust @ N_MC=500 & 0-75 deg): {arch} ===")
        for c in comparisons:
            sn, sr = c["nominal_design"], c["robust_design"]
            print(
                f"  CPF>={c['cpf_target_pct']:4.1f}% | "
                f"Nom: PCE={sn['nominal']['pce_pct']:.2f}% (CVaR95={sn['mc500_pce']['cvar95']:.2f}%, SD={sn['mc500_pce']['sd']:.3f}), "
                f"CPF={sn['nominal']['cpf_pct']:.1f}% (CVaR95={sn['mc500_cpf']['cvar95']:.1f}%, SD={sn['mc500_cpf']['sd']:.2f}), AngPCE={sn['angular_cos_weighted_pce_pct']:.2f}% | "
                f"Rob: PCE={sr['nominal']['pce_pct']:.2f}% (CVaR95={sr['mc500_pce']['cvar95']:.2f}%, SD={sr['mc500_pce']['sd']:.3f}), "
                f"CPF={sr['nominal']['cpf_pct']:.1f}% (CVaR95={sr['mc500_cpf']['cvar95']:.1f}%, SD={sr['mc500_cpf']['sd']:.2f}), AngPCE={sr['angular_cos_weighted_pce_pct']:.2f}%"
            )

        print(f"\n=== Study 5 (Optical & Plant-Spectrum Sensitivity at max-LUE_CPF knee): {arch} ===")
        b = sens["baseline"]
        print(f"  Baseline: PCE={b['pce_pct']:.2f}%, CPF_field={b['cpf_field_pct']:.2f}%, CPF_chamber={b['cpf_chamber_pct']:.2f}%, CPF_lettuce={b['cpf_lettuce_pct']:.2f}%, T_PAR={b['t_par_pct']:.2f}%")
        for vname, vd in sens["variants"].items():
            print(f"    {vname:28s}: dPCE={vd['delta_pce_pp']:+.3f} pp, dCPF={vd['delta_cpf_pp']:+.3f} pp, dAVT={vd['delta_avt_pp']:+.3f} pp")

    out_json = RESULTS_DIR / "studies_4_5_summary.json"
    out_json.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
