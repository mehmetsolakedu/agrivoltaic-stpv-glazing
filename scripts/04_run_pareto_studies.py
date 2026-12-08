#!/usr/bin/env python3
"""
Studies 1 & 2: Primary 2D Pareto Comparisons (PCE vs AVT, CPF_field, T_PAR) and
3D Hot-Climate Greenhouse Extension (PCE vs CPF_field vs R_NIR) for BOTH
Architecture A (a-Si:H + ZnO/Ag/TiO2 DMD) and Architecture B (PTB7:PC71BM + MoO3/Ag/TiO2 DMD).

Uses pymoo NSGA-II with 5 independent random seeds per regime, exact hypervolume convergence
diagnostics, pooled non-dominated frontiers, and matched-PCE / matched-transmittance divergence tables.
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
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.device_models import ARCH_A_SPEC, ARCH_B_SPEC, DeviceSimulator

RESULTS_DIR = ROOT / "results" / "pareto"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


class STPVProblem(ElementwiseProblem):
    """Multi-objective ST-PV stack optimization problem (minimization of negative objectives)."""

    def __init__(self, arch_id: str, mode: str) -> None:
        self.sim = DeviceSimulator(arch_id)
        self.mode = mode
        spec = self.sim.spec
        n_obj = 3 if mode == "3d_pce_cpf_rnir" else 2
        super().__init__(n_var=len(spec.var_names), n_obj=n_obj, xl=spec.lb, xu=spec.ub)

    def _evaluate(self, x: np.ndarray, out: dict, *args: Any, **kwargs: Any) -> None:
        pce, avt, cpf, tpar, rnir = self.sim.evaluate_fast_objectives(x, theta_deg=0.0)
        if self.mode == "2d_avt":
            out["F"] = np.array([-pce, -avt])
        elif self.mode == "2d_cpf":
            out["F"] = np.array([-pce, -cpf])
        elif self.mode == "2d_tpar":
            out["F"] = np.array([-pce, -tpar])
        elif self.mode == "3d_pce_cpf_rnir":
            out["F"] = np.array([-pce, -cpf, -rnir])
        else:
            raise ValueError(f"Unknown mode: {self.mode}")


def _run_single_nsga2(args: tuple[str, str, int, int, int]) -> dict[str, Any]:
    arch_id, mode, seed, pop_size, n_gen = args
    t0 = time.perf_counter()
    problem = STPVProblem(arch_id, mode)
    algo = NSGA2(
        pop_size=pop_size,
        sampling=LHS(),
        crossover=SBX(prob=0.9, eta=15.0),
        mutation=PM(eta=20.0),
        eliminate_duplicates=True,
    )
    res = minimize(problem, algo, ("n_gen", n_gen), seed=seed, verbose=False)
    elapsed = time.perf_counter() - t0

    # Hypervolume in minimization space [-pce, -trans, (-rnir)] with reference point (0, 0[, 0])
    ref_pt = np.zeros(problem.n_obj)
    hv = float(HV(ref_point=ref_pt)(res.F))
    return {
        "arch_id": arch_id,
        "mode": mode,
        "seed": seed,
        "hv": hv,
        "elapsed_s": elapsed,
        "n_nd": int(len(res.X)),
        "X": res.X.tolist(),
        "F": res.F.tolist(),
    }


def pool_and_enrich_frontier(arch_id: str, mode: str, seed_runs: list[dict[str, Any]]) -> pd.DataFrame:
    """Pool non-dominated solutions across all seeds, re-filter Pareto front, and compute full diagnostics."""
    X_all = np.vstack([np.asarray(r["X"], dtype=float) for r in seed_runs])
    F_all = np.vstack([np.asarray(r["F"], dtype=float) for r in seed_runs])

    # Deduplicate near-identical designs (within 0.05 nm) before NDS
    nd_idx = NonDominatedSorting().do(F_all, only_non_dominated_front=True)
    X_nd = X_all[nd_idx]
    F_nd = F_all[nd_idx]

    # Sort by PCE ascending (F[:,0] descending since F[:,0] = -pce)
    order = np.argsort(-F_nd[:, 0])
    X_nd = X_nd[order]

    sim = DeviceSimulator(arch_id)
    var_names = sim.spec.var_names
    rows = []
    for x in X_nd:
        d = sim.evaluate(x, theta_deg=0.0, illumination="glass")
        row = {"arch_id": arch_id, "mode": mode}
        for k, v in zip(var_names, x):
            row[k] = float(v)
        row.update(d)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_divergence_summary(arch_id: str, dfs_2d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """
    Quantify exact cross-regime optimality divergence:
    1) Matched-PCE slices: compare AVT-optimized vs CPF-optimized vs T_PAR-optimized stacks.
    2) Matched-CPF slices: compare PCE of CPF-optimized vs AVT-optimized stacks.
    3) Peak LUE (PCE * AVT, PCE * CPF, PCE * T_PAR) comparison.
    """
    df_avt = dfs_2d["2d_avt"].sort_values("pce_pct")
    df_cpf = dfs_2d["2d_cpf"].sort_values("pce_pct")
    df_par = dfs_2d["2d_tpar"].sort_values("pce_pct")

    pce_lo = max(df_avt["pce_pct"].min(), df_cpf["pce_pct"].min(), df_par["pce_pct"].min()) + 0.15
    pce_hi = min(df_avt["pce_pct"].max(), df_cpf["pce_pct"].max(), df_par["pce_pct"].max()) - 0.15
    pce_targets = np.round(np.linspace(pce_lo, pce_hi, 5), 2)

    def nearest_at(df: pd.DataFrame, col: str, target: float) -> dict[str, float]:
        idx = int(np.argmin(np.abs(df[col].to_numpy() - target)))
        return df.iloc[idx].to_dict()

    matched_pce_rows = []
    for pt in pce_targets:
        ra = nearest_at(df_avt, "pce_pct", pt)
        rc = nearest_at(df_cpf, "pce_pct", pt)
        rp = nearest_at(df_par, "pce_pct", pt)
        act_col = "d_i_aSiH" if arch_id == "arch_a_asi_h" else "d_PTB7"
        matched_pce_rows.append({
            "pce_target_pct": float(pt),
            "avt_opt_pce": ra["pce_pct"], "avt_opt_avt": ra["avt_pct"], "avt_opt_cpf": ra["cpf_field_pct"], "avt_opt_tpar": ra["t_par_pct"],
            "avt_opt_d_act": ra[act_col], "avt_opt_d_ag": ra["d_Ag"], "avt_opt_d_tio2": ra["d_TiO2"], "avt_opt_rnir": ra["r_nir_pct"],
            "cpf_opt_pce": rc["pce_pct"], "cpf_opt_avt": rc["avt_pct"], "cpf_opt_cpf": rc["cpf_field_pct"], "cpf_opt_tpar": rc["t_par_pct"],
            "cpf_opt_d_act": rc[act_col], "cpf_opt_d_ag": rc["d_Ag"], "cpf_opt_d_tio2": rc["d_TiO2"], "cpf_opt_rnir": rc["r_nir_pct"],
            "tpar_opt_pce": rp["pce_pct"], "tpar_opt_cpf": rp["cpf_field_pct"], "tpar_opt_tpar": rp["t_par_pct"],
            "delta_cpf_pp_cpf_minus_avt": rc["cpf_field_pct"] - ra["cpf_field_pct"],
            "delta_tpar_pp_tpar_minus_avt": rp["t_par_pct"] - ra["t_par_pct"],
            "delta_avt_pp_cpf_minus_avt": rc["avt_pct"] - ra["avt_pct"],
            "delta_d_act_nm": rc[act_col] - ra[act_col],
            "delta_d_tio2_nm": rc["d_TiO2"] - ra["d_TiO2"],
        })

    # Peak LUE designs
    best_lue_avt = df_avt.loc[df_avt["lue_avt_pct"].idxmax()].to_dict()
    best_lue_cpf = df_cpf.loc[df_cpf["lue_cpf_pct"].idxmax()].to_dict()
    best_lue_par = df_par.loc[df_par["lue_par_pct"].idxmax()].to_dict()

    # Exact CPF gap across the full overlapping PCE grid via interpolation
    pce_grid = np.linspace(pce_lo, pce_hi, 100)
    cpf_on_cpf = np.interp(pce_grid, df_cpf["pce_pct"], df_cpf["cpf_field_pct"])
    cpf_on_avt = np.interp(pce_grid, df_avt["pce_pct"], df_avt["cpf_field_pct"])
    tpar_on_par = np.interp(pce_grid, df_par["pce_pct"], df_par["t_par_pct"])
    tpar_on_avt = np.interp(pce_grid, df_avt["pce_pct"], df_avt["t_par_pct"])

    return {
        "pce_overlap_range_pct": [float(pce_lo), float(pce_hi)],
        "mean_cpf_gain_pp": float(np.mean(cpf_on_cpf - cpf_on_avt)),
        "max_cpf_gain_pp": float(np.max(cpf_on_cpf - cpf_on_avt)),
        "mean_tpar_gain_pp": float(np.mean(tpar_on_par - tpar_on_avt)),
        "max_tpar_gain_pp": float(np.max(tpar_on_par - tpar_on_avt)),
        "matched_pce_table": matched_pce_rows,
        "peak_lue_designs": {
            "avt_opt_max_lue_avt": best_lue_avt,
            "cpf_opt_max_lue_cpf": best_lue_cpf,
            "tpar_opt_max_lue_par": best_lue_par,
        },
    }


def summarize_3d_cooling(df_3d: pd.DataFrame, df_2d_cpf: pd.DataFrame) -> dict[str, Any]:
    """Compare 3D (PCE, CPF, R_NIR) hot-greenhouse stacks against 2D (PCE, CPF) stacks at CPF floors."""
    slices = []
    for cpf_min in [20.0, 25.0, 30.0, 35.0, 40.0]:
        sub3 = df_3d[df_3d["cpf_field_pct"] >= cpf_min]
        sub2 = df_2d_cpf[df_2d_cpf["cpf_field_pct"] >= cpf_min]
        if len(sub3) == 0 or len(sub2) == 0:
            continue
        best_rnir = sub3.loc[sub3["r_nir_pct"].idxmax()]
        best_pce2 = sub2.loc[sub2["pce_pct"].idxmax()]
        # Also balanced 3D point maximizing PCE * CPF * R_NIR inside the CPF slice
        bal_idx = (sub3["pce"] * sub3["cpf_field"] * sub3["r_nir"]).idxmax()
        bal = sub3.loc[bal_idx]
        slices.append({
            "cpf_floor_pct": cpf_min,
            "n_3d_feasible": int(len(sub3)),
            "2d_max_pce_stack": {
                "pce_pct": float(best_pce2["pce_pct"]), "cpf_pct": float(best_pce2["cpf_field_pct"]),
                "r_nir_pct": float(best_pce2["r_nir_pct"]), "a_nir_pct": float(best_pce2["a_nir_pct"]),
                "d_Ag": float(best_pce2["d_Ag"]),
            },
            "3d_max_rnir_stack": {
                "pce_pct": float(best_rnir["pce_pct"]), "cpf_pct": float(best_rnir["cpf_field_pct"]),
                "r_nir_pct": float(best_rnir["r_nir_pct"]), "a_nir_pct": float(best_rnir["a_nir_pct"]),
                "d_Ag": float(best_rnir["d_Ag"]),
            },
            "3d_balanced_stack": {
                "pce_pct": float(bal["pce_pct"]), "cpf_pct": float(bal["cpf_field_pct"]),
                "r_nir_pct": float(bal["r_nir_pct"]), "a_nir_pct": float(bal["a_nir_pct"]),
                "d_Ag": float(bal["d_Ag"]),
            },
            "delta_rnir_max_pp": float(best_rnir["r_nir_pct"] - best_pce2["r_nir_pct"]),
            "delta_pce_at_max_rnir_pp": float(best_rnir["pce_pct"] - best_pce2["pce_pct"]),
        })
    return {"cooling_slices": slices}


def main() -> None:
    t_start = time.perf_counter()
    seeds = [0, 1, 2, 3, 4]
    arches = ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]
    modes_2d = ["2d_avt", "2d_cpf", "2d_tpar"]

    tasks = []
    for arch in arches:
        for mode in modes_2d:
            for s in seeds:
                tasks.append((arch, mode, s, 100, 80))
        for s in seeds:
            tasks.append((arch, "3d_pce_cpf_rnir", s, 120, 80))

    print(f"Launching {len(tasks)} NSGA-II runs across 6 worker processes...")
    with ProcessPoolExecutor(max_workers=6) as ex:
        raw_runs = list(ex.map(_run_single_nsga2, tasks))

    print(f"All {len(raw_runs)} NSGA-II runs completed in {time.perf_counter() - t_start:.1f} s.")

    summary: dict[str, Any] = {"hv_convergence": {}, "study1_divergence": {}, "study2_3d_cooling": {}}

    for arch in arches:
        dfs_2d = {}
        for mode in modes_2d + ["3d_pce_cpf_rnir"]:
            runs = [r for r in raw_runs if r["arch_id"] == arch and r["mode"] == mode]
            hvs = [r["hv"] for r in runs]
            times = [r["elapsed_s"] for r in runs]
            key = f"{arch}__{mode}"
            summary["hv_convergence"][key] = {
                "hv_mean": float(np.mean(hvs)),
                "hv_sd": float(np.std(hvs, ddof=1)),
                "hv_cv_pct": float(np.std(hvs, ddof=1) / max(np.mean(hvs), 1e-12) * 100.0),
                "mean_time_s": float(np.mean(times)),
                "seed_hvs": hvs,
            }
            df = pool_and_enrich_frontier(arch, mode, runs)
            out_csv = RESULTS_DIR / f"frontier_{arch}_{mode}.csv"
            df.to_csv(out_csv, index=False)
            print(
                f"  [{key:36s}] HV={np.mean(hvs):.6f} ± {np.std(hvs, ddof=1):.6f} "
                f"(CV={summary['hv_convergence'][key]['hv_cv_pct']:.2f}%) | "
                f"n_ND={len(df):3d} | PCE=[{df['pce_pct'].min():.2f}, {df['pce_pct'].max():.2f}]% | "
                f"CPF=[{df['cpf_field_pct'].min():.1f}, {df['cpf_field_pct'].max():.1f}]%"
            )
            if mode in modes_2d:
                dfs_2d[mode] = df
            else:
                df_3d = df

        div = compute_divergence_summary(arch, dfs_2d)
        summary["study1_divergence"][arch] = div
        summary["study2_3d_cooling"][arch] = summarize_3d_cooling(df_3d, dfs_2d["2d_cpf"])

        print(f"\n  >>> {arch} Study 1 Cross-Regime Divergence (CPF-opt minus AVT-opt at matched PCE):")
        print(f"      Mean CPF gain = {div['mean_cpf_gain_pp']:+.2f} pp (max {div['max_cpf_gain_pp']:+.2f} pp)")
        print(f"      Mean T_PAR gain = {div['mean_tpar_gain_pp']:+.2f} pp (max {div['max_tpar_gain_pp']:+.2f} pp)")
        for row in div["matched_pce_table"]:
            print(
                f"      PCE={row['pce_target_pct']:4.2f}% | "
                f"AVT-opt: AVT={row['avt_opt_avt']:5.2f}%, CPF={row['avt_opt_cpf']:5.2f}%, d_act={row['avt_opt_d_act']:5.1f}, Ag={row['avt_opt_d_ag']:4.1f}, TiO2={row['avt_opt_d_tio2']:4.1f} | "
                f"CPF-opt: AVT={row['cpf_opt_avt']:5.2f}%, CPF={row['cpf_opt_cpf']:5.2f}%, d_act={row['cpf_opt_d_act']:5.1f}, Ag={row['cpf_opt_d_ag']:4.1f}, TiO2={row['cpf_opt_d_tio2']:4.1f} | "
                f"dCPF={row['delta_cpf_pp_cpf_minus_avt']:+.2f} pp"
            )

    out_json = RESULTS_DIR / "studies_1_2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
