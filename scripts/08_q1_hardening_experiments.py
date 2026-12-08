#!/usr/bin/env python3
"""
Addendum 03: Pre-Freeze Q1 Hardening Experiments (strictly additive; leaves scripts/01-07 untouched).

Runs four focused verification/hardening checks writing exclusively to results/hardening/ and
generating fig7 (Main Text: cell-to-module upscaling + agronomic spectral boundary map) and
figS1 (Supporting Information: 10x-budget DQN scaling + industrial +/-10% tolerance stress test):
  H1: 10x-budget DQN scaling check (N_eval = 20,000, n = 5 seeds, Arch A & Arch B)
  H2: Monolithic strip-width cell-to-module upscaling (W_strip in {0.2, 0.5, 1.0, 1.5} cm)
  H3: Industrial +/-10% large-area coating tolerance stress test (Robust-10% vs Nominal, N_MC=500)
  H4: Agronomic spectral boundary audit (B:R_rel & R:FR) + Wilken (2015) all_14 vs capped_12 ledger
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import dataclasses
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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

from src.device_models import DeviceSimulator

RES_DIR = ROOT / "results"
HARD_DIR = RES_DIR / "hardening"
HARD_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ARCHES = ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]
ARCH_LABELS = {
    "arch_a_asi_h": "Arch A: a-Si:H + ZnO/Ag/TiO$_2$",
    "arch_b_ptb7_pc71bm": "Arch B: PTB7:PC$_{71}$BM + MoO$_3$/Ag/TiO$_2$",
}

# Match fig1-fig6 publication styling identically
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "figure.constrained_layout.use": True,
})

PAL = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#222222",
    "gray": "#777777",
}

# ==============================================================================
# H1: 10x-Budget DQN Scaling Check (N_eval = 20,000, seeds 0..4)
# ==============================================================================
DQN_BUDGET = 20000
DQN_CHECKPOINTS = [200, 400, 1000, 2000, 4000, 6000, 8000, 10000, 15000, 20000]
DQN_SEEDS = [0, 1, 2, 3, 4]


class QNet(nn.Module):
    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _compute_hv_checkpoints(F_history: np.ndarray, checkpoints: list[int]) -> dict[int, float]:
    hv_calc = HV(ref_point=np.array([0.0, 0.0]))
    out: dict[int, float] = {}
    for cp in checkpoints:
        sub = F_history[:cp]
        nd_idx = NonDominatedSorting().do(sub, only_non_dominated_front=True)
        out[cp] = float(hv_calc(sub[nd_idx]))
    return out


def _run_dqn_20k(task: tuple[str, int]) -> dict[str, Any]:
    """Identical Double-DQN agent as Study 3, scaled cleanly 10x to N_eval = 20,000."""
    arch_id, seed = task
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    sim = DeviceSimulator(arch_id)
    spec = sim.spec
    d = len(spec.var_names)
    state_dim = d + 1
    action_dim = 2 * d + 1
    step_size = 0.06
    pce_scale = 0.06
    cpf_scale = 0.60

    q_online = QNet(state_dim, action_dim)
    q_target = QNet(state_dim, action_dim)
    q_target.load_state_dict(q_online.state_dict())
    opt = torch.optim.Adam(q_online.parameters(), lr=3e-3)
    loss_fn = nn.SmoothL1Loss()

    buf_cap = DQN_BUDGET
    buf_s = np.zeros((buf_cap, state_dim), dtype=np.float32)
    buf_a = np.zeros(buf_cap, dtype=np.int64)
    buf_r = np.zeros(buf_cap, dtype=np.float32)
    buf_ns = np.zeros((buf_cap, state_dim), dtype=np.float32)
    buf_done = np.zeros(buf_cap, dtype=np.float32)
    buf_n = 0

    n_episodes = 800
    ep_steps = DQN_BUDGET // n_episodes  # 25 steps * 800 = 20,000 exact evals
    gamma = 0.90
    batch_size = 64
    total_step = 0
    F_hist = np.empty((DQN_BUDGET, 2), dtype=float)

    ep_weights = np.tile(np.linspace(0.05, 0.95, 10), n_episodes // 10)
    rng.shuffle(ep_weights)

    for ep in range(n_episodes):
        w = float(ep_weights[ep])
        u = rng.random(d)
        s = np.concatenate([u, [w]]).astype(np.float32)

        for st in range(ep_steps):
            # Proportional 70% epsilon decay (14,000 / 20,000 matching Study 3's 1,400 / 2,000)
            eps = max(0.05, 1.0 - 0.95 * (total_step / 14000.0))
            if rng.random() < eps:
                a = int(rng.integers(0, action_dim))
            else:
                with torch.no_grad():
                    q_vals = q_online(torch.from_numpy(s).unsqueeze(0))
                    a = int(torch.argmax(q_vals, dim=1).item())

            u_next = u.copy()
            if a < d:
                u_next[a] = min(1.0, u_next[a] + step_size)
            elif a < 2 * d:
                u_next[a - d] = max(0.0, u_next[a - d] - step_size)

            x = spec.lb + np.clip(u_next, 0.0, 1.0) * (spec.ub - spec.lb)
            pce, _, cpf, _, _ = sim.evaluate_fast_objectives(x, theta_deg=0.0)
            F_hist[total_step, 0] = -pce
            F_hist[total_step, 1] = -cpf

            reward = float(w * (pce / pce_scale) + (1.0 - w) * (cpf / cpf_scale))
            done = 1.0 if st == ep_steps - 1 else 0.0
            ns = np.concatenate([u_next, [w]]).astype(np.float32)

            idx = buf_n % buf_cap
            buf_s[idx] = s
            buf_a[idx] = a
            buf_r[idx] = reward
            buf_ns[idx] = ns
            buf_done[idx] = done
            buf_n += 1

            u = u_next
            s = ns
            total_step += 1

            if buf_n >= batch_size and (total_step % 2 == 0):
                n_avail = min(buf_n, buf_cap)
                b_idx = rng.integers(0, n_avail, size=batch_size)
                bs = torch.from_numpy(buf_s[b_idx])
                ba = torch.from_numpy(buf_a[b_idx]).unsqueeze(1)
                br = torch.from_numpy(buf_r[b_idx])
                bns = torch.from_numpy(buf_ns[b_idx])
                bd = torch.from_numpy(buf_done[b_idx])

                q_pred = q_online(bs).gather(1, ba).squeeze(1)
                with torch.no_grad():
                    next_a = torch.argmax(q_online(bns), dim=1, keepdim=True)
                    next_q = q_target(bns).gather(1, next_a).squeeze(1)
                    target = br + gamma * (1.0 - bd) * next_q

                loss = loss_fn(q_pred, target)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_online.parameters(), 5.0)
                opt.step()

                with torch.no_grad():
                    for p_t, p_o in zip(q_target.parameters(), q_online.parameters()):
                        p_t.data.mul_(0.95).add_(0.05 * p_o.data)

    elapsed = time.perf_counter() - t0
    assert total_step == DQN_BUDGET
    return {
        "arch_id": arch_id,
        "seed": seed,
        "elapsed_s": elapsed,
        "hv_curve": _compute_hv_checkpoints(F_hist, DQN_CHECKPOINTS),
    }


# ==============================================================================
# H2: Monolithic Strip-Width Cell-to-Module Upscaling (W_strip = 0.2..1.5 cm)
# ==============================================================================
STRIP_WIDTHS_CM = [0.2, 0.5, 1.0, 1.5]
W_SEEDS = [0, 1, 2]


def _run_wstrip_seed(task: tuple[str, float, int]) -> dict[str, Any]:
    arch_id, w_cm, seed = task
    t0 = time.perf_counter()
    sim = DeviceSimulator(arch_id)
    sim.elec_params = dataclasses.replace(sim.elec_params, strip_width_cm=float(w_cm))
    spec = sim.spec

    class Prob(ElementwiseProblem):
        def __init__(self) -> None:
            super().__init__(n_var=len(spec.var_names), n_obj=2, xl=spec.lb, xu=spec.ub)

        def _evaluate(self, x: np.ndarray, out: dict, *args: Any, **kwargs: Any) -> None:
            pce, _, cpf, _, _ = sim.evaluate_fast_objectives(x, theta_deg=0.0)
            out["F"] = np.array([-pce, -cpf], dtype=float)

    algo = NSGA2(
        pop_size=80,
        sampling=LHS(),
        crossover=SBX(prob=0.9, eta=15.0),
        mutation=PM(eta=20.0),
        eliminate_duplicates=True,
    )
    res = minimize(Prob(), algo, ("n_gen", 75), seed=seed, verbose=False)
    return {
        "arch_id": arch_id,
        "w_cm": w_cm,
        "seed": seed,
        "elapsed_s": time.perf_counter() - t0,
        "X": res.X.tolist(),
        "F": res.F.tolist(),
    }


# ==============================================================================
# H3: Industrial +/-10% Tolerance Stress Test (Robust-10% NSGA-II + MC500)
# ==============================================================================
def _build_sigma_points(d: int, tol: float) -> np.ndarray:
    pts = [np.ones(d, dtype=float)]
    for i in range(d):
        p_hi = np.ones(d, dtype=float)
        p_lo = np.ones(d, dtype=float)
        p_hi[i] = 1.0 + tol
        p_lo[i] = 1.0 - tol
        pts.append(p_hi)
        pts.append(p_lo)
    return np.asarray(pts, dtype=float)


class Robust10Problem(ElementwiseProblem):
    def __init__(self, arch_id: str) -> None:
        self.sim = DeviceSimulator(arch_id)
        spec = self.sim.spec
        self.d = len(spec.var_names)
        self.pert = _build_sigma_points(self.d, tol=0.10)
        self.angles = [0.0, 35.0, 60.0]
        w = np.cos(np.deg2rad(self.angles))
        self.ang_w = w / np.sum(w)
        super().__init__(n_var=self.d, n_obj=2, xl=spec.lb, xu=spec.ub)

    def _evaluate(self, x: np.ndarray, out: dict, *args: Any, **kwargs: Any) -> None:
        pces = np.empty(len(self.pert), dtype=float)
        cpfs = np.empty(len(self.pert), dtype=float)
        for i, mult in enumerate(self.pert):
            pce, _, cpf, _, _ = self.sim.evaluate_fast_objectives(x * mult, theta_deg=0.0)
            pces[i] = pce
            cpfs[i] = cpf
        pce_tail = float(np.mean(np.sort(pces)[:2]))
        cpf_tail = float(np.mean(np.sort(cpfs)[:2]))
        pce_ang = 0.0
        cpf_ang = 0.0
        for ang, wt in zip(self.angles, self.ang_w):
            if ang == 0.0:
                p_a, c_a = pces[0], cpfs[0]
            else:
                p_a, _, c_a, _, _ = self.sim.evaluate_fast_objectives(x, theta_deg=ang)
            pce_ang += wt * p_a
            cpf_ang += wt * c_a
        out["F"] = np.array([-(0.6 * pce_tail + 0.4 * pce_ang), -(0.6 * cpf_tail + 0.4 * cpf_ang)])


def _run_robust10_seed(task: tuple[str, int]) -> dict[str, Any]:
    arch_id, seed = task
    t0 = time.perf_counter()
    prob = Robust10Problem(arch_id)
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


def _tail_stats(arr: np.ndarray) -> dict[str, float]:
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


def _eval_mc_tol(sim: DeviceSimulator, x: np.ndarray, mc_mults: np.ndarray) -> dict[str, Any]:
    nom = sim.evaluate(x, theta_deg=0.0)
    n_mc = len(mc_mults)
    pces = np.empty(n_mc)
    cpfs = np.empty(n_mc)
    for i in range(n_mc):
        p, _, c, _, _ = sim.evaluate_fast_objectives(x * mc_mults[i], theta_deg=0.0)
        pces[i] = p * 100.0
        cpfs[i] = c * 100.0
    st_p = _tail_stats(pces)
    st_c = _tail_stats(cpfs)
    return {
        "x_nm": {k: float(v) for k, v in zip(sim.spec.var_names, x)},
        "nom_pce_pct": float(nom["pce_pct"]),
        "nom_cpf_pct": float(nom["cpf_field_pct"]),
        "mc500_pce": st_p,
        "mc500_cpf": st_c,
        "pce_drop_cvar95_pp": float(nom["pce_pct"] - st_p["cvar95"]),
        "cpf_drop_cvar95_pp": float(nom["cpf_field_pct"] - st_c["cvar95"]),
    }


# ==============================================================================
# H4: Agronomic Boundary Audit & Wilken Transparent Ledger
# ==============================================================================
def compute_h4_audits() -> dict[str, Any]:
    # 1. Agronomic B:R_rel and R:FR operating boundaries across existing 2D CPF Pareto fronts
    sim_ref = DeviceSimulator("arch_a_asi_h")
    bare_rfr = float(sim_ref.evaluator.bare_rfr)
    bare_br = float(sim_ref.evaluator.bare_br)
    agro: dict[str, Any] = {"bare_am15g": {"bare_br": bare_br, "bare_rfr": bare_rfr}}
    for arch in ARCHES:
        df = pd.read_csv(RES_DIR / "pareto" / f"frontier_{arch}_2d_cpf.csv")
        prac = df[df["cpf_field_pct"] >= 25.0]
        knee = df.loc[df["lue_cpf_pct"].idxmax()]
        agro[arch] = {
            "n_frontier": int(len(df)),
            "br_rel_min": float(df["br_ratio_rel"].min()),
            "br_rel_max": float(df["br_ratio_rel"].max()),
            "br_rel_knee": float(knee["br_ratio_rel"]),
            "r_fr_min": float(df["r_fr_ratio"].min()),
            "r_fr_max": float(df["r_fr_ratio"].max()),
            "r_fr_knee": float(knee["r_fr_ratio"]),
            "frac_br_ge_0p5": float((df["br_ratio_rel"] >= 0.5).mean()),
            "frac_rfr_ge_0p8": float((df["r_fr_ratio"] >= 0.8).mean()),
            "frac_both_natural": float(((df["br_ratio_rel"] >= 0.5) & (df["r_fr_ratio"] >= 0.8)).mean()),
            "prac_cpf25_br_min": float(prac["br_ratio_rel"].min()),
            "prac_cpf25_br_max": float(prac["br_ratio_rel"].max()),
            "prac_cpf25_rfr_min": float(prac["r_fr_ratio"].min()),
            "prac_cpf25_rfr_max": float(prac["r_fr_ratio"].max()),
        }

    # 2. Wilken (2015) transparent all_14 vs capped_12 breakdown
    cal = json.loads((RES_DIR / "calibration_report.json").read_text(encoding="utf-8"))
    rows = cal["gate_g2_wilken2015"]["rows"]

    def _stats(sub: list[dict[str, Any]]) -> dict[str, float]:
        je = np.array([r["jsc_exp"] for r in sub], dtype=float)
        js = np.array([r["jsc_sim"] for r in sub], dtype=float)
        pe = np.array([r["pce_exp"] for r in sub], dtype=float)
        ps = np.array([r["pce_sim"] for r in sub], dtype=float)
        r2 = lambda y, yh: float(1.0 - np.sum((y - yh) ** 2) / np.sum((y - np.mean(y)) ** 2))
        return {
            "n": int(len(sub)),
            "jsc_r": float(np.corrcoef(je, js)[0, 1]),
            "jsc_r2": r2(je, js),
            "jsc_mae_mA_cm2": float(np.mean(np.abs(je - js))),
            "pce_r": float(np.corrcoef(pe, ps)[0, 1]),
            "pce_r2": r2(pe, ps),
            "pce_mae_pp": float(np.mean(np.abs(pe - ps))),
        }

    wilken_ledger = {
        "all_14": _stats(rows),
        "capped_12_dcap_gt_0": _stats([r for r in rows if r["d_cap"] > 0]),
        "bottom_all_7": _stats([r for r in rows if r["illum"] == "glass"]),
        "bottom_capped_6": _stats([r for r in rows if r["illum"] == "glass" and r["d_cap"] > 0]),
        "top_all_7_oos": _stats([r for r in rows if r["illum"] == "top"]),
        "top_capped_6_oos": _stats([r for r in rows if r["illum"] == "top" and r["d_cap"] > 0]),
    }
    return {"agronomic_boundaries": agro, "wilken_2015_ledger": wilken_ledger}


# ==============================================================================
# Publication Figures: Fig. 7 (Main Text) and Fig. S1 (Supporting Information)
# ==============================================================================
def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [FIG] Saved {stem}.png and {stem}.pdf")


def make_fig7_upscaling_and_agronomy(w_summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4))
    w_colors = {0.2: PAL["sky"], 0.5: PAL["blue"], 1.0: PAL["orange"], 1.5: PAL["vermilion"]}
    w_styles = {0.2: "--", 0.5: "-", 1.0: "-.", 1.5: ":"}

    # (a) Arch A W_strip Pareto upscaling; (b) Arch B W_strip Pareto upscaling
    for col, arch in enumerate(ARCHES):
        ax = axes[0, col]
        for w_cm in STRIP_WIDTHS_CM:
            df_w = pd.read_csv(HARD_DIR / f"frontier_{arch}_W{w_cm:.1f}cm.csv").sort_values("cpf_field_pct")
            lbl = f"$W_{{\\mathrm{{strip}}}}={w_cm:.1f}$ cm"
            if w_cm == 0.2:
                lbl += " (lab pixel)"
            elif w_cm == 0.5:
                lbl += " (baseline)"
            elif w_cm == 1.5:
                lbl += " (module)"
            ax.plot(
                df_w["cpf_field_pct"], df_w["pce_pct"],
                color=w_colors[w_cm], ls=w_styles[w_cm], lw=2.2, label=lbl,
            )

        # Mark naive lab->module drop vs coupled re-optimization at CPF >= 35%
        nd = w_summary[arch]["naive_0p2_at_1p5_cpf35"]
        cp_1p5 = w_summary[arch]["by_width"]["1.5"]["at_cpf35"]
        ax.scatter([nd["cpf_pct"]], [nd["pce_pct"]], s=72, marker="x", color=PAL["black"], lw=2.1, zorder=6,
                   label="Naive 0.2 cm design @ 1.5 cm")
        ax.scatter([cp_1p5["cpf_pct"]], [cp_1p5["pce_pct"]], s=68, marker="o", color=PAL["vermilion"],
                   edgecolor="white", lw=0.8, zorder=7, label="Coupled opt. @ 1.5 cm")

        # Annotate exact physical bottleneck recovery cleanly
        rec_pce = cp_1p5["pce_pct"] - nd["pce_pct"]
        if arch == "arch_a_asi_h":
            shift_txt = f"($d_{{\\mathrm{{Ag}}}}$: {nd['d_Ag']:.1f}→{cp_1p5['d_Ag']:.1f} nm)"
            xytext = (cp_1p5["cpf_pct"] + 4.8, cp_1p5["pce_pct"] + 0.52)
        else:
            shift_txt = f"($d_{{\\mathrm{{ITO}}}}$: {nd['d_ITO']:.0f}→{cp_1p5['d_ITO']:.0f} nm)"
            xytext = (cp_1p5["cpf_pct"] + 5.5, cp_1p5["pce_pct"] + 0.58)
        ax.annotate(
            f"Coupled opt.\nrecovers {rec_pce:+.2f} pp PCE\n{shift_txt}",
            xy=(cp_1p5["cpf_pct"], cp_1p5["pce_pct"]),
            xytext=xytext,
            arrowprops=dict(arrowstyle="->", color=PAL["black"], lw=0.9),
            fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["gray"], alpha=0.94),
        )
        ax.set_xlabel("Crop Photosynthesis Factor, CPF$_{\\mathrm{field}}$ (%)")
        ax.set_ylabel("Power Conversion Efficiency, PCE (%)")
        ax.set_xlim(18, 60 if arch == "arch_b_ptb7_pc71bm" else 55)
        ax.set_ylim(1.5, 6.2)
        ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)
        panel_lbl = "(a)" if col == 0 else "(b)"
        short_name = "Arch A (a-Si:H)" if col == 0 else "Arch B (PTB7:PC$_{71}$BM)"
        ax.set_title(f"{panel_lbl} Cell-to-Module Upscaling: {short_name}")

    # (c) Bottleneck electrode thickening (% vs W=0.2 cm, annotated with nm) & peak LUE_CPF vs W_strip
    ax = axes[1, 0]
    ws = np.array(STRIP_WIDTHS_CM)
    ag_a = np.array([w_summary["arch_a_asi_h"]["by_width"][f"{w:.1f}"]["at_cpf35"]["d_Ag"] for w in ws])
    ito_b = np.array([w_summary["arch_b_ptb7_pc71bm"]["by_width"][f"{w:.1f}"]["at_cpf35"]["d_ITO"] for w in ws])
    ag_rel = (ag_a / ag_a[0] - 1.0) * 100.0
    ito_rel = (ito_b / ito_b[0] - 1.0) * 100.0
    lue_a = [w_summary["arch_a_asi_h"]["by_width"][f"{w:.1f}"]["max_lue_cpf_pct"] for w in ws]
    lue_b = [w_summary["arch_b_ptb7_pc71bm"]["by_width"][f"{w:.1f}"]["max_lue_cpf_pct"] for w in ws]

    l1 = ax.plot(ws, ag_rel, "-o", color=PAL["vermilion"], lw=2.2, ms=6.5, label="a-Si:H bottleneck $d_{\\mathrm{Ag}}$ (% vs 0.2 cm)")
    l2 = ax.plot(ws, ito_rel, "-s", color=PAL["blue"], lw=2.2, ms=6.5, label="PTB7:PC$_{71}$BM bottleneck $d_{\\mathrm{ITO}}$ (% vs 0.2 cm)")
    ag_offsets = {0.2: (-6, 8), 0.5: (-4, 8), 1.0: (0, 8), 1.5: (0, -13)}
    ito_offsets = {0.2: (4, -12), 0.5: (14, -11), 1.0: (14, -10), 1.5: (-4, 8)}
    for w, yv, nm in zip(ws, ag_rel, ag_a):
        dx, dy = ag_offsets[float(w)]
        ax.annotate(f"{nm:.1f} nm", (w, yv), xytext=(dx, dy), textcoords="offset points",
                    ha="center", fontsize=7.2, color=PAL["vermilion"], fontweight="bold")
    for w, yv, nm in zip(ws, ito_rel, ito_b):
        dx, dy = ito_offsets[float(w)]
        ax.annotate(f"{nm:.0f} nm", (w, yv), xytext=(dx, dy), textcoords="offset points",
                    ha="center", fontsize=7.2, color=PAL["blue"], fontweight="bold")

    ax.set_xlabel("Monolithic Sub-Cell Strip Width, $W_{\\mathrm{strip}}$ (cm)")
    ax.set_ylabel("Bottleneck Electrode Thickening vs. 0.2 cm (%)")
    ax.set_xticks(ws)
    ax.set_xlim(0.12, 1.62)
    ax.set_ylim(-14, 108)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(ws, lue_a, "--^", color=PAL["orange"], lw=1.7, ms=5.5, label="a-Si:H peak LUE$_{\\mathrm{CPF}}$ (%)")
    l4 = ax2.plot(ws, lue_b, "--D", color=PAL["green"], lw=1.7, ms=5.5, label="PTB7:PC$_{71}$BM peak LUE$_{\\mathrm{CPF}}$ (%)")
    ax2.set_ylabel("Peak Light Utilization Efficiency, LUE$_{\\mathrm{CPF}}$ (%)")
    ax2.set_ylim(0.85, 2.35)
    ax2.grid(False)

    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="lower center", frameon=True, framealpha=0.93, fontsize=7.2, ncol=1)
    ax.set_title("(c) Divergent Electrode Thickening & Peak LUE$_{\\mathrm{CPF}}$ Scaling")

    # (d) Agronomic spectral boundary map: B:R_rel vs R:FR across complete 2D CPF Pareto fronts
    ax = axes[1, 1]
    df_a = pd.read_csv(RES_DIR / "pareto" / "frontier_arch_a_asi_h_2d_cpf.csv")
    df_b = pd.read_csv(RES_DIR / "pareto" / "frontier_arch_b_ptb7_pc71bm_2d_cpf.csv")

    ax.axvspan(0.5, 2.35, color="#E8F5E9", alpha=0.35, zorder=0)
    ax.axvline(0.5, color=PAL["green"], ls="--", lw=1.1, alpha=0.85)
    ax.axhline(0.8, color=PAL["purple"], ls="--", lw=1.1, alpha=0.85)
    sim_ref = DeviceSimulator("arch_a_asi_h")
    bare_rfr = float(sim_ref.evaluator.bare_rfr)
    ax.scatter([1.0], [bare_rfr], s=115, marker="*", color=PAL["black"], zorder=8,
               label=f"Bare AM1.5G (R:FR={bare_rfr:.2f})")

    # Solid crisp colors so every single point is visible against white background
    ax.scatter(df_a["br_ratio_rel"], df_a["r_fr_ratio"], color=PAL["vermilion"], s=20, alpha=0.72,
               marker="o", edgecolor="none", label="a-Si:H Pareto front ($n=323$)")
    ax.scatter(df_b["br_ratio_rel"], df_b["r_fr_ratio"], color=PAL["blue"], s=22, alpha=0.72,
               marker="^", edgecolor="none", label="PTB7:PC$_{71}$BM Pareto front ($n=289$)")

    ax.annotate(
        "a-Si:H hard material ceiling:\nB:R$_{\\mathrm{rel}} \\leq 0.122$ everywhere\n(needs partial coverage or blue LED)",
        xy=(0.06, 1.85), xytext=(0.56, 2.02),
        arrowprops=dict(arrowstyle="->", color=PAL["vermilion"], lw=1.0),
        fontsize=7.5, color=PAL["vermilion"],
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["vermilion"], alpha=0.94),
    )
    ax.annotate(
        "PTB7:PC$_{71}$BM preserves B:R\n(0.54–2.09) but lower R:FR\n(0.48–0.96, shade-avoidance watch)",
        xy=(1.22, 0.80), xytext=(0.98, 1.38),
        arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=1.0),
        fontsize=7.5, color=PAL["blue"],
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["blue"], alpha=0.94),
    )
    ax.text(0.52, 0.39, "B:R$_{\\mathrm{rel}} = 0.5$", fontsize=7.3, color=PAL["green"], va="bottom")
    ax.text(2.22, 0.83, "R:FR = 0.8", fontsize=7.3, color=PAL["purple"], ha="right", va="bottom")
    ax.set_xlabel("Relative Blue:Red Photon Ratio, B:R$_{\\mathrm{rel}}$ (vs. AM1.5G)")
    ax.set_ylabel("Red:Far-Red Photon Ratio, R:FR (660/730 nm)")
    ax.set_xlim(-0.05, 2.26)
    ax.set_ylim(0.35, 2.75)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.3)
    ax.set_title("(d) Agronomic Spectral Envelopes Across Full 2D Pareto Fronts")

    save_fig(fig, "fig7_upscaling_and_agronomy")


def make_figS1_rl_scaling_and_tol10(dqn_summary: dict[str, Any], tol10_summary: dict[str, Any]) -> None:
    s3 = json.loads((RES_DIR / "benchmark" / "study3_benchmark_summary.json").read_text(encoding="utf-8"))
    s4 = json.loads((RES_DIR / "robust_sensitivity" / "studies_4_5_summary.json").read_text(encoding="utf-8"))["study4_robust"]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))

    # (a)-(b) 10x-budget DQN scaling vs MOBO-ParEGO & NSGA-II reference lines
    for col, arch in enumerate(ARCHES):
        ax = axes[0, col]
        cps = np.array(DQN_CHECKPOINTS, dtype=float)
        dqn_m = np.array([dqn_summary[arch]["anytime_mean"][str(c)] for c in DQN_CHECKPOINTS])
        dqn_s = np.array([dqn_summary[arch]["anytime_sd"][str(c)] for c in DQN_CHECKPOINTS])

        ax.plot(cps, dqn_m, "-o", color=PAL["vermilion"], lw=2.2, ms=5.0, label="Double-DQN (10× budget, $n=5$)")
        ax.fill_between(cps, dqn_m - dqn_s, dqn_m + dqn_s, color=PAL["vermilion"], alpha=0.18)

        mobo_400 = s3[arch]["by_algo"]["MOBO-ParEGO"]["anytime_mean"]["400"]
        mobo_2k = s3[arch]["by_algo"]["MOBO-ParEGO"]["hv_mean"]
        nsga_2k = s3[arch]["by_algo"]["NSGA-II"]["hv_mean"]
        sobol_2k = s3[arch]["by_algo"]["Sobol"]["hv_mean"]

        ax.axhline(mobo_2k, color=PAL["blue"], ls="-", lw=1.7, label=f"MOBO-ParEGO @ 2k ({mobo_2k:.5f})")
        ax.axhline(nsga_2k, color=PAL["green"], ls="--", lw=1.6, label=f"NSGA-II @ 2k ({nsga_2k:.5f})")
        ax.axhline(mobo_400, color=PAL["sky"], ls=":", lw=1.6, label=f"MOBO-ParEGO @ 400 ({mobo_400:.5f})")
        ax.axhline(sobol_2k, color=PAL["gray"], ls="-.", lw=1.3, label=f"Sobol @ 2k ({sobol_2k:.5f})")
        ax.axvline(2000, color=PAL["black"], ls=":", lw=1.0, alpha=0.6)

        ax.set_xscale("log")
        ax.set_xlabel("Cumulative Physics Evaluations ($N_{\\mathrm{eval}}$, log scale)")
        ax.set_ylabel("2D Hypervolume (ref = (0, 0))")
        ax.set_xlim(180, 23000)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)
        pl = "(a)" if col == 0 else "(b)"
        short_name = "Arch A (a-Si:H)" if col == 0 else "Arch B (PTB7:PC$_{71}$BM)"
        ax.set_title(f"{pl} 10×-Budget DQN Scaling: {short_name}")

    # (c)-(d) +/-5% vs +/-10% Nominal vs Robust CVaR95 CPF drop at matched CPF targets
    for col, arch in enumerate(ARCHES):
        ax = axes[1, col]
        s4_map = {c["cpf_target_pct"]: c for c in s4[arch]["matched_cpf_comparisons"]}
        t10_map = {c["cpf_target_pct"]: c for c in tol10_summary[arch]["matched_cpf_comparisons"]}
        targets = sorted(set(s4_map.keys()) & set(t10_map.keys()))

        x_pos = np.arange(len(targets))
        w = 0.19
        nom5 = [s4_map[t]["nominal_design"]["cpf_drop_cvar95_pp"] for t in targets]
        rob5 = [s4_map[t]["robust_design"]["cpf_drop_cvar95_pp"] for t in targets]
        nom10 = [t10_map[t]["nominal"]["cpf_drop_cvar95_pp"] for t in targets]
        rob10 = [t10_map[t]["robust_10pct"]["cpf_drop_cvar95_pp"] for t in targets]

        ax.bar(x_pos - 1.55 * w, nom5, width=w, color=PAL["sky"], label="Nominal (±5% tol.)")
        ax.bar(x_pos - 0.55 * w, rob5, width=w, color=PAL["blue"], label="Robust-5% (±5% tol.)")
        ax.bar(x_pos + 0.50 * w, nom10, width=w, color=PAL["orange"], label="Nominal (±10% tol.)")
        ax.bar(x_pos + 1.55 * w, rob10, width=w, color=PAL["vermilion"], label="Robust-10% (±10% tol.)")

        for i, t in enumerate(targets):
            ax.text(x_pos[i] + 0.50 * w, nom10[i] + 0.08, f"{nom10[i]:.1f}", ha="center", va="bottom", fontsize=6.9)
            ax.text(x_pos[i] + 1.55 * w, rob10[i] + 0.08, f"{rob10[i]:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"CPF≥{int(t)}%" for t in targets])
        ax.set_ylabel("Worst-5% Tail Drop, $\\Delta$CPF$_{\\mathrm{CVaR95}}$ (pp)")
        ax.set_ylim(0, max(nom10 + rob10) * 1.28)
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3, ncol=2)
        pl = "(c)" if col == 0 else "(d)"
        short_name = "Arch A (a-Si:H)" if col == 0 else "Arch B (PTB7:PC$_{71}$BM)"
        ax.set_title(f"{pl} Tolerance Tail Drop (±5% vs. ±10%): {short_name}")

    save_fig(fig, "figS1_rl_scaling_and_tol10")


def main() -> None:
    t_all = time.perf_counter()
    ctx = mp.get_context("spawn")

    # ------------------------------------------------------------------
    # H1: 10x-Budget DQN Scaling (10 runs)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    dqn_tasks = [(arch, s) for arch in ARCHES for s in DQN_SEEDS]
    print(f"[H1] Running {len(dqn_tasks)} high-budget DQN runs (N_eval={DQN_BUDGET}) on 4 workers...", flush=True)
    dqn_runs = []
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        futs = [ex.submit(_run_dqn_20k, t) for t in dqn_tasks]
        for fut in as_completed(futs):
            r = fut.result()
            dqn_runs.append(r)
            print(f"  [H1] {r['arch_id']} seed={r['seed']} HV@20k={r['hv_curve'][DQN_BUDGET]:.6f} ({r['elapsed_s']:.1f}s)", flush=True)

    s3 = json.loads((RES_DIR / "benchmark" / "study3_benchmark_summary.json").read_text(encoding="utf-8"))
    dqn_rows = []
    dqn_summary: dict[str, Any] = {}
    for arch in ARCHES:
        sub = [r for r in dqn_runs if r["arch_id"] == arch]
        sub.sort(key=lambda x: x["seed"])
        for r in sub:
            row = {"arch_id": arch, "seed": r["seed"], "elapsed_s": r["elapsed_s"], "hv_20000": r["hv_curve"][DQN_BUDGET]}
            for cp in DQN_CHECKPOINTS:
                row[f"hv_{cp}"] = r["hv_curve"][cp]
            dqn_rows.append(row)
        hvs20 = np.array([r["hv_curve"][DQN_BUDGET] for r in sub])
        mobo_400 = s3[arch]["by_algo"]["MOBO-ParEGO"]["anytime_mean"]["400"]
        mobo_2k = s3[arch]["by_algo"]["MOBO-ParEGO"]["hv_mean"]
        nsga_2k = s3[arch]["by_algo"]["NSGA-II"]["hv_mean"]
        dqn_2k = s3[arch]["by_algo"]["DQN"]["hv_mean"]
        dqn_summary[arch] = {
            "n_seeds": len(sub),
            "budget": DQN_BUDGET,
            "hv_20k_mean": float(np.mean(hvs20)),
            "hv_20k_sd": float(np.std(hvs20, ddof=1)),
            "hv_20k_max": float(np.max(hvs20)),
            "time_mean_s": float(np.mean([r["elapsed_s"] for r in sub])),
            "anytime_mean": {str(cp): float(np.mean([r["hv_curve"][cp] for r in sub])) for cp in DQN_CHECKPOINTS},
            "anytime_sd": {str(cp): float(np.std([r["hv_curve"][cp] for r in sub], ddof=1)) for cp in DQN_CHECKPOINTS},
            "ref_mobo_400": float(mobo_400),
            "ref_mobo_2000": float(mobo_2k),
            "ref_nsga2_2000": float(nsga_2k),
            "ref_dqn_2000": float(dqn_2k),
            "gap_vs_mobo_2k_pct": float((np.mean(hvs20) - mobo_2k) / mobo_2k * 100.0),
            "gap_vs_nsga2_2k_pct": float((np.mean(hvs20) - nsga_2k) / nsga_2k * 100.0),
            "gap_vs_mobo_400_pct": float((np.mean(hvs20) - mobo_400) / mobo_400 * 100.0),
            "reached_mobo_400_in_20k": bool(np.mean(hvs20) >= mobo_400),
            "reached_nsga2_2k_in_20k": bool(np.mean(hvs20) >= nsga_2k),
        }
    pd.DataFrame(dqn_rows).to_csv(HARD_DIR / "h1_dqn_20k_seeds.csv", index=False)
    print(f"[H1] Done in {time.perf_counter() - t0:.1f} s.", flush=True)

    # ------------------------------------------------------------------
    # H2: Monolithic Strip-Width Upscaling (24 NSGA-II runs)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    w_tasks = [(arch, w_cm, s) for arch in ARCHES for w_cm in STRIP_WIDTHS_CM for s in W_SEEDS]
    print(f"[H2] Running {len(w_tasks)} strip-width upscaling NSGA-II runs on 4 workers...", flush=True)
    w_runs = []
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        for r in ex.map(_run_wstrip_seed, w_tasks):
            w_runs.append(r)

    w_summary: dict[str, Any] = {}
    for arch in ARCHES:
        base_sim = DeviceSimulator(arch)
        var_names = list(base_sim.spec.var_names)
        w_summary[arch] = {"by_width": {}}
        frontiers_by_w: dict[float, pd.DataFrame] = {}

        for w_cm in STRIP_WIDTHS_CM:
            sim_w = DeviceSimulator(arch)
            sim_w.elec_params = dataclasses.replace(sim_w.elec_params, strip_width_cm=float(w_cm))
            sub = [r for r in w_runs if r["arch_id"] == arch and abs(r["w_cm"] - w_cm) < 1e-9]
            X_all = np.vstack([np.asarray(r["X"], dtype=float) for r in sub])
            F_all = np.vstack([np.asarray(r["F"], dtype=float) for r in sub])
            nd_idx = NonDominatedSorting().do(F_all, only_non_dominated_front=True)
            rows = []
            for x in X_all[nd_idx]:
                ev = sim_w.evaluate(x, theta_deg=0.0)
                row = {k: float(v) for k, v in zip(var_names, x)}
                row.update(ev)
                rows.append(row)
            df_w = pd.DataFrame(rows).sort_values("pce_pct").reset_index(drop=True)
            df_w.to_csv(HARD_DIR / f"frontier_{arch}_W{w_cm:.1f}cm.csv", index=False)
            frontiers_by_w[w_cm] = df_w

            knee = df_w.loc[df_w["lue_cpf_pct"].idxmax()]
            c35 = df_w[df_w["cpf_field_pct"] >= 35.0].sort_values("pce_pct", ascending=False).iloc[0]
            hv_val = float(HV(ref_point=np.array([0.0, 0.0]))(np.column_stack([-df_w["pce"], -df_w["cpf_field"]])))
            w_summary[arch]["by_width"][f"{w_cm:.1f}"] = {
                "n_nd": int(len(df_w)),
                "hv_2d": hv_val,
                "max_pce_pct": float(df_w["pce_pct"].max()),
                "max_lue_cpf_pct": float(knee["lue_cpf_pct"]),
                "knee_pce_pct": float(knee["pce_pct"]),
                "knee_cpf_pct": float(knee["cpf_field_pct"]),
                "knee_d_Ag_nm": float(knee["d_Ag"]),
                "knee_r_s_ohm_cm2": float(knee["r_s_ohm_cm2"]),
                "knee_ff": float(knee["ff"]),
                "at_cpf35": {
                    "pce_pct": float(c35["pce_pct"]),
                    "cpf_pct": float(c35["cpf_field_pct"]),
                    "d_Ag": float(c35["d_Ag"]),
                    "d_ITO": float(c35["d_ITO"]),
                    "r_s_ohm_cm2": float(c35["r_s_ohm_cm2"]),
                    "ff": float(c35["ff"]),
                },
            }

        # Evaluate naive 0.2 cm design (at CPF >= 35%) when deployed unadapted at 1.5 cm module strip!
        df_02 = frontiers_by_w[0.2]
        c35_02 = df_02[df_02["cpf_field_pct"] >= 35.0].sort_values("pce_pct", ascending=False).iloc[0]
        x_02 = np.array([c35_02[k] for k in var_names], dtype=float)
        sim_15 = DeviceSimulator(arch)
        sim_15.elec_params = dataclasses.replace(sim_15.elec_params, strip_width_cm=1.5)
        ev_naive = sim_15.evaluate(x_02, theta_deg=0.0)
        coupled_15 = w_summary[arch]["by_width"]["1.5"]["at_cpf35"]
        w_summary[arch]["naive_0p2_at_1p5_cpf35"] = {
            "d_Ag": float(c35_02["d_Ag"]),
            "d_ITO": float(c35_02["d_ITO"]),
            "pce_at_0p2_pct": float(c35_02["pce_pct"]),
            "pce_pct": float(ev_naive["pce_pct"]),
            "cpf_pct": float(ev_naive["cpf_field_pct"]),
            "ff_at_0p2": float(c35_02["ff"]),
            "ff_at_1p5": float(ev_naive["ff"]),
            "r_s_at_1p5_ohm_cm2": float(ev_naive["r_s_ohm_cm2"]),
            "coupled_recovery_pce_pp": float(coupled_15["pce_pct"] - ev_naive["pce_pct"]),
            "coupled_recovery_ff_pp": float((coupled_15["ff"] - ev_naive["ff"]) * 100.0),
        }
    print(f"[H2] Done in {time.perf_counter() - t0:.1f} s.", flush=True)

    # ------------------------------------------------------------------
    # H3: Industrial +/-10% Coating-Tolerance Stress Test (6 runs + MC500)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    r10_tasks = [(arch, s) for arch in ARCHES for s in [0, 1, 2]]
    print(f"[H3] Running {len(r10_tasks)} Robust-10% NSGA-II runs on 4 workers...", flush=True)
    r10_runs = []
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        for r in ex.map(_run_robust10_seed, r10_tasks):
            r10_runs.append(r)

    tol10_summary: dict[str, Any] = {}
    for arch in ARCHES:
        sim = DeviceSimulator(arch)
        var_names = list(sim.spec.var_names)
        d = len(var_names)
        sub = [r for r in r10_runs if r["arch_id"] == arch]
        X_all = np.vstack([np.asarray(r["X"], dtype=float) for r in sub])
        F_all = np.vstack([np.asarray(r["F"], dtype=float) for r in sub])
        nd_idx = NonDominatedSorting().do(F_all, only_non_dominated_front=True)
        rows = []
        for x in X_all[nd_idx]:
            ev = sim.evaluate(x, theta_deg=0.0)
            row = {k: float(v) for k, v in zip(var_names, x)}
            row.update(ev)
            rows.append(row)
        df_r10 = pd.DataFrame(rows).sort_values("pce_pct").reset_index(drop=True)
        df_r10.to_csv(HARD_DIR / f"frontier_robust10_{arch}.csv", index=False)

        df_nom = pd.read_csv(RES_DIR / "pareto" / f"frontier_{arch}_2d_cpf.csv").sort_values("pce_pct").reset_index(drop=True)
        rng = np.random.default_rng(2026)
        mc_mults_10 = 1.0 + np.clip(rng.normal(0.0, 0.05, size=(500, d)), -0.10, 0.10)

        comps = []
        for ct in [25.0, 30.0, 35.0, 40.0, 45.0]:
            if df_nom["cpf_field_pct"].max() < ct or df_r10["cpf_field_pct"].max() < ct:
                continue
            if df_nom["cpf_field_pct"].min() > ct or df_r10["cpf_field_pct"].min() > ct:
                continue
            rn = df_nom[df_nom["cpf_field_pct"] >= ct].sort_values("pce_pct", ascending=False).iloc[0]
            rr = df_r10[df_r10["cpf_field_pct"] >= ct].sort_values("pce_pct", ascending=False).iloc[0]
            xn = np.array([rn[k] for k in var_names], dtype=float)
            xr = np.array([rr[k] for k in var_names], dtype=float)
            st_n = _eval_mc_tol(sim, xn, mc_mults_10)
            st_r = _eval_mc_tol(sim, xr, mc_mults_10)
            comps.append({
                "cpf_target_pct": ct,
                "nominal": st_n,
                "robust_10pct": st_r,
                "delta_cvar95_pce_pp": st_r["mc500_pce"]["cvar95"] - st_n["mc500_pce"]["cvar95"],
                "delta_cvar95_cpf_pp": st_r["mc500_cpf"]["cvar95"] - st_n["mc500_cpf"]["cvar95"],
                "delta_cpf_sd_pp": st_r["mc500_cpf"]["sd"] - st_n["mc500_cpf"]["sd"],
                "cpf_sd_reduction_pct": (st_r["mc500_cpf"]["sd"] - st_n["mc500_cpf"]["sd"]) / max(st_n["mc500_cpf"]["sd"], 1e-12) * 100.0,
            })
        tol10_summary[arch] = {"matched_cpf_comparisons": comps}
    print(f"[H3] Done in {time.perf_counter() - t0:.1f} s.", flush=True)

    # ------------------------------------------------------------------
    # H4: Agronomic Spectral Boundary & Wilken Ledger
    # ------------------------------------------------------------------
    h4 = compute_h4_audits()

    full_summary = {
        "h1_dqn_20k_scaling": dqn_summary,
        "h2_strip_width_upscaling": w_summary,
        "h3_industrial_tol10": tol10_summary,
        "h4_agronomy_and_wilken": h4,
        "total_runtime_s": float(time.perf_counter() - t_all),
    }
    out_json = HARD_DIR / "hardening_summary.json"
    out_json.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)

    # Generate Fig. 7 (Main Text) and Fig. S1 (SI)
    make_fig7_upscaling_and_agronomy(w_summary)
    make_figS1_rl_scaling_and_tol10(dqn_summary, tol10_summary)

    # Print crisp audit readout
    print("\n================ Q1 HARDENING SUMMARY ================")
    for arch in ARCHES:
        d1 = dqn_summary[arch]
        print(
            f"[H1 {arch}] DQN@20k HV={d1['hv_20k_mean']:.6f}±{d1['hv_20k_sd']:.6f} "
            f"(vs MOBO@400={d1['ref_mobo_400']:.6f} [{d1['gap_vs_mobo_400_pct']:+.2f}%], "
            f"NSGA2@2k={d1['ref_nsga2_2000']:.6f} [{d1['gap_vs_nsga2_2k_pct']:+.2f}%], "
            f"MOBO@2k={d1['ref_mobo_2000']:.6f} [{d1['gap_vs_mobo_2k_pct']:+.2f}%])"
        )
    for arch in ARCHES:
        print(f"\n[H2 {arch}] Strip-width upscaling (CPF>=35% & peak LUE):")
        for w_cm in STRIP_WIDTHS_CM:
            bw = w_summary[arch]["by_width"][f"{w_cm:.1f}"]
            c35 = bw["at_cpf35"]
            print(
                f"  W={w_cm:.1f} cm: peak LUE={bw['max_lue_cpf_pct']:.3f}%, max PCE={bw['max_pce_pct']:.2f}% | "
                f"@CPF35: PCE={c35['pce_pct']:.2f}%, d_Ag={c35['d_Ag']:.2f} nm, Rs={c35['r_s_ohm_cm2']:.2f} ohm cm2, FF={c35['ff']:.3f}"
            )
        nd = w_summary[arch]["naive_0p2_at_1p5_cpf35"]
        print(
            f"  Naive 0.2cm@1.5cm: PCE={nd['pce_pct']:.2f}% (FF={nd['ff_at_1p5']:.3f}, Rs={nd['r_s_at_1p5_ohm_cm2']:.2f}) -> "
            f"Coupled opt recovers {nd['coupled_recovery_pce_pp']:+.2f} pp PCE ({nd['coupled_recovery_ff_pp']:+.1f} pp FF)"
        )
    for arch in ARCHES:
        print(f"\n[H3 {arch}] Industrial +/-10% tolerance (N_MC=500):")
        for c in tol10_summary[arch]["matched_cpf_comparisons"]:
            sn, sr = c["nominal"], c["robust_10pct"]
            print(
                f"  CPF>={c['cpf_target_pct']:4.1f}% | Nom: CPF_CVaR95={sn['mc500_cpf']['cvar95']:.2f}% (drop={sn['cpf_drop_cvar95_pp']:.2f}, SD={sn['mc500_cpf']['sd']:.2f}), "
                f"PCE_CVaR95={sn['mc500_pce']['cvar95']:.2f}% | "
                f"Rob10: CPF_CVaR95={sr['mc500_cpf']['cvar95']:.2f}% (drop={sr['cpf_drop_cvar95_pp']:.2f}, SD={sr['mc500_cpf']['sd']:.2f}, {c['cpf_sd_reduction_pct']:+.1f}%), "
                f"dCVaR_CPF={c['delta_cvar95_cpf_pp']:+.2f} pp, dCVaR_PCE={c['delta_cvar95_pce_pp']:+.2f} pp"
            )
    print("\n[H4] Wilken (2015) transparent ledger:")
    for k, v in h4["wilken_2015_ledger"].items():
        print(f"  {k:22s} (n={v['n']:2d}): Jsc r={v['jsc_r']:.3f}, R2={v['jsc_r2']:.3f}, MAE={v['jsc_mae_mA_cm2']:.2f} | PCE r={v['pce_r']:.3f}, R2={v['pce_r2']:.3f}, MAE={v['pce_mae_pp']:.2f} pp")
    print(f"\nTotal runtime: {time.perf_counter() - t_all:.1f} s.")


def replot_from_saved() -> None:
    """Enrich saved hardening_summary.json with d_ITO from saved CSVs and re-render fig7 & figS1."""
    out_json = HARD_DIR / "hardening_summary.json"
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    w_summary = summary["h2_strip_width_upscaling"]
    for arch in ARCHES:
        for w_cm in STRIP_WIDTHS_CM:
            df_w = pd.read_csv(HARD_DIR / f"frontier_{arch}_W{w_cm:.1f}cm.csv")
            c35 = df_w[df_w["cpf_field_pct"] >= 35.0].sort_values("pce_pct", ascending=False).iloc[0]
            w_summary[arch]["by_width"][f"{w_cm:.1f}"]["at_cpf35"]["d_ITO"] = float(c35["d_ITO"])
            if abs(w_cm - 0.2) < 1e-9:
                w_summary[arch]["naive_0p2_at_1p5_cpf35"]["d_ITO"] = float(c35["d_ITO"])
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_fig7_upscaling_and_agronomy(w_summary)
    make_figS1_rl_scaling_and_tol10(summary["h1_dqn_20k_scaling"], summary["h3_industrial_tol10"])


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        replot_from_saved()
    else:
        main()
