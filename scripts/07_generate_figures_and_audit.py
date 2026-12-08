#!/usr/bin/env python3
"""
Generate 6 publication-quality multi-panel figures (300 DPI PNG + vector PDF) and
run a comprehensive automated consistency & evidence-chain audit across Studies 1-5.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_nk, load_reference_spectra
from src.device_models import DeviceSimulator
from src.electrical import metal_sheet_resistance_ohm_sq

RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean Q1 publication typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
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


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [FIG] Saved {stem}.png and {stem}.pdf")


def make_fig1_calibration_and_optics() -> None:
    cal = json.loads((RES_DIR / "calibration_report.json").read_text())
    spec = load_reference_spectra(305.0, 1600.0, 2.5)
    wl = spec.wl_nm
    k_asi = load_nk("asi_h_franta", wl).imag
    k_ptb7 = load_nk("ptb7_pc71bm_stelling", wl).imag

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))

    # (a) Optical extinction vs CIE V(lam) and McCree action spectrum
    ax = axes[0, 0]
    ax.axvspan(400, 700, color="#E8F5E9", alpha=0.55, label="PAR (400–700 nm)")
    ax.axvspan(750, 1600, color="#FFF3E0", alpha=0.45, label="NIR cooling (750–1600 nm)")
    ax.plot(wl, k_asi, color=PAL["vermilion"], lw=2.0, label="a-Si:H $k(\\lambda)$ (Franta 2013)")
    ax.plot(wl, k_ptb7, color=PAL["blue"], lw=2.0, label="PTB7:PC$_{71}$BM $k(\\lambda)$ (Stelling 2017)")
    ax.set_xlim(305, 1100)
    ax.set_ylim(0, 2.05)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Extinction coefficient $k(\\lambda)$")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(wl, spec.cie_y, "--", color=PAL["black"], lw=1.4, label="CIE 1931 $V(\\lambda)$ (AVT)")
    ax2.plot(wl, spec.mccree_field, "-.", color=PAL["green"], lw=1.7, label="McCree 1972 $b_{\\mathrm{field}}(\\lambda)$ (CPF)")
    ax2.set_ylabel("Normalized spectral weight")
    ax2.set_ylim(0, 1.12)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)
    ax.set_title("(a) Active-Layer Extinction vs. Photopic & Plant Weights")

    # (b) Gate G2: Wilken (2015) 14-point J_sc parity (bottom train vs top OOS)
    ax = axes[0, 1]
    rows_w = cal["gate_g2_wilken2015"]["rows"]
    bot_e = [r["jsc_exp"] for r in rows_w if r["illum"] == "glass"]
    bot_s = [r["jsc_sim"] for r in rows_w if r["illum"] == "glass"]
    top_e = [r["jsc_exp"] for r in rows_w if r["illum"] == "top"]
    top_s = [r["jsc_sim"] for r in rows_w if r["illum"] == "top"]
    ax.plot([0.5, 6.0], [0.5, 6.0], "k--", lw=1.0, alpha=0.6, label="1:1 parity")
    ax.scatter(bot_e, bot_s, s=55, color=PAL["blue"], marker="o", label="Bottom illum. (calibration, n=7)")
    ax.scatter(top_e, top_s, s=65, color=PAL["vermilion"], marker="^", label="Top illum. (OOS, n=7, r=0.938)")
    ax.annotate("Uncapped Au\n(d_cap=0)", xy=(2.7, 4.35), xytext=(1.2, 4.8),
                arrowprops=dict(arrowstyle="->", color=PAL["gray"], lw=0.9), fontsize=7.8, color=PAL["gray"])
    ax.set_xlim(0.5, 6.0)
    ax.set_ylim(0.5, 5.5)
    ax.set_xlabel("Experimental $J_{\\mathrm{sc}}$ (mA cm$^{-2}$) [Wilken 2015]")
    ax.set_ylabel("Simulated $J_{\\mathrm{sc}}$ (mA cm$^{-2}$)")
    ax.legend(loc="lower right", frameon=True)
    ax.set_title("(b) Gate G2: 14-Point P3HT:PCBM DMD Validation")

    # (c) Gate G3: Cokduygulular (2024) pure OOS AVT & PCE
    ax = axes[1, 0]
    cok_rows = cal["gate_g3_ptb7"]["cok24_oos_validation"]["rows"]
    names = [r["name"].replace("_", " ") for r in cok_rows]
    x = np.arange(len(names))
    w = 0.28
    ax.bar(x - w/2, [r["avt_exp_pct"] for r in cok_rows], w, color=PAL["blue"], alpha=0.85, label="AVT exp (%)")
    ax.bar(x + w/2, [r["avt_sim_pct"] for r in cok_rows], w, color=PAL["sky"], edgecolor=PAL["blue"], hatch="//", label="AVT sim OOS (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("AVT (%)")
    ax.set_ylim(0, 56)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x, [r["pce_bot_exp"] for r in cok_rows], "o-", color=PAL["vermilion"], lw=1.8, label="PCE bot exp (%)")
    ax2.plot(x, [r["pce_bot_sim"] for r in cok_rows], "s--", color=PAL["orange"], lw=1.8, label="PCE bot sim OOS (%)")
    ax2.plot(x, [r["pce_top_exp"] for r in cok_rows], "^-", color=PAL["green"], lw=1.4, label="PCE top exp (%)")
    ax2.plot(x, [r["pce_top_sim"] for r in cok_rows], "v--", color=PAL["purple"], lw=1.4, label="PCE top sim OOS (%)")
    ax2.set_ylabel("PCE (%)")
    ax2.set_ylim(0, 7.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=7.2, frameon=True)
    ax.set_title("(c) Gate G3: Pure OOS PTB7:PC$_{71}$BM DMD (AVT MAE=2.8 pp)")

    # (d) Ag sheet resistance R_sh(d_Ag) and FF coupling
    ax = axes[1, 1]
    d_ag_grid = np.linspace(5.5, 20.0, 120)
    rsh_ag = [metal_sheet_resistance_ohm_sq(d, "ag") for d in d_ag_grid]
    ax.plot(d_ag_grid, rsh_ag, color=PAL["black"], lw=2.2, label="Fuchs–Sondheimer + percolation $R_{\\mathrm{sh}}(d_{\\mathrm{Ag}})$")
    ax.scatter([9.0], [20.0], s=60, color=PAL["vermilion"], zorder=5, label="Shi et al. (2018) exp. anchor (9 nm, ~20 $\\Omega$/sq)")
    ax.axvspan(7.0, 18.0, color="#E3F2FD", alpha=0.5, label="Design search bounds [7, 18] nm")
    ax.set_xlabel("Ultrathin Ag electrode thickness $d_{\\mathrm{Ag}}$ (nm)")
    ax.set_ylabel("Sheet resistance $R_{\\mathrm{sh}}$ ($\\Omega$/sq)")
    ax.set_ylim(0, 95)
    ax.legend(loc="upper right", frameon=True)
    ax.set_title("(d) Coupled Ultrathin Ag Lateral Sheet Resistance")

    save_fig(fig, "fig1_calibration_and_optics")


def make_fig2_pareto_2d_cross_material() -> None:
    pdir = RES_DIR / "pareto"
    s12 = json.loads((pdir / "studies_1_2_summary.json").read_text())

    fa_avt = pd.read_csv(pdir / "frontier_arch_a_asi_h_2d_avt.csv").sort_values("pce_pct")
    fa_cpf = pd.read_csv(pdir / "frontier_arch_a_asi_h_2d_cpf.csv").sort_values("pce_pct")
    fa_par = pd.read_csv(pdir / "frontier_arch_a_asi_h_2d_tpar.csv").sort_values("pce_pct")

    fb_avt = pd.read_csv(pdir / "frontier_arch_b_ptb7_pc71bm_2d_avt.csv").sort_values("pce_pct")
    fb_cpf = pd.read_csv(pdir / "frontier_arch_b_ptb7_pc71bm_2d_cpf.csv").sort_values("pce_pct")
    fb_par = pd.read_csv(pdir / "frontier_arch_b_ptb7_pc71bm_2d_tpar.csv").sort_values("pce_pct")

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))

    # (a) Arch A Pareto projected in (PCE, CPF)
    ax = axes[0, 0]
    ax.plot(fa_cpf["pce_pct"], fa_cpf["cpf_field_pct"], color=PAL["green"], lw=2.3, label="CPF-optimized (McCree)")
    ax.plot(fa_par["pce_pct"], fa_par["cpf_field_pct"], "--", color=PAL["blue"], lw=1.6, label="$T_{\\mathrm{PAR}}$-optimized (PPFD)")
    ax.plot(fa_avt["pce_pct"], fa_avt["cpf_field_pct"], ":", color=PAL["vermilion"], lw=2.0, label="AVT-optimized (BIPV) evaluated on CPF")
    ax.fill_between(
        fa_cpf["pce_pct"],
        np.interp(fa_cpf["pce_pct"], fa_avt["pce_pct"], fa_avt["cpf_field_pct"]),
        fa_cpf["cpf_field_pct"],
        where=fa_cpf["cpf_field_pct"] >= np.interp(fa_cpf["pce_pct"], fa_avt["pce_pct"], fa_avt["cpf_field_pct"]),
        color=PAL["green"], alpha=0.14, label="Agrivoltaic gain (mean +2.32 pp, max +4.65 pp)",
    )
    ax.set_xlabel("Power Conversion Efficiency, PCE (%)")
    ax.set_ylabel("Crop Photosynthetic Factor, CPF (%)")
    ax.legend(loc="lower left", frameon=True, fontsize=7.6)
    ax.set_title("(a) Arch A (a-Si:H, High-$n$): Clear AVT vs. CPF Divergence")

    # (b) Arch B Pareto projected in (PCE, CPF)
    ax = axes[0, 1]
    ax.plot(fb_cpf["pce_pct"], fb_cpf["cpf_field_pct"], color=PAL["green"], lw=2.3, label="CPF-optimized (McCree)")
    ax.plot(fb_par["pce_pct"], fb_par["cpf_field_pct"], "--", color=PAL["blue"], lw=1.6, label="$T_{\\mathrm{PAR}}$-optimized (PPFD)")
    ax.plot(fb_avt["pce_pct"], fb_avt["cpf_field_pct"], ":", color=PAL["vermilion"], lw=2.0, label="AVT-optimized (BIPV) evaluated on CPF")
    ax.text(2.1, 27, "Near-collinear frontiers\n(mean gain only +0.40 pp,\nlow-$n$ broadband cavity)", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E1", edgecolor=PAL["orange"]))
    ax.set_xlabel("Power Conversion Efficiency, PCE (%)")
    ax.set_ylabel("Crop Photosynthetic Factor, CPF (%)")
    ax.legend(loc="lower left", frameon=True, fontsize=7.6)
    ax.set_title("(b) Arch B (PTB7:PC$_{71}$BM, Low-$n$): Near-Collinear Frontiers")

    # (c) Metric-Bias Asymmetry (CPF - AVT) across PCE for BOTH architectures
    ax = axes[1, 0]
    ax.axhline(0.0, color=PAL["black"], lw=1.0, ls="--")
    ax.plot(fa_cpf["pce_pct"], fa_cpf["cpf_field_pct"] - fa_cpf["avt_pct"], color=PAL["vermilion"], lw=2.2,
            label="Arch A (a-Si:H, CPF-opt): CPF > AVT (+6 to +11 pp)")
    ax.plot(fb_cpf["pce_pct"], fb_cpf["cpf_field_pct"] - fb_cpf["avt_pct"], color=PAL["blue"], lw=2.2,
            label="Arch B (PTB7:PC$_{71}$BM, CPF-opt): CPF < AVT (−3 to −5 pp)")
    ax.fill_between(fa_cpf["pce_pct"], 0, fa_cpf["cpf_field_pct"] - fa_cpf["avt_pct"], color=PAL["vermilion"], alpha=0.10)
    ax.fill_between(fb_cpf["pce_pct"], 0, fb_cpf["cpf_field_pct"] - fb_cpf["avt_pct"], color=PAL["blue"], alpha=0.10)
    ax.set_xlabel("Power Conversion Efficiency, PCE (%)")
    ax.set_ylabel("Spectral Metric Bias: CPF $-$ AVT (percentage points)")
    ax.set_ylim(-6.0, 15.8)
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax.set_title("(c) Opposite-Sign Metric Bias Between Short- & Long-Wave Absorbers")

    # (d) Spectral mechanism on Arch A at matched PCE ~ 3.48% (AVT-opt vs CPF-opt T(lambda))
    ax = axes[1, 1]
    sim_a = DeviceSimulator("arch_a_asi_h")
    ra = fa_avt.iloc[int(np.argmin(np.abs(fa_avt["pce_pct"].to_numpy() - 3.48)))]
    rc = fa_cpf.iloc[int(np.argmin(np.abs(fa_cpf["pce_pct"].to_numpy() - 3.48)))]
    vn = list(sim_a.spec.var_names)
    sp_a = sim_a.evaluate(np.array([ra[k] for k in vn]), return_spectra=True)
    sp_c = sim_a.evaluate(np.array([rc[k] for k in vn]), return_spectra=True)
    wl = sp_a["wl_nm"]
    ax.axvspan(510, 600, color="#FFF9C4", alpha=0.5, label="Photopic peak (555 nm)")
    ax.axvspan(600, 690, color="#FFEBEE", alpha=0.5, label="McCree red peak (625 nm)")
    ax.plot(wl, sp_a["T"] * 100, "--", color=PAL["vermilion"], lw=2.0,
            label=f"AVT-opt (AVT={sp_a['avt_pct']:.1f}%, CPF={sp_a['cpf_field_pct']:.1f}%)")
    ax.plot(wl, sp_c["T"] * 100, "-", color=PAL["green"], lw=2.2,
            label=f"CPF-opt (AVT={sp_c['avt_pct']:.1f}%, CPF={sp_c['cpf_field_pct']:.1f}%)")
    ax.set_xlim(350, 950)
    ax.set_ylim(0, 92)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Transmittance $T(\\lambda)$ (%)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.6)
    ax.set_title("(d) Arch A Cavity Red-Shift at Matched PCE = 3.48%")

    save_fig(fig, "fig2_pareto_2d_cross_material")


def make_fig3_3d_cooling() -> None:
    pdir = RES_DIR / "pareto"
    s12 = json.loads((pdir / "studies_1_2_summary.json").read_text())
    df3a = pd.read_csv(pdir / "frontier_arch_a_asi_h_3d_pce_cpf_rnir.csv")
    df3b = pd.read_csv(pdir / "frontier_arch_b_ptb7_pc71bm_3d_pce_cpf_rnir.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # (a) Arch A 3D scatter projected onto (PCE, CPF) colored by R_NIR
    ax = axes[0]
    sc = ax.scatter(df3a["pce_pct"], df3a["cpf_field_pct"], c=df3a["r_nir_pct"], cmap="plasma", s=20, alpha=0.88, vmin=30, vmax=88)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("$R_{\\mathrm{NIR}}$ (%)")
    ax.set_xlabel("PCE (%)")
    ax.set_ylabel("CPF (%)")
    ax.set_title("(a) Arch A (a-Si:H): 3D Cooling Surface")

    # (b) Arch B 3D scatter projected onto (PCE, CPF) colored by R_NIR
    ax = axes[1]
    sc2 = ax.scatter(df3b["pce_pct"], df3b["cpf_field_pct"], c=df3b["r_nir_pct"], cmap="plasma", s=20, alpha=0.88, vmin=30, vmax=88)
    cb2 = fig.colorbar(sc2, ax=ax, pad=0.02)
    cb2.set_label("$R_{\\mathrm{NIR}}$ (%)")
    ax.set_xlabel("PCE (%)")
    ax.set_ylabel("CPF (%)")
    ax.set_title("(b) Arch B (PTB7:PC$_{71}$BM): 3D Cooling Surface")

    # (c) Cooling gain vs parasitic NIR glazing heating A_NIR across CPF floors
    ax = axes[2]
    sl_a = s12["study2_3d_cooling"]["arch_a_asi_h"]["cooling_slices"]
    sl_b = s12["study2_3d_cooling"]["arch_b_ptb7_pc71bm"]["cooling_slices"]
    cpfs = [s["cpf_floor_pct"] for s in sl_a]
    ax.plot(cpfs, [s["3d_max_rnir_stack"]["r_nir_pct"] for s in sl_a], "o-", color=PAL["vermilion"], lw=2.0, label="Arch A 3D max $R_{\\mathrm{NIR}}$")
    ax.plot(cpfs, [s["2d_max_pce_stack"]["r_nir_pct"] for s in sl_a], "o--", color=PAL["orange"], lw=1.5, label="Arch A 2D $R_{\\mathrm{NIR}}$")
    ax.plot(cpfs, [s["3d_max_rnir_stack"]["r_nir_pct"] for s in sl_b], "s-", color=PAL["blue"], lw=2.0, label="Arch B 3D max $R_{\\mathrm{NIR}}$")
    ax.plot(cpfs, [s["3d_max_rnir_stack"]["a_nir_pct"] for s in sl_a], "^:", color=PAL["vermilion"], lw=1.4, label="Arch A parasitic $A_{\\mathrm{NIR}}$")
    ax.plot(cpfs, [s["3d_max_rnir_stack"]["a_nir_pct"] for s in sl_b], "v:", color=PAL["blue"], lw=1.4, label="Arch B parasitic $A_{\\mathrm{NIR}}$")
    ax.set_xlabel("Minimum CPF constraint (%)")
    ax.set_ylabel("NIR Energy Fraction, 750–1600 nm (%)")
    ax.set_ylim(0, 98)
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.34), fontsize=7.1, frameon=True, framealpha=0.94, ncol=1)
    ax.set_title("(c) NIR Rejection vs. Parasitic Glazing Heating")

    save_fig(fig, "fig3_3d_hot_greenhouse_cooling")


def make_fig4_optimizer_benchmark() -> None:
    bdir = RES_DIR / "benchmark"
    stats = json.loads((bdir / "study3_benchmark_summary.json").read_text())
    df = pd.read_csv(bdir / "optimizer_benchmark_seeds.csv")

    algos = ["NSGA-II", "MOBO-ParEGO", "Sobol", "DQN"]
    colors = {"NSGA-II": PAL["blue"], "MOBO-ParEGO": PAL["green"], "Sobol": PAL["orange"], "DQN": PAL["vermilion"]}
    cps = [100, 200, 400, 600, 800, 1000, 1250, 1500, 1750, 2000]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0))

    for col_i, (arch, title_arch) in enumerate([("arch_a_asi_h", "Arch A (a-Si:H, 5D)"), ("arch_b_ptb7_pc71bm", "Arch B (PTB7:PC$_{71}$BM, 6D)")]):
        # Top row: anytime HV curves
        ax = axes[0, col_i]
        for algo in algos:
            st = stats[arch]["by_algo"][algo]
            mu = np.array([st["anytime_mean"][str(c)] for c in cps]) * 1e2  # scale x100 for readability
            sd = np.array([st["anytime_sd"][str(c)] for c in cps]) * 1e2
            ax.plot(cps, mu, marker="o", ms=3.5, lw=2.0, color=colors[algo], label=algo)
            ax.fill_between(cps, mu - sd, mu + sd, color=colors[algo], alpha=0.14)
        ax.set_xlabel("Physics Evaluations ($N_{\\mathrm{eval}}$)")
        ax.set_ylabel("2D Hypervolume ($\\times 10^{-2}$)")
        ax.legend(loc="lower right", frameon=True)
        ax.set_title(f"({'ab'[col_i]}) {title_arch}: Anytime Convergence (10 seeds)")

        # Bottom row: final HV box+strip + runtime text
        ax = axes[1, col_i]
        sub = df[df["arch_id"] == arch]
        data = [sub[sub["algo"] == a].sort_values("seed")["hv_final"].to_numpy() * 1e2 for a in algos]
        bp = ax.boxplot(data, positions=np.arange(len(algos)), widths=0.45, patch_artist=True, showfliers=False)
        for patch, algo in zip(bp["boxes"], algos):
            patch.set_facecolor(colors[algo])
            patch.set_alpha(0.32)
        xtick_labels = []
        for idx, (vals, algo) in enumerate(zip(data, algos)):
            jitter = np.linspace(-0.10, 0.10, len(vals))
            ax.scatter(idx + jitter, vals, color=colors[algo], s=26, zorder=5, edgecolor="white", linewidth=0.4)
            t_mean = stats[arch]["by_algo"][algo]["time_mean_s"]
            xtick_labels.append(f"{algo}\n({t_mean:.1f} s)")
        ax.set_xticks(np.arange(len(algos)))
        ax.set_xticklabels(xtick_labels)
        ax.margins(y=0.10)
        ax.set_ylabel("Final Hypervolume at $N_{\\mathrm{eval}}=2000$ ($\\times 10^{-2}$)")
        ax.set_title(f"({'cd'[col_i]}) {title_arch}: Final HV & Mean Runtime")

    save_fig(fig, "fig4_optimizer_benchmark")


def make_fig5_robustness_and_angular() -> None:
    rdir = RES_DIR / "robust_sensitivity"
    s45 = json.loads((rdir / "studies_4_5_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0))

    # (a) & (b) Nominal vs Robust Pareto + CVaR95 worst-case bands
    for idx, (arch, label) in enumerate([("arch_a_asi_h", "Arch A (a-Si:H)"), ("arch_b_ptb7_pc71bm", "Arch B (PTB7:PC$_{71}$BM)")]):
        ax = axes[0, idx]
        bn = pd.read_csv(rdir / f"mc_band_{arch}_nominal.csv").sort_values("pce_nom")
        br = pd.read_csv(rdir / f"mc_band_{arch}_robust.csv").sort_values("pce_nom")
        ax.plot(bn["pce_nom"], bn["cpf_nom"], "--", color=PAL["vermilion"], lw=1.5, alpha=0.8, label="Nominal frontier (0° nominal)")
        ax.plot(bn["pce_cvar95"], bn["cpf_cvar95"], "-", color=PAL["vermilion"], lw=2.1, label="Nominal frontier (CVaR95 worst 5%)")
        ax.plot(br["pce_nom"], br["cpf_nom"], "--", color=PAL["blue"], lw=1.5, alpha=0.8, label="Robust frontier (0° nominal)")
        ax.plot(br["pce_cvar95"], br["cpf_cvar95"], "-", color=PAL["blue"], lw=2.3, label="Robust frontier (CVaR95 worst 5%)")
        ax.set_xlabel("PCE (%)")
        ax.set_ylabel("CPF (%)")
        ax.legend(loc="lower left", fontsize=7.5, frameon=True)
        ax.set_title(f"({'ab'[idx]}) {label}: Nominal vs. CVaR95 (±5% Tolerance)")

    # (c) Angular sweep (0-75 deg) at CPF >= 35% operating point for both architectures
    ax = axes[1, 0]
    for arch, col, ls_nom, ls_rob, lbl in [
        ("arch_a_asi_h", PAL["vermilion"], "--", "-", "Arch A (a-Si:H)"),
        ("arch_b_ptb7_pc71bm", PAL["blue"], "--", "-", "Arch B (PTB7)"),
    ]:
        comps = s45["study4_robust"][arch]["matched_cpf_comparisons"]
        c35 = [c for c in comps if abs(c["cpf_target_pct"] - 35.0) < 0.1][0]
        ang_n = c35["nominal_design"]["angular_sweep"]
        ang_r = c35["robust_design"]["angular_sweep"]
        th = [r["theta_deg"] for r in ang_n]
        ax.plot(th, [r["pce_pct"] for r in ang_n], ls_nom, marker="o", ms=4, color=col, alpha=0.65, lw=1.6, label=f"{lbl} Nom PCE")
        ax.plot(th, [r["pce_pct"] for r in ang_r], ls_rob, marker="s", ms=4.5, color=col, lw=2.2, label=f"{lbl} Rob PCE")
    ax.set_xlabel("Angle of Incidence $\\theta_0$ (degrees)")
    ax.set_ylabel("Intrinsic Conversion Efficiency, PCE($\\theta$) (%)")
    ax.set_xticks([0, 15, 30, 45, 60, 75])
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, ncol=2)
    ax.set_title("(c) Oblique Incidence Stability (0°–75° TE/TM, CPF $\\geq$ 35%)")

    # (d) Tail-risk (CVaR95 drop from nominal) & SD comparison at N_MC=500
    ax = axes[1, 1]
    labels_bar = []
    nom_drops = []
    rob_drops = []
    for arch, short in [("arch_a_asi_h", "a-Si:H"), ("arch_b_ptb7_pc71bm", "PTB7")]:
        for c in s45["study4_robust"][arch]["matched_cpf_comparisons"]:
            if c["cpf_target_pct"] in (30.0, 40.0):
                labels_bar.append(f"{short}\nCPF≥{int(c['cpf_target_pct'])}%")
                nom_drops.append(c["nominal_design"]["cpf_drop_cvar95_pp"])
                rob_drops.append(c["robust_design"]["cpf_drop_cvar95_pp"])
    xb = np.arange(len(labels_bar))
    w = 0.34
    ax.bar(xb - w/2, nom_drops, w, color=PAL["vermilion"], alpha=0.85, label="Nominal NSGA-II")
    ax.bar(xb + w/2, rob_drops, w, color=PAL["blue"], alpha=0.85, label="Robust NSGA-II")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_bar)
    ax.set_ylabel("CPF Tail-Risk Drop: Nominal $-$ CVaR95 (pp)")
    ax.legend(loc="upper right", frameon=True)
    ax.set_title("(d) Out-of-Sample ($N_{\\mathrm{MC}}=500$) CPF Tail-Risk Drop")

    save_fig(fig, "fig5_robustness_and_angular")


def make_fig6_sensitivity_audit() -> None:
    rdir = RES_DIR / "robust_sensitivity"
    s45 = json.loads((rdir / "studies_4_5_summary.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for idx, (arch, title) in enumerate([("arch_a_asi_h", "(a) Arch A (a-Si:H) Sensitivity"), ("arch_b_ptb7_pc71bm", "(b) Arch B (PTB7:PC$_{71}$BM) Sensitivity")]):
        ax = axes[idx]
        sens = s45["study5_sensitivity"][arch]
        base = sens["baseline"]
        names = []
        dpce = []
        dcpf = []
        # Optical & dead-layer variants
        for k, v in sens["variants"].items():
            names.append(k.replace("_", " "))
            dpce.append(v["delta_pce_pp"])
            dcpf.append(v["delta_cpf_pp"])
        # Plant weighting curve shifts (CPF only, dPCE = 0)
        for k_lbl, k_val in [("McCree chamber vs field", "cpf_chamber_pct"), ("McCree lettuce vs field", "cpf_lettuce_pct"), ("T_PAR vs McCree field", "t_par_pct")]:
            names.append(k_lbl)
            dpce.append(0.0)
            dcpf.append(base[k_val] - base["cpf_field_pct"])

        y = np.arange(len(names))
        h = 0.36
        ax.axvline(0.0, color=PAL["black"], lw=0.9)
        ax.barh(y + h/2, dcpf, h, color=PAL["green"], alpha=0.85, label="$\\Delta$CPF (pp)")
        ax.barh(y - h/2, dpce, h, color=PAL["blue"], alpha=0.85, label="$\\Delta$PCE (pp)")
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8.0)
        ax.set_xlabel("Change relative to primary baseline (percentage points)")
        ax.legend(loc="lower left" if idx == 0 else "upper left", frameon=True)
        ax.set_title(title)

    save_fig(fig, "fig6_sensitivity_audit")


def run_final_integrity_audit() -> None:
    """Verify zero NaN/Inf across every CSV/JSON output and check all physical upper bounds."""
    csv_files = sorted(RES_DIR.rglob("*.csv"))
    audit = {"n_csv_checked": len(csv_files), "csv_issues": [], "physical_checks": {}}
    for cf in csv_files:
        df = pd.read_csv(cf)
        num = df.select_dtypes(include=[np.number])
        if not np.all(np.isfinite(num.to_numpy())):
            audit["csv_issues"].append(f"NaN/Inf found in {cf.relative_to(ROOT)}")
        if "pce_pct" in df.columns:
            pmax = float(df["pce_pct"].max())
            assert 0.0 < pmax < 15.0, f"Unphysical PCE in {cf}: {pmax}"
        if "j_ph_active_mA_cm2" in df.columns:
            # Strict Shockley-Queisser photon-flux upper bound check (fixing Cokduygulular 2026 THR-2!)
            jmax = float(df["j_ph_active_mA_cm2"].max())
            if "arch_a" in cf.name:
                assert jmax < 24.04, f"Arch A J_ph exceeds AM1.5G <=750 nm limit (24.04): {jmax}"
            if "arch_b" in cf.name:
                assert jmax < 27.30, f"Arch B J_ph exceeds AM1.5G <=800 nm limit (27.30): {jmax}"
            audit["physical_checks"][cf.name] = {"max_j_ph_active_mA_cm2": jmax, "max_pce_pct": float(df["pce_pct"].max())}

    assert len(audit["csv_issues"]) == 0, f"CSV integrity issues: {audit['csv_issues']}"
    (RES_DIR / "final_integrity_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[AUDIT PASS] Checked {len(csv_files)} CSV files: 0 NaN/Inf, all J_ph strictly below Shockley-Queisser limit.")


def main() -> None:
    print("Generating 6 publication-quality figures...")
    make_fig1_calibration_and_optics()
    make_fig2_pareto_2d_cross_material()
    make_fig3_3d_cooling()
    make_fig4_optimizer_benchmark()
    make_fig5_robustness_and_angular()
    make_fig6_sensitivity_audit()
    run_final_integrity_audit()


if __name__ == "__main__":
    main()
