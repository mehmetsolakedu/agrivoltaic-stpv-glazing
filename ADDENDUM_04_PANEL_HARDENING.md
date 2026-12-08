# ADDENDUM 04 — Panel-Driven Physics, Statistical, and Algorithmic Hardening

**Date:** 2026-12-08  
**Scope:** Additive post-review hardening suite triggered by the 3-reviewer independent adversarial audit (`editorial_panel_claude_codex_deepseek_r1.md`) prior to *Solar Energy Materials and Solar Cells* (`paper_v3/`) submission.  
**Archive Inviolability:** All 119 locked baseline files (`src/`, `scripts/01`–`08`, `data/`, `results/{pareto,benchmark,robust_sensitivity,hardening}`, `RESEARCH_SPEC.md`, `ADDENDUM_01`–`03`, and `paper_v2/`) remain unmodified byte-for-byte. All new code and data reside strictly in [scripts/09_addendum04_panel_hardening.py](scripts/09_addendum04_panel_hardening.py) and [results/addendum04/](results/addendum04/).

---

## Execution Provenance & Compute Receipt

- **Preflight:** Verified locally on macOS ARM64 (`--preflight --workers 8`, `20.1 s`, zero errors/warnings, exact Gate G3 `Cok24` 150 nm match).
- **Production Run:** Executed in full (`--full --workers 8`) on Google Colab High-RAM (`8 vCPUs`, `50 GiB RAM`, Python `3.13.18`, PyTorch `2.14.1+cpu`; GPU endpoints `H100/A100/G4/L4` returned transient HTTP `503` at allocation time). Total runtime: **`3002.9 s`**, compute consumed: **`0.22 CU`** (`2533.20 → 2532.98 CU`), VM stopped immediately after download, verified **`Active assignments: 0`** ([colab_compute_receipt_addendum04.json](results/addendum04/colab_compute_receipt_addendum04.json)).
- **Master Data File:** [results/addendum04/addendum04_summary.json](results/addendum04/addendum04_summary.json) + 22 production CSV tables.

---

## Summary of Measured Outcomes (`A4.1`–`A4.6`)

### A4.1 — Layer-Resolved $A_{\mathrm{NIR}}$, Full-Spectrum $Q_{\mathrm{net}}$ / $\mathrm{SHGC}$, `ito_konig`, and Structural Greenhouse Glass
1. **True Causality of $A_{\mathrm{NIR}}$ ($750\text{--}1600\,\mathrm{nm}$ at $\mathrm{CPF} \ge 30\%$ max-$R_{\mathrm{NIR}}$):**
   - **a-Si:H ($A_{\mathrm{NIR}} = 6.44\%$):** `ITO = 4.33%` (**67.3%** of $A_{\mathrm{NIR}}$), `Ag = 1.37%`, `Glass = 0.52%`, `i-a-Si:H = 0.052%` (`0.81%`).
   - **PTB7:PC$_{71}$BM ($A_{\mathrm{NIR}} = 17.72\%$):** `ITO = 13.38%` (**75.5%** of $A_{\mathrm{NIR}}$), `Ag = 3.38%`, `Glass = 0.45%`, `PTB7:PC71BM = 0.256%` (`1.44%`). Free-carrier/ENZ absorption in front sputtered ITO (`ito_minenkov`) amplified by cavity trapping—not active-layer sub-bandgap absorption—drives $A_{\mathrm{NIR}}$.
   - Swapping `ito_minenkov → ito_konig` ($750\text{--}995\,\mathrm{nm}$) cuts PTB7 $A_{\mathrm{NIR}}$ by **`-8.31 pp`** (`16.40% → 8.10%`) and lifts $R_{\mathrm{NIR}}$ by **`+7.27 pp`** (`53.16% → 60.42%`); in a-Si:H, $A_{\mathrm{NIR}}$ drops **`-3.95 pp`** (`7.00% → 3.05%`) and $R_{\mathrm{NIR}}$ rises **`+3.19 pp`**.
2. **Full-Spectrum ($305\text{--}1600\,\mathrm{nm}$, $923.48\,\mathrm{W\,m^{-2}}$; $76.89\,\mathrm{W\,m^{-2}}$ $>1600\,\mathrm{nm}$ omitted) Net Glazing Heat & SHGC:**
   - **a-Si:H:** $Q_{\mathrm{net}} = 233.09\,\mathrm{W\,m^{-2}}$ (`25.24%`), $T_{\mathrm{sol}} = 153.41\,\mathrm{W\,m^{-2}}$, $\mathrm{SHGC}(N_i{=}0.30) = 0.242$.
   - **PTB7:PC$_{71}$BM:** $Q_{\mathrm{net}} = 260.38\,\mathrm{W\,m^{-2}}$ (`28.20%`, **`+11.7%`** higher total glazing heat—not "nearly triple"), $T_{\mathrm{sol}} = 313.55\,\mathrm{W\,m^{-2}}$, $\mathrm{SHGC}(N_i{=}0.30) = 0.424$.
3. **Study 2 PCE Trade-Off & Matched-PCE Baselines:**
   - Achieving max $R_{\mathrm{NIR}}$ at $\mathrm{CPF} \ge 30\%$ reduces PCE vs. the 2D max-PCE stack by **`-1.93 pp (-38.2%)`** in a-Si:H (`5.06% → 3.12%`) and **`-1.29 pp (-27.3%)`** in PTB7 (`4.70% → 3.42%`). Against **matched-PCE** 2D stacks (`3.12% / 3.39%`), 3D cooling still delivers **`+30.8 pp`** (`54.7% → 85.5%`) in a-Si:H and **`+14.4 pp`** (`47.7% → 62.1%`) in PTB7.
4. **Structural Greenhouse Glass Prerequisite ($3.2\text{--}4.0\,\mathrm{mm}$):**
   - Standard clear soda-lime (`glass_rubin_clear`) at `3.2 / 4.0 mm` collapses a-Si:H $R_{\mathrm{NIR}}$ from `85.46%` to **`63.29% / 58.74%`** (`A_NIR = 29.74% / 34.54%`) and PTB7 from `62.06%` to **`46.54% / 43.32%`** (`A_NIR = 36.10% / 39.96%`).
   - Ultra-low-iron solar glass (`glass_vogt_5ppm`, $\le 5\,\mathrm{ppm}$ $\mathrm{Fe_2O_3}$) at `3.2 / 4.0 mm` retains **`84.54% / 84.20%`** $R_{\mathrm{NIR}}$ (`A_NIR = 7.40% / 7.77%`) in a-Si:H and `61.42% / 61.18%` in PTB7.
5. **Electrode-Thickening vs. Cooling Coupling:** Thickening ITO to `160 nm` on the 3D cooling stacks lowers $R_{\mathrm{NIR}}$ by `-8.23 / -7.57 pp` and increases $A_{\mathrm{NIR}}$ by `+9.52 / +8.46 pp` (`15.97% / 26.18%`), resolving the `paper_v2` Fig. 10b contradiction.

### A4.2 — Laminated Double-Glass (`3.2 mm + EVA n=1.49 + 3.2 mm`) & Kreibig/FS Drude Ag Damping ($A = 0.75$)
- **Unadapted drop-in of air-exit knees:** Lamination shifts CPF by `-4.59 pp` (`a-Si:H`) and `-6.15 pp` (`PTB7`) while slightly lifting PCE (`+0.10 / +0.34 pp`).
- **Full 3-seed NSGA-II re-optimization (combined `3.2 mm double-glass + EVA + Drude Ag A=0.75`):**
  - **a-Si:H:** `AVT → CPF` divergence persists at **`+1.71 pp` mean (`+1.18 pp` dominance envelope, `+4.44 pp` max)**; peak $\mathrm{LUE}_{\mathrm{CPF}} = 1.530\%$ (`PCE 4.34%, CPF 35.24%, AVT 26.62%`); 3D max $R_{\mathrm{NIR}} = 77.53\%$ (`A_NIR = 8.87%`, `PCE = 3.06%`, `CPF = 30.36%`).
  - **PTB7:PC$_{71}$BM:** Remains near-collinear (`+0.21 / +0.18 pp` mean); peak $\mathrm{LUE}_{\mathrm{CPF}} = 1.661\%$ (`PCE 3.71%, CPF 44.83%, AVT 47.13%`); 3D max $R_{\mathrm{NIR}} = 57.19\%$ (`A_NIR = 20.18%`, `PCE = 3.26%`, `CPF = 39.12%`).

### A4.3 — Unconfounded 7-Optimizer Benchmark & Exact Unpaired Mann–Whitney U
- **Methodological Corrections:** Replaced invalid paired Wilcoxon tests across independent RNG streams with exact **two-sided unpaired Mann–Whitney U + Holm–Bonferroni** and unpaired bootstrap 95% CIs; added `MOBO-qParEGO (exact MC-EI)`, repaired discrete `Fixed-DQN` (continuous $w$, Tchebycheff reward, cache-aware action mask, step `0.10`, no `HOLD`, `done=0`), and `Continuous-RL (SAC-Bandit)` (hindsight multi-objective preference relabeling + annealed entropy).
- **2,000-evaluation HV (`n = 10` seeds; mean $\pm$ SD, mean runtime):**
  - **a-Si:H (5D):** `MOBO-qParEGO` `0.025720 ± 0.000007` (`45.1 s`) $>$ `MOBO-ParEGO` `0.025654 ± 0.000017` (`6.5 s`) $>$ `NSGA-II` `0.025532 ± 0.000093` (`1.2 s`) $>$ `Continuous-RL (SAC)` `0.025399 ± 0.000100` (`81.8 s`) $>$ `Fixed-DQN` `0.024059 ± 0.000722` (`24.7 s`) $>$ `Sobol` `0.023267 ± 0.000327` (`1.1 s`) $>$ legacy `DQN` `0.021952 ± 0.001594` (`1.9 s`). All 21 pairwise differences are statistically significant (`p_holm ≤ 0.0257`; `p_holm ≤ 0.0219` for `NSGA-II`/`MOBO` vs. `Continuous-RL`).
  - **PTB7:PC$_{71}$BM (6D):** `MOBO-qParEGO` `0.028156 ± 0.000042` (`43.3 s`) $>$ `MOBO-ParEGO` `0.028043 ± 0.000049` (`6.0 s`) $>$ `NSGA-II` `0.027903 ± 0.000103` (`1.1 s`) $>$ `Continuous-RL (SAC)` `0.027660 ± 0.000145` (`80.8 s`) $>$ `Sobol` `0.026860 ± 0.000131` (`1.0 s`) $\approx$ `Fixed-DQN` `0.026710 ± 0.000292` (`18.2 s`, `p_holm = 0.0515`) $>$ legacy `DQN` `0.026322 ± 0.000377` (`1.6 s`).
- **10$\times$ Budget Scaling ($N_{\mathrm{eval}} = 20{,}000$, $n = 5$ seeds):**
  - `Continuous-RL (SAC)` reaches `0.025616 ± 0.000016` (`433 s`, a-Si:H) and `0.028094 ± 0.000057` (`319 s`, PTB7); `Fixed-DQN` reaches `0.025648 ± 0.000036` (`186 s`, a-Si:H) and `0.027948 ± 0.000041` (`186 s`, PTB7). Both repaired RL solvers surpass 2k `NSGA-II`, yet **2,000-evaluation `MOBO-qParEGO` still outperforms 20,000-evaluation `Continuous-RL` and `Fixed-DQN` on both architectures** (`>10×` sample-efficiency advantage over well-engineered continuous RL, and `NSGA-II` is `~70×` faster in wall-clock runtime than `Continuous-RL` at 2k).

### A4.4 — Aperture-Area GFF, Expanded Bounds, Stelling 1D Ridge & Electrode Resistivity Sensitivity
- **P1–P2–P3 Geometric Fill Factor (`GFF = W / (W + W_dead)`):** At `W_dead = 0.3 / 0.5 mm`, aperture-area PCE exhibits an interior optimum at **`W = 0.5 cm`** (`4.31% / 4.16%` a-Si:H; `4.19% / 4.03%` PTB7), shifting to `W = 1.0 cm` (`3.82% / 3.74%`) at coarse `W_dead = 1.0 mm`.
- **Thermal Side Effects of Upscaling (`0.2 → 1.5 cm`, `CPF ≥ 35%`):** Thickening Ag in a-Si:H lifts $R_{\mathrm{NIR}}$ (`35.7% → 50.1%`, $A_{\mathrm{NIR}}$ `7.6% → 9.5%`), whereas thickening ITO in PTB7 lowers $R_{\mathrm{NIR}}$ (`42.9% → 37.0%`) and elevates $A_{\mathrm{NIR}}$ (`17.7% → 24.3%`).
- **Expanded Box Bounds ($d_{\mathrm{ITO}} \in [40, 250]\,\mathrm{nm}$, $d_{\mathrm{Ag}} \in [7, 25]\,\mathrm{nm}$):** Confirms the "opposite bottlenecks" contrast is specific to the bounded `[80, 160] / [7, 18] nm` semi-transparent glazing box: with expanded bounds at `W = 1.5 cm`, a-Si:H thickens both Ag (`11.3 nm`) and ITO (`236.8 nm`, $+0.07\,\mathrm{pp}$ PCE at $+14.6\,\mathrm{pp}$ $A_{\mathrm{NIR}}$ penalty), while PTB7 thickens both Ag (`21.8 nm`) and ITO (`249.9 nm`, $A_{\mathrm{NIR}} = 34.5\%$). Under 3D cooling, allowing $d_{\mathrm{ITO}} \ge 40\,\mathrm{nm}$ and $d_{\mathrm{Ag}} \le 25\,\mathrm{nm}$ elevates PTB7 $R_{\mathrm{NIR}}$ to `75.6%` ($A_{\mathrm{NIR}} = 11.6\%$) and lowers a-Si:H $A_{\mathrm{NIR}}$ to `4.69%` ($R_{\mathrm{NIR}} = 84.1\%$).
- **Stelling 1D Ridge & Resistivity Sensitivity at `W = 1.5 cm`:** Exact ridge endpoints `(n_id=1.20, rs0=8.55)` and `(n_id=1.80, rs0=5.07)` reproduce Stelling (`0.71 V, 12.9 mA/cm², FF=0.65`) identically and hold PTB7 upscaling recovery within **`+0.42` to `+0.46 pp`**. Using `XY15S` ITO ($\rho_{\mathrm{ITO}} = 1.65{\times}10^{-6}\,\Omega\cdot\mathrm{m}$) yields `+0.85 / +0.33 pp` recovery; doubling $R_{\mathrm{sh,Ag}}$ (`2×`, accounting for the conservative Shi et al. 12–15 nm curve) deepens a-Si:H unadapted collapse to `2.15%`, nearly doubling coupled recovery to **`+1.46 pp`**.

### A4.5 — True 3-Objective a-Si:H $(\mathrm{PCE}, \mathrm{CPF}, \mathrm{B{:}R}_{\mathrm{rel}})$, Wide-Bandgap Contacts, `0.5 nm` R:FR, and CIE $(x,y)$
- **Narrow-gap `5/15 nm` dead layers:** 3-objective optimization lifts $\mathrm{B{:}R}_{\mathrm{rel}}$ to `0.592` overall, but only at severely dimmed `CPF ≤ 16.9%` (`max B:R_rel = 0.342` at `CPF ≥ 30%`; `0` stacks meet both `B:R_rel ≥ 0.50` and `CPF ≥ 30%`).
- **Wide-bandgap transparent doped contacts (`0/0 nm` dead-layer proxy):** Opens a narrow ultrathin-absorber (`d_i ≈ 49 nm`) full-roof window reaching **`max B:R_rel = 0.771` at `CPF ≥ 30%`** (`127/235` stacks $\ge 0.50$; best `CPF ≥ 30%` stack: `PCE = 3.58%`, `CPF = 33.1%`, `B:R_rel = 0.501`, `R:FR = 1.44`). Thus `0.122` is strictly the ceiling on the **unconstrained 2D `(PCE, CPF)` frontier** under narrow-gap `5/15 nm` dead layers.
- **`0.5 nm` Trapezoidal R:FR & CIE $(x, y)$:** Refining R:FR integration shifts PTB7 full-roof compliance from `60.2% (174/289)` to `58.5% (169/289)` (bare R:FR `1.098`). Transmitted CIE 1931 $(x, y)$ at 2D knees: a-Si:H `(0.554, 0.429)` (deep orange-amber) vs. PTB7 `(0.323, 0.358)` (near-neutral daylight vs. bare AM1.5G `(0.332, 0.343)`).

### A4.6 — Dominance Envelope, Non-Tautological Gate G1, `Cok24` Split/FTO Sweep & Equal-Density True-Cosine Robust NSGA-II
- **Study 1 Dominance Upper-Envelope Gain:** Accounting for `119/308` upward CPF jumps on `df_avt` refines mean a-Si:H `AVT → CPF` gain from `+2.17 / +2.32 pp` (`np.interp`) to **`+1.41 pp` mean / `+4.50 pp` max** (dominance upper envelope); PTB7 refines to **`+0.38 pp` mean / `+1.49 pp` max** (`-0.36 pp` tail non-convergence).
- **Non-Tautological Gate G1:** Standalone coherent S-matrix conservation `≤ 3.77×10⁻¹⁵`; independent analytical infinite-series $A_{\mathrm{glass}}$ residual `≤ 3.56×10⁻¹⁵`; laminated double-glass conservation `≤ 2.22×10⁻¹⁶` (non-negative everywhere).
- **`Cok24` Side Split & FTO Thickness Sweep:** At `150 nm`, overall `6`-point `R² = 0.712` (`MAE = 0.76 pp`) splits into top-side `R² = +0.885` (`MAE = 0.28 pp`) vs. glass-side `R² = -0.670` (`MAE = 1.25 pp`). Sweeping TCO thickness `150 → 300 → 450 → 600 nm` degrades `AVT MAE` (`2.83 → 3.60 → 4.54 → 5.40 pp`) and `6`-point `R²` (`0.712 → 0.662 → 0.586 → 0.497`; top `R²` remains `0.885–0.899`).
- **Equal-Density (`5-seed, pop=100, gen=75, n=304–340`) True-Cosine + Multi-Layer Correlated Robust NSGA-II:**
  - Whereas the archived sparse 3-seed axial Robust-5% trailed Nominal slightly in global `CVaR95` HV (`-0.08%` a-Si:H, `-0.48%` PTB7), the equal-density multi-layer true-cosine robust solver **beats Nominal globally in PTB7 (`+0.22%` at `±5%`, `+0.33%` at `±10%`) while cutting correlated all-layer CPF drop by `-33%` (`2.46 → 1.66 pp` at `±5%`) and `-41%` (`4.92 → 2.92 pp` at `±10%`)**. In a-Si:H, global `CVaR95` HV stays near-neutral (`-0.05% / -0.18%`) with modest `-8.2%` correlated `±10%` drop reduction (`4.19 → 3.85 pp`), transparently revealing material-dependent robustness leverage.
