# Addendum 03: Pre-Freeze Q1 Reviewer-Hardening & Reproducibility Package

**Date:** 2026-12-07  
**Parent Protocol:** [RESEARCH_SPEC.md](RESEARCH_SPEC.md) (locked, unmodified)  
**Prior Addenda:** [ADDENDUM_01_GRID_CONVERGENCE.md](ADDENDUM_01_GRID_CONVERGENCE.md), [ADDENDUM_02_CALIBRATION_PHYSICS.md](ADDENDUM_02_CALIBRATION_PHYSICS.md)  

## 1. Rationale & Scope Boundary
Following an internal Q1-referee self-audit of completed Studies 1–5 (`scripts/01–07`), four targeted verification gaps were identified that could trigger major-revision requests during peer review. To close these gaps **without altering any previously locked data, physics modules, or baseline results**, this addendum authorizes a single strictly additive script (`scripts/08_q1_hardening_experiments.py`) writing exclusively to `results/hardening/` and generating one focused main-text figure (`fig7`) plus one Supporting Information figure (`figS1`), followed by a hard freeze of the computational experimental phase.

## 2. Authorized Additive Experiments
1. **H1 — High-Budget RL Scaling Check (`N_eval = 20,000`, `n = 5` seeds `0..4`, Arch A & Arch B):**
   - Evaluates the exact Study 3 preference-conditioned Double-DQN agent at `10×` evaluation budget (`800 episodes × 25 steps = 20,000` physics evaluations, proportional `70%` epsilon decay over `14,000` steps) with identical hypervolume reference `(0, 0)` and checkpoints `[200, 400, 1000, 2000, 4000, 6000, 8000, 10000, 15000, 20000]`.
   - Quantifies exact *evaluations-to-target* against Study 3 `MOBO-ParEGO` (`N_eval = 400` and `2,000`) and `NSGA-II` (`N_eval = 2,000`). Placed in Supporting Information (`figS1`) and as a single summary row in Study 3's table.
2. **H2 — Cell-to-Module Monolithic Strip-Width Upscaling (`W_strip ∈ {0.2, 0.5, 1.0, 1.5} cm`, Arch A & Arch B):**
   - Re-optimizes the 2D `(PCE, CPF_field)` Pareto frontier (`3` pooled `NSGA-II` seeds, `pop = 80, gen = 75`) across four monolithic sub-cell strip widths from lab-scale pixel (`0.2 cm`) to greenhouse module strip (`1.5 cm`), keeping all other electrical/optical parameters strictly identical.
   - Quantifies optimal `d_Ag` thickening, `LUE_CPF` / `PCE` scaling penalty, and the direct engineering recovery (`ΔPCE`, `ΔFF`) achieved by coupled `R_s(d_Ag)` re-optimization versus naive deployment of a `0.2 cm` lab design at `1.5 cm` module scale. Placed in Main Text (`fig7a–b`).
3. **H3 — Industrial `±10%` Coating-Tolerance Stress Test (`N_MC = 500`, Arch A & Arch B):**
   - Extends Study 4's precision `±5%` tolerance check to industrial large-area roll-to-roll / wide-web sputter tolerance (`±10%` axial sigma-points in-loop `Robust-10%` NSGA-II; out-of-sample `N_MC = 500` truncated Gaussian with `σ = 5%`, clipped to `±10%`).
   - Compares Nominal vs. `Robust-10%` `CVaR95` and `SD` at matched `CPF` targets. Placed in Supporting Information (`figS1`) and Study 4's summary table.
4. **H4 — Agronomic Spectral Boundary Map (`B:R_rel` & `R:FR`), Calibration Full/Capped Ledger, and Reproducibility Packaging:**
   - Summarizes exact `B:R_rel` and `R:FR` operating envelopes from existing Study 1/2 Pareto CSVs (`fig7c–d`, zero new physics runs).
   - Appends transparent `Wilken (2015)` `all_14` vs. `capped_12` (`d_cap > 0`) side-by-side breakdown to `ENGINEERING_AUDIT_REPORT.md` without discarding any experimental point.
   - Adds `README.md`, pinned `requirements.txt`, and `run_all.sh` to `agrivoltaic_stpv/`.

## 3. Freeze Condition
Upon completion and zero-NaN integrity verification of `scripts/08_q1_hardening_experiments.py` and visual inspection of `fig7` / `figS1`, the computational experimental phase is **frozen**; no further simulations will be added prior to manuscript drafting.
