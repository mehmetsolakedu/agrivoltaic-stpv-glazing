# Engineering Audit & Verification Report: Agrivoltaic Semi-Transparent Thin-Film PV Cover Stacks

**Workspace:** `agrivoltaic_stpv/`  
**Pre-Registered Protocol:** [RESEARCH_SPEC.md](RESEARCH_SPEC.md)  
**Addenda:** [ADDENDUM_01_GRID_CONVERGENCE.md](ADDENDUM_01_GRID_CONVERGENCE.md), [ADDENDUM_02_CALIBRATION_PHYSICS.md](ADDENDUM_02_CALIBRATION_PHYSICS.md), [ADDENDUM_03_Q1_HARDENING.md](ADDENDUM_03_Q1_HARDENING.md)  
**Status:** Computational experimental phase **FROZEN** (2026-12-07) — ready for manuscript drafting.

---

## 1. Executive Engineering Verdict

All four verification gates (**G1–G4**) and all five computational studies (**Studies 1–5**) completed with zero `NaN`/`Inf` entries across 15 generated CSV tables ([final_integrity_audit.json](results/final_integrity_audit.json)) and 100% verbatim CC0 `RefractiveIndex.INFO` optical constants over `305–1600 nm` with zero spectral extrapolation ([data_manifest.json](data/data_manifest.json)).

### Key Verified Findings (Measured from Simulations & Experimental Benchmarks)

1. **Cross-Material Symmetry Breaking (`AVT` vs. `CPF` / `T_PAR`, Study 1 — [fig2_pareto_2d_cross_material.png](figures/fig2_pareto_2d_cross_material.png)):**
   - **Arch A (`a-Si:H` p–i–n + `ZnO/Ag/TiO2` DMD, high-$n \approx 4.1\text{–}5.1$, short-wave absorber):** Re-optimizing the DMD optical cavity from human-eye `AVT` to McCree-weighted `CPF` yields **`+2.32 pp` mean CPF gain** (**`+4.65 pp` max**) at identical `PCE`, and **`+2.24 pp` mean** (**`+4.58 pp` max**) on unweighted `T_PAR` by red-shifting the Fabry–Pérot transmittance peak from `555 nm` into the `625–690 nm` photosynthetic band. Across the operating window (`PCE = 3.5–5.3%`), `CPF` exceeds `AVT` by **`+6 to +11 pp`** on the same stack (peak `LUE_CPF = 1.714%` at `PCE = 4.28%, CPF = 40.06%, AVT = 31.64%`).
   - **Arch B (`PTB7:PC71BM` + `MoO3/Ag/TiO2` DMD, low-$n \approx 1.9\text{–}2.2$, long-wave broadband absorber):** **Honest negative/asymmetric result** — re-optimizing from `AVT` to `CPF` yields only **`+0.40 pp` mean CPF gain** (**`+1.46 pp` max**; `+0.93 pp` mean `T_PAR`) because weak internal refractive-index contrast produces low-Q cavity modes where `AVT` and `CPF` Pareto frontiers are nearly collinear. Furthermore, the metric bias **inverts sign**: `CPF` sits **`3–5 pp` BELOW `AVT`** across practical `PCE = 1.8–4.4%` (peak `LUE_CPF = 1.763%` at `PCE = 3.76%, CPF = 46.93%, AVT = 51.45%`).
   - **Critical agronomic trade-off (`B:R` photon ratio):** While `a-Si:H` delivers strong cavity selectivity and NIR cooling, it severely depletes blue photons (`B:R_rel = 0.02–0.04` relative to bare AM1.5G), whereas `PTB7:PC71BM` preserves near-natural blue/red balance (`B:R_rel = 1.13–1.32`).

2. **3D Hot-Climate Greenhouse Cooling Extension (`PCE`–`CPF`–`R_NIR`, Study 2 — [fig3_3d_hot_greenhouse_cooling.png](figures/fig3_3d_hot_greenhouse_cooling.png)):**
   - At `CPF ≥ 30%`, 3D optimization increases NIR solar heat reflection (`750–1600 nm`) from **`42.8% → 85.5%` (`+42.7 pp`)** in `a-Si:H` with low parasitic glazing heating (`A_NIR = 6.4%`, balanced 3D knee: `PCE = 2.90%, CPF = 45.5%, R_NIR = 73.8%`), versus **`37.7% → 62.1%` (`+24.3 pp`)** in `PTB7:PC71BM` with ~2.8× higher parasitic NIR glazing absorption (`A_NIR = 17.7%`, balanced knee: `PCE = 3.78%, CPF = 44.4%, R_NIR = 56.6%`).

3. **Equal-Budget 4-Optimizer Paired-Seed Benchmark (`N_eval = 2,000`, `n = 10` seeds, Study 3 — [fig4_optimizer_benchmark.png](figures/fig4_optimizer_benchmark.png)):**
   - Strictly identical ordering on BOTH architectures (`p_holm ≤ 0.0273` for all 12 pairwise Wilcoxon signed-rank tests; 10/10 unanimous on classical-vs-RL): **`MOBO-ParEGO` > `NSGA-II` > `Sobol` > `DQN`**.
   - **Arch A (5D):** `MOBO-ParEGO` `HV = 0.025654 ± 0.000017` (`6.51 s`) > `NSGA-II` `0.025532 ± 0.000093` (`1.15 s`) > `Sobol` `0.023267 ± 0.000327` (`1.08 s`) > corrected `DQN` `0.021952 ± 0.001594` (`1.92 s`). `MOBO-ParEGO` and `NSGA-II` outperform `DQN` by **`+16.86%`** and **`+16.31%`** (`p_holm = 0.0117`).
   - **Arch B (6D):** `MOBO-ParEGO` `HV = 0.028043 ± 0.000049` (`5.96 s`) > `NSGA-II` `0.027903 ± 0.000103` (`1.09 s`) > `Sobol` `0.026860 ± 0.000131` (`1.02 s`) > `DQN` `0.026322 ± 0.000377` (`1.59 s`). `MOBO-ParEGO` and `NSGA-II` outperform `DQN` by **`+6.54%`** and **`+6.01%`** (`p_holm = 0.0117`).
   - Direct empirical refutation of unbenchmarked RL claims on low-dimensional static TMM stacks: `MOBO-ParEGO` reaches `>99.5%` converged hypervolume within **400 evaluations (`~1.5 s`)**, whereas episodic step-wise `DQN` trails even zero-learning `Sobol` quasi-random search at `N_eval = 2,000`.

4. **Manufacturing Tolerance (`±5%`, `N_MC = 500`) & Angular (`0°–75°`) Robustness (Study 4 — [fig5_robustness_and_angular.png](figures/fig5_robustness_and_angular.png)):**
   - Single-cavity DMD stacks exhibit modest intrinsic sensitivity (`PCE SD = 0.04–0.07 pp`; `CVaR95` PCE drop `<0.15 pp`). In-loop `Robust NSGA-II` reduces out-of-sample `CPF` standard deviation at `CPF ≥ 35%` by **`-24.4%`** (`0.86 → 0.65 pp`) in `a-Si:H` (`+0.50 pp` `CVaR95 CPF` at equal nominal `PCE = 4.57%`) and by **`-10.3%`** (`1.17 → 1.05 pp`) in `PTB7:PC71BM` (`+0.60 pp` `CVaR95 CPF`, `-14.7%` `PCE SD`), while preserving `>97%` of `0°` intrinsic `PCE` up to `60°` incidence (`~85%` at `75°`).

5. **Optical Constant, Dead-Layer & Plant-Spectrum Sensitivity (Study 5 — [fig6_sensitivity_audit.png](figures/fig6_sensitivity_audit.png)):**
   - Alternative `Ag` datasets (`Yang`, `Johnson`, `McPeak`) shift `Arch A` by `<0.01 pp` PCE / `<0.15 pp` CPF and `Arch B` by `+0.10–0.13 pp` PCE / `-1.16 to -1.44 pp` CPF. Switching `Arch B` `MoO3` from crystalline `Lajaunie-alpha` to amorphous `Stelling` shifts `PCE` by only `+0.071 pp` (`CPF -0.781 pp`).
   - The dominant modeling uncertainty in `Arch A` is the front `p`-layer dead-layer proxy (`0 / 5 / 10 nm` → `+0.56 / 0 / -0.45 pp` PCE).
   - Across `McCree field`, `McCree chamber`, and `McCree lettuce`, `CPF` varies by `≤1.0 pp` (`Arch A`) and `≤0.08 pp` (`Arch B`); switching to unweighted `T_PAR` lowers `Arch A` by `-3.45 pp` (due to blue depletion) and shifts `Arch B` by `+0.07 pp`.

---

## 2. Verification & Calibration Gate Ledger

| Gate | Benchmark / Invariant | Measured Result | Verdict & Transparent Notes |
|---|---|---|---|
| **G1** | Energy conservation (`0°–75°`, TE/TM, 3 stacks) | Max error `2.22 × 10⁻¹⁶` | **PASS** ([gate_g1_physics_tests.json](results/gate_g1_physics_tests.json)) |
| **G1** | Lorentz reciprocity `|T_glass − T_top|` & Airy slab | `2.22 × 10⁻¹⁵` / `6.66 × 10⁻¹⁶` | **PASS** |
| **G1** | Poynting `A_active` vs spatial `∫Q(z)dz` (550 nm) | Relative diff `2.50 × 10⁻⁷` | **PASS** |
| **G1** | Grid convergence (`2.5 nm` vs `0.5 nm`, flux-conserving) | Max relative diff `0.192%` (`<0.2%`) | **PASS** after Addendum 01 (`0.35 ms/eval`) |
| **G2** | Wilken et al. (2015) 14-pt `P3HT:PC61BM` DMD | All 14: `J_sc r=0.827, R²=0.578, MAE=0.65`, `PCE r=0.788, R²=0.577, MAE=0.23 pp`; Capped 12 (`d_cap>0`): `J_sc r=0.919, R²=0.726, MAE=0.54`, `PCE r=0.930, R²=0.766, MAE=0.17 pp`; OOS top (`n=7`): `J_sc r=0.938, MAE=0.60`, `PCE r=0.911, MAE=0.16 pp` | **PASS (transparent dual reporting):** uncapped `d_cap=0` cell exhibits air-degradation outlier (`2.7` vs `4.35 mA/cm²`), reducing bottom-all `n=7` `R²` to `0.233` (`bottom_capped_6`: `R²=0.486, r=0.760`; `top_capped_6`: `PCE R²=0.817, r=0.974`) |
| **G3** | Stelling (2017) → pure OOS Cokduygulular (2024) `PTB7:PC71BM` DMD | `AVT MAE=2.83 pp`; all-6 `PCE R²=0.711`, `MAE=0.76 pp`; bifaciality `1.07/0.35/0.36` vs `0.93/0.34/0.25` | **PASS (with note):** Cok24 omitted FTO thickness and had higher-IQE batch (`15.0` vs `12.9 mA/cm²` opaque) |
| **G4** | Cho et al. (2019) `a-Si:H` (`150–450 nm`) | `AVT(150 nm)=24.94%` vs `22.76%` exp; planar `Voc=0.88–0.89 V`, `FF=0.72–0.73`, `PCE=4.16–5.15%` | **PASS (conservative planar bound):** `~1.8–2.3 pp` below Cho's textured-TCO cells because planar TMM excludes Lambertian haze |

---

## 3. Pre-Freeze Q1 Hardening Studies (Addendum 03 — [hardening_summary.json](results/hardening/hardening_summary.json))

1. **H1 — `10×`-Budget RL Scaling Check (`DQN` at `N_eval = 20,000`, `n = 5` seeds — [figS1_rl_scaling_and_tol10.png](figures/figS1_rl_scaling_and_tol10.png)):**
   - Even after **`20,000` physics evaluations** (`10×` the Study 3 budget and **`50×`** the evaluations used by `MOBO-ParEGO` at `N_eval = 400`), preference-conditioned Double-DQN **still fails to reach `MOBO-ParEGO`'s 400-evaluation hypervolume** on both architectures:
     - **Arch A (`a-Si:H`):** `DQN@20k = 0.024405 ± 0.000201` (`16.5 s`) vs. `MOBO@400 = 0.025505` (`-4.31%`), `NSGA-II@2k = 0.025532` (`-4.42%`), `MOBO@2k = 0.025654` (`-4.87%`). `DQN` requires `~8,000–10,000` evaluations merely to surpass zero-learning `Sobol@2k` (`0.023267`).
     - **Arch B (`PTB7:PC71BM`):** `DQN@20k = 0.027490 ± 0.000104` (`14.9 s`) vs. `MOBO@400 = 0.027737` (`-0.89%`), `NSGA-II@2k = 0.027903` (`-1.48%`), `MOBO@2k = 0.028043` (`-1.97%`). `DQN` requires `~6,000` evaluations to surpass `Sobol@2k` (`0.026860`).

2. **H2 — Cell-to-Module Monolithic Strip-Width Upscaling (`W_strip ∈ {0.2, 0.5, 1.0, 1.5} cm` — [fig7_upscaling_and_agronomy.png](figures/fig7_upscaling_and_agronomy.png)):**
   - Scaling from lab pixel (`0.2 cm`) to monolithic greenhouse module strip (`1.5 cm`) reduces peak `LUE_CPF` from `1.769% → 1.356%` (`-23.3%`) in `a-Si:H` and `1.800% → 1.481%` (`-17.7%`) in `PTB7:PC71BM`, while revealing **divergent electrode resistance bottlenecks**:
     - **Arch A (`a-Si:H`, `CPF ≥ 35%`):** Thin Ag is the bottleneck; coupled optimization thickens `d_Ag` from **`7.02 → 12.33 nm`** (`+76%`, keeping `d_ITO ≈ 80–84 nm`). Deploying the unadapted `0.2 cm` lab design at `1.5 cm` collapses `FF` (`0.734 → 0.469`, `R_s = 51.98 Ω cm²`, `PCE = 2.90%`), whereas coupled re-optimization recovers **`+0.84 pp` PCE** (`3.74%`, `FF = 0.608`, `+13.9 pp` FF, `R_s = 26.54 Ω cm²`).
     - **Arch B (`PTB7:PC71BM`, `CPF ≥ 35%`):** `d_Ag` already sits at `17.9–18.0 nm`, shifting the bottleneck to the front TCO; coupled optimization thickens `d_ITO` monotonically from **`86.9 → 107.5 → 149.2 → 159.6 nm`** (`+84%`). Unadapted `0.2 cm` deployment at `1.5 cm` drops to `PCE = 3.24%` (`FF = 0.483`, `R_s = 27.66 Ω cm²`), whereas coupled re-optimization recovers **`+0.44 pp` PCE** (`3.69%`, `FF = 0.563`, `+8.0 pp` FF, `R_s = 19.25 Ω cm²`).

3. **H3 — Industrial `±10%` Large-Area Coating Tolerance (`N_MC = 500` — [figS1_rl_scaling_and_tol10.png](figures/figS1_rl_scaling_and_tol10.png)):**
   - Widening manufacturing variance from `±5%` to `±10%` roughly doubles nominal worst-5% tail drops (`ΔCPF_CVaR95`: `2.16–4.28 pp` in `a-Si:H`, `3.68–4.64 pp` in `PTB7:PC71BM`).
   - **Honest regime-dependent finding:** `Robust-10%` yields substantial localized protection near sharp cavity transitions — cutting `CPF SD` by **`-50.4%`** (`2.35 → 1.17 pp`, `+1.99 pp` `CVaR95 CPF` and `+0.11 pp` `CVaR95 PCE`) at `Arch B CPF ≥ 25%` and by **`-15.4%`** (`1.65 → 1.40 pp`, `+0.63 pp` `CVaR95 CPF`) at `Arch A CPF ≥ 35%` — while yielding modest gains (`≤0.75 pp` `CVaR95 CPF`, `-1%` to `-6%` SD) on broad cavity plateaus (`CPF ≥ 30%, 40%, 45%`).

4. **H4 — Agronomic Spectral Operating Envelopes (`B:R_rel` & `R:FR`, bare AM1.5G `B:R = 0.700, R:FR = 1.101` — [fig7_upscaling_and_agronomy.png](figures/fig7_upscaling_and_agronomy.png)):**
   - **Arch A (`a-Si:H`, `n = 323`):** Hard material ceiling `B:R_rel ∈ [0.002, 0.122]` (`0.0%` satisfies `B:R_rel ≥ 0.5`; knee `0.019`) alongside high `R:FR ∈ [0.991, 2.616]` (`100.0% ≥ 0.8`; knee `1.463`) → requires partial-coverage roof geometry (striped/checkerboard) or blue LED supplementation.
   - **Arch B (`PTB7:PC71BM`, `n = 289`):** Full blue-balance preservation `B:R_rel ∈ [0.538, 2.090]` (`100.0% ≥ 0.5`; knee `1.154`) with lower `R:FR ∈ [0.484, 0.963]` (`60.2% ≥ 0.8`; knee `0.828`) → `60.2%` of the Pareto frontier (including the peak `LUE_CPF` knee) simultaneously meets both `B:R_rel ≥ 0.5` and `R:FR ≥ 0.8` for full-roof greenhouse glazing.

---

## 4. Known Limitations & Sim-to-Real Boundaries (To Report Explicitly in Manuscript)

1. **Planar coherent optics:** Excludes TCO surface texturing/haze; planar `a-Si:H` `PCE` represents a conservative lower bound relative to textured commercial `a-Si:H` modules.
2. **Doped `p/n` `a-Si:H` optical constants:** Modeled via `Franta.yml` dead layers (`5 nm` / `15 nm`) because dedicated CC0 `p-a-SiC:H` and `n-a-Si:H` ellipsometry files are absent from `RefractiveIndex.INFO` (uncertainty explicitly quantified in Study 5: `±0.5 pp` PCE).
3. **Lumped electrical physics:** Uses calibrated 1-diode + Hecht/BHJ collection + Fuchs–Sondheimer lateral sheet resistance rather than full 2D drift–diffusion; neglects thermal temperature-coefficient heating under hot-greenhouse irradiance and light-induced Staebler–Wronski / OPV UV-oxygen degradation.
4. **Glazing-level agronomic metrics only:** `CPF`, `T_PAR`, `B:R`, and `R:FR` measure transmitted photon spectrum at the cover, not canopy light interception, yield, or HVAC energy balance.

---

## 5. Reproducible Artifact Index

- **Environment & Runner:** [README.md](README.md), [requirements.txt](requirements.txt), [run_all.sh](run_all.sh) (`Python 3.9.6`, macOS arm64)
- **Specifications:** [RESEARCH_SPEC.md](RESEARCH_SPEC.md), [ADDENDUM_01_GRID_CONVERGENCE.md](ADDENDUM_01_GRID_CONVERGENCE.md), [ADDENDUM_02_CALIBRATION_PHYSICS.md](ADDENDUM_02_CALIBRATION_PHYSICS.md), [ADDENDUM_03_Q1_HARDENING.md](ADDENDUM_03_Q1_HARDENING.md)
- **Core Library (`src/`):** [data_loader.py](src/data_loader.py), [tmm_hybrid.py](src/tmm_hybrid.py), [metrics.py](src/metrics.py), [electrical.py](src/electrical.py), [device_models.py](src/device_models.py)
- **Pipeline Scripts (`scripts/`):** [01_fetch_and_audit_data.py](scripts/01_fetch_and_audit_data.py) → [02_unit_tests_physics.py](scripts/02_unit_tests_physics.py) → [03_calibrate_and_validate.py](scripts/03_calibrate_and_validate.py) → [04_run_pareto_studies.py](scripts/04_run_pareto_studies.py) → [05_run_optimizer_benchmark.py](scripts/05_run_optimizer_benchmark.py) → [06_run_robust_and_sensitivity.py](scripts/06_run_robust_and_sensitivity.py) → [07_generate_figures_and_audit.py](scripts/07_generate_figures_and_audit.py) → [08_q1_hardening_experiments.py](scripts/08_q1_hardening_experiments.py)
- **Data & Results (`data/`, `results/`):** [data_manifest.json](data/data_manifest.json), [gate_g1_physics_tests.json](results/gate_g1_physics_tests.json), [calibration_report.json](results/calibration_report.json), [calibrated_params.json](results/calibrated_params.json), [studies_1_2_summary.json](results/pareto/studies_1_2_summary.json), [study3_benchmark_summary.json](results/benchmark/study3_benchmark_summary.json), [studies_4_5_summary.json](results/robust_sensitivity/studies_4_5_summary.json), [hardening_summary.json](results/hardening/hardening_summary.json), [final_integrity_audit.json](results/final_integrity_audit.json)
- **Publication Figures (`figures/`, 300 DPI PNG + vector PDF):** [fig1_calibration_and_optics.png](figures/fig1_calibration_and_optics.png), [fig2_pareto_2d_cross_material.png](figures/fig2_pareto_2d_cross_material.png), [fig3_3d_hot_greenhouse_cooling.png](figures/fig3_3d_hot_greenhouse_cooling.png), [fig4_optimizer_benchmark.png](figures/fig4_optimizer_benchmark.png), [fig5_robustness_and_angular.png](figures/fig5_robustness_and_angular.png), [fig6_sensitivity_audit.png](figures/fig6_sensitivity_audit.png), [fig7_upscaling_and_agronomy.png](figures/fig7_upscaling_and_agronomy.png), **SI:** [figS1_rl_scaling_and_tol10.png](figures/figS1_rl_scaling_and_tol10.png)
