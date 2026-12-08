# Electro-Optical Inverse Design of Semi-Transparent Photovoltaic Greenhouse Glazing: Material Selectivity, Strip Upscaling, and Multi-Objective Optimization

Open-data reproducibility package for the coupled electro-optical inverse-design, multi-literature experimental validation, monolithic strip upscaling, and multi-objective optimization benchmark of cadmium-free and lead-free semi-transparent thin-film photovoltaic (ST-PV) greenhouse roof glazing.

## Studied Thin-Film Glazing Architectures

1. **Architecture A (`arch_a_asi_h`, 5D):** Short-wave, high-refractive-index inorganic stack `Glass / ITO / p-dead / i-a-Si:H / n-dead / ZnO / Ag / TiO2` with tunable thicknesses `(d_ITO, d_i_aSiH, d_ZnO, d_Ag, d_TiO2)`.
2. **Architecture B (`arch_b_ptb7_pc71bm`, 6D):** Broadband, low-refractive-index organic bulk-heterojunction stack `Glass / ITO / ZnO / PTB7:PC71BM / MoO3 / Ag / TiO2` with tunable thicknesses `(d_ITO, d_ZnO, d_PTB7, d_MoO3, d_Ag, d_TiO2)`.

## Physics, Validation & Hardening Scope

- **Verbatim Open Optical & Spectral Data (`data/`):** 18 CC0 `RefractiveIndex.INFO` optical constant datasets covering `305–1600 nm` with zero spectral extrapolation, flux-conserving `2.5 nm` `ASTM G173-03 AM1.5G` irradiance, `CIE 1931 2°` photopic sensitivity $V(\lambda)$, and `McCree (1972)` plant photosynthetic action spectra (SHA-256 verified in [`data/data_manifest.json`](data/data_manifest.json)).
- **Hybrid Coherent–Incoherent Optics (`src/tmm_hybrid.py`):** Overflow-proof 2×2 Redheffer S-matrix solver for coherent thin films coupled incoherently to thick glass substrates (`0°–75°`, unpolarized TE/TM) with exact Poynting-flux separation of active-layer absorption from parasitic losses. Extended in Addendum 04 (`scripts/09_addendum04_panel_hardening.py`) with `3.2–4.0 mm` ultra-low-iron vs. clear soda-lime structural glass, `3.2 mm + EVA (n = 1.49) + 3.2 mm` laminated double-glass encapsulation, and finite-size Kreibig/Fuchs–Sondheimer Drude silver damping.
- **Coupled Monolithic Strip Electricals (`src/electrical.py`):** Ultrathin Ag Fuchs–Sondheimer + percolation sheet resistance $R_{\mathrm{sh}}(d_{\mathrm{Ag}})$, ITO sheet resistance, monolithic strip lateral series resistance $R_s(W_{\mathrm{strip}})$, P1–P2–P3 scribe geometric fill factor (GFF), pinhole shunt resistance, carrier collection models, and exact `scipy.special.lambertw` single-diode evaluation inside every optimization call.
- **Verification Gates (`G1–G4`):** Machine-precision energy conservation (`G1`, residual $\le 3.8 \times 10^{-15}$) plus experimental calibration and out-of-sample checks (`G2–G4`) against Wilken et al. (2015), Stelling et al. (2017) → Cokduygulular et al. (2024), and Cho et al. (2019).
- **7-Optimizer Benchmark & Statistical Hardening (`Addendum 04`):** Head-to-head comparison of exact-Monte-Carlo Bayesian optimization (`MOBO-qParEGO`), scalarized `MOBO-ParEGO`, evolutionary `NSGA-II`, `Continuous-RL (SAC-Bandit)`, repaired discrete `Fixed-DQN`, `Sobol`, and legacy `DQN` (`N_eval = 2,000`, `n = 10` seeds, plus `10×` RL scaling at `N_eval = 20,000`), evaluated with exact two-sided unpaired Mann–Whitney $U$ tests and Holm–Bonferroni correction.

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`RESEARCH_SPEC.md`](RESEARCH_SPEC.md) | Locked pre-registered computational protocol |
| [`ADDENDUM_01_GRID_CONVERGENCE.md`](ADDENDUM_01_GRID_CONVERGENCE.md) | Wavelength grid convergence audit |
| [`ADDENDUM_02_CALIBRATION_PHYSICS.md`](ADDENDUM_02_CALIBRATION_PHYSICS.md) | Experimental calibration & physics refinements |
| [`ADDENDUM_03_Q1_HARDENING.md`](ADDENDUM_03_Q1_HARDENING.md) | `10×` DQN scaling, strip-width upscaling, and `±10%` tolerance checks |
| [`ADDENDUM_04_PANEL_HARDENING.md`](ADDENDUM_04_PANEL_HARDENING.md) | Layer-resolved $A_{\mathrm{NIR}}$, laminated/Drude optics, 7-optimizer benchmark, GFF, wide-bandgap contacts, and equal-density robust NSGA-II |
| [`ENGINEERING_AUDIT_REPORT.md`](ENGINEERING_AUDIT_REPORT.md) | Baseline engineering audit report and verification ledger |
| [`src/`](src/) | Core electro-optical modeling library (`tmm_hybrid.py`, `electrical.py`, `metrics.py`, `data_loader.py`, `device_models.py`) |
| [`scripts/`](scripts/) | Reproducible pipeline scripts `01_fetch_and_audit_data.py` through `09_addendum04_panel_hardening.py` |
| [`data/`](data/) | Raw and processed open optical/spectral datasets + `data_manifest.json` |
| [`results/`](results/) | Complete JSON summaries and CSV Pareto, benchmark, sensitivity, hardening, and `addendum04/` outputs |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies |
| [`run_all.sh`](run_all.sh) | Deterministic runner for baseline Stages 1–8 |

## Quick Start

Tested on Python 3.9+ (baseline verified on Python `3.9.6` macOS ARM64; Addendum 04 full production suite verified on Python `3.13` Linux x86_64).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Reproduce Baseline Pipeline (Stages 1–8)

Runs data audit, physics gates (`G1–G4`), Studies 1–5, and Addendum 03 hardening (~5–6 min on a 4-core CPU):

```bash
chmod +x run_all.sh
./run_all.sh
```

Individual stages can be executed standalone, for example:

```bash
python3 scripts/02_unit_tests_physics.py
python3 scripts/03_calibrate_and_validate.py
```

### 2. Reproduce Addendum 04 Hardening Suite (Stage 9)

Run a fast local smoke test (~20 s on 8 CPU cores):

```bash
python3 scripts/09_addendum04_panel_hardening.py --preflight --workers 8
```

Or run the full production suite (`A4.1`–`A4.6`, ~50 min on 8 CPU cores; outputs written to `results/addendum04/`):

```bash
python3 scripts/09_addendum04_panel_hardening.py --full --workers 8
```

## Citation

If you use this code, optical pipeline, or benchmark datasets in academic work, please cite the accompanying manuscript (a permanent Zenodo archival DOI for this release will be minted upon manuscript acceptance):

```bibtex
@article{Solak2026STPVGlazing,
  author  = {Solak, Mehmet},
  title   = {Electro-Optical Inverse Design of Semi-Transparent Photovoltaic Greenhouse Glazing: Material Selectivity, Strip Upscaling, and Multi-Objective Optimization},
  journal = {Solar Energy Materials and Solar Cells},
  year    = {2026},
  note    = {Manuscript submitted; code and data available at https://github.com/mehmetsolakedu/agrivoltaic-stpv-glazing}
}
```

**Author:** Mehmet Solak (Department of Biosystems Engineering, Faculty of Agriculture, Siirt University, Siirt, Türkiye; ORCID: [0000-0002-0800-0334](https://orcid.org/0000-0002-0800-0334))

## Licensing

- **Code, Pipeline Scripts, Results & Documentation:** Released under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Optical Constant Datasets (`data/`):** Verbatim optical constant files sourced from [RefractiveIndex.INFO](https://refractiveindex.info/) are dedicated to the public domain under **CC0 1.0 Universal**. Original literature references, upstream URLs, and SHA-256 checksums for all optical and spectral reference files are documented in [`data/data_manifest.json`](data/data_manifest.json).
