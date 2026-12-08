# Pre-Registered Computational Engineering Specification
**Project:** Agrivoltaic Semi-Transparent Thin-Film Photovoltaic (ST-PV) Multilayer Cover Design  
**Directory:** `agrivoltaic_stpv/`  
**Status:** LOCKED BEFORE SIMULATION & OPTIMIZATION (any methodological change requires a separate dated `ADDENDUM_*.md` file)  
**Date:** 2026-12-07

---

## 1. Scope & Engineering Mandate

This is a strictly **self-contained, open-data computational optical–electrical device design study** for semi-transparent thin-film photovoltaic (ST-PV) greenhouse glazing stacks.

- **Included:** Hybrid optical propagation (incoherent thick glass + coherent thin-film S-matrix, TE/TM oblique angles `0°–75°`), strict separation of active-layer absorption from parasitic losses, coupled thickness-dependent electrical 1-diode modeling including thin-film metal sheet resistance $R_s(d_{\text{Ag}})$ and carrier collection length $L_c$, experimental calibration against published peer-reviewed ST-PV datasets, multi-objective optimization across photopic (`AVT`) vs. agronomic (`CPF`, `T_PAR`, `R_NIR`) targets, fair equal-budget optimizer benchmarking, and manufacturing-tolerance (`±5%`) / angular robustness optimization.
- **Explicitly Excluded (scope honesty):** No crop growth simulation, no greenhouse HVAC/microclimate energy-balance solver, no experimental fabrication. All agronomic quantities are spectral photon-transmittance figures of merit evaluated at the glazing level.

---

## 2. Research Questions & Falsifiable Hypotheses

- **RQ1 (BIPV vs. Agrivoltaic Spectral Divergence & Cross-Material Symmetry Breaking):** At matched power conversion efficiency (`PCE`), how do optimal stack geometries (`d_active, d_Ag, d_outer`) and transmitted spectra (`AVT`, `CPF`, `T_PAR`, `B:R`, `R:FR`) differ when optimizing for human photopic vision (`AVT`) vs. McCree-weighted photosynthesis (`CPF`) vs. unweighted PAR photon flux (`T_PAR`), and does the direction of divergence invert between a short-wave inorganic absorber (`a-Si:H`) and a long-wave organic absorber (`PTB7:PC71BM`)?
- **RQ2 (3D Hot-Climate NIR Heat-Rejection Extension):** Extending `(PCE, CPF)` to 3D `(PCE, CPF, R_NIR)` (with `R_NIR` over `750–1600 nm`), what additional solar heat rejection is attainable via Ag-DMD cavity tuning, and what is the exact penalty in `PCE`, `CPF`, and parasitic NIR glass heating (`A_NIR`)?
- **RQ3 (Equal-Budget Multi-Seed Optimizer Benchmark):** On the continuous 5D/6D thin-film design space under an identical fixed evaluation budget (`N_eval = 2000`, `10` paired seeds), how do `NSGA-II`, Multi-Objective Bayesian Optimization (`MOBO`, GP-ParEGO), `Sobol` quasi-random search, and a potential-free scalarized `DQN` compare in Pareto hypervolume (`HV`) and wall-clock runtime?
- **RQ4 (Nominal vs. Manufacturing/Angular-Robust Design):** How severely do nominal Pareto-optimal DMD stacks lose worst-case (`p05` / `CVaR95`) performance under `±5%` layer thickness tolerances and `0°–75°` oblique incidence, and how effectively does in-loop `Robust NSGA-II` recover tail-risk robustness?

---

## 3. Verified Open Datasets (Zero Extrapolation on `305–1600 nm`)

All raw datasets and SHA-256 hashes are locked in `data/data_manifest.json`. Primary wavelength grid: $\lambda \in [305, 1600]\text{ nm}$, $\Delta\lambda = 5\text{ nm}$ ($N_\lambda = 260$); grid convergence verified against $\Delta\lambda = 1\text{ nm}$ ($N_\lambda = 1296$).

| Role | Primary CC0 Dataset (`RefractiveIndex.INFO`) | Span (nm) | Sensitivity Alternatives |
|---|---|---|---|
| Substrate (`Glass`, 1.1 mm incoherent) | `glass_vogt_5ppm` (Vogt et al., 2016) | `300–1690` | `glass_rubin_clear` (Rubin, 1985) |
| Bottom TCO (`ITO`) | `ito_minenkov` (Minenkov et al., 2024) | `191.5–1688.7` | `ito_konig` (König et al., 2014, `≤1000 nm`) |
| ETL / n-side DMD inner (`ZnO`) | `zno_stelling` (Stelling et al., 2017) | `301.6–1684.9` | `zno_aguilar` (Aguilar et al., 2019) |
| Arch A Active (`a-Si:H`) | `asi_h_franta` (Franta et al., 2013, PECVD a-Si:H) | `138–26915` | — (p/n dead-layer sensitivity tested explicitly) |
| Arch B Active (`PTB7:PC71BM`) | `ptb7_pc71bm_stelling` (Stelling et al., 2017) | `301.6–1684.9` | — |
| Validation Active (`P3HT:PC61BM`) | `p3ht_pc61bm_stelling` (Stelling et al., 2017) | `247.2–1684.9` | — |
| Arch B HTL / p-side DMD inner (`MoO3`) | `moo3_lajaunie_alpha` (Lajaunie et al., 2013) | `19.1–24797` | `moo3_stelling` (Stelling et al., 2017, `301–899 nm`) |
| Ultrathin Metal (`Ag`) | `ag_yang` (Yang et al., 2015) | `270–24920` | `ag_johnson` (1972), `ag_mcpeak` (2015) |
| Outer DMD Capping (`TiO2`) | `tio2_siefke` (Siefke et al., 2016) | `120–125123` | `wo3_kulikova` (Kulikova et al., 2020, `≤1000 nm`) |

Standard reference spectra:
- **Solar Irradiance:** ASTM G173-03 AM1.5G global tilt ($I_{\text{AM1.5G}}(\lambda)$ in $\text{W m}^{-2}\text{ nm}^{-1}$, total 280–4000 nm = $1000.37\text{ W m}^{-2}$; photon flux $\Phi_{\text{AM1.5G}}(\lambda) = \frac{\lambda}{hc} I_{\text{AM1.5G}}(\lambda)$).
- **Human Eye Photopic Response:** CIE 1931 2° Standard Observer $V(\lambda) \equiv \bar{y}_2(\lambda)$ (`360–830 nm`, $V(555) = 1.000000$, $V(380) = 0.000039$).
- **Plant Photosynthetic Action Spectrum:** McCree (1972) Table IV field-grown 22-crop mean relative photon action spectrum $b_{\text{field}}(\lambda)$ (`350–725 nm`, peak `1.00` at `625 nm`), with sensitivity checks on Table III chamber-grown mean $b_{\text{chamber}}(\lambda)$ and Lettuce (`Lactuca sativa`).

---

## 4. Device Architectures & Design Variable Bounds

Illumination enters from the glass superstrate side (primary configuration); top-side illumination is also implemented for bifacial validation.

### Architecture A — Short-Wave Inorganic `a-Si:H` p–i–n with `ZnO/Ag/TiO2` DMD
`Air / Glass (1.1 mm, incoherent) / ITO (d0) / p-a-Si:H (10 nm, fixed parasitic dead layer) / i-a-Si:H (d1, active) / n-a-Si:H (15 nm, fixed parasitic dead layer) / ZnO (d2) / Ag (d3) / TiO2 (d4) / Air`

| Variable | Layer | Bounds (nm) | Physical Justification |
|---|---|---|---|
| `d0` | `ITO` | `[80, 160]` | Standard sputtered TCO range (`R_sh ~ 10–25 Ω/□`) |
| `d1` | `i-a-Si:H` (active) | `[40, 220]` | Semi-transparent ultra-thin absorber regime (Cho 2019, Lim 2014) |
| `d2` | `ZnO` (n-side inner dielectric) | `[15, 70]` | Electron-selective barrier + optical spacer to Ag |
| `d3` | `Ag` (ultrathin metal) | `[7, 18]` | Percolation continuity floor (`≥7 nm`) to semi-transparent ceiling (`≤18 nm`) |
| `d4` | `TiO2` (outer capping) | `[15, 90]` | High-index anti-reflection / cavity tuning layer |

*Explicit modeling assumption (transparent limitation):* Dedicated CC0 `n, k` tables for doped `p-a-SiC:H` and `n-a-Si:H` do not exist in `RefractiveIndex.INFO`; they are modeled optically using `Franta.yml` `a-Si:H` as non-collecting dead layers (`10 nm` front p-layer, `15 nm` rear n-layer) whose absorption is strictly excluded from $A_{\text{active}}(\lambda)$, with dead-layer thickness sensitivity audited separately.

### Architecture B — Long-Wave Organic `PTB7:PC71BM` Inverted ST-OSC with `MoO3/Ag/TiO2` DMD
`Air / Glass (1.1 mm, incoherent) / ITO (d0) / ZnO (d1) / PTB7:PC71BM (d2, active) / MoO3 (d3) / Ag (d4) / TiO2 (d5) / Air`

| Variable | Layer | Bounds (nm) | Physical Justification |
|---|---|---|---|
| `d0` | `ITO` | `[80, 160]` | Standard TCO cathode |
| `d1` | `ZnO` (ETL) | `[20, 60]` | Sol-gel/nanoparticle electron transport layer (Stelling 2017, Wilken 2015) |
| `d2` | `PTB7:PC71BM` (active) | `[40, 160]` | Semi-transparent BHJ thickness range |
| `d3` | `MoO3` (HTL / inner dielectric) | `[5, 25]` | Hole-transport + Ag wetting/nucleation layer |
| `d4` | `Ag` (ultrathin metal) | `[7, 18]` | Continuous semitransparent anode |
| `d5` | `TiO2` (outer capping) | `[15, 90]` | Outer cavity / anti-reflection dielectric |

---

## 5. Mathematical Formulations

### 5.1 Optical Engine (Hybrid Incoherent Glass + Coherent S-Matrix)
- Coherent multilayer solved via 2×2 Redheffer Scattering Matrix (unconditionally stable, strictly bounded propagation factors $|e^{i k_{z,m} d_m}| \le 1$) for both `TE (s)` and `TM (p)` polarizations at angle $\theta_0$. Unpolarized response: $X = \frac{1}{2}(X^{(s)} + X^{(p)})$.
- Per-layer absorption $A_{\text{stack},m}(\lambda)$ computed via exact normal Poynting-flux difference across layer boundaries, guaranteeing $|R + T + \sum A_m - 1| < 10^{-12}$.
- Thick glass substrate ($d_g = 1.1\text{ mm}$) coupled via exact infinite-series incoherent intensity summation including glass attenuation $P_g = \exp(-4\pi\,\text{Im}(\tilde{n}_g \cos\tilde{\theta}_g) d_g / \lambda)$.

### 5.2 Spectral Figures of Merit (Explicit Limits & Weighting)
1. **Average Visible Transmittance (`AVT`, photopic human eye, photon-flux weighted per Yang et al., *Joule* 2019):**
   $$\mathrm{AVT} = \frac{\int_{380}^{740} T(\lambda)\,V(\lambda)\,\Phi_{\text{AM1.5G}}(\lambda)\,d\lambda}{\int_{380}^{740} V(\lambda)\,\Phi_{\text{AM1.5G}}(\lambda)\,d\lambda}$$
   *(Energy-weighted ISO 9050 AVT also computed as diagnostic check.)*
2. **Crop Photosynthetic Factor (`CPF`, McCree field-grown mean, photon-flux weighted over `400–700 nm`):**
   $$\mathrm{CPF} = \frac{\int_{400}^{700} T(\lambda)\,b_{\text{field}}(\lambda)\,\Phi_{\text{AM1.5G}}(\lambda)\,d\lambda}{\int_{400}^{700} b_{\text{field}}(\lambda)\,\Phi_{\text{AM1.5G}}(\lambda)\,d\lambda}$$
3. **Unweighted PAR Photon Transmittance (`T_PAR`, Stallknecht et al., *Sci. Rep.* 2023, `400–700 nm`):**
   $$T_{\text{PAR}} = \frac{\int_{400}^{700} T(\lambda)\,\Phi_{\text{AM1.5G}}(\lambda)\,d\lambda}{\int_{400}^{700} \Phi_{\text{AM1.5G}}(\lambda)\,d\lambda}$$
4. **Near-Infrared Solar Heat Rejection (`R_NIR`, energy-weighted reflectance over `750–1600 nm`):**
   $$R_{\text{NIR}} = \frac{\int_{750}^{1600} R(\lambda)\,I_{\text{AM1.5G}}(\lambda)\,d\lambda}{\int_{750}^{1600} I_{\text{AM1.5G}}(\lambda)\,d\lambda}$$
   *(Companion thermal diagnostics: $T_{\text{NIR}}$ and parasitic glazing heating $A_{\text{NIR}} = 1 - R_{\text{NIR}} - T_{\text{NIR}}$.)*
5. **Agronomic Light-Quality Ratios:**
   - Transmitted Blue-to-Red photon ratio $\mathrm{B:R} = \frac{\int_{400}^{500} T(\lambda)\Phi(\lambda)\,d\lambda}{\int_{600}^{700} T(\lambda)\Phi(\lambda)\,d\lambda}$ (normalized against bare AM1.5G $\mathrm{B:R}_0$).
   - Transmitted Red-to-Far-Red photon ratio $\mathrm{R:FR} = \frac{\int_{655}^{665} T(\lambda)\Phi(\lambda)\,d\lambda}{\int_{725}^{735} T(\lambda)\Phi(\lambda)\,d\lambda}$ (phytochrome morphogenic cue).
   - **CIE 1931 $(x, y)$ chromaticity** of transmitted light (D65/AM1.5G reference).

### 5.3 Coupled Electro-Optical PV Model (Evaluated Inside Every Optimization Step)
1. **Optical active-layer photogenerated current density** (strictly active layer only, integrating up to $\lambda_g$ where $k_{\text{active}}$ drops to optical tail: $\lambda_g = 750\text{ nm}$ for `a-Si:H`, `800 nm` for `PTB7:PC71BM`, `700 nm` for `P3HT:PC61BM`):
   $$J_{\text{ph,opt}} = q \int_{305}^{\lambda_g} A_{\text{active}}(\lambda)\,\Phi_{\text{AM1.5G}}(\lambda)\,d\lambda$$
2. **Thickness-dependent carrier collection efficiency $\eta_{\text{col}}(d_{\text{act}})$:**
   - `a-Si:H` (Hecht drift-collection): $\eta_{\text{col}}(d_i) = \eta_0 \frac{L_c}{d_i}(1 - e^{-d_i/L_c})$.
   - Organic BHJ (`PTB7:PC71BM`, `P3HT:PC61BM`): $\eta_{\text{col}}(d_{\text{act}}) = \eta_0 \left[1 + (d_{\text{act}}/d_c)^2\right]^{-1}$ (capturing bimolecular recombination / extraction roll-off in thick BHJ layers).
   - Effective photogenerated current: $J_L = \eta_{\text{col}}(d_{\text{act}}) \cdot J_{\text{ph,opt}}$.
3. **Thickness-dependent lateral series resistance $R_s(d_{\text{ITO}}, d_{\text{Ag}}, d_{\text{act}})$:**
   - Ultra-thin Ag sheet resistance (Fuchs–Sondheimer surface scattering + percolation onset below ~8 nm, calibrated to experimental `MoO3/Ag` data, Shi et al. 2018: `~20 Ω/□` at `9 nm`, `~4–6 Ω/□` at `15 nm`):
     $$R_{\text{sh,Ag}}(d) = \frac{\rho_0}{d}\left(1 + \frac{3}{8}\frac{\ell_0}{d}(1 - p)\right)\left(1 + \left(\frac{d_{\text{scale}}}{\max(d - d_p,\, 0.5\text{ nm})}\right)^2\right)$$
     with $\rho_0 = 1.59\times 10^{-8}\ \Omega\cdot\text{m}$, $\ell_0 = 52\text{ nm}$, $p = 0.2$, $d_p = 4.5\text{ nm}$, $d_{\text{scale}} = 5.5\text{ nm}$ (gives `~68 Ω/□` at `7 nm`, `~19.5 Ω/□` at `9 nm`, `~8.4 Ω/□` at `12 nm`, `~4.8 Ω/□` at `15 nm`, `~0.16 Ω/□` at `100 nm`!).
   - ITO sheet resistance: $R_{\text{sh,ITO}}(d_{\text{ITO}}) = \rho_{\text{ITO}} / d_{\text{ITO}}$ with $\rho_{\text{ITO}} = 2.13\times 10^{-6}\ \Omega\cdot\text{m}$ (`10 Ω/□` at `213 nm` per Stelling 2017; `19.4 Ω/□` at `110 nm`).
   - Monolithic sub-cell strip lumped series resistance (strip width $W_{\text{strip}} = 0.5\text{ cm}$, 1D collection geometry factor $W_{\text{strip}}^2 / 3$):
     $$R_s = R_{s,0} + \frac{W_{\text{strip}}^2}{3}\left(R_{\text{sh,ITO}}(d_{\text{ITO}}) + R_{\text{sh,Ag}}(d_{\text{Ag}})\right) + \rho_{\text{act}} d_{\text{act}}$$
   - Shunt resistance with ultra-thin pinhole penalty below $d_{\text{act}} < 60\text{ nm}$ (calibrated to Wilken 2015 `60 nm` FF/Voc drop!):
     $$R_{\text{shunt}}(d_{\text{act}}) = R_{\text{shunt},\infty} \cdot \left(1 - \exp\!\left(-(d_{\text{act}} / d_{\text{pin}})^3\right)\right)$$
4. **Exact 1-diode $J$–$V$ solution via `scipy.special.lambertw`** at $T = 298.15\text{ K}$:
   $$J(V) = J_L - J_0\left(\exp\!\left(\frac{q(V + J R_s)}{n_{\text{id}} k_B T}\right) - 1\right) - \frac{V + J R_s}{R_{\text{shunt}}}$$
   yielding exact $V_{\text{oc}}$, $J_{\text{sc}}$, $\text{FF}$, and $\text{PCE} = \max_V (V \cdot J(V)) / P_{\text{AM1.5G}}$ ($P_{\text{AM1.5G}} = 100.037\text{ mW cm}^{-2}$).

---

## 6. Pre-Registered Calibration & Verification Gates

No optimization results are accepted until all four verification gates pass and are logged in `results/calibration_report.json`:

- **Gate G1 (Physics & Numerical Hygiene):** Energy conservation error $< 10^{-12}$ (TE/TM, $0^\circ$–$75^\circ$); TE = TM at $0^\circ$ ($<10^{-14}$); Brewster angle $r_p = 0$ ($<10^{-14}$); spectral grid convergence ($\Delta\lambda = 5\text{ nm}$ vs $1\text{ nm}$) within $< 0.2\%$ relative.
- **Gate G2 (Wilken et al., 2015, `10.1021/am5061917` — 16-Point P3HT:PCBM DMD Benchmark):** Validate hybrid TMM + coupled electrical model against active-layer thickness series (`60–200 nm`), outer `MoO3` capping series (`0–75 nm`), and top-vs-bottom illumination (`16` measured points) using CC0 `RefractiveIndex.INFO` data (`R² ≥ 0.80` on $J_{\text{sc}}$ and `PCE`, correct sign of bifacial asymmetry and capping maximum).
- **Gate G3 (Stelling et al., 2017 `10.1038/srep42530` + Cokduygulular et al., 2024 `10.1038/s41598-024-76366-1` — `PTB7:PC71BM` Calibration & Out-of-Sample DMD Validation):** Calibrate `PTB7:PC71BM` diode parameters on Stelling's opaque ITO reference (`Voc=0.71 V, Jsc=12.9 mA/cm², FF=65%, PCE=6.0%`), then predict out-of-sample the 3 experimental DMD semitransparent devices (`Ag = 5, 20, 21 nm`) of Cokduygulular (2024) (`AVT`, `PCE`, top-vs-bottom trend).
- **Gate G4 (Cho et al., 2019 `10.1016/j.solmat.2019.110078` — `a-Si:H` Calibration):** Calibrate `a-Si:H` diode and drift collection parameters on `i-a-Si:H = 150–450 nm` bifacial ST-PV data (`AVT = 22.76% → 15.67%`, front `PCE = 6.01% → 7.50%`, rear `PCE = 5.25% → 6.25%`), explicitly documenting residual uncertainty from unreported TCO thicknesses in Cho (2019).

---

## 7. Pre-Registered Experimental & Statistical Plan

1. **Study 1 — Primary 2D Pareto Comparison (`Arch A` & `Arch B` × `{AVT, CPF, T_PAR}`):** `NSGA-II` (`pop=100, gen=80, N_eval=8000`, `5` seeds per regime). Quantify cross-regime optimality loss ($\Delta\text{CPF}$ at matched `PCE`, $\Delta\text{PCE}$ at matched `CPF`), parameter shifts (`d_active, d_Ag, d_outer`), and agronomic metrics (`B:R`, `R:FR`, `R_NIR`, CIE xy).
2. **Study 2 — 3D Hot-Greenhouse Extension (`Arch A` & `Arch B`):** `NSGA-II` (`pop=120, gen=80, N_eval=9600`, `5` seeds) maximizing `(PCE, CPF, R_NIR)` to extract the cooling heat-rejection Pareto surface and parasitic `A_NIR` trade-off.
3. **Study 3 — Fair 4-Optimizer Equal-Budget Benchmark:** `N_eval = 2000` × `10` paired seeds (`seeds = 0..9`) on 2D `(PCE, CPF)` for both `Arch A` and `Arch B`, comparing:
   - `NSGA-II` (`pop=50, gen=40`),
   - `MOBO` (GP-ParEGO with Matérn-5/2 kernel + augmented Tchebycheff scalarization + Expected Improvement),
   - `Sobol` quasi-random sampling (uniform baseline),
   - `DQN` (Double-DQN with normalized states, potential-free direct scalarized objective reward over 5 preference weights — eliminating Cokduygulular 2026's oscillatory reward-hacking pathology — strictly capped at `2000` total physics evaluations).
   - **Inference unit:** `n = 10` paired seeds; report median [IQR], mean ± SD, paired Wilcoxon signed-rank p-values with Holm–Bonferroni correction, and 10,000-resample paired bootstrap 95% CIs on Hypervolume (`HV`) and wall-clock time.
4. **Study 4 — Nominal vs. Manufacturing- & Angular-Robust Optimization (`Arch A` & `Arch B`):**
   - `Robust NSGA-II`: inside-loop evaluation over deterministic `13`-point sigma/Sobol thickness perturbations (`±5%` on every layer) + `3` incidence angles (`0°, 35°, 60°` cosine-weighted), maximizing worst-case 10th-percentile / `CVaR`-style `(PCE_rob, CPF_rob)`.
   - Independent out-of-sample evaluation of both Nominal and Robust Pareto sets via `N_MC = 500` Monte Carlo thickness draws (`N(d, (0.025 d)^2)` truncated to `±5%`, i.e., `2σ = 5%`, plus uniform `±5%` worst-case audit) and full `0°–75°` (`15°` steps, TE/TM) angular sweep.
5. **Study 5 — Optical Dataset & Plant-Spectrum Sensitivity Audit:** Re-evaluate knee-point optimal stacks under alternative CC0 optical datasets (`Ag: Yang vs Johnson vs McPeak`, `ITO: Minenkov vs Konig`, `ZnO: Stelling vs Aguilar`, `MoO3: Lajaunie-alpha vs Stelling` over `305–895 nm`, `Glass: Vogt vs Rubin`) and plant curves (`McCree field`, `McCree chamber`, `McCree lettuce`).
