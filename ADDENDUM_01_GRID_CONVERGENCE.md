# Addendum 01 — Spectral Grid Refinement & Flux-Conserving AM1.5G Resampling
**Date:** 2026-12-07  
**Parent Spec:** `RESEARCH_SPEC.md` (untouched)  
**Trigger:** Gate G1 numerical convergence test (`scripts/02_unit_tests_physics.py`)

## Finding
Point-interpolating `ASTM G173-03 AM1.5G` onto the pre-registered `Δλ = 5.0 nm` grid produced a `0.32%–0.59%` relative discretization error on high-index `a-Si:H` stacks (`n ≈ 4.6`, sharp Fabry–Pérot fringes + narrow solar Fraunhofer/atmospheric lines), exceeding the pre-registered `<0.2%` Gate G1 convergence target.

## Fix Applied
1. Refined the working spectral grid from `Δλ = 5.0 nm` (`N = 260`) to `Δλ = 2.5 nm` (`N = 519`, `305–1600 nm`).
2. Replaced point interpolation of `ASTM G173-03` with exact flux-conserving cumulative-integral bin averaging (`_bin_average_spectrum` in `src/data_loader.py`).
3. Re-verified convergence against a `Δλ = 0.5 nm` (`N = 2591`) reference grid while keeping per-evaluation runtime under `0.5 ms`.
