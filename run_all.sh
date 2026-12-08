#!/usr/bin/env bash
# End-to-end deterministic reproduction of all verification gates (G1-G4),
# computational studies (Studies 1-5), Q1 hardening checks (Addendum 03),
# and publication figures (fig1-fig7, figS1).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

echo "=== [1/8] Fetching & auditing CC0 optical constants and reference spectra ==="
python3 scripts/01_fetch_and_audit_data.py

echo "=== [2/8] Gate G1: Hybrid TMM & Lambert-W physics unit tests ==="
python3 scripts/02_unit_tests_physics.py

echo "=== [3/8] Gates G2-G4: Multi-literature experimental calibration & OOS validation ==="
python3 scripts/03_calibrate_and_validate.py

echo "=== [4/8] Studies 1 & 2: 2D (AVT/CPF/T_PAR) & 3D (R_NIR) Pareto frontiers ==="
python3 scripts/04_run_pareto_studies.py

echo "=== [5/8] Study 3: Equal-budget 4-optimizer paired-seed benchmark (N_eval=2000) ==="
python3 scripts/05_run_optimizer_benchmark.py

echo "=== [6/8] Studies 4 & 5: +/-5% manufacturing & angular robustness + sensitivity audit ==="
python3 scripts/06_run_robust_and_sensitivity.py

echo "=== [7/8] Generating Figs. 1-6 and running baseline integrity audit ==="
python3 scripts/07_generate_figures_and_audit.py

echo "=== [8/8] Addendum 03: Q1 hardening (DQN 20k, W_strip upscaling, +/-10% tol.) + Fig. 7 & Fig. S1 ==="
python3 scripts/08_q1_hardening_experiments.py

echo "=== Pipeline completed cleanly ==="
