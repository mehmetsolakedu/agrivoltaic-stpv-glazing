#!/usr/bin/env python3
"""
Study 3: Fair 4-Optimizer Equal-Budget Benchmark (N_eval = 2000, 10 paired seeds)
on the 2D Agrivoltaic problem (PCE vs CPF_field) for BOTH Arch A (a-Si:H, 5D) and
Arch B (PTB7:PC71BM, 6D).

Algorithms compared under strictly identical evaluation budget (2,000 physics calls):
1. Sobol    - Scrambled Sobol quasi-random sampling (space-filling baseline)
2. NSGA-II  - Multi-objective evolutionary algorithm (pop=50, gen=40)
3. MOBO     - Batched GP-ParEGO (Matern-5/2 GP + augmented Tchebycheff + Expected Improvement)
4. DQN      - Preference-conditioned Double-DQN (normalized state, potential-free direct reward,
              hold action, Huber loss — fixing all Cokduygulular 2026 RL pathologies)

Tracks anytime Hypervolume at checkpoints [100, 200, 400, 600, 800, 1000, 1250, 1500, 1750, 2000],
wall-clock time, paired Wilcoxon signed-rank tests (Holm-Bonferroni corrected), and
10,000-resample paired bootstrap 95% CIs.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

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
from scipy.stats import norm, qmc, wilcoxon
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.device_models import DeviceSimulator

RESULTS_DIR = ROOT / "results" / "benchmark"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BUDGET = 2000
CHECKPOINTS = [100, 200, 400, 600, 800, 1000, 1250, 1500, 1750, 2000]
SEEDS = list(range(10))


def compute_anytime_hv(F_history: np.ndarray) -> dict[int, float]:
    """Compute 2D Hypervolume (ref=(0,0) in minimization space [-pce, -cpf]) at each checkpoint."""
    hv_calc = HV(ref_point=np.array([0.0, 0.0]))
    out = {}
    for cp in CHECKPOINTS:
        sub = F_history[:cp]
        nd_idx = NonDominatedSorting().do(sub, only_non_dominated_front=True)
        out[cp] = float(hv_calc(sub[nd_idx]))
    return out


class TrackedEval:
    """Wraps DeviceSimulator to record every single (x, [-pce, -cpf]) call up to BUDGET."""

    def __init__(self, arch_id: str) -> None:
        self.sim = DeviceSimulator(arch_id)
        self.spec = self.sim.spec
        self.X_hist: list[np.ndarray] = []
        self.F_hist: list[np.ndarray] = []

    def eval_norm(self, u: np.ndarray) -> tuple[float, float]:
        u_clip = np.clip(u, 0.0, 1.0)
        x = self.spec.lb + u_clip * (self.spec.ub - self.spec.lb)
        pce, _, cpf, _, _ = self.sim.evaluate_fast_objectives(x, theta_deg=0.0)
        self.X_hist.append(x.copy())
        self.F_hist.append(np.array([-pce, -cpf], dtype=float))
        return pce, cpf

    def eval_phys(self, x: np.ndarray) -> np.ndarray:
        x_clip = np.clip(x, self.spec.lb, self.spec.ub)
        pce, _, cpf, _, _ = self.sim.evaluate_fast_objectives(x_clip, theta_deg=0.0)
        f = np.array([-pce, -cpf], dtype=float)
        self.X_hist.append(x_clip.copy())
        self.F_hist.append(f)
        return f


def run_sobol(arch_id: str, seed: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    tr = TrackedEval(arch_id)
    d = len(tr.spec.var_names)
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    # Draw power-of-2 >= BUDGET and slice exact BUDGET
    m = int(np.ceil(np.log2(BUDGET)))
    U = sampler.random_base2(m)[:BUDGET]
    for u in U:
        tr.eval_norm(u)
    elapsed = time.perf_counter() - t0
    F = np.asarray(tr.F_hist[:BUDGET])
    return {"arch_id": arch_id, "algo": "Sobol", "seed": seed, "elapsed_s": elapsed, "hv_curve": compute_anytime_hv(F)}


def run_nsga2(arch_id: str, seed: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    tr = TrackedEval(arch_id)
    spec = tr.spec

    class Prob(ElementwiseProblem):
        def __init__(self) -> None:
            super().__init__(n_var=len(spec.var_names), n_obj=2, xl=spec.lb, xu=spec.ub)

        def _evaluate(self, x: np.ndarray, out: dict, *args: Any, **kwargs: Any) -> None:
            out["F"] = tr.eval_phys(x)

    algo = NSGA2(
        pop_size=50,
        sampling=LHS(),
        crossover=SBX(prob=0.9, eta=15.0),
        mutation=PM(eta=20.0),
        eliminate_duplicates=True,
    )
    minimize(Prob(), algo, ("n_eval", BUDGET), seed=seed, verbose=False)
    elapsed = time.perf_counter() - t0
    F = np.asarray(tr.F_hist[:BUDGET])
    assert len(F) >= BUDGET, f"NSGA2 under-evaluated: {len(F)}"
    return {"arch_id": arch_id, "algo": "NSGA-II", "seed": seed, "elapsed_s": elapsed, "hv_curve": compute_anytime_hv(F)}


def run_mobo_parego(arch_id: str, seed: int) -> dict[str, Any]:
    """
    Batched GP-ParEGO (Knowles 2006) with Matern-5/2 GP + Expected Improvement:
    - 100 initial scrambled Sobol points
    - 76 batches x 25 points = 1900 sequential BO points (total = exact 2000)
    - Uses separate fast GP surrogates for PCE and CPF fitted on up to 300 most informative
      points (all Pareto front points + diverse/recent subset) to keep runtime practical (~8-12 s/seed),
      then selects 25 candidate points maximizing Expected Improvement on 25 stratified
      augmented-Tchebycheff scalarization weights with Kriging-believer diversity exclusion.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    tr = TrackedEval(arch_id)
    d = len(tr.spec.var_names)
    lb, ub = tr.spec.lb, tr.spec.ub

    n_init = 100
    batch_q = 25
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    U_init = sampler.random_base2(7)[:n_init]
    U_obs = []
    Y_obs = []  # [pce, cpf]
    for u in U_init:
        pce, cpf = tr.eval_norm(u)
        U_obs.append(u)
        Y_obs.append([pce, cpf])

    U_arr = np.asarray(U_obs, dtype=float)
    Y_arr = np.asarray(Y_obs, dtype=float)

    n_rounds = (BUDGET - n_init) // batch_q
    for r_idx in range(n_rounds):
        # Select well-conditioned training subset up to 220 points (min separation 0.015 to avoid
        # near-singular Cholesky on clustered Pareto fronts)
        F_cur = -Y_arr
        nd_idx = NonDominatedSorting().do(F_cur, only_non_dominated_front=True)
        max_train = 220
        cand_order = list(nd_idx) + list(range(len(U_arr) - 1, -1, -1))
        chosen_tr: list[int] = []
        chosen_pts: list[np.ndarray] = []
        for idx in cand_order:
            if len(chosen_tr) >= max_train:
                break
            u_cand = U_arr[idx]
            if chosen_pts:
                d_min = min(float(np.linalg.norm(u_cand - p)) for p in chosen_pts)
                if d_min < 0.015:
                    continue
            chosen_tr.append(idx)
            chosen_pts.append(u_cand)
        train_idx = np.array(chosen_tr, dtype=int)

        X_tr = U_arr[train_idx]
        Y_tr = Y_arr[train_idx]

        # Normalize objectives to [0, 1] for isotropic Tchebycheff scalarization
        y_min = np.min(Y_arr, axis=0)
        y_max = np.max(Y_arr, axis=0)
        y_span = np.maximum(y_max - y_min, 1e-6)
        Y_tr_norm = (Y_tr - y_min) / y_span

        # Fit well-conditioned Matern-5/2 GPs (alpha=1e-4 nugget prevents Cholesky singularity!)
        opt_flag = "fmin_l_bfgs_b" if (r_idx % 8 == 0) else None
        if r_idx == 0:
            k1 = ConstantKernel(1.0, (0.05, 5.0)) * Matern(length_scale=np.full(d, 0.35), length_scale_bounds=(0.08, 2.0), nu=2.5) + WhiteKernel(1e-3, (1e-4, 1e-1))
            k2 = ConstantKernel(1.0, (0.05, 5.0)) * Matern(length_scale=np.full(d, 0.35), length_scale_bounds=(0.08, 2.0), nu=2.5) + WhiteKernel(1e-3, (1e-4, 1e-1))
            gp1 = GaussianProcessRegressor(kernel=k1, alpha=1e-4, optimizer=opt_flag, n_restarts_optimizer=0, normalize_y=True, random_state=seed)
            gp2 = GaussianProcessRegressor(kernel=k2, alpha=1e-4, optimizer=opt_flag, n_restarts_optimizer=0, normalize_y=True, random_state=seed + 100)
        else:
            gp1 = GaussianProcessRegressor(kernel=gp1.kernel_, alpha=1e-4, optimizer=opt_flag, n_restarts_optimizer=0, normalize_y=True, random_state=seed)
            gp2 = GaussianProcessRegressor(kernel=gp2.kernel_, alpha=1e-4, optimizer=opt_flag, n_restarts_optimizer=0, normalize_y=True, random_state=seed + 100)

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp1.fit(X_tr, Y_tr_norm[:, 0])
            gp2.fit(X_tr, Y_tr_norm[:, 1])

        # Generate 1500 candidate points: 1000 global random + 500 local perturbations around Pareto front
        n_glob = 1000
        n_loc = 500
        U_glob = rng.random((n_glob, d))
        parents = U_arr[rng.choice(nd_idx, size=n_loc, replace=True)]
        U_loc = np.clip(parents + rng.normal(0.0, 0.06, size=(n_loc, d)), 0.0, 1.0)
        U_cand = np.vstack([U_glob, U_loc])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu1, sd1 = gp1.predict(U_cand, return_std=True)
            mu2, sd2 = gp2.predict(U_cand, return_std=True)
        assert np.all(np.isfinite(mu1)) and np.all(np.isfinite(mu2)), "Non-finite GP prediction!"

        # Stratified augmented-Tchebycheff ParEGO weights across [0, 1]
        weights = np.clip(np.linspace(0.02, 0.98, batch_q) + rng.uniform(-0.02, 0.02, size=batch_q), 0.01, 0.99)
        rho = 0.05
        selected_u = []
        chosen_mask = np.zeros(len(U_cand), dtype=bool)

        Y_all_norm = (Y_arr - y_min) / y_span
        for w in weights:
            # Scalarized utility to MAXIMIZE (augmented Chebyshev around utopia (1,1)):
            # s(y) = -max(w*(1-y1), (1-w)*(1-y2)) - rho*(w*(1-y1) + (1-w)*(1-y2))
            # Approximated cleanly in GP posterior:
            def _scalar(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
                d1 = w * (1.0 - y1)
                d2 = (1.0 - w) * (1.0 - y2)
                return -(np.maximum(d1, d2) + rho * (d1 + d2))

            best_obs = float(np.max(_scalar(Y_all_norm[:, 0], Y_all_norm[:, 1])))
            mu_s = _scalar(mu1, mu2)
            # Propagate uncertainty conservatively via weighted quadrature
            sd_s = np.sqrt((w * sd1) ** 2 + ((1.0 - w) * sd2) ** 2) + 1e-9
            z = (mu_s - best_obs) / sd_s
            ei = (mu_s - best_obs) * norm.cdf(z) + sd_s * norm.pdf(z)
            ei[chosen_mask] = -1.0

            # Enforce minimum batch separation (0.02 in normalized space) for batch diversity
            if selected_u:
                sel_arr = np.asarray(selected_u)
                dists = np.min(np.linalg.norm(U_cand[:, None, :] - sel_arr[None, :, :], axis=2), axis=1)
                ei[dists < 0.025] = -1.0

            idx_best = int(np.argmax(ei))
            chosen_mask[idx_best] = True
            selected_u.append(U_cand[idx_best])

        new_Y = []
        for u in selected_u:
            pce, cpf = tr.eval_norm(u)
            new_Y.append([pce, cpf])
        U_arr = np.vstack([U_arr, np.asarray(selected_u)])
        Y_arr = np.vstack([Y_arr, np.asarray(new_Y)])

    elapsed = time.perf_counter() - t0
    F = np.asarray(tr.F_hist[:BUDGET])
    assert len(F) == BUDGET, f"MOBO count mismatch: {len(F)}"
    return {"arch_id": arch_id, "algo": "MOBO-ParEGO", "seed": seed, "elapsed_s": elapsed, "hv_curve": compute_anytime_hv(F)}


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


def run_dqn(arch_id: str, seed: int) -> dict[str, Any]:
    """
    Corrected, preference-conditioned Double-DQN under exact N_eval = 2000 budget:
    - State: normalized thicknesses u in [0,1]^D concatenated with preference weight w in [0,1]
    - Actions: 2*D step actions (±0.06 normalized step per layer) + 1 HOLD action (0 delta)
    - Reward: potential-free direct normalized scalarized objective r = w*(pce/pce_scale) + (1-w)*(cpf/cpf_scale)
      (eliminating Cokduygulular 2026's asymmetric oscillatory step-delta reward hacking!)
    - 80 episodes x 25 steps = exact 2000 physics evaluations; stratified weights across episodes.
    """
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr = TrackedEval(arch_id)
    d = len(tr.spec.var_names)
    state_dim = d + 1
    action_dim = 2 * d + 1  # 0..d-1: +step, d..2d-1: -step, 2d: HOLD
    step_size = 0.06

    # Physical normalization scales (pre-fixed from domain scale, ~6% PCE and ~60% CPF)
    pce_scale = 0.06
    cpf_scale = 0.60

    q_online = QNet(state_dim, action_dim)
    q_target = QNet(state_dim, action_dim)
    q_target.load_state_dict(q_online.state_dict())
    opt = torch.optim.Adam(q_online.parameters(), lr=3e-3)
    loss_fn = nn.SmoothL1Loss()

    # Replay buffer arrays
    buf_cap = BUDGET
    buf_s = np.zeros((buf_cap, state_dim), dtype=np.float32)
    buf_a = np.zeros(buf_cap, dtype=np.int64)
    buf_r = np.zeros(buf_cap, dtype=np.float32)
    buf_ns = np.zeros((buf_cap, state_dim), dtype=np.float32)
    buf_done = np.zeros(buf_cap, dtype=np.float32)
    buf_n = 0

    n_episodes = 80
    ep_steps = BUDGET // n_episodes  # 25 steps * 80 eps = 2000 exact evals
    gamma = 0.90
    batch_size = 64
    total_step = 0

    # Stratified preference weights cycling cleanly across Pareto front
    ep_weights = np.tile(np.linspace(0.05, 0.95, 10), n_episodes // 10)
    rng.shuffle(ep_weights)

    for ep in range(n_episodes):
        w = float(ep_weights[ep])
        u = rng.random(d)
        s = np.concatenate([u, [w]]).astype(np.float32)

        for st in range(ep_steps):
            eps = max(0.05, 1.0 - 0.95 * (total_step / 1400.0))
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
            # else a == 2*d: HOLD (no change)

            pce, cpf = tr.eval_norm(u_next)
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

            # Update online Q-network every 2 steps once warm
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
                    # Double-DQN target
                    next_a = torch.argmax(q_online(bns), dim=1, keepdim=True)
                    next_q = q_target(bns).gather(1, next_a).squeeze(1)
                    target = br + gamma * (1.0 - bd) * next_q

                loss = loss_fn(q_pred, target)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_online.parameters(), 5.0)
                opt.step()

                # Soft target update
                with torch.no_grad():
                    for p_t, p_o in zip(q_target.parameters(), q_online.parameters()):
                        p_t.data.mul_(0.95).add_(0.05 * p_o.data)

    elapsed = time.perf_counter() - t0
    F = np.asarray(tr.F_hist[:BUDGET])
    assert len(F) == BUDGET, f"DQN count mismatch: {len(F)}"
    return {"arch_id": arch_id, "algo": "DQN", "seed": seed, "elapsed_s": elapsed, "hv_curve": compute_anytime_hv(F)}


def _dispatch(task: tuple[str, str, int]) -> dict[str, Any]:
    arch_id, algo, seed = task
    if algo == "Sobol":
        return run_sobol(arch_id, seed)
    elif algo == "NSGA-II":
        return run_nsga2(arch_id, seed)
    elif algo == "MOBO-ParEGO":
        return run_mobo_parego(arch_id, seed)
    elif algo == "DQN":
        return run_dqn(arch_id, seed)
    raise ValueError(algo)


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = np.mean(diff[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    t_start = time.perf_counter()
    arches = ["arch_a_asi_h", "arch_b_ptb7_pc71bm"]
    algos = ["Sobol", "NSGA-II", "MOBO-ParEGO", "DQN"]
    tasks = [(arch, algo, s) for arch in arches for algo in algos for s in SEEDS]

    print(f"Running {len(tasks)} paired-seed benchmark runs (budget={BUDGET} evals each) across 4 spawn workers...", flush=True)
    results = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        futs = [ex.submit(_dispatch, t) for t in tasks]
        for done_i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            if done_i % 10 == 0 or done_i == len(tasks):
                print(
                    f"  [{done_i:2d}/{len(tasks)}] {r['arch_id']} {r['algo']:11s} seed={r['seed']} "
                    f"HV={r['hv_curve'][BUDGET]:.6f} ({r['elapsed_s']:.1f}s) | wall={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )

    print(f"All {len(results)} benchmark runs completed in {time.perf_counter() - t_start:.1f} s.")

    # Save tidy per-seed table
    rows = []
    for r in results:
        row = {
            "arch_id": r["arch_id"],
            "algo": r["algo"],
            "seed": r["seed"],
            "elapsed_s": r["elapsed_s"],
            "hv_final": r["hv_curve"][BUDGET],
        }
        for cp in CHECKPOINTS:
            row[f"hv_{cp}"] = r["hv_curve"][cp]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "optimizer_benchmark_seeds.csv", index=False)

    # Statistical summary + paired Wilcoxon with Holm-Bonferroni correction
    stats_out: dict[str, Any] = {}
    for arch in arches:
        sub = df[df["arch_id"] == arch]
        arch_stats: dict[str, Any] = {"by_algo": {}, "pairwise_tests": []}
        print(f"\n=== Study 3 Summary: {arch} (N_eval={BUDGET}, n={len(SEEDS)} paired seeds) ===")
        for algo in algos:
            g = sub[sub["algo"] == algo].sort_values("seed")
            hv = g["hv_final"].to_numpy()
            tm = g["elapsed_s"].to_numpy()
            q25, med, q75 = np.percentile(hv, [25, 50, 75])
            arch_stats["by_algo"][algo] = {
                "hv_mean": float(np.mean(hv)),
                "hv_sd": float(np.std(hv, ddof=1)),
                "hv_median": float(med),
                "hv_iqr": float(q75 - q25),
                "hv_min": float(np.min(hv)),
                "hv_max": float(np.max(hv)),
                "time_mean_s": float(np.mean(tm)),
                "time_sd_s": float(np.std(tm, ddof=1)),
                "anytime_mean": {str(cp): float(g[f"hv_{cp}"].mean()) for cp in CHECKPOINTS},
                "anytime_sd": {str(cp): float(g[f"hv_{cp}"].std(ddof=1)) for cp in CHECKPOINTS},
            }
            print(
                f"  {algo:12s}: HV = {np.mean(hv):.6f} ± {np.std(hv, ddof=1):.6f} "
                f"(med={med:.6f}, IQR={q75-q25:.6f}) | time = {np.mean(tm):5.2f} ± {np.std(tm, ddof=1):4.2f} s"
            )

        # All 6 pairwise comparisons
        pairs = []
        for i in range(len(algos)):
            for j in range(i + 1, len(algos)):
                a1, a2 = algos[i], algos[j]
                v1 = sub[sub["algo"] == a1].sort_values("seed")["hv_final"].to_numpy()
                v2 = sub[sub["algo"] == a2].sort_values("seed")["hv_final"].to_numpy()
                diff = v1 - v2
                stat, pval = wilcoxon(v1, v2)
                ci_lo, ci_hi = paired_bootstrap_ci(diff)
                pairs.append({
                    "algo_a": a1, "algo_b": a2,
                    "mean_diff_a_minus_b": float(np.mean(diff)),
                    "rel_diff_pct": float(np.mean(diff) / max(np.mean(v2), 1e-12) * 100.0),
                    "boot95_ci": [ci_lo, ci_hi],
                    "wilcoxon_stat": float(stat),
                    "p_raw": float(pval),
                })

        # Holm-Bonferroni correction across the 6 pairs
        order = np.argsort([p["p_raw"] for p in pairs])
        m_tests = len(pairs)
        prev_adj = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, max(prev_adj, pairs[idx]["p_raw"] * (m_tests - rank)))
            pairs[idx]["p_holm"] = float(adj)
            prev_adj = adj

        arch_stats["pairwise_tests"] = pairs
        for p in pairs:
            print(
                f"    {p['algo_a']:11s} vs {p['algo_b']:11s}: "
                f"dHV={p['mean_diff_a_minus_b']:+.6f} ({p['rel_diff_pct']:+.2f}%), "
                f"95%CI=[{p['boot95_ci'][0]:+.6f}, {p['boot95_ci'][1]:+.6f}], p_holm={p['p_holm']:.4f}"
            )
        stats_out[arch] = arch_stats

    out_json = RESULTS_DIR / "study3_benchmark_summary.json"
    out_json.write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
