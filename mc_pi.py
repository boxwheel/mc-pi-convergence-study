"""
Monte Carlo estimation of π: convergence study.

Strategies:
  - plain:       i.i.d. uniform random points
  - stratified:  jittered stratified grid (sqrt(N) x sqrt(N) strata)
  - halton:      quasi-random Halton sequence (base 2, base 3)

Measures |π_hat - π| vs N across multiple seeds, fits error ≈ c·N^(-k),
reports exponent k with bootstrap CI.
"""

import json
import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import stats
from scipy.optimize import curve_fit

RNG_SEEDS = [42, 137, 271, 314, 999, 1234, 5678, 8192, 31415, 99991]
N_VALUES = [
    1_000, 2_000, 5_000,
    10_000, 20_000, 50_000,
    100_000, 200_000, 500_000,
    1_000_000, 2_000_000, 5_000_000,
    10_000_000,
]
PI_TRUE = np.pi


# ── Halton sequence ────────────────────────────────────────────────────────────

def halton_sequence(n: int, base: int) -> np.ndarray:
    """Van der Corput / Halton sequence in given base."""
    seq = np.zeros(n)
    denom = 1.0
    remainder = np.arange(1, n + 1)
    while remainder.any():
        denom *= base
        seq += (remainder % base) / denom
        remainder //= base
    return seq


# ── Estimators ─────────────────────────────────────────────────────────────────

def estimate_pi_plain(n: int, rng: np.random.Generator) -> float:
    x = rng.uniform(0, 1, n)
    y = rng.uniform(0, 1, n)
    return 4.0 * np.sum(x**2 + y**2 <= 1.0) / n


def estimate_pi_stratified(n: int, rng: np.random.Generator) -> float:
    """Jittered stratified grid: floor(sqrt(N))^2 strata, jitter within each."""
    s = int(np.floor(np.sqrt(n)))
    n_used = s * s          # may be < n; accepted rounding
    # cell centers on [0,1]
    cx = (np.tile(np.arange(s), s) + rng.uniform(0, 1, n_used)) / s
    cy = (np.repeat(np.arange(s), s) + rng.uniform(0, 1, n_used)) / s
    return 4.0 * np.sum(cx**2 + cy**2 <= 1.0) / n_used


def estimate_pi_halton(n: int, _rng: np.random.Generator) -> float:
    """Halton sequence (base-2, base-3), no randomisation."""
    x = halton_sequence(n, 2)
    y = halton_sequence(n, 3)
    return 4.0 * np.sum(x**2 + y**2 <= 1.0) / n


STRATEGIES = {
    "plain":      estimate_pi_plain,
    "stratified": estimate_pi_stratified,
    "halton":     estimate_pi_halton,
}


# ── Power-law fit ──────────────────────────────────────────────────────────────

def power_law(n, c, k):
    return c * n ** (-k)


def fit_power_law(ns: np.ndarray, errors: np.ndarray):
    """
    Fit error ~ c * N^(-k) via log-linear OLS (more stable than curve_fit
    for wide N ranges).  Returns (c, k, k_lo95, k_hi95) with bootstrap CI.
    """
    log_n = np.log(ns)
    log_e = np.log(errors)
    slope, intercept, r, p, se = stats.linregress(log_n, log_e)
    k_hat = -slope
    c_hat = np.exp(intercept)

    # Bootstrap CI on k
    n_boot = 5000
    rng = np.random.default_rng(0)
    k_boots = []
    idx = np.arange(len(ns))
    for _ in range(n_boot):
        ii = rng.choice(idx, size=len(idx), replace=True)
        s_b, _, *_ = stats.linregress(log_n[ii], log_e[ii])
        k_boots.append(-s_b)
    k_boots = np.array(k_boots)
    k_lo, k_hi = np.percentile(k_boots, [2.5, 97.5])
    return c_hat, k_hat, k_lo, k_hi


# ── Main experiment ────────────────────────────────────────────────────────────

def run_experiment():
    t0 = time.time()
    results = {}          # strategy -> list of {n, seed, error, pi_est}
    mean_errors = {}      # strategy -> per-N mean |error|

    for strat_name, estimator in STRATEGIES.items():
        print(f"\n=== Strategy: {strat_name} ===")
        rows = []
        for n in N_VALUES:
            errs = []
            for seed in RNG_SEEDS:
                rng = np.random.default_rng(seed)
                pi_est = estimator(n, rng)
                err = abs(pi_est - PI_TRUE)
                rows.append({"strategy": strat_name, "n": n, "seed": seed,
                             "pi_est": pi_est, "abs_error": err})
                errs.append(err)
            mean_e = np.mean(errs)
            std_e  = np.std(errs, ddof=1)
            print(f"  N={n:>10,}  mean_err={mean_e:.6e}  std={std_e:.6e}")
        results[strat_name] = rows

    # Per-strategy mean errors
    fit_results = {}
    for strat_name, rows in results.items():
        row_by_n = {}
        for r in rows:
            row_by_n.setdefault(r["n"], []).append(r["abs_error"])
        ns = np.array(N_VALUES, dtype=float)
        me = np.array([np.mean(row_by_n[n]) for n in N_VALUES])
        mean_errors[strat_name] = (ns, me)

        c, k, k_lo, k_hi = fit_power_law(ns, me)
        fit_results[strat_name] = {"c": c, "k": k, "k_lo95": k_lo, "k_hi95": k_hi}
        print(f"\n{strat_name}: k={k:.4f}  95%CI=[{k_lo:.4f},{k_hi:.4f}]  c={c:.4e}")

    elapsed = time.time() - t0
    print(f"\nTotal wall time: {elapsed:.1f}s")
    return results, mean_errors, fit_results, elapsed


# ── CSV export ─────────────────────────────────────────────────────────────────

def save_csv(results, outdir: Path):
    path = outdir / "convergence.csv"
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["strategy", "n", "seed", "pi_est", "abs_error"])
        w.writeheader()
        for rows in results.values():
            w.writerows(rows)
    return path


# ── Log-log plot ───────────────────────────────────────────────────────────────

COLORS = {"plain": "#e74c3c", "stratified": "#2ecc71", "halton": "#3498db"}
MARKERS = {"plain": "o", "stratified": "s", "halton": "^"}
THEORY_SLOPE = {"plain": 0.5, "stratified": 1.0, "halton": 1.0}

def save_loglog_plot(mean_errors, fit_results, outdir: Path):
    fig, ax = plt.subplots(figsize=(9, 6))

    for strat, (ns, me) in mean_errors.items():
        fr = fit_results[strat]
        label = (f"{strat}  k={fr['k']:.3f} [{fr['k_lo95']:.3f},{fr['k_hi95']:.3f}]")
        ax.loglog(ns, me, marker=MARKERS[strat], color=COLORS[strat],
                  linewidth=1.8, markersize=6, label=label)
        # fitted line
        ns_fit = np.geomspace(ns[0], ns[-1], 200)
        ax.loglog(ns_fit, fr["c"] * ns_fit ** (-fr["k"]),
                  "--", color=COLORS[strat], linewidth=0.9, alpha=0.7)

    # Reference slopes
    n_ref = np.array([1e3, 1e7])
    ax.loglog(n_ref, 3e0 * n_ref**-0.5, "k:", linewidth=0.7, alpha=0.5, label="N^{-0.5} ref")
    ax.loglog(n_ref, 5e1 * n_ref**-1.0, "k-.", linewidth=0.7, alpha=0.5, label="N^{-1.0} ref")

    ax.set_xlabel("Sample count N", fontsize=13)
    ax.set_ylabel("|π̂ − π|  (mean over seeds)", fontsize=13)
    ax.set_title("Monte Carlo π estimation: convergence by strategy\n"
                 f"(mean of {len(RNG_SEEDS)} seeds)", fontsize=13)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    path = outdir / "loglog_convergence.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ── run.json ──────────────────────────────────────────────────────────────────

def save_run_json(fit_results, elapsed, outdir: Path):
    payload = {
        "command": "python3 mc_pi.py",
        "python_version": "3.x",
        "numpy_version": np.__version__,
        "scipy_version": str(scipy.__version__),
        "seeds": RNG_SEEDS,
        "n_values": N_VALUES,
        "elapsed_seconds": round(elapsed, 1),
        "pi_true": PI_TRUE,
        "fit_results": fit_results,
    }
    path = outdir / "run.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


if __name__ == "__main__":
    outdir = Path(__file__).parent / "artifacts"
    outdir.mkdir(exist_ok=True)

    results, mean_errors, fit_results, elapsed = run_experiment()

    csv_path  = save_csv(results, outdir)
    plot_path = save_loglog_plot(mean_errors, fit_results, outdir)
    run_path  = save_run_json(fit_results, elapsed, outdir)

    print(f"\nOutputs:\n  {csv_path}\n  {plot_path}\n  {run_path}")
    print("\n=== FIT SUMMARY ===")
    for s, fr in fit_results.items():
        winner = " ← FASTEST" if fr["k"] == max(v["k"] for v in fit_results.values()) else ""
        print(f"  {s:12s}  k={fr['k']:.4f}  95%CI=[{fr['k_lo95']:.4f},{fr['k_hi95']:.4f}]"
              f"  c={fr['c']:.4e}{winner}")
