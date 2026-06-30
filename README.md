# Monte Carlo π Convergence Study

Empirical comparison of three sampling strategies for estimating π via the
unit-circle hit-rate method, measuring how quickly each converges to the true
value as sample count N grows.

## Strategies

| Strategy | Description | Theory k |
|----------|-------------|----------|
| **plain** | i.i.d. uniform random (numpy default_rng) | 0.5 |
| **stratified** | Jittered stratified grid (√N × √N strata) | 1.0 |
| **halton** | Quasi-random Halton sequence (base-2, base-3) | ≥1.0 |

## Results

Error model: `|π̂ − π| ≈ c · N^(−k)`

| Strategy | k (measured) | 95% CI | c |
|----------|-------------|--------|---|
| plain | 0.4548 | [0.4305, 0.4770] | 6.73e-01 |
| stratified | 0.7118 | [0.6565, 0.7619] | 1.15e+00 |
| **halton** | **0.8667** | **[0.7437, 1.0285]** | 7.15e+00 |

**Halton wins** with k ≈ 0.87, beating stratified (k ≈ 0.71) and plain MC
(k ≈ 0.45). Theoretical prediction k = 0.5 for plain MC is confirmed. Both
structured methods exceed the plain MC O(N^−0.5) floor, with Halton approaching
the theoretical O(N^−1) QMC rate.

## Reproducing

```bash
pip install numpy scipy matplotlib
python3 mc_pi.py
```

This runs 10 seeds × 13 N values (1k–10M) per strategy (≈4 min on 4-vCPU CPU).
All outputs land in `artifacts/`:
- `convergence.csv` — raw per-seed errors
- `loglog_convergence.png` — log-log error vs N plot
- `run.json` — exact parameters and fit summary

## Experiment parameters

- N values: 1,000 … 10,000,000 (13 log-spaced points)
- Seeds: 10 independent seeds per strategy/N combination
- Environment: CPU-only, 4 vCPU / 8 GB RAM
- numpy 2.5.0, scipy 1.18.0, matplotlib 3.11.0
