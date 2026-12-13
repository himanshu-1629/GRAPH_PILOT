# GraphPilot — Gate 6 Fair Equal-Budget Benchmark Report

## Experimental Setup

- **Frozen primary model:** `data/ml_artifacts/models/extra_trees.joblib`
- **Model SHA-256:** `48ae449cb17c621ee1bb36fd6ea987ebdd5f7c3fa7476d2da54a780cc65cba6b`
- **Training/retraining during Gate 6:** None (strictly frozen; verified unchanged checksum in automated tests).
- **Fresh benchmark suite:** 60 unique graphs (`10` per family across `path`, `cycle`, `erdos_renyi`, `watts_strogatz`, `barabasi_albert`, `random_regular`), node sizes `4..12`, `40` weighted / `20` unweighted.
- **Overlap with Gate 5 (train ∪ val ∪ test):** `0` graphs (`6` duplicate/overlap exclusions logged in `data/gate6_benchmark/benchmark_graph_manifest.json`).
- **Paired trials:** 3 scrambled Sobol candidate pools (`seeds = [101, 202, 303]`), pool size `64`, domain `gamma_scaled ∈ [0, 2π]`, `beta ∈ [0, π]`.
- **Budget:** Maximum `8` actual ideal QAOA `p=1` simulator evaluations per method per trial.
- **Total actual simulator evaluations:** `4,320` (`1,440` per method across `180` graph-trial pairs).

*Note:* Small unweighted `path`/`cycle` graphs are unique up to canonical node ordering, so Gate 6 `path` and `cycle` graphs use weighted realizations (`[0.4, 3.0]`) to guarantee zero fingerprint overlap with Gate 5.

## Overall Results (60 Graphs × 3 Paired Seeds = 180 Trials / Method)

| Method | Mean Best Norm Cut | Median | Mean Optimality Gap | Success Rate (tol `1e-4`) | Mean Evals (Total) | Mean Sim Time | Mean ML Inference |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ml_guided_top8` | `0.6007` | `0.5788` | `0.2955` | `0.00%` | `8.00` (`1440`) | `85.45 ms` | `13.84 ms` |
| `random_top8` | `0.6005` | `0.5804` | `0.2957` | `0.00%` | `8.00` (`1440`) | `85.28 ms` | `0.00 ms` |
| `cobyla_budget8` | `0.5873` | `0.5666` | `0.3089` | `0.00%` | `8.00` (`1440`) | `85.88 ms` | `0.00 ms` |

## Paired Graph-Level Comparisons (`n = 60` Independent Graphs, 10,000 Bootstrap Resamples)

| Comparison | Mean Diff | 95% Bootstrap CI | Wins / Ties / Losses | Wilcoxon p-value |
| :--- | ---: | :--- | :---: | ---: |
| `ML − Random` | `+0.00020` | `[-0.00918, +0.00948]` | `36 / 0 / 24` | `0.5363` |
| `ML − COBYLA` | `+0.01343` | `[+0.00302, +0.02400]` | `37 / 0 / 23` | `0.0208` |
| `Random − COBYLA` | `+0.01323` | `[+0.00241, +0.02424]` | `39 / 0 / 21` | `0.0151` |

## Per-Family Mean Best Normalized Expected Cut

| Family | ML-Guided Top-8 | Random Top-8 | COBYLA (8) | ML − Random | ML − COBYLA |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `barabasi_albert` | `0.5997` | `0.5965` | `0.5661` | `+0.0031` | `+0.0336` |
| `cycle` | `0.5917` | `0.6251` | `0.6140` | `-0.0334` | `-0.0223` |
| `erdos_renyi` | `0.5637` | `0.5604` | `0.5543` | `+0.0033` | `+0.0094` |
| `path` | `0.6256` | `0.6187` | `0.6048` | `+0.0068` | `+0.0208` |
| `random_regular` | `0.6540` | `0.6443` | `0.6349` | `+0.0096` | `+0.0191` |
| `watts_strogatz` | `0.5695` | `0.5578` | `0.5495` | `+0.0118` | `+0.0200` |

## Evidence-Based Conclusion

**Result: Inconclusive / No reliable overall advantage of greedy frozen ML Top-8 over Random Top-8 on this benchmark.**

- Both `ml_guided_top8` (`+0.01343`, `p = 0.0208`) and `random_top8` (`+0.01323`, `p = 0.0151`) outperformed random-start 8-evaluation `cobyla_budget8`, showing that low-discrepancy Sobol exploration helps under a tight 8-evaluation budget.
- However, `ml_guided_top8` did **not** show a statistically reliable overall gain over `random_top8` (`+0.00020`, 95% CI `[-0.00918, +0.00948]`, `p = 0.5363`).
- Per-family analysis reveals why: ML slightly outperformed Random on 5 of 6 families (`+0.0031` to `+0.0118`), but substantially **underperformed** on weighted `cycle` graphs (`-0.0334`), where greedy top-8 selection concentrates all 8 evaluations into a predicted peak without diversity/uncertainty-aware exploration (and weighted cycles had a wider weight range `[0.4, 3.0]` than Gate 5's `[0.5, 2.5]`).
- ML inference overhead was small (`13.84 ms` mean per trial vs. `85.45 ms` simulator time).

No claim of quantum advantage, hardware performance, or reliable overall ML optimization speedup is made.

## Generated Artifacts & Plots

- `data/gate6_benchmark/benchmark_graph_manifest.json`
- `data/gate6_benchmark/candidate_pool_manifest.json`
- `data/gate6_benchmark/raw_trial_results.jsonl`
- `data/gate6_benchmark/aggregated_results.json`
- `data/gate6_benchmark/plots/01_best_normalized_expected_cut.png` through `08_graph_instance_distribution.png`
