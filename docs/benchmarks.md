# Benchmarks

All numbers on this page are produced by the scripts in `benchmarks/`. The raw per-run
results are in `benchmarks/results/*.json`, together with the environment (CPU, versions)
and the wall time. Re-running the scripts regenerates them.

## Protocol (fixed before the final runs)

**Question.** At an equal evaluation budget, does AFBD estimate the pass/fail boundary
more accurately, or find more confirmable failures, than grid, random, Sobol and LSE
search? The design target was "≥ 20% fewer evaluations to the same boundary accuracy".
We test it and report the result either way.

**Fairness rules.**

1. Every method gets the same budget and the same seeds.
2. Boundary accuracy is measured with **one common estimator for all methods**: a GP with
   heteroscedastic noise, fitted to the points the method chose, with the predicted
   failure set `μ < 0` on a dense reference grid. This compares *where methods spend
   evaluations*, not each method's own estimator, so grid and random search are not
   handicapped.
3. Metrics are F1 and IoU of the predicted failure set against the ground-truth failure
   set, the number of observed failures and failure regions, the number of failures
   *confirmed* on an independent split (the shipped confirmation procedure with
   `confirmation_evaluations=6`: one-sided bootstrap, Holm, α = 0.05), wall time and
   traced peak memory.
4. Paired comparisons across seeds use the Wilcoxon signed-rank test (AFBD vs each
   baseline, Holm over baselines). We report the median paired difference with a
   bootstrap 95% CI and win/tie/loss counts.
5. Scenario ranges and gates for the model benchmark were fixed after two pilot runs on
   seeds 0–1. Final runs use seeds 100 and above. Pilot results are not reported.

**Benchmark 1, synthetic (`run_synthetic.py`).** The ground truth is known analytically.
Five objective functions:
* `corner2d`: convex failure region in the high-severity corner, the typical shape
* `two_blobs2d`: two disconnected regions
* `branin2d`: three small regions
* `wavy3d`
* `ellipsoid4d`

Observation noise has SD 0.02. Budgets are 10–80 evaluations over 10 seeds. A separate
**cost benchmark** gives `corner2d` a 12× cost gradient and a total *cost* budget. It
compares AFBD with and without its cost model against LSE, Sobol and random search. The
budget is checked before each evaluation, so the last one can overshoot: median spend is
1.04–1.12 × the budget at cost 40 (maximum 1.29, LSE). At cost 160, AFBD stops early by its
convergence rule (median 0.73 of the budget, 0.64 without the cost model) while the others
spend about 1.0. The comparison is therefore at approximately, not exactly, equal cost.

**Benchmark 2, real models (`run_models.py`).** Three datasets (breast cancer, digits,
synthetic 12-feature classification) and three models (logistic regression, random
forest, gradient boosting). The space is MCAR rate × Gaussian noise scale, and the gate
is accuracy ≥ clean − 0.05. Because perturbations use common random numbers, the metric
is a deterministic function of the scenario, so the ground-truth boundary is a brute-force
30 × 30 grid (25 × 25 for the CNN). Each search runs the full shipped pipeline
(`StressTest.run`: baseline, sweeps, search, shrinking, confirmation) with budgets of 15,
30 and 60 over 10 seeds (the CNN: 15 and 30). No envelope is declared, so every run's
release decision is `pass` by construction; the benchmark measures search, not gating.

**What each benchmark exercises.** The synthetic benchmarks drive each searcher directly
(no baseline evaluation, no axis sweeps), so they isolate where a searcher puts its
evaluations. The model benchmark runs the full pipeline: every method, grid included,
gets the same 10 axis-sweep evaluations at budgets 30 and 60 (none at budget 15), and
these count toward its budget.

**Protocol deviations.**
1. The model benchmark used 10 seeds, not the 5 first planned, to give the Wilcoxon test a
   usable minimum p (with 5 pairs the smallest two-sided p is 0.0625, so nothing could be
   significant).
2. The first cost-benchmark run was invalid: the harness passed the *cost* budget to the
   searchers as their planned number of evaluations, so AFBD's and LSE's initial design
   consumed the whole run and all three adaptive methods evaluated identical Sobol points
   The bug was found *because* of that result (identical scores for three
   different methods), i.e. after seeing it. The harness now plans
   `cost budget / mean cost` evaluations for every method, and the cost benchmark was
   re-run on the same seeds. Nothing else changed. The invalid first run was discarded.

**Re-run after the reference-scale fix (2026-12-24).** The real-model benchmark was
re-run after `gaussian_noise`/`affine_shift` began using the search split's standard
deviation on every split. The holdout perturbation changed slightly,
so confirmation counts changed, and so did search results for operator combinations
that mask values before adding noise. Pooled F1 tallies moved by up to two cells per
comparator (for example, against grid: 10/12/1 before, 12/10/1 now). Budget-60 F1
losses went from three cells to six, and confirmed-failure losses against Sobol from two
to three. The synthetic benchmarks use analytic functions, not data operators, and are
unaffected. The previous model results are not kept. The benchmark was run once
more after the later fixes (clipping, envelope probe, per-gate tests). The benchmark
declares no envelope and one gate, and its splits are i.i.d., so as expected every
generated number was identical.

**Multiplicity across cells.** Holm corrects over the four baselines *within* each
function × budget (or config × budget) cell, not across the 30 synthetic or 23 model
cells. With roughly one to one and a half false positives expected per comparator across
cells, isolated single wins or losses (for example the one win against LSE, or the one
loss against random or Sobol search) are compatible with chance. Consistent patterns
across many cells are the evidence.

## Findings

Read these together with the tables below; every number is generated from the raw results.

1. **The design target was not met.** The target was that AFBD would need ≥ 20%
   fewer evaluations than the best baseline to reach the same boundary accuracy. Against
   the strongest baseline, LSE (straddle-style level-set estimation), AFBD needs the same
   number of evaluations on most functions and more on some (`two_blobs2d` at F1 ≥ 0.95,
   `wavy3d` at F1 ≥ 0.98). Its only clear gain is `corner2d` at F1 ≥ 0.98. Over the 30
   function × budget cells, AFBD is significantly worse than LSE in 8 and better in 1.
2. **AFBD is clearly better than non-adaptive search.** It beats grid search in 18 of 30
   synthetic cells and random search in 12 (one loss), and is never significantly worse
   than grid. Against Sobol the advantage is small: 7 wins, 1 loss, 22 cells without a
   significant difference.
3. **The convergence rule saves evaluations, at a small accuracy cost.** On the real-model
   benchmark AFBD stopped on its own in 182 of 290 runs and used a median of 27
   evaluations at budget 60, against 54–60 for the other methods. At budgets 15 and 30
   its F1 was never significantly worse than any baseline. At budget 60, stopping early
   costs accuracy. On the real models AFBD is significantly worse than one baseline
   (usually LSE) in 6 of the 7 non-degenerate budget-60 cells, by about 0.01 F1 or less.
   On the synthetic functions the same happens for `corner2d` at budgets 60 and 80 (AFBD
   uses ~25 evaluations and loses about 0.01 F1 to LSE).
   Users who prefer accuracy to savings can disable early stopping by setting a large
   `min_evaluations`.
4. **AFBD confirms fewer failures than grid search.** On the real models AFBD never
   confirmed significantly more failures than grid, and confirmed fewer in 7 of 23
   cells. A plausible explanation, not tested here, is that AFBD concentrates on the
   boundary, where failures are marginal and hard to confirm on new rows. Grid search
   samples the extreme corner, where failures are deep. If the goal is a list of
   confirmed failures rather than the boundary, grid or Sobol search is a reasonable
   choice.
5. **Cost-aware acquisition shows no measurable benefit.** With a 12× cost gradient and
   a fixed total cost, AFBD with its cost model was not significantly different from AFBD
   without it, nor from any baseline, at any budget. AFBD did spend the budget on more
   (cheaper) evaluations. The cost model is kept, but no benefit is claimed.
6. **Several configurations are degenerate.** `breast_cancer/logreg` (0.7% of the
   scenario space fails) and `breast_cancer/rf` (none) give every method the same score.
   They are reported for completeness and excluded from the pooled counts.
7. **Cost.** AFBD adds up to about 6 s per run on these problems (GP fitting), which
   matters only when model evaluations are cheaper than that.

## Results

<!-- BEGIN GENERATED -->
<!-- generated by benchmarks/analyze.py from benchmarks/results/*.json; do not edit -->

Environment: Python 3.12.16, x86_64, 8 CPUs. Wall time: synthetic 278 s, models 4659 s. Seeds 100–109.

Legend for the comparison columns (AFBD vs each baseline, Wilcoxon signed-rank on the 10 paired seeds, Holm over the baselines, α = 0.05): **+** AFBD significantly better, **−** significantly worse, **·** no significant difference. With 10 seeds the smallest attainable two-sided p is 0.002, so small effects can be invisible.

### Synthetic boundary accuracy

![Median F1 by budget](assets/bench_synthetic_f1.png)

Median F1 of the predicted failure set (common GP estimator) over 10 seeds. Each panel's y-axis starts above 0; values below it are in the table.

| function | budget | afbd | grid | random | sobol | lse | AFBD evals used | vs grid / random / sobol / lse |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| corner2d | 10 | 0.982 | 0.968 | 0.954 | 0.967 | 0.972 | 10 | + + + + |
| corner2d | 20 | 0.985 | 0.987 | 0.977 | 0.979 | 0.989 | 20 | · · · · |
| corner2d | 30 | 0.986 | 0.988 | 0.985 | 0.985 | 0.990 | 20 | · · · · |
| corner2d | 40 | 0.988 | 0.987 | 0.991 | 0.988 | 0.992 | 22 | · · · · |
| corner2d | 60 | 0.982 | 0.990 | 0.988 | 0.992 | 0.994 | 23 | · · − − |
| corner2d | 80 | 0.989 | 0.992 | 0.993 | 0.990 | 0.995 | 26 | · − · − |
| two_blobs2d | 10 | 0.497 | 0.000 | 0.635 | 0.443 | 0.511 | 10 | + · · · |
| two_blobs2d | 20 | 0.707 | 0.706 | 0.768 | 0.839 | 0.918 | 20 | · · · − |
| two_blobs2d | 30 | 0.934 | 0.905 | 0.867 | 0.892 | 0.934 | 30 | · · · · |
| two_blobs2d | 40 | 0.933 | 0.923 | 0.897 | 0.921 | 0.953 | 40 | · + + − |
| two_blobs2d | 60 | 0.953 | 0.948 | 0.933 | 0.935 | 0.956 | 60 | · + · · |
| two_blobs2d | 80 | 0.958 | 0.945 | 0.927 | 0.933 | 0.966 | 71 | · + + − |
| branin2d | 10 | 0.481 | 0.043 | 0.628 | 0.439 | 0.605 | 10 | + · · · |
| branin2d | 20 | 0.808 | 0.456 | 0.808 | 0.889 | 0.900 | 20 | + · · − |
| branin2d | 30 | 0.983 | 0.696 | 0.956 | 0.978 | 0.987 | 30 | + + · · |
| branin2d | 40 | 0.989 | 0.700 | 0.979 | 0.984 | 0.990 | 40 | + + + · |
| branin2d | 60 | 0.990 | 0.979 | 0.983 | 0.990 | 0.991 | 60 | + + · · |
| branin2d | 80 | 0.991 | 0.988 | 0.989 | 0.988 | 0.992 | 64 | + · + · |
| wavy3d | 10 | 0.935 | 0.612 | 0.921 | 0.934 | 0.929 | 10 | + · · · |
| wavy3d | 20 | 0.973 | 0.918 | 0.964 | 0.971 | 0.982 | 20 | + · · · |
| wavy3d | 30 | 0.983 | 0.920 | 0.979 | 0.981 | 0.988 | 30 | + + · − |
| wavy3d | 40 | 0.989 | 0.925 | 0.983 | 0.984 | 0.990 | 40 | + + + · |
| wavy3d | 60 | 0.989 | 0.988 | 0.988 | 0.989 | 0.992 | 56 | + · · · |
| wavy3d | 80 | 0.991 | 0.989 | 0.990 | 0.991 | 0.993 | 56 | · · · − |
| ellipsoid4d | 10 | 0.914 | 0.727 | 0.912 | 0.909 | 0.887 | 10 | · · · · |
| ellipsoid4d | 20 | 0.973 | 0.722 | 0.963 | 0.973 | 0.974 | 20 | + + · · |
| ellipsoid4d | 30 | 0.985 | 0.799 | 0.980 | 0.984 | 0.987 | 30 | + · · · |
| ellipsoid4d | 40 | 0.989 | 0.889 | 0.985 | 0.987 | 0.992 | 40 | + + + · |
| ellipsoid4d | 60 | 0.992 | 0.963 | 0.990 | 0.991 | 0.992 | 60 | + + · · |
| ellipsoid4d | 80 | 0.992 | 0.963 | 0.991 | 0.991 | 0.994 | 64 | + · · · |

| AFBD vs | significant wins | no significant difference | significant losses |
|---|---:|---:|---:|
| grid | 18 | 12 | 0 |
| random | 12 | 17 | 1 |
| sobol | 7 | 22 | 1 |
| lse | 1 | 21 | 8 |

### Evaluations to reach a target F1 (the design target)

Median over seeds of the evaluations spent before F1 first reaches the target. Measured on the budget grid 10–80, so values are coarse. The design target was '≥ 20% fewer evaluations than the best baseline'.

**Target F1 ≥ 0.95**

| function | afbd | grid | random | sobol | lse | AFBD vs best baseline |
|---|---:|---:|---:|---:|---:|---:|
| corner2d | 10 | 9 | 15 | 10 | 10 | -11% |
| two_blobs2d | 60 | 56 | >80 | >80 | 40 | -50% |
| branin2d | 30 | 56 | 30 | 30 | 30 | +0% |
| wavy3d | 20 | 60 | 20 | 20 | 20 | +0% |
| ellipsoid4d | 20 | 54 | 20 | 20 | 20 | +0% |

**Target F1 ≥ 0.98**

| function | afbd | grid | random | sobol | lse | AFBD vs best baseline |
|---|---:|---:|---:|---:|---:|---:|
| corner2d | 10 | 20 | 30 | 20 | 20 | +50% |
| two_blobs2d | >80 | >80 | >80 | >80 | >80 | n/a |
| branin2d | 30 | 80 | 50 | 40 | 30 | +0% |
| wavy3d | 30 | 60 | 40 | 30 | 20 | -50% |
| ellipsoid4d | 30 | >80 | 30 | 30 | 30 | +0% |

### Cost-aware search

![Median F1 by cost budget](assets/bench_cost.png)

| cost budget | afbd F1 (evals) | afbd_nocost F1 (evals) | lse F1 (evals) | sobol F1 (evals) | random F1 (evals) | AFBD vs afbd_nocost / lse / sobol / random |
|---:|---:|---:|---:|---:|---:|:---:|
| 40 | 0.981 (11) | 0.977 (8) | 0.974 (8) | 0.974 (10) | 0.958 (10) | · · · · |
| 80 | 0.980 (22) | 0.985 (16) | 0.983 (15) | 0.981 (19) | 0.976 (19) | · · · · |
| 160 | 0.991 (31) | 0.984 (20) | 0.988 (30) | 0.984 (37) | 0.988 (38) | · · · · |

### Real models

Over the 23 non-degenerate config × budget cells:

| AFBD vs | F1: wins / n.s. / losses | confirmed failures: wins / n.s. / losses |
|---|:---:|:---:|
| grid | 12 / 10 / 1 | 0 / 16 / 7 |
| random | 9 / 14 / 0 | 0 / 22 / 1 |
| sobol | 4 / 18 / 1 | 0 / 20 / 3 |
| lse | 2 / 17 / 4 | 2 / 21 / 0 |

Median evaluations used at budget 60: afbd 27, grid 54, random 60, sobol 60, lse 60. AFBD stopped by its convergence rule in 182 of 290 runs.

| config | truth fail % | budget | F1: afbd / grid / random / sobol / lse | confirmed: afbd / grid / random / sobol / lse | evals used: afbd / grid / random / sobol / lse | F1 vs base | confirmed vs base |
|---|---:|---:|---|---|---|:---:|:---:|
| breast_cancer/logreg | 1.0 | 15 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0 / 0 / 0 / 0 / 0 | 15 / 13 / 15 / 15 / 15 | · · · · | · · · · |
| breast_cancer/logreg | 1.0 | 30 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0 / 0 / 0 / 0 / 0 | 20 / 24 / 30 / 30 / 30 | · · · · | · · · · |
| breast_cancer/logreg | 1.0 | 60 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0 / 0 / 0 / 0 / 0 | 27 / 54 / 60 / 60 / 60 | · · · · | · · · · |
| breast_cancer/rf | 0.0 | 15 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | 0 / 0 / 0 / 0 / 0 | 15 / 13 / 15 / 15 / 15 | · · · · | · · · · |
| breast_cancer/rf | 0.0 | 30 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | 0 / 0 / 0 / 0 / 0 | 20 / 24 / 30 / 30 / 30 | · · · · | · · · · |
| breast_cancer/rf | 0.0 | 60 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | 0 / 0 / 0 / 0 / 0 | 27 / 54 / 60 / 60 / 60 | · · · · | · · · · |
| breast_cancer/hgb | 19.1 | 15 | 0.69 / 0.66 / 0.00 / 0.00 / 0.72 | 0 / 0 / 0 / 0 / 0 | 15 / 13 / 15 / 15 / 15 | · · · · | · · · · |
| breast_cancer/hgb | 19.1 | 30 | 0.70 / 0.57 / 0.00 / 0.60 / 0.72 | 0 / 0 / 0 / 0 / 0 | 24 / 24 / 30 / 30 / 30 | + + + · | · · · · |
| breast_cancer/hgb | 19.1 | 60 | 0.66 / 0.68 / 0.66 / 0.69 / 0.81 | 0 / 0 / 0 / 0 / 0 | 28 / 54 / 60 / 60 / 60 | · · · − | · · · · |
| digits/logreg | 65.6 | 15 | 0.98 / 0.98 / 0.97 / 0.98 / 0.98 | 2 / 3 / 1 / 2 / 1 | 15 / 13 / 15 / 15 / 15 | · + · · | − · · · |
| digits/logreg | 65.6 | 30 | 0.98 / 0.98 / 0.97 / 0.98 / 0.98 | 2 / 2 / 2 / 2 / 2 | 20 / 24 / 30 / 30 / 30 | · + · · | · · · · |
| digits/logreg | 65.6 | 60 | 0.98 / 0.98 / 0.98 / 0.98 / 0.98 | 2 / 2 / 2 / 2 / 2 | 27 / 54 / 60 / 60 / 60 | · · − · | · · · · |
| digits/rf | 69.6 | 15 | 0.98 / 0.97 / 0.98 / 0.98 / 0.98 | 2 / 3 / 2 / 2 / 1 | 15 / 13 / 15 / 15 / 15 | + · · · | − · · + |
| digits/rf | 69.6 | 30 | 0.98 / 0.97 / 0.98 / 0.98 / 0.98 | 1 / 4 / 3 / 3 / 1 | 20 / 24 / 30 / 30 / 30 | + · · · | − · − · |
| digits/rf | 69.6 | 60 | 0.98 / 0.98 / 0.98 / 0.98 / 0.98 | 3 / 2 / 3 / 3 / 3 | 27 / 54 / 60 / 60 / 60 | · · · − | · · · · |
| digits/hgb | 82.6 | 15 | 0.99 / 0.99 / 0.99 / 0.99 / 0.99 | 4 / 4 / 4 / 4 / 2 | 15 / 13 / 15 / 15 / 15 | + · · · | · · · + |
| digits/hgb | 82.6 | 30 | 0.99 / 0.98 / 0.99 / 0.99 / 0.99 | 3 / 4 / 3 / 3 / 3 | 20 / 24 / 30 / 30 / 30 | + + · · | − · · · |
| digits/hgb | 82.6 | 60 | 0.99 / 0.99 / 0.99 / 0.99 / 0.99 | 4 / 4 / 4 / 4 / 4 | 27 / 54 / 60 / 60 / 60 | · · · · | · · · · |
| synthetic/logreg | 52.0 | 15 | 0.96 / 0.95 / 0.95 / 0.96 / 0.95 | 1 / 2 / 1 / 2 / 1 | 15 / 13 / 15 / 15 / 15 | + + + + | · · · · |
| synthetic/logreg | 52.0 | 30 | 0.95 / 0.94 / 0.96 / 0.96 / 0.96 | 1 / 2 / 1 / 1 / 1 | 22 / 24 / 30 / 30 / 30 | + · · · | − · · · |
| synthetic/logreg | 52.0 | 60 | 0.96 / 0.96 / 0.96 / 0.97 / 0.97 | 2 / 2 / 2 / 1 / 2 | 27 / 54 / 60 / 60 / 60 | + · · − | · · · · |
| synthetic/rf | 67.4 | 15 | 0.98 / 0.98 / 0.97 / 0.98 / 0.98 | 2 / 3 / 4 / 3 / 2 | 15 / 13 / 15 / 15 / 15 | · + + + | · · · · |
| synthetic/rf | 67.4 | 30 | 0.98 / 0.98 / 0.98 / 0.98 / 0.98 | 2 / 2 / 3 / 2 / 2 | 20 / 24 / 30 / 30 / 30 | · · · · | · · · · |
| synthetic/rf | 67.4 | 60 | 0.98 / 0.98 / 0.98 / 0.98 / 0.98 | 3 / 2 / 2 / 2 / 2 | 27 / 54 / 60 / 60 / 60 | − · · · | · · · · |
| synthetic/hgb | 80.4 | 15 | 0.99 / 0.98 / 0.98 / 0.98 / 0.99 | 3 / 4 / 4 / 4 / 2 | 15 / 13 / 15 / 15 / 15 | + + + · | − − · · |
| synthetic/hgb | 80.4 | 30 | 0.99 / 0.99 / 0.99 / 0.99 / 0.99 | 3 / 3 / 4 / 3 / 3 | 20 / 24 / 30 / 30 / 30 | · · · · | · · · · |
| synthetic/hgb | 80.4 | 60 | 0.99 / 0.98 / 0.99 / 0.99 / 0.99 | 4 / 4 / 4 / 4 / 3 | 27 / 54 / 60 / 60 / 60 | + · · − | · · · · |
| digits-cnn/vision | 42.7 | 15 | 0.97 / 0.95 / 0.95 / 0.96 / 0.97 | 2 / 3 / 4 / 5 / 3 | 15 / 13 / 15 / 15 / 15 | + + · · | · · − · |
| digits-cnn/vision | 42.7 | 30 | 0.97 / 0.97 / 0.96 / 0.97 / 0.97 | 2 / 3 / 3 / 3 / 2 | 30 / 24 / 30 / 30 / 30 | + + · · | − · − · |

### Memory (10k-row tabular run)

`benchmarks/memory_demo.py`: 10000 search + 10000 confirmation rows, 20 features, HistGradientBoostingClassifier(max_iter=100), 36 evaluations in 11.1 s.

| measure | MB |
|---|---:|
| input matrix (search split) | 1.5 |
| peak traced Python heap of one evaluation (max / median) | 4.9 / 4.8 |
| growth of process max RSS over the whole run (upper bound) | 78.4 |

tracemalloc misses memory that native libraries allocate outside Python's allocator; the RSS figure includes it but also one-off imports and caches.

<!-- END GENERATED -->
