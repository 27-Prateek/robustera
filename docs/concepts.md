# Concepts

## Scenarios, spaces and the unit cube

A **scenario** is an ordered composition of perturbation steps, for example
`mcar(rate=0.2) ∘ gaussian_noise(scale=0.5)`. A **scenario space** declares, for each step,
the parameters that vary and their ranges. Every space is mapped to the unit cube
`[0, 1]^d`, where searchers work. Integer, log-scaled and categorical dimensions are
snapped to valid values. Declarative constraints (`LinearConstraint`, `ForbiddenRegion`)
remove invalid combinations. Configuration code is never executed.

**Common random numbers.** The random stream of an operator depends only on
`(run seed, step index, operator name)`, never on its parameter values. As a result
`mcar(rate=0.3)` masks a superset of the cells masked by `mcar(rate=0.2)`, and
neighbouring scenarios differ only by the change in severity, not by fresh noise. This
makes the measured metric a deterministic, mostly monotone function of severity, which
search and shrinking rely on.

**Scale-relative operators use one reference scale.** `gaussian_noise(scale=s)` and
`affine_shift(shift=s)` are measured in units of each feature's *reference* standard
deviation. It is inferred from the search split and stored in the schema
(`FeatureSpec.scale`, recorded in the manifest), so a scenario is the same absolute
perturbation on the search, confirmation and shift splits. A feature that is constant on
the search split gets a reference scale of 1 (in its own units). In composite scenarios,
the reference is the clean search split. So `affine_shift(scale=1)` followed by
`gaussian_noise(0.5)` adds noise of 0.5 clean standard deviations, not 0.5 of the shifted
column's.

**Clipping.** With `bound: clip` (the default), perturbed values are clipped to the
feature's range: the bounds inferred from the search split, widened to the range observed
in the split being perturbed. A holdout value outside the search range is therefore never
moved by clipping alone.

**What uncertainty is conditioned on.** The bootstrap resamples evaluation *rows* of one
perturbed dataset. Margin CIs and confirmation p-values are therefore conditional on the
one random realisation of each stochastic operator that the run seed determines: which
cells became missing, which noise was drawn. A confirmed failure is confirmed for that
realisation on new rows, not averaged over the perturbation distribution. To probe
sensitivity to the realisation, repeat a run with different seeds.

## Margin and three-valued status

For a gate `metric ≥ τ` the **margin** is `g(s) = M(s) − τ`; for lower-is-better metrics
(ECE, Brier, RMSE, …) it is `τ − M(s)`. Failure means `g < 0`. With several gates, each
margin is divided by the gate's declared `scale` and the minimum is taken.

Every evaluation also gets a bootstrap confidence interval for `g`. Its status is:

| status | meaning |
|---|---|
| `pass` | CI entirely above 0 |
| `fail` | CI entirely below 0 |
| `uncertain` | CI straddles 0 (near the boundary, or too little data) |
| `error` | the model raised. Always a failure: scored at the metric's worst margin when one exists (accuracy, F1, ...); otherwise (RMSE, NLL, ...) the margin is undefined and the surrogate sees a conservative sentinel below every observed margin |
| `invalid` | the scenario violated a constraint (no budget charged) |
| `skipped` | the budget was exhausted |

## Search

All searchers get the same budget and write to the same history.

* `grid`, `random` and `sobol` are non-adaptive baselines.
* `lse` is the straddle heuristic `argmax 1.96σ − |μ|` of Bryan et al. (2005).
* `afbd` (default). The run starts with the clean baseline and (budget permitting)
  one-dimensional axis sweeps. AFBD then runs its *own* full Sobol initial design (25% of
  the remaining search budget; sweep points do not count toward it). Each round then fits
  a surrogate of `g`:
  * Surrogate choice: a GP with an ARD Matérn-5/2 kernel when the space is continuous and
    has at most 8 dimensions; otherwise extra-trees with K-fold-calibrated uncertainty.
  * The GP's per-point noise is the bootstrap SE², and its hyperparameters are
    re-optimised every 5 rounds. Its σ is the **latent** (noise-free) posterior SD.
  * Candidates are scored by
    `a = (2·U + w_F·P_fail·novelty) / cost^γ`, where `U = Φ(−|μ|/σ)` is the probability of
    misclassifying the sign and `P_fail = Φ(−μ/σ)`. `novelty` discounts points near known
    failures; `w_F = 0.5` and `γ = 0.5`.
  * Batches use multiplicative local penalisation, and exactly 10% of picks are
    deterministic space-filling exploration.
  * **Stopping** uses an ε-accuracy rule after Gotovos et al. (2013). A pool point counts
    as classified when `μ + 1.96σ < ε` (fail) or `μ − 1.96σ > −ε` (pass), where ε defaults
    to the median bootstrap SE (the resolution the evaluations support). The search
    declares convergence when fewer than 1% of pool points are unclassified for 5 rounds
    and at least 10·d evaluations have been made. Otherwise it stops at budget. On the
    synthetic pilot (seeds 0–3), this stopped within 0.02 F1 of the full 150-evaluation
    result.

  These are allocation heuristics, not guarantees.

## Shrinking

For each failure region, the least severe observed failure is moved toward the mildest
scenario, one coordinate at a time by bisection, as long as it still fails. Shrunk
scenarios join the confirmation family.

## Independent confirmation

**Why a holdout is needed.** An adaptive searcher looks hardest where the measured margin
dips. So the search-split estimates of the scenarios it reports are biased toward
failure, even though each one is measured correctly. In the ground-truth study
([Validation](validation.md)) this bias is about 0.3 standard errors for AFBD, and
indistinguishable from zero for a non-adaptive Sobol design. Release decisions therefore
use only fresh holdout rows, tested on a family fixed before any holdout prediction.

1. A family of up to `confirmation_evaluations` scenarios is chosen from the search
   results alone: the worst failure, diverse failures and shrunk failures.
2. The family is serialised and hashed with SHA-256. The hash is computed and
   timestamped (`locked_at`) **before** any prediction is made on the confirmation split.
   It is written to the manifest when the run ends.
3. Each scenario is evaluated on the confirmation split and tested with a one-sided
   bootstrap test of `H1: g < 0`, using the add-one p-value `(1 + #{g* ≥ 0}) / (B + 1)`.
   Bootstrap resampling is by row, by cluster when `clusters` are given, or by moving
   block when `block_size` is set.
4. p-values are adjusted with Holm (default) or Benjamini–Hochberg. `B` is raised
   automatically until the smallest attainable p-value can survive the correction.
5. The degradation versus clean data is estimated with a *paired* bootstrap on the same
   rows.

Untested members stay in the family with p = 1, so the family size is fixed at lock
time. A member is untested when the budget skipped it, or when no bootstrap test was
possible (fewer than 90% valid replicates, e.g. AUROC on a holdout with almost no
positives). An untested member is never `confirmed`; inside the envelope it makes the
decision `inconclusive`. A model error on the holdout is a failure with p = 0, since a
crash needs no statistics. Without a bootstrap interval, a search-split record is
`uncertain`, never `fail`.

**Independence of the splits.** Identical search and confirmation data is refused. Beyond
that, Robustera compares (features, label) rows across the splits with the duplicate rate
expected by chance, measured within the search split, and estimates the fraction of
confirmation rows that are copies of search rows. It warns when that estimate exceeds
2% plus two null standard errors. It refuses to run when it is ≥ 50% and duplicates are
otherwise rare (expected rate < 5%). Low-cardinality data, where identical rows are
normal, is not flagged. The estimate is recorded in the manifest
(`data.confirm.row_overlap_with_search`).

## Decision

| decision | exit | when |
|---|---|---|
| `fail` | 1 | the clean model misses a gate (decided by point estimate: the gate is about the model as is); or, inside the declared `envelope`, any search scenario raises a model error, or a locked failure is confirmed on the holdout (without holdout data: a search failure whose CI is below 0) |
| `inconclusive` | 1 | none of the above, but observed in-envelope failures could not all be locked and tested within `confirmation_evaluations`; or the envelope's most severe corner could not be evaluated, or not tested on the holdout |
| `pass` | 0 | otherwise: no failure inside the envelope was confirmed at level alpha. Failures outside the envelope are reported but do not fail the run |
| `invalid` | 2 | the run could not produce a decision (bad config or data, clean baseline not evaluable, ...) |

**What `pass` means.** `pass` means that no in-envelope failure was *confirmed*. It is
the outcome of a test whose false-alarm rate is controlled, not a proof of safety.
Marginal failures are often not confirmed: in the ground-truth study a corner failing by
2 standard errors gave `fail` in only about a third of runs ([Validation](validation.md),
"Power"). Use larger holdouts to detect smaller failures.

**The envelope is always examined.** The search explores the whole scenario space and
concentrates on its failure boundary, which can lie entirely outside a narrower envelope.
So when an envelope is declared, the runner:

1. evaluates the envelope's corners, most severe first (up to 8, and at most a quarter
   of the search budget);
2. if the envelope is smaller than the space, evaluates a space-filling design inside it
   (15% of the search budget, also capped at a quarter);
3. always locks the most severe evaluated corner(s) (up to 2) for holdout confirmation,
   whether or not they failed on the search split;
4. then locks in-envelope failures, then the rest.

If a corner could not be evaluated or tested, the decision is at best `inconclusive`.
Corners are ranked by their distance from the clean point in parameter space, not by the
metric. All corners are evaluated (up to 8), but only the top-ranked ones are always
locked. If severity is not monotone in the parameters, the worst point may lie inside
the envelope. There only the search and the interior design can find it, without the
corner guarantee.
Without this probe, a model failing clearly at the envelope's edge could pass whenever
the search happened not to sample there.

**Several gates.** Each locked scenario is tested on the holdout once per gate, with a
one-sided bootstrap test of that gate's margin. The scenario's p-value is the Bonferroni
combination `min(1, K * min_k p_k)` over its K gates, and Holm then runs across
scenarios. A single test of the combined margin `min_k g_k / scale_k` would be
anti-conservative, because the minimum of noisy margins is biased low.
Search-split statuses still use the combined margin; they are exploratory.

**Budgets.** Every evaluation is charged before it starts. Confirmation evaluations and
their predictions are reserved at start-up: search can never consume them, and a
reservation that cannot fit `max_predictions` is rejected before anything runs.
`max_seconds` caps the search phases only. The reserved confirmation always runs.

## Subgroups

When `groups` are given, the clean model is evaluated per subgroup level. Missing values
form an explicit `<missing>` level. Levels below `min_subgroup_support` rows are reported
but not tested. For each supported level the run reports:
* the metric with a bootstrap CI;
* the gate margin;
* a one-sided test of "this subgroup fails the gate", adjusted across all supported
  levels.

This search-split analysis is exploratory: the reported worst subgroup is the minimum of
point estimates and is biased toward failure. Subgroups with a negative search margin are
locked and re-tested on the confirmation split with their own correction. Only those
results are confirmatory.

## Failure atlas

The atlas reports observed regions (single-linkage clusters of observed failures) and
surrogate-*predicted* fractions: predicted fail, predicted pass, and **unknown** (the
predicted sign is not significant at `atlas_alpha`). Predicted regions are labelled as
interpolations everywhere they appear.

## Replay

Subgroup results are reported (with their own locked confirmation) but never change the
release decision.

A bundle contains `manifest.json` (environment, data and model fingerprints, the space,
the budget, search diagnostics, the confirmation lock and evaluation keys),
`report.json`, `records.jsonl` and the requested reports. `robustera replay`:

1. re-evaluates every record, `invalid` ones included, and compares status, margins,
   CIs, metrics and prediction hashes within a tolerance (default `1e-9`). The record
   list must match the manifest's `evaluation_keys`. A `skipped` record is accepted only
   in a phase that can run out of budget and when a budget stop is recorded;
2. compares the data fingerprints and the behavioural fingerprint of the model (a hash of
   its clean predictions);
3. recomputes the confirmation family from the replayed search evidence, its lock hash,
   every p-value, the adjustment, the `confirmed` flags and the decision, and compares
   them with `report.json`.

A replay with a recorded split missing is not `ok`. Any mismatch exits with code 1.
Replay verifies the recorded evaluations and everything concluded from them. It does not
re-run the searcher, so a bundle from which records were removed *consistently*
(records, manifest and report all edited together) cannot be detected. Replay is a
consistency check, not a signature.

**Checkpoints.** A checkpoint starts with a header (hash of the run spec, behavioural
model fingerprint, data fingerprints). `--resume` refuses a checkpoint written by a
different model, spec or data.
