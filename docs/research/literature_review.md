# Robustera literature review and positioning

*Status: research note for the Robustera v0.1 design. Compiled 2026-12-21.*

## Scope and method

This note reviews prior work relevant to **AFBD (Adaptive Failure Boundary Discovery)**. AFBD estimates the failure level set g(s) = M(s) − τ = 0 of a frozen model's metric M over a space of parameterised data perturbations s. The note then positions Robustera against existing tools.

Every reference in the numbered list at the end was checked against a primary or authoritative record during this review: a publisher or proceedings page, arXiv, DBLP, JMLR, ACL Anthology, PMLR or JOSS. Where sources disagreed, or where a claim could only be checked against an abstract or a secondary source, the text says so. Bracketed numbers refer to the list at the end.

**Verification caveat.** Most entries were checked at the level of bibliographic metadata and abstract. Formulas attributed below (for example the exact form of the U-function or the EFF) follow the standard statements in the literature and in the Moustapha et al. survey [7]. They should be checked against the original PDFs before the documentation reproduces equations or attributes them verbatim.

---

## 1. Level-set, contour and failure-boundary estimation with surrogates

### Literature matrix

- **Bryan, Nichol, Genovese, Schneider, Miller, Wasserman (NIPS 2005) [1]** — *Active learning for identifying function threshold boundaries.*
  - Sequential selection to locate where a function crosses a threshold. Criteria are based on entropy, misclassification rate and variance, including the "straddle" heuristic (roughly 1.96·σ(x) − |μ(x) − τ|).
  - Applied to cosmological parameter confidence regions, with about an order of magnitude less computation.
  - Relevance: the original GP threshold-boundary acquisition, simple and robust. It is the baseline AFBD must beat.
  - Note: author order differs between NeurIPS proceedings and DBLP. Use the proceedings order.
- **Ranjan, Bingham, Michailidis (Technometrics 2008) [2]** — *Sequential experiment design for contour estimation from complex computer codes.* DOI 10.1198/004017008000000541.
  - An expected-improvement criterion adapted to estimating a contour of a GP-modelled simulator.
  - Only secondary summaries and the DOI were verified, not the full text.
- **Bichon, Eldred, Swiler, Mahadevan, McFarland (AIAA J. 2008) [3]** — EGRA. DOI 10.2514/1.34321.
  - The Expected Feasibility Function (EFF) rewards points whose predictive distribution falls inside ±ε (typically ε = 2σ) of the limit state.
  - Relevance: a standard reliability-engineering acquisition for limit-state learning, implemented in Dakota.
- **Echard, Gayton, Lemaire (Structural Safety 2011) [4]** — AK-MCS. DOI 10.1016/j.strusafe.2011.01.002.
  - Kriging plus a Monte Carlo candidate pool. The learning function U(x) = |μ(x) − τ| / σ(x) is the deviation in standard deviations from the limit state; Φ(−U) is the probability of misclassifying the sign.
  - The usual stopping rule is min U over the pool ≥ 2, which means every candidate has a misclassification probability of about 2.3 % or less.
  - Relevance: the direct template for a pool-based boundary acquisition and a principled stopping rule.
- **Gotovos, Casati, Hitz, Krause (IJCAI 2013) [5]** — LSE.
  - GP confidence intervals classify points as above or below the threshold, or still ambiguous. Sampling targets the ambiguous points, with an ε-accuracy parameter and theoretical guarantees.
  - Relevance: a formal classification view of the level set. Pages are listed as 1344–1349 by IJCAI and 1344–1350 by DBLP.
- **Bect, Ginsbourger, Li, Picheny, Vazquez (Stat. Comput. 2012) [6]** — stepwise uncertainty reduction (SUR) for estimating a probability of failure. DOI 10.1007/s11222-011-9241-4.
  - A Bayesian, non-myopic-in-spirit view: choose points that most reduce expected uncertainty about the excursion set.
  - Relevance: integrated (global) boundary criteria as an alternative to pointwise U or straddle.
- **Bogunovic, Scarlett, Krause, Cevher (NIPS 2016) [8]** — TruVaR.
  - Unifies BO and LSE by greedily shrinking a sum of truncated variances over unclassified points.
  - Explicitly handles pointwise costs and heteroscedastic noise.
  - Relevance: the closest theoretical precedent for *cost-aware* level-set estimation under *heteroscedastic* noise, both of which apply to AFBD.
- **Moustapha, Marelli, Sudret (Structural Safety 2022) [7]** — survey, modular framework and benchmark of active-learning reliability methods. DOI 10.1016/j.strusafe.2021.102174.
  - Four modules: surrogate, reliability estimator, learning function, stopping criterion.
  - 39 strategies on 20 benchmark problems, more than 12,000 runs in total.
  - Relevance: AFBD's architecture maps onto this framework almost exactly. Robustera should adopt its vocabulary and benchmarking discipline.
- **Moss, Kochenderfer, Gariel, Dubois (J. Aerospace Inf. Syst. 2024) [9]** — Bayesian safety validation. DOI 10.2514/1.I011395.
  - GP-based search over an operating domain. Three acquisitions cover the space, target the failure boundary and sample predicted failure regions, followed by importance-sampled failure probability.
  - Applied to a neural-network runway detector.
  - Relevance: the **closest prior art** to AFBD in an ML-validation context, although its inputs are operating conditions rather than data-perturbation operators applied to a fixed evaluation set.

### Cost-awareness, batching and noise

- **Snoek, Larochelle, Adams (NIPS 2012) [10]**
  - Practical GP-BO for ML hyperparameters. The abstract confirms an algorithm that accounts for variable evaluation cost, the "EI per second" idea.
  - The per-second formulation is also described in the same authors' 2011 workshop paper on opportunity cost.
  - Relevance: dividing acquisition by predicted cost has a precedent. It is also known to be imperfect: it is myopic and can favour cheap but uninformative points.
- **Lee, Perrone, Archambeau, Seeger (arXiv 2020) [11]** — cost-aware BO, arXiv:2003.10870.
- **Lee, Eriksson, Perrone, Seeger (UAI 2021) [12]** — non-myopic cost-constrained BO.
  - Relevance: evidence that a naive acquisition-to-cost ratio can underperform. AFBD should cap or temper the cost term, for example acq / cost^α with α ∈ [0, 1], and keep an exploration quota.
- **González, Dai, Hennig, Lawrence (AISTATS 2016) [13]** — local penalisation for batch BO.
  - A Lipschitz-based repulsion around pending points at negligible overhead.
  - Relevance: an inexpensive diversity mechanism for batch AFBD.
- **Goldberg, Williams, Bishop (NIPS 1997) [14]** — GP regression with input-dependent noise.
- **Ankenman, Nelson, Staum (Oper. Res. 2010) [15]** — stochastic kriging, which separates intrinsic simulation noise from extrinsic surface uncertainty. DOI 10.1287/opre.1090.0754.
  - Relevance: AFBD evaluations are metric *estimates* with known, varying sampling error. Feeding the bootstrap variance of M(s) into the GP as a fixed per-point nugget (stochastic-kriging style) is well founded.
- **Hutter, Hoos, Leyton-Brown (LION 2011) [16]** — SMAC.
  - Random-forest surrogate for mixed and conditional parameter spaces, with predictive variance estimated from tree spread.
  - Relevance: precedent for AFBD's tree-ensemble surrogate on mixed spaces. Its variance estimates are known to be poorly calibrated, so U-type criteria on forests need care, for example empirical recalibration.

---

## 2. ML robustness, testing and failure-discovery frameworks

- **Deepchecks (Chorev et al., JMLR MLOSS 2022) [17]**
  - A suite of checks for data integrity, train/test drift and model performance on tabular and other data.
  - Licence: **AGPL**. The checks are static; it does not run an adaptive search over perturbation severity.
- **Giskard [18]**
  - An open-source ML/LLM testing library with an automated "scan" for performance, robustness and bias issues. GitHub README badge: Apache-2.0.
  - The project moved to a `giskard-oss` repository, and the README says v2 is no longer actively maintained.
  - Not peer-reviewed. Cite the repository only.
- **Robustness Gym (Goel et al., NAACL 2021 Demos) [19]**
  - Unifies subpopulations, transformations, evaluation sets and adversarial attacks for NLP evaluation.
  - The arXiv and NAACL author lists differ. Use the ACL Anthology list.
- **CheckList (Ribeiro, Wu, Guestrin, Singh, ACL 2020) [20]**
  - Behavioural testing with a capability × test-type matrix: minimum functionality, invariance and directional tests.
  - Relevance: a software-testing framing of ML evaluation that AFBD shares, though CheckList is template-driven, not search-driven.
- **Hendrycks & Dietterich (ICLR 2019) [21]**
  - ImageNet-C and ImageNet-P: 15 corruption types at 5 fixed severities, and the mean Corruption Error (mCE).
  - Relevance: the canonical image perturbation catalogue. AFBD generalises its fixed severity grid to a continuous, adaptively searched severity space.
- **RobustBench (Croce et al., NeurIPS D&B 2021) [22]**
  - Standardised adversarial (ℓ∞, ℓ2) and common-corruption leaderboards using AutoAttack.
  - Relevance: a benchmark, not a per-model failure-discovery tool. A possible source of image models for AFBD experiments.
- **Jenga (Schelter, Rukat, Biessmann, EDBT 2021) [23]**
  - A library for injecting synthetic data errors (missing values, noise, scaling, swapped columns and others) into tabular data and measuring their impact on predictions.
  - Relevance: **the closest open-source precedent for Robustera's tabular perturbation operators.** Robustera adds adaptive search, statistical confirmation and replay.
- **WILDS (Koh, Sagawa et al., ICML 2021) [24]**, **Shifts (Malinin et al., NeurIPS D&B 2021) [25]**, **TableShift (Gardner, Popović, Schmidt, NeurIPS D&B 2023) [26]**
  - Benchmarks of *real* distribution shift.
  - Relevance: external validity. Synthetic perturbation boundaries should eventually be compared with failures on real shifts. TableShift is the most relevant for tabular data.
- **Slice Finder (Chung et al., ICDE 2019; extended in TKDE) [27]**, **SliceLine (Sagadeeva & Boehm, SIGMOD 2021) [28]**, **Domino (Eyuboglu et al., ICLR 2022) [29]**
  - Discovery of under-performing data subgroups: lattice or decision-tree search with significance testing (Slice Finder), exact pruned enumeration with linear algebra (SliceLine), and cross-modal embedding mixtures with natural-language descriptions (Domino).
  - Relevance: subgroup ("slice") failures are complementary to perturbation-severity failures. AFBD's minimum-subgroup-support safeguard echoes Slice Finder's and SliceLine's size constraints.
  - Note: the exact ICDE author list of Slice Finder was not confirmed. Check IEEE Xplore document 8731353.
- **Adaptive stress testing (Lee et al., JAIR 2020) [30]**
  - Searches for the *most likely* failure trajectories of black-box simulated systems with MDP or MCTS formulations.
  - Relevance: the "find failures before deployment" philosophy. AFBD's inputs are static perturbation parameters, not sequential disturbances.
- **Corso, Moss, Koren, (Lee,) Kochenderfer (JAIR 2021) [31]**
  - A survey of black-box safety validation: falsification, most-likely failure analysis and failure-probability estimation.
  - Relevance: provides the taxonomy Robustera should use. AFBD performs *boundary characterisation*, which sits between falsification and failure-probability estimation.
  - Note: JAIR lists four authors; the arXiv v3 adds Ritchie Lee.
- **Deshmukh, Horvat, Jin, Majumdar, Prabhu (ACM TECS 2017) [32]**
  - Falsification of cyber-physical systems through Bayesian optimisation (including REMBO) over temporal-logic robustness.
  - Note: the author list in the brief included "Seshia". DBLP does not list Seshia; the correct list is given here.

---

## 3. Statistical methodology

- **Bootstrap.**
  - Efron & Tibshirani (1993) [33] is the general reference.
  - For dependent rows: the moving-block bootstrap (Künsch 1989) [34] for time-ordered data, and the cluster bootstrap (Field & Welsh 2007) [35] for grouped rows such as several rows per patient or per user. Field & Welsh show that whether a bootstrap scheme is consistent depends on the assumed model, and that the cluster bootstrap is consistent under both the random-effect and transformation models.
  - Recommendation: Robustera's CIs should resample the declared independent unit (row, cluster or block) and record that choice in the evidence bundle.
  - *Paired* bootstrap means resampling the same index set for baseline and perturbed metrics, so the CI is computed on ΔM. This is standard practice; no single canonical citation was verified for it.
  - Bouthillier et al. (MLSys 2021) [36] show that data-sampling variance dominates benchmark variance. This supports always reporting CIs instead of point estimates.
- **Multiplicity.** Holm (1979) [37] gives a step-down Bonferroni procedure that controls the family-wise error rate and is uniformly more powerful than Bonferroni. It suits confirmatory tests of a *locked* family of scenarios on the holdout split.
- **Calibration metrics.**
  - Guo et al. (ICML 2017) [38] popularised binned ECE and temperature scaling.
  - Nixon et al. (CVPRW 2019) [39] show that ECE depends on binning and top-label-only scoring, and propose adaptive and classwise variants (ACE, SCE).
  - Kumar, Liang, Ma (NeurIPS 2019) [40] show that plugin ECE is biased and that binning can underestimate calibration error, and give a debiased estimator.
  - Recommendation: report binning scheme, number of bins and norm with every ECE. Offer equal-mass bins and a debiased estimate. Never compare ECE across different binnings.
- **Selective prediction.** Geifman & El-Yaniv (NIPS 2017) [41] define risk–coverage curves for selective classifiers. Geifman, Uziel, El-Yaniv (ICLR 2019) [42] use AURC and E-AURC, which subtracts the oracle AURC, to score confidence functions. Some sources attribute AURC to the 2018 arXiv version of [42].
- **Test-case shrinking.**
  - Delta debugging (Zeller & Hildebrandt, TSE 2002) [43] reduces a failing input to a 1-minimal one, where removing any single element makes the failure disappear.
  - QuickCheck (Claessen & Hughes, ICFP 2000) [44] introduced property-based testing.
  - Hypothesis (MacIver & Hatfield-Dodds, JOSS 2019) [45] reduces failing examples automatically, and its JOSS paper describes test-case reduction.
  - Relevance: AFBD's "shrink to minimal severity" is the continuous analogue of these methods. Minimality must be defined precisely, for example: "no coordinate can be reduced by one step of size δ while the confirmed failure persists". Each shrink step is itself a noisy test, so the final shrunk scenario must be re-confirmed on the holdout.

---

## 4. Missingness mechanisms and simulation

- **Rubin (Biometrika 1976) [46]** defined the conditions under which the missingness mechanism can be ignored. This is the origin of what is now called MCAR / MAR / MNAR.
  - Robustera's missingness operator should expose `mechanism ∈ {MCAR, MAR, MNAR}`. For MAR, the mask should depend only on *observed* covariates. For MNAR, it should depend on the value being masked ("self-masking"), for example through a logistic or quantile rule.
- **Schouten, Lugtig, Vink (J. Stat. Comput. Simul. 2018) [47]**
  - Multivariate amputation (`mice::ampute`). It argues that common ad hoc univariate amputation is inadequate, and it controls missingness patterns, mechanism type and weights.
  - Pages: the publisher gives 2909–2930; the `mice` documentation says 1909–1930.
- **R-miss-tastic (Mayer, Sportisse, Tierney, Vialaneix, Josse, R Journal 2022) [48]**
  - A platform that includes "how to generate missing values" workflows in R and Python (MCAR, MAR, MNAR including self-masked; R function `produce_NA`).
  - **Not verified:** the brief's reference to a Muzellec "How to simulate missing data" resource. I found the R-miss-tastic page (rmisstastic.netlify.com/how-to/generate/misssimul) but could not confirm its authorship. Muzellec et al. (ICML 2020) [49] evaluate imputation under MCAR, MAR and MNAR, and their code is commonly reused for simulation, but I did not verify that link. Cite [47] and [48] as the reproducible simulation references.
- **Practical requirement:** a "missingness rate" parameter s must be the *realised* fraction, or the documentation must state that it is a target fraction. MAR and MNAR logistic rules only hit a target rate after calibrating an intercept, for example by root-finding. Robustera should calibrate it and record the realised rate.

---

## 5. Novelty and positioning

### Already known (Robustera must credit prior work)

1. **GP surrogate level-set estimation** with straddle, LSE, EFF, U or SUR criteria [1–8].
2. **Space-filling initial design** followed by sequential active learning, and **stopping rules** based on misclassification probability [4, 7].
3. **Cost-aware acquisition** (acquisition divided by cost) [10–12] and **batch diversity** via local penalisation [13].
4. **Heteroscedastic / stochastic-kriging** noise models [14, 15] and random-forest surrogates for mixed spaces [16].
5. **Data-corruption robustness testing** with fixed severities [21, 23] and **slice discovery** [27–29].
6. **BO-based falsification and safety-boundary search** for black-box systems, including neural-network perception [9, 30–32].
7. **Holm correction, bootstrap CIs and test-case shrinking** are all textbook [33–37, 43–45].

### Plausibly new, as a combination (to be demonstrated, not assumed)

No paper or tool found in this review combines all of the following for *ML models over data-perturbation operator spaces*:

- (a) cost-aware, diversity-regularised boundary search over a mixed (continuous and categorical) perturbation-severity space applied to a fixed evaluation set;
- (b) a pre-registered discovery/holdout protocol with scenario locking, paired bootstrap and Holm correction, which turns adaptive search *findings* into *confirmatory claims*;
- (c) delta-debugging-style shrinking toward minimal failing severity, with re-confirmation;
- (d) portable, hash-identified replay bundles (seed, operator specification, data fingerprint, model fingerprint) that let a third party reproduce each failure.

The closest single piece of prior art is Bayesian safety validation [9], which covers part of (a), plus Jenga [23] for the operators. This statement reflects a focused search, not a systematic review. Robustera should describe it as "to our knowledge" and invite corrections.

### Claims Robustera must NOT make

- That AFBD is a new level-set estimation *algorithm* or acquisition function. The components are established.
- That it "guarantees" finding all failure modes, or certifies robustness. A sampled, surrogate-guided search gives no completeness guarantee outside the declared perturbation space and budget.
- That synthetic perturbation boundaries predict real-world distribution shift. That would require separate validation, for example on TableShift or WILDS [24, 26].
- Sample-efficiency gains over baselines (random, Sobol, grid, straddle, LSE) that have not been measured in Robustera's own reproducible benchmarks with CIs over seeds.
- That holdout confirmation controls error rates for scenarios *not* locked before the holdout was examined.
- That ECE values are comparable across binning choices.

### Update after the final benchmarks (2026-12-22)

The benchmarks ([Benchmarks](../benchmarks.md)) confirm that the efficiency claims above
must not be made. AFBD beat grid and random search, was roughly on par with Sobol search, and
was *not* better than the straddle (LSE) baseline [1]: significantly worse in 8 of 30
synthetic cells and better in 1. The design target of ≥ 20% fewer evaluations was not met. The
cost-aware acquisition showed no measurable benefit. Whatever novelty Robustera has lies in
the combination (b)–(d) above, not in the search algorithm.

### Algorithmic recommendations to strengthen AFBD

1. **Heteroscedastic noise.** Fit the GP with a per-point fixed noise equal to the bootstrap variance of M(s) at each evaluated s (stochastic kriging [15]). This prevents over-confident boundaries when the evaluation set is small or a subgroup is rare.
2. **Primary boundary acquisition = U-function or misclassification probability.** Use U(s) = |μ(s) − τ| / σ(s) and P_mis(s) = Φ(−U(s)) [4], or the straddle score [1] as a robust alternative. Combine with cost as P_mis(s) / c(s)^α, with α < 1 by default to limit the cheap-point bias reported for naive cost ratios [11, 12].
3. **Diversity.** Use local penalisation [13] or a minimum-distance exclusion in normalised space for batch selection.
4. **Stopping rule.** Stop when max over a dense candidate pool of P_mis(s) < p₀ (equivalently min U ≥ u₀, e.g. u₀ = 2 [4, 7]), or when the predicted failure set is stable between iterations (symmetric-difference volume below ε), or when the budget is exhausted. Report which criterion fired.
5. **Tree-ensemble surrogate.** Calibrate forest uncertainty, for example by conformal or empirical scaling on out-of-bag residuals, before using it in U-type criteria. Otherwise fall back to a straddle-like score with an exploration quota.
6. **Evaluation of boundary accuracy** on synthetic problems with known g, and on real models with an expensive dense-grid "ground truth":
   - IoU and F1 of the predicted failure region {μ < τ} against the true region on a dense grid or Monte Carlo pool;
   - misclassification rate on that pool;
   - the number of evaluations needed to reach a target F1;
   - all compared with random, Sobol, grid, straddle and LSE baselines over at least 10–20 seeds, with CIs.

   This mirrors the benchmarking discipline in [7].
7. **Confirmation protocol.** Freeze the scenario family before touching the holdout. Use paired bootstrap on ΔM = M_base − M(s), resampling the declared unit (row, cluster or block [34, 35]). Apply Holm [37] across the locked family. Enforce a minimum subgroup support n_min, and report effect sizes with CIs, not just p-values.
8. **Shrinking.** Do coordinate-wise bisection or a 1-minimality search toward the clean point [43, 45] on the discovery split, then re-confirm the shrunk scenario on the holdout as part of the locked family.

---

## 6. PyPI name check: "robustera"

Checked on 2026-12-21:

- `https://pypi.org/pypi/robustera/json` → **HTTP 404**. The control `https://pypi.org/pypi/requests/json` returned 200, so the check is valid.
- `https://pypi.org/simple/robustera/` → **HTTP 404**.
- `https://pypi.org/project/robustera/` → HTTP 200, but the body is a JavaScript "Client Challenge" page (bot protection), not a project page. It is therefore inconclusive by itself.
- A web search for "robustera" found no Python package or GitHub project of that name. There are similarly named but distinct packages, such as `robpy`, `robustipy` and `robustcov`.

**Conclusion:** as of 2026-12-21, no project named `robustera` is registered on PyPI. The name appears to be available. This is not a reservation: the name can be claimed by anyone until a first upload is made, and publishing needs the owner's explicit approval.

---

## References (verified)

1. Bryan, B., Nichol, R. C., Genovese, C. R., Schneider, J., Miller, C. J., Wasserman, L. (2005). Active Learning for Identifying Function Threshold Boundaries. *NIPS 18*, 163–170. https://proceedings.neurips.cc/paper/2005/hash/8e930496927757aac0dbd2438cb3f4f6-Abstract.html
2. Ranjan, P., Bingham, D., Michailidis, G. (2008). Sequential Experiment Design for Contour Estimation From Complex Computer Codes. *Technometrics* 50(4). https://doi.org/10.1198/004017008000000541
3. Bichon, B. J., Eldred, M. S., Swiler, L. P., Mahadevan, S., McFarland, J. M. (2008). Efficient Global Reliability Analysis for Nonlinear Implicit Performance Functions. *AIAA Journal* 46(10), 2459–2468. https://doi.org/10.2514/1.34321
4. Echard, B., Gayton, N., Lemaire, M. (2011). AK-MCS: An active learning reliability method combining Kriging and Monte Carlo Simulation. *Structural Safety* 33(2), 145–154. https://doi.org/10.1016/j.strusafe.2011.01.002
5. Gotovos, A., Casati, N., Hitz, G., Krause, A. (2013). Active Learning for Level Set Estimation. *IJCAI 2013*, 1344–1349. https://www.ijcai.org/Abstract/13/202
6. Bect, J., Ginsbourger, D., Li, L., Picheny, V., Vazquez, E. (2012). Sequential design of computer experiments for the estimation of a probability of failure. *Statistics and Computing* 22(3), 773–793. https://doi.org/10.1007/s11222-011-9241-4
7. Moustapha, M., Marelli, S., Sudret, B. (2022). Active learning for structural reliability: Survey, general framework and benchmark. *Structural Safety* 96, 102174. https://doi.org/10.1016/j.strusafe.2021.102174 (arXiv:2106.01713)
8. Bogunovic, I., Scarlett, J., Krause, A., Cevher, V. (2016). Truncated Variance Reduction: A Unified Approach to Bayesian Optimization and Level-Set Estimation. *NIPS 29*, 1515–1523. https://papers.nips.cc/paper/2016/hash/ce78d1da254c0843eb23951ae077ff5f-Abstract.html
9. Moss, R. J., Kochenderfer, M. J., Gariel, M., Dubois, A. (2024). Bayesian Safety Validation for Failure Probability Estimation of Black-Box Systems. *Journal of Aerospace Information Systems* 21(7), 533–546. https://doi.org/10.2514/1.I011395 (arXiv:2305.02449)
10. Snoek, J., Larochelle, H., Adams, R. P. (2012). Practical Bayesian Optimization of Machine Learning Algorithms. *NIPS 25*. https://arxiv.org/abs/1206.2944
11. Lee, E. H., Perrone, V., Archambeau, C., Seeger, M. (2020). Cost-aware Bayesian Optimization. arXiv:2003.10870 (ICML 2020 AutoML Workshop). https://arxiv.org/abs/2003.10870
12. Lee, E. H., Eriksson, D., Perrone, V., Seeger, M. (2021). A Nonmyopic Approach to Cost-Constrained Bayesian Optimization. *UAI 2021*, PMLR 161. https://proceedings.mlr.press/v161/lee21a.html
13. González, J., Dai, Z., Hennig, P., Lawrence, N. (2016). Batch Bayesian Optimization via Local Penalization. *AISTATS 2016*, PMLR 51, 648–657. https://proceedings.mlr.press/v51/gonzalez16a.html
14. Goldberg, P. W., Williams, C. K. I., Bishop, C. M. (1997). Regression with Input-dependent Noise: A Gaussian Process Treatment. *NIPS 10*, 493–499. https://proceedings.neurips.cc/paper/1997/hash/afe434653a898da20044041262b3ac74-Abstract.html
15. Ankenman, B., Nelson, B. L., Staum, J. (2010). Stochastic Kriging for Simulation Metamodeling. *Operations Research* 58(2), 371–382. https://doi.org/10.1287/opre.1090.0754
16. Hutter, F., Hoos, H. H., Leyton-Brown, K. (2011). Sequential Model-Based Optimization for General Algorithm Configuration. *LION 5*, LNCS 6683, 507–523. https://doi.org/10.1007/978-3-642-25566-3_40
17. Chorev, S., Tannor, P., Ben Israel, D., Bressler, N., Gabbay, I., Hutnik, N., Liberman, J., Perlmutter, M., Romanyshyn, Y., Rokach, L. (2022). Deepchecks: A Library for Testing and Validating Machine Learning Models and Data. *JMLR* 23(285), 1–6. https://jmlr.org/papers/v23/22-0281.html
18. Giskard-AI. Giskard (open-source software repository; not peer-reviewed). https://github.com/Giskard-AI/giskard
19. Goel, K., Rajani, N. F., Vig, J., Taschdjian, Z., Bansal, M., Ré, C. (2021). Robustness Gym: Unifying the NLP Evaluation Landscape. *NAACL 2021 Demonstrations*, 42–55. https://aclanthology.org/2021.naacl-demos.6
20. Ribeiro, M. T., Wu, T., Guestrin, C., Singh, S. (2020). Beyond Accuracy: Behavioral Testing of NLP Models with CheckList. *ACL 2020*, 4902–4912. https://aclanthology.org/2020.acl-main.442
21. Hendrycks, D., Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. *ICLR 2019*. https://arxiv.org/abs/1903.12261
22. Croce, F., Andriushchenko, M., Sehwag, V., Debenedetti, E., Flammarion, N., Chiang, M., Mittal, P., Hein, M. (2021). RobustBench: a standardized adversarial robustness benchmark. *NeurIPS 2021 Datasets and Benchmarks*. https://arxiv.org/abs/2010.09670
23. Schelter, S., Rukat, T., Biessmann, F. (2021). JENGA – A Framework to Study the Impact of Data Errors on the Predictions of Machine Learning Models. *EDBT 2021*, 529–534. https://edbt2021proceedings.github.io/docs/p134.pdf
24. Koh, P. W., Sagawa, S., et al. (2021). WILDS: A Benchmark of in-the-Wild Distribution Shifts. *ICML 2021*, PMLR 139, 5637–5664. https://proceedings.mlr.press/v139/koh21a.html
25. Malinin, A., et al. (2021). Shifts: A Dataset of Real Distributional Shift Across Multiple Large-Scale Tasks. *NeurIPS 2021 Datasets and Benchmarks*. https://arxiv.org/abs/2107.07455
26. Gardner, J., Popović, Z., Schmidt, L. (2023). Benchmarking Distribution Shift in Tabular Data with TableShift. *NeurIPS 2023 Datasets and Benchmarks*. https://arxiv.org/abs/2312.07577
27. Chung, Y., Kraska, T., Polyzotis, N., Tae, K. H., Whang, S. E. (2019). Slice Finder: Automated Data Slicing for Model Validation. *ICDE 2019* (final ICDE author list not confirmed; see https://ieeexplore.ieee.org/document/8731353). arXiv:1807.06068.
28. Sagadeeva, S., Boehm, M. (2021). SliceLine: Fast, Linear-Algebra-based Slice Finding for ML Model Debugging. *SIGMOD 2021*. https://doi.org/10.1145/3448016.3457323
29. Eyuboglu, S., Varma, M., Saab, K., Delbrouck, J.-B., Lee-Messer, C., Dunnmon, J., Zou, J., Ré, C. (2022). Domino: Discovering Systematic Errors with Cross-Modal Embeddings. *ICLR 2022*. https://arxiv.org/abs/2203.14960
30. Lee, R., Mengshoel, O. J., Saksena, A., Gardner, R. W., Genin, D., Silbermann, J., Owen, M., Kochenderfer, M. J. (2020). Adaptive Stress Testing: Finding Likely Failure Events with Reinforcement Learning. *JAIR* 69, 1165–1201. https://doi.org/10.1613/jair.1.12190
31. Corso, A., Moss, R. J., Koren, M., Lee, R., Kochenderfer, M. J. (2021). A Survey of Algorithms for Black-Box Safety Validation of Cyber-Physical Systems. *JAIR* 72, 377–428. https://doi.org/10.1613/jair.1.12716 (JAIR lists four authors without Lee; arXiv v3 includes Lee.)
32. Deshmukh, J. V., Horvat, M., Jin, X., Majumdar, R., Prabhu, V. S. (2017). Testing Cyber-Physical Systems through Bayesian Optimization. *ACM TECS* 16(5s), 170:1–170:18. https://doi.org/10.1145/3126521
33. Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall, Monographs on Statistics and Applied Probability 57. ISBN 9780412042317.
34. Künsch, H. R. (1989). The Jackknife and the Bootstrap for General Stationary Observations. *Annals of Statistics* 17(3), 1217–1241. https://doi.org/10.1214/aos/1176347265
35. Field, C. A., Welsh, A. H. (2007). Bootstrapping clustered data. *JRSS Series B* 69(3), 369–390. https://doi.org/10.1111/j.1467-9868.2007.00593.x
36. Bouthillier, X., et al. (2021). Accounting for Variance in Machine Learning Benchmarks. *MLSys 2021*. https://arxiv.org/abs/2103.03098
37. Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics* 6(2), 65–70. JSTOR 4615733.
38. Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML 2017*, PMLR 70, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html
39. Nixon, J., Dusenberry, M. W., Zhang, L., Jerfel, G., Tran, D. (2019). Measuring Calibration in Deep Learning. *CVPR Workshops 2019*, 38–41. https://openaccess.thecvf.com/content_CVPRW_2019/html/Uncertainty_and_Robustness_in_Deep_Visual_Learning/Nixon_Measuring_Calibration_in_Deep_Learning_CVPRW_2019_paper.html
40. Kumar, A., Liang, P., Ma, T. (2019). Verified Uncertainty Calibration. *NeurIPS 2019*. https://papers.nips.cc/paper/8635-verified-uncertainty-calibration
41. Geifman, Y., El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *NIPS 2017*. https://arxiv.org/abs/1705.08500
42. Geifman, Y., Uziel, G., El-Yaniv, R. (2019). Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers. *ICLR 2019*. https://arxiv.org/abs/1805.08206
43. Zeller, A., Hildebrandt, R. (2002). Simplifying and Isolating Failure-Inducing Input. *IEEE Transactions on Software Engineering* 28(2), 183–200. https://www.st.cs.uni-saarland.de/papers/tse2002/
44. Claessen, K., Hughes, J. (2000). QuickCheck: A Lightweight Tool for Random Testing of Haskell Programs. *ICFP 2000*, 268–279. https://doi.org/10.1145/357766.351266
45. MacIver, D. R., Hatfield-Dodds, Z., et al. (2019). Hypothesis: A new approach to property-based testing. *Journal of Open Source Software* 4(43), 1891. https://doi.org/10.21105/joss.01891
46. Rubin, D. B. (1976). Inference and Missing Data. *Biometrika* 63(3), 581–592. https://doi.org/10.1093/biomet/63.3.581
47. Schouten, R. M., Lugtig, P., Vink, G. (2018). Generating missing values for simulation purposes: a multivariate amputation procedure. *Journal of Statistical Computation and Simulation* 88(15), 2909–2930. https://doi.org/10.1080/00949655.2018.1491577
48. Mayer, I., Sportisse, A., Tierney, N., Vialaneix, N., Josse, J. (2022). R-miss-tastic: a unified platform for missing values methods and workflows. *The R Journal* (RJ-2022-040). https://journal.r-project.org/articles/RJ-2022-040
49. Muzellec, B., Josse, J., Boyer, C., Cuturi, M. (2020). Missing Data Imputation using Optimal Transport. *ICML 2020*, PMLR 119, 7130–7140. https://proceedings.mlr.press/v119/muzellec20a.html
