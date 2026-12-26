---
hide:
  - navigation
---

<div class="rb-hero" markdown>
<img class="rb-logo" src="assets/logo.svg" alt="Robustera logo">

# Robustera

<p class="rb-tag">Find where your ML model stops being good enough, and prove it.</p>

[Get started](getting-started.md){ .md-button .md-button--primary }
[How it works](concepts.md){ .md-button }
[View on GitHub](https://github.com/saky-semicolon/robustera){ .md-button }
</div>

Robustera stress-tests a trained model under realistic data perturbations: missing
values, sensor noise, drift, dropped features, image corruptions. It searches for the
boundary where the model stops meeting its requirement, **confirms** each failure on
independent holdout data with multiplicity-corrected tests, and writes a **replayable**
evidence bundle. The verdict is a CI-ready exit code.

![robustera run](assets/demo-run.svg){ .rb-shot width="780" }

## Key features

- **Focused search.** A fixed budget of model evaluations is spent near the point where
  the model starts to fail, instead of on a fixed grid.
- **Independent confirmation.** Each suspected failure is recorded, then tested again on
  separate holdout data with Holm correction for multiple tests.
- **A clear release decision.** The result is `pass`, `fail`, `inconclusive` or `invalid`,
  with exit codes for CI and a pytest plugin.
- **Reproducible results.** `robustera replay` re-runs every evaluation and derives the
  decision again.
- **Easy setup.** `robustera init` asks a few questions and writes a commented config file.
- **Offline and safe by default.** No cloud service, LLM or telemetry. Configs use safe
  YAML. Pickled models need an explicit flag and a SHA-256 pin.

## Three commands

```bash
robustera init                        # a few questions -> robustera.yaml
robustera run robustera.yaml          # live progress, then a verdict
robustera open robustera_runs/<name>  # the HTML report
```

## What the results show

Robustera's statistics are checked against planted failures with known answers:
149 of 156 pre-registered checks pass, and the false-alarm rate at the exact boundary is
2.6% at α = 5% (see [Validation](validation.md)). The benchmarks report negative results
too: the default searcher is **not** better than the level-set baseline at locating the
boundary ([Benchmarks](benchmarks.md)). `pass` means *no failure was confirmed*, not
*proven safe* ([Limitations](limitations.md)).
