# Getting started

This page takes you from install to your first verdict in about five minutes.

## 1. Install

Robustera needs Python 3.10–3.14. Until the first PyPI release, install it from GitHub:

```bash
pip install "robustera @ git+https://github.com/saky-semicolon/robustera"
```

Optional extras: `[plot]` (PDF/PNG figures, via Matplotlib), `[vision]` (image
operators), `[torch]` (PyTorch models), `[pandas]`, `[parquet]` (Parquet data), and
`[all]` (plot, vision, pandas and parquet; PyTorch is kept separate because it is large):

```bash
pip install "robustera[all] @ git+https://github.com/saky-semicolon/robustera"
```

Check the install:

```bash
robustera version
```

## 2. Write a config with the wizard

```bash
robustera init
```

The wizard asks about your data (CSV, Parquet, NPZ or a bundled scikit-learn dataset),
the task, the model, the quality bar and the conditions the model must survive. It can
train the model once and show its clean score to help you pick a realistic bar.
Press Enter to accept a default; Ctrl-C quits without writing anything.

![robustera init](assets/demo-init.svg){ .rb-shot width="640" }

The result is a commented `robustera.yaml`. You can edit it by hand; the format is in
[Configuration](configuration.md).

## 3. Run it

```bash
robustera run robustera.yaml
```

A progress line shows the search and confirmation phases, then a summary:

![robustera run](assets/demo-run.svg){ .rb-shot width="760" }

## 4. Read the result

| You see | It means | Exit code |
|---|---|:---:|
| **PASS** | No failure inside the envelope (the "must handle" ranges) was confirmed on the holdout | 0 |
| **FAIL** | The clean model misses the bar, it crashed inside the envelope, or an in-envelope failure was confirmed | 1 |
| **INCONCLUSIVE** | Some in-envelope failures, or the envelope's worst corner, could not all be tested within the budget: raise the budget or add holdout data | 1 |
| **INVALID** | The run could not produce a decision; the message says why | 2 |

Failures *outside* the envelope are listed but never block a release: they map where the
model breaks.

!!! note "What `pass` does and does not mean"
    `pass` means no in-envelope failure was *confirmed* at level α. It is a test result,
    not a proof of safety: marginal failures are often missed with small holdout sets.
    See [Limitations](limitations.md) and the power table in [Validation](validation.md).

## 5. Look closer, and reproduce

```bash
robustera open robustera_runs/<name>     # the HTML report: atlas, failures, provenance
robustera show robustera_runs/<name>     # the summary again
robustera replay robustera_runs/<name>   # re-run every evaluation and verify it
```

## Next steps

* Use it in [CI or pytest](configuration.md#exit-codes): exit codes make it a gate.
* Use the [Python API](api/index.md) from a notebook: see the [Tutorials](tutorials/index.md).
* Understand the method: [Concepts](concepts.md).
* Add a perturbation of your own: [Extending](extending.md).
