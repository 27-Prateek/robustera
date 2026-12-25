# Benchmarks and validation

Everything Robustera claims about its own accuracy is produced by the scripts in this
folder. The raw per-run results are committed in [`results/`](results/), and the
documentation pages are generated from them: no number is typed by hand.

| Script | What it measures | Output | Generated page |
|---|---|---|---|
| [`ground_truth.py`](ground_truth.py) | End-to-end correctness against planted failures with known answers: decisions, false-alarm rates at the exact boundary, metric error, interval coverage, subgroups, model comparison | `results/ground_truth.json` | [`docs/validation.md`](../docs/validation.md) via `analyze_ground_truth.py` |
| [`run_synthetic.py`](run_synthetic.py) | Boundary accuracy of every searcher on synthetic functions with analytic boundaries, at equal evaluation and cost budgets | `results/synthetic.json`, `results/synthetic_cost.json` | [`docs/benchmarks.md`](../docs/benchmarks.md) via `analyze.py` |
| [`run_models.py`](run_models.py) | The same comparison on real scikit-learn models and a small CNN, including how many failures are confirmed on a holdout | `results/models.json` | [`docs/benchmarks.md`](../docs/benchmarks.md) via `analyze.py` |
| [`memory_demo.py`](memory_demo.py) | Peak memory of a 10,000-row tabular run | `results/memory.json` | [`docs/benchmarks.md`](../docs/benchmarks.md) |
| [`reference_sims.py`](reference_sims.py) | Simulations without Robustera that explain parts of the validation results | `results/reference_sims.json` | [`docs/validation.md`](../docs/validation.md) |
| [`diag_selection.py`](diag_selection.py) | Diagnostic: whether a small metric offset comes from adaptive selection | `results/diag_selection_seed*.json` | [`docs/validation.md`](../docs/validation.md) |

`harness.py` holds the shared protocol: equal budgets, shared seeds and one common
boundary estimator for every method.

## Reproduce

Install the development extras first (`pip install -e ".[dev,all]"`). Then:

```bash
# validation study (the published run took about 2 hours; --quick for a smoke run)
python benchmarks/ground_truth.py --out benchmarks/results/ground_truth.json
python benchmarks/reference_sims.py --out benchmarks/results/reference_sims.json
python benchmarks/analyze_ground_truth.py          # rewrites docs/validation.md

# searcher benchmarks (synthetic about 5 minutes, models about 80 minutes on 8 cores)
python benchmarks/run_synthetic.py
python benchmarks/run_models.py
python benchmarks/memory_demo.py
python benchmarks/analyze.py                       # rewrites the generated part of docs/benchmarks.md
```

The searcher benchmarks record their environment (Python version, CPUs, package
versions) and wall time; the validation study records its wall time. The protocol is
fixed before results are seen, and every method's result is reported, including the
negative ones: see [`docs/benchmarks.md`](../docs/benchmarks.md).
