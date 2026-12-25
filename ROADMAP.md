# Roadmap

Robustera 0.1.0 is feature-complete for tabular and image models and has been through
a ground-truth validation study. This roadmap lists what is planned, drawn from the
[known limitations](https://github.com/saky-semicolon/robustera/blob/main/docs/limitations.md).
Nothing here is promised by a date.
Comments and votes in [Discussions](https://github.com/saky-semicolon/robustera/discussions)
help set the order.

## Next: release 0.1.x

- [ ] First run of the CI matrix on GitHub (Linux, macOS, Windows × Python 3.10–3.14). It is
      configured but has only run locally on Linux so far.
- [ ] Publish to TestPyPI, then PyPI (trusted publishing workflow is in place).
- [ ] Zenodo DOI for citation.
- [ ] Hosted documentation on GitHub Pages.

## Later: 0.2

- [ ] **Benchmarks on public datasets:** OpenML suites and a real held-out shift dataset
      next to the synthetic operators (the `shifts=` API already accepts them).
- [ ] **Row ids** for exact search/holdout leakage detection on low-cardinality data.
- [ ] **Per-gate search statuses** with calibrated intervals (today the search uses a
      combined margin; holdout confirmation is already per gate).
- [ ] **Faster mixed categorical spaces** (currently about 10 times slower than continuous ones).
- [ ] **Replay as a signature:** detecting consistently removed records needs replay to
      re-run the searcher.

## Ideas, not yet scoped

- Text and time-series perturbation operators.
- Distributed execution of evaluations.
- A web dashboard for browsing many runs.

Have an idea? Open a [feature request](https://github.com/saky-semicolon/robustera/issues/new/choose).
