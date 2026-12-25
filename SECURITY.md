# Security policy and threat model

## Reporting a vulnerability

Please report vulnerabilities privately through the repository's private security
advisory feature, not in public issues. We aim to acknowledge reports within 7 days.

## Threat model

Robustera reads **configs, datasets and models** that may come from other people (for
example in CI on pull requests), and writes **reports** that may be shared.

| Asset / entry point | Threat | Control |
|---|---|---|
| YAML configs | code execution via YAML tags | `yaml.safe_load` only; pydantic models with `extra="forbid"` |
| Config-specified models | arbitrary code via pickle or import | allowlisted scikit-learn estimators by default; pickle needs `--trust-model` **and** a matching SHA-256; import factories need `--allow-import` |
| `.npz` data | pickle inside object arrays | `np.load(..., allow_pickle=False)` |
| Replay bundles | tampered manifests | schema-major check; replay recomputes and compares data and model fingerprints and every metric |
| HTML report | script injection via feature names, scenario names or config values | Jinja2 autoescaping; no JavaScript; CSP `default-src 'none'; style-src 'unsafe-inline'; img-src data:` |
| Reports / manifests | data leakage | aggregate metrics only; no raw rows unless explicitly requested; no host names, user names or paths of the environment; no environment variables |
| Network | exfiltration, telemetry | no network access, telemetry, cloud or LLM calls |
| Resources | runaway cost | hard evaluation, prediction and wall-clock budgets |

Python-API users pass live objects (models, functions). Those run with the user's
privileges, as any Python code does. The controls above protect the CLI and file inputs.

## Supported versions

Security fixes go to the latest minor release.
