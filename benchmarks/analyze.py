"""Turn ``benchmarks/results/*.json`` into the tables and figures in ``docs/benchmarks.md``.
# ruff: noqa: E501

Everything reported in the docs comes from here; nothing is typed by hand. Usage::

    python benchmarks/analyze.py          # rewrites the generated block of docs/benchmarks.md

The generated block sits between ``<!-- BEGIN GENERATED -->`` and ``<!-- END GENERATED -->``.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
DOC = ROOT / "docs" / "benchmarks.md"
FIG = ROOT / "docs" / "assets"
BASELINES = ["grid", "random", "sobol", "lse"]
ALPHA = 0.05


def load(name: str) -> dict[str, Any]:
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def med(xs: list[float]) -> float:
    return float(st.median(xs)) if xs else float("nan")


def verdict(t: dict[str, Any], tol: float = 0.0) -> str:
    """AFBD vs one baseline: '+' significant win, '−' significant loss, '·' no evidence."""
    if t["p_holm"] < ALPHA and t["median_improvement"] > tol:
        return "+"
    if t["p_holm"] < ALPHA and t["median_improvement"] < -tol:
        return "−"
    if t["p_holm"] < ALPHA:  # significant but zero median (many ties): use wins/losses
        return "+" if t["wins"] > t["losses"] else "−"
    return "·"


# ----------------------------------------------------------------------- synthetic
def synthetic_tables(d: dict[str, Any]) -> tuple[str, dict[str, int]]:
    rows = d["rows"]
    methods = ["afbd", *BASELINES]
    out = [
        "| function | budget | "
        + " | ".join(methods)
        + " | AFBD evals used | vs grid / random / sobol / lse |",
        "|---|---:|" + "---:|" * len(methods) + "---:|:---:|",
    ]
    tally = {"+": 0, "−": 0, "·": 0}
    per_base = {b: {"+": 0, "−": 0, "·": 0} for b in BASELINES}
    for f in d["functions"]:
        for b in d["budgets"]:
            cells = []
            for m in methods:
                rr = [
                    r for r in rows if r["function"] == f and r["budget"] == b and r["method"] == m
                ]
                cells.append(f"{med([r['f1'] for r in rr]):.3f}")
            used = med(
                [
                    r["n_evals"]
                    for r in rows
                    if r["function"] == f and r["budget"] == b and r["method"] == "afbd"
                ]
            )
            t = d["paired_f1_tests"][f"{f}@{b}"]
            vs = []
            for base in BASELINES:
                v = verdict(t[base])
                tally[v] += 1
                per_base[base][v] += 1
                vs.append(v)
            out.append(f"| {f} | {b} | " + " | ".join(cells) + f" | {used:.0f} | {' '.join(vs)} |")
    summary = [
        "| AFBD vs | significant wins | no significant difference | significant losses |",
        "|---|---:|---:|---:|",
    ]
    for base in BASELINES:
        c = per_base[base]
        summary.append(f"| {base} | {c['+']} | {c['·']} | {c['−']} |")
    return "\n".join(out) + "\n\n" + "\n".join(summary), tally


def evals_to_target(d: dict[str, Any], target: float) -> str:
    """Evaluations a method needs before its F1 reaches ``target``, per seed.

    Uses the evaluations actually spent (AFBD may stop before the budget). A seed that never
    reaches the target within 80 evaluations counts as 'more than 80' and makes the median
    censored (shown as '>80')."""
    rows = d["rows"]
    methods = ["afbd", *BASELINES]
    lines = [
        "| function | " + " | ".join(methods) + " | AFBD vs best baseline |",
        "|---|" + "---:|" * len(methods) + "---:|",
    ]
    cap = max(d["budgets"]) + 1
    for f in d["functions"]:
        meds = {}
        for m in methods:
            need = []
            for seed in d["seeds"]:
                rr = sorted(
                    (
                        r
                        for r in rows
                        if r["function"] == f and r["method"] == m and r["seed"] == seed
                    ),
                    key=lambda r: r["budget"],
                )
                hit = next((r["n_evals"] for r in rr if r["f1"] >= target), cap)
                need.append(hit)
            meds[m] = float(np.median(need))
        cells = [(">80" if meds[m] >= cap else f"{meds[m]:.0f}") for m in methods]
        best = min(meds[b] for b in BASELINES)
        if meds["afbd"] >= cap and best >= cap:
            rel = "n/a"
        elif meds["afbd"] >= cap:
            rel = "worse (not reached)"
        else:
            rel = f"{100 * (1 - meds['afbd'] / best):+.0f}%" if best < cap else "better (only AFBD)"
        lines.append(f"| {f} | " + " | ".join(cells) + f" | {rel} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------- cost
def cost_table(c: dict[str, Any]) -> str:
    methods = ["afbd", "afbd_nocost", "lse", "sobol", "random"]
    budgets = sorted({r["cost_budget"] for r in c["rows"]})
    lines = [
        "| cost budget | "
        + " | ".join(f"{m} F1 (evals)" for m in methods)
        + " | AFBD vs afbd_nocost / lse / sobol / random |",
        "|---:|" + "---:|" * len(methods) + ":---:|",
    ]
    for b in budgets:
        cells = []
        for m in methods:
            rr = [r for r in c["rows"] if r["method"] == m and r["cost_budget"] == b]
            cells.append(
                f"{med([r['f1'] for r in rr]):.3f} ({med([r['n_evals'] for r in rr]):.0f})"
            )
        t = c["paired_f1_tests"][str(b)]
        vs = " ".join(verdict(t[m]) for m in ["afbd_nocost", "lse", "sobol", "random"])
        lines.append(f"| {b:g} | " + " | ".join(cells) + f" | {vs} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------- models
def model_tables(m: dict[str, Any]) -> str:
    methods = ["afbd", *BASELINES]
    lines = [
        "| config | truth fail % | budget | F1: "
        + " / ".join(methods)
        + " | confirmed: "
        + " / ".join(methods)
        + " | evals used: "
        + " / ".join(methods)
        + " | F1 vs base | confirmed vs base |",
        "|---|---:|---:|---|---|---|:---:|:---:|",
    ]
    for cfg in m["configs"]:
        R = cfg["rows"]
        name = R[0]["config"]
        for b in sorted({r["budget"] for r in R}):

            def agg(key: str, fmt: str, R: list = R, b: int = b) -> str:
                return " / ".join(
                    format(med([r[key] for r in R if r["budget"] == b and r["method"] == me]), fmt)
                    for me in methods
                )

            tf = m["paired_tests"][f"{name}@{b}:f1"]
            tc = m["paired_tests"][f"{name}@{b}:confirmed"]
            lines.append(
                f"| {name} | {100 * cfg['truth_fail_fraction']:.1f} | {b} | {agg('f1', '.2f')} | "
                f"{agg('confirmed', '.0f')} | {agg('n_evals', '.0f')} | "
                f"{' '.join(verdict(tf[x]) for x in BASELINES)} | "
                f"{' '.join(verdict(tc[x]) for x in BASELINES)} |"
            )
    return "\n".join(lines)


def model_overall(m: dict[str, Any]) -> str:
    """Pooled counts of significant wins/losses over all non-degenerate configs x budgets."""
    out = {k: {b: {"+": 0, "−": 0, "·": 0} for b in BASELINES} for k in ("f1", "confirmed")}
    n_cells = 0
    for cfg in m["configs"]:
        if cfg["truth_fail_fraction"] < 0.02:  # degenerate: (almost) nothing to find
            continue
        name = cfg["rows"][0]["config"]
        for b in sorted({r["budget"] for r in cfg["rows"]}):
            n_cells += 1
            for k in out:
                t = m["paired_tests"][f"{name}@{b}:{k}"]
                for base in BASELINES:
                    out[k][base][verdict(t[base])] += 1
    lines = [
        f"Over the {n_cells} non-degenerate config × budget cells:",
        "",
        "| AFBD vs | F1: wins / n.s. / losses | confirmed failures: wins / n.s. / losses |",
        "|---|:---:|:---:|",
    ]
    for base in BASELINES:
        f, c = out["f1"][base], out["confirmed"][base]
        lines.append(
            f"| {base} | {f['+']} / {f['·']} / {f['−']} | {c['+']} / {c['·']} / {c['−']} |"
        )
    evals = {}
    for me in ["afbd", *BASELINES]:
        evals[me] = med(
            [
                r["n_evals"]
                for cfg in m["configs"]
                for r in cfg["rows"]
                if r["method"] == me and r["budget"] == 60
            ]
        )
    conv = sum(
        r["stop_reason"] == "converged"
        for cfg in m["configs"]
        for r in cfg["rows"]
        if r["method"] == "afbd"
    )
    tot = sum(r["method"] == "afbd" for cfg in m["configs"] for r in cfg["rows"])
    lines += [
        "",
        "Median evaluations used at budget 60: "
        + ", ".join(f"{k} {v:.0f}" for k, v in evals.items())
        + f". AFBD stopped by its convergence rule in {conv} of {tot} runs.",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------- figures
def figures(d: dict[str, Any], c: dict[str, Any]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    FIG.mkdir(parents=True, exist_ok=True)
    ink, muted, grid = "#191919", "#666666", "#e5e5e5"
    style = {  # 3 colour slots (validated all-pairs); the other baselines are grey + dash
        "afbd": dict(color="#257de0", lw=2.0, ls="-", marker="o", ms=4),
        "lse": dict(color="#f47230", lw=2.0, ls="-", marker="s", ms=4),
        "sobol": dict(color="#00b894", lw=2.0, ls="-", marker="^", ms=4),
        "random": dict(color="#9c9c9c", lw=1.5, ls="--", marker=None, ms=0),
        "grid": dict(color="#9c9c9c", lw=1.5, ls=":", marker=None, ms=0),
    }
    fns = d["functions"]
    fig, axes = plt.subplots(1, len(fns), figsize=(3.0 * len(fns), 3.0), sharey=False)
    for ax, f in zip(axes, fns):
        for meth, s in style.items():
            ys = [
                med(
                    [
                        r["f1"]
                        for r in d["rows"]
                        if r["function"] == f and r["method"] == meth and r["budget"] == b
                    ]
                )
                for b in d["budgets"]
            ]
            ax.plot(d["budgets"], ys, label=meth, **s)
        ax.set_title(f, fontsize=10, color=ink)
        ax.set_xlabel("budget (evaluations)", fontsize=8, color=muted)
        ax.grid(color=grid, lw=0.6)
        ax.tick_params(labelsize=7, colors=muted)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        lo = min(
            min(
                med(
                    [
                        r["f1"]
                        for r in d["rows"]
                        if r["function"] == f and r["method"] == m and r["budget"] == 20
                    ]
                )
                for m in style
            ),
            0.9,
        )
        ax.set_ylim(max(0.0, lo - 0.05), 1.0)
    axes[0].set_ylabel("median F1 of failure set", fontsize=8, color=muted)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    p1 = FIG / "bench_synthetic_f1.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    cm = ["afbd", "afbd_nocost", "lse", "sobol", "random"]
    budgets = sorted({r["cost_budget"] for r in c["rows"]})
    cstyle = {
        "afbd": style["afbd"],
        "afbd_nocost": dict(color="#257de0", lw=1.5, ls="--", marker="o", ms=3),
        "lse": style["lse"],
        "sobol": style["sobol"],
        "random": style["random"],
    }
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    for meth in cm:
        ys = [
            med([r["f1"] for r in c["rows"] if r["method"] == meth and r["cost_budget"] == b])
            for b in budgets
        ]
        ax.plot(budgets, ys, label=meth, **cstyle[meth])
    ax.set_xlabel("total cost budget", fontsize=8, color=muted)
    ax.set_ylabel("median F1 (corner2d)", fontsize=8, color=muted)
    ax.grid(color=grid, lw=0.6)
    ax.tick_params(labelsize=7, colors=muted)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    p2 = FIG / "bench_cost.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    return [p1.name, p2.name]


def memory_section() -> list[str]:
    p = RES / "memory.json"
    if not p.exists():
        return []
    r = json.loads(p.read_text(encoding="utf-8"))
    return [
        "### Memory (10k-row tabular run)",
        "",
        f"`benchmarks/memory_demo.py`: {r['rows_search']} search + {r['rows_confirm']} "
        f"confirmation rows, {r['features']} features, {r['model']}, "
        f"{r['evaluations']} evaluations in {r['seconds']:.1f} s.",
        "",
        "| measure | MB |",
        "|---|---:|",
        f"| input matrix (search split) | {r['input_size_mb']:.1f} |",
        f"| peak traced Python heap of one evaluation (max / median) | "
        f"{r['peak_traced_mb']:.1f} / {r['median_traced_mb']:.1f} |",
        f"| growth of process max RSS over the whole run (upper bound) | "
        f"{r['rss_increase_mb']:.1f} |",
        "",
        "tracemalloc misses memory that native libraries allocate outside Python's "
        "allocator; the RSS figure includes it but also one-off imports and caches.",
        "",
    ]


def main() -> None:
    d, c, m = load("synthetic"), load("synthetic_cost"), load("models")
    syn, tally = synthetic_tables(d)
    figs = figures(d, c)
    env = d["environment"]
    parts = [
        "<!-- BEGIN GENERATED -->",
        "<!-- generated by benchmarks/analyze.py from benchmarks/results/*.json; do not edit -->",
        "",
        f"Environment: Python {env['python']}, {env.get('cpu', env['machine'])}, "
        f"{env['cpu_count']} CPUs. Wall time: synthetic {d['wall_seconds']:.0f} s, "
        f"models {m['wall_seconds']:.0f} s. Seeds {d['seeds'][0]}–{d['seeds'][-1]}.",
        "",
        "Legend for the comparison columns (AFBD vs each baseline, Wilcoxon signed-rank on the "
        "10 paired seeds, Holm over the baselines, α = 0.05): **+** AFBD significantly better, "
        "**−** significantly worse, **·** no significant difference. With 10 seeds the "
        "smallest attainable two-sided p is 0.002, so small effects can be invisible.",
        "",
        "### Synthetic boundary accuracy",
        "",
        *([f"![Median F1 by budget](assets/{figs[0]})", ""] if figs else []),
        "Median F1 of the predicted failure set (common GP estimator) over 10 seeds. Each "
        "panel's y-axis starts above 0; values below it are in the table.",
        "",
        syn,
        "",
        "### Evaluations to reach a target F1 (the design target)",
        "",
        "Median over seeds of the evaluations spent before F1 first reaches the target. "
        "Measured on the budget grid 10–80, so values are coarse. The design target was "
        "'≥ 20% fewer evaluations than the best baseline'.",
        "",
        "**Target F1 ≥ 0.95**",
        "",
        evals_to_target(d, 0.95),
        "",
        "**Target F1 ≥ 0.98**",
        "",
        evals_to_target(d, 0.98),
        "",
        "### Cost-aware search",
        "",
        *([f"![Median F1 by cost budget](assets/{figs[1]})", ""] if len(figs) > 1 else []),
        cost_table(c),
        "",
        "### Real models",
        "",
        model_overall(m),
        "",
        model_tables(m),
        "",
        *memory_section(),
        "<!-- END GENERATED -->",
    ]
    block = "\n".join(parts)
    doc = DOC.read_text(encoding="utf-8")
    if "<!-- BEGIN GENERATED -->" in doc:
        i = doc.index("<!-- BEGIN GENERATED -->")
        j = doc.index("<!-- END GENERATED -->") + len("<!-- END GENERATED -->")
        doc = doc[:i] + block + doc[j:]
    else:
        doc = doc.rstrip() + "\n\n## Results\n\n" + block + "\n"
    DOC.write_text(doc, encoding="utf-8")
    print(f"tally (synthetic, AFBD vs baselines): {tally}")


if __name__ == "__main__":
    main()
