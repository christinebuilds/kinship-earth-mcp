"""Cross-field check: Taylor's power law in annual river flow (spec 039).

    uv run --package kinship-orchestrator python canon/checks/taylors_law_rivers.py

Across gauges: log10 variance of annual mean flow vs log10 mean.

Expectation, written before any run: 95% pairs-bootstrap CI of the slope b
inside [1, 2] and R^2 >= 0.8.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
NODE = ROOT / "canon" / "patterns" / "taylors-power-law.md"
RESULT = ROOT / "canon" / "snapshots" / "results" / "taylors-law-rivers.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "taylors-law-rivers.png"
CHECK_ID = "usgs-annual-flow-tpl-crossfield"
N_BOOT = 2000


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hp = _load("hurst_phenomenon", "hurst_phenomenon.py")
SITES = hp.SITES
st = hp.st


def fit(means, variances, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    x, y = np.log10(means), np.log10(variances)
    b, a = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (a + b * x)) ** 2) / np.sum((y - y.mean()) ** 2)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0:
            bs.append(np.polyfit(x[i], y[i], 1)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"b": round(float(b), 3), "log10_a": round(float(a), 3), "r2": round(float(r2), 3),
            "b_ci95": [round(float(lo), 3), round(float(hi), 3)]}


def run(records: dict, n_boot: int = N_BOOT) -> dict:
    per = {}
    for site, rec in records.items():
        a = hp.annual_means(rec)
        if len(a) >= 20 and min(a) > 0:
            per[site] = {"name": SITES.get(site, site), "n_years": len(a),
                         "mean_cfs": round(float(np.mean(a)), 2),
                         "var_cfs2": round(float(np.var(a, ddof=1)), 2),
                         "cv": round(float(np.std(a, ddof=1) / np.mean(a)), 3)}
    m = np.array([r["mean_cfs"] for r in per.values()])
    v = np.array([r["var_cfs2"] for r in per.values()])
    f = fit(m, v, n_boot)
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "expect": "95% bootstrap CI of b inside [1, 2] and R^2 >= 0.8 (spec 039)",
        "n_gauges": len(per), **f,
        "pass": bool(f["b_ci95"][0] >= 1 and f["b_ci95"][1] <= 2 and f["r2"] >= 0.8),
        "per_gauge": per,
    }


def write_figure(result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = list(result["per_gauge"].values())
    m = np.array([r["mean_cfs"] for r in g])
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=120)
    ax.loglog(m, [r["var_cfs2"] for r in g], "o", color="#2f6fb5")
    xs = np.logspace(np.log10(m.min()), np.log10(m.max()), 50)
    ax.loglog(xs, 10 ** result["log10_a"] * xs ** result["b"], color="#b5482f",
              label=f"b = {result['b']} (95% {result['b_ci95'][0]}–{result['b_ci95'][1]})")
    for r in g:
        ax.annotate(r["name"], (r["mean_cfs"], r["var_cfs2"]), fontsize=5, xytext=(3, 2),
                    textcoords="offset points")
    ax.set_xlabel("Mean annual flow (cfs)")
    ax.set_ylabel("Variance of annual flow (cfs²)")
    ax.set_title(f"Taylor's law across {result['n_gauges']} rivers, R² = {result['r2']}", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE)
    plt.close(fig)


def update_node(result: dict) -> None:
    import frontmatter
    post = frontmatter.load(NODE)
    checks = post.metadata.get("checks") or []
    entry = next((c for c in checks if c.get("id") == CHECK_ID), None)
    if entry is None:
        entry = {"id": CHECK_ID, "runner": "canon/checks/taylors_law_rivers.py",
                 "data": {"adapter": "usgs-nwis",
                          "method": "cross-field: log variance vs log mean of annual flow across 21 rivers"},
                 "expect": {"b_ci95_within": [1.0, 2.0], "r2_at_least": 0.8}}
        checks.append(entry)
    entry["last_run"] = result["run_at"]
    entry["result"] = {"pass": result["pass"], "n_gauges": result["n_gauges"], "b": result["b"],
                       "b_ci95": result["b_ci95"], "r2": result["r2"],
                       "snapshot": "canon/snapshots/results/taylors-law-rivers.json"}
    post.metadata["checks"] = checks
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    records = {s: st.load_snapshot(s) for s in SITES}
    if not all(records.values()):
        raise SystemExit("missing snapshots")
    result = run(records)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    write_figure(result)
    update_node(result)
    for r in sorted(result["per_gauge"].values(), key=lambda r: r["mean_cfs"]):
        print(f"{r['name']:26s} mean={r['mean_cfs']:9.1f} cv={r['cv']:.2f}")
    print(f"b={result['b']} CI={result['b_ci95']} R2={result['r2']} pass={result['pass']}")


if __name__ == "__main__":
    main()
