"""Check: the Hurst phenomenon in annual river flow (spec 032).

    uv run --package kinship-orchestrator python canon/checks/hurst_phenomenon.py

Hurst (1951), Trans. ASCE 116:770-799, doi:10.1061/TACEAT.0006518.
H by DFA-1 on annual mean flow; each gauge's bar is the 95th percentile of H
over 1,000 shuffles of its own series.

Expectation, written before any run: H above its shuffle bar at >= half of
the gauges with >= 60 complete water years.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
NODE = ROOT / "canon" / "patterns" / "hurst-phenomenon.md"
RESULT = ROOT / "canon" / "snapshots" / "results" / "hurst-phenomenon.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "hurst-phenomenon.png"
MIN_YEARS = 60
N_SHUFFLE = 1000


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bw = _load("budyko", "budyko_water_balance.py")
st = bw.st
SITES = bw.SITES   # the 21 unregulated gauges with committed snapshots


def annual_means(record) -> list[float]:
    by: dict[int, list[float]] = {}
    for d, q in record:
        if q is not None and q >= 0:
            by.setdefault(st.water_year(d), []).append(q)
    return [float(np.mean(v)) for wy, v in sorted(by.items()) if len(v) >= 360]


def dfa_hurst(x) -> float:
    """DFA-1 exponent of a series (H ~ 0.5 for independent values)."""
    x = np.asarray(x, float)
    y = np.cumsum(x - x.mean())
    n = len(x)
    sizes = np.unique(np.floor(np.logspace(np.log10(4), np.log10(n // 4), 10)).astype(int))
    F = []
    for s in sizes:
        k = n // s
        segs = y[: k * s].reshape(k, s)
        t = np.arange(s)
        resid = [seg - np.polyval(np.polyfit(t, seg, 1), t) for seg in segs]
        F.append(np.sqrt(np.mean(np.square(resid))))
    return float(np.polyfit(np.log(sizes), np.log(F), 1)[0])


def shuffled_hs(x, n: int | None = None, seed: int = 0) -> np.ndarray:
    n = N_SHUFFLE if n is None else n
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    return np.array([dfa_hurst(rng.permutation(x)) for _ in range(n)])


def shuffle_bar(x, n: int | None = None, seed: int = 0) -> float:
    return float(np.percentile(shuffled_hs(x, n, seed), 95))


def pooled_test(observed_h: list[float], shuffled: list[np.ndarray]) -> dict:
    """Spec 033: observed median H across gauges vs medians of independently
    shuffled gauges (shuffle i of every gauge forms one pooled replicate)."""
    obs_median = float(np.median(observed_h))
    reps = np.median(np.vstack(shuffled), axis=0)
    above_half = np.sum(np.vstack(shuffled) > 0.5, axis=0)
    return {
        "median_H": round(obs_median, 3),
        "shuffled_median_95": round(float(np.percentile(reps, 95)), 3),
        "pass": bool(obs_median > np.percentile(reps, 95)),
        "gauges_H_above_half": int(sum(h > 0.5 for h in observed_h)),
        "shuffled_count_above_half_95": int(np.percentile(above_half, 95)),
    }


def run(records: dict) -> dict:
    per, shuffles = {}, []
    for site, rec in records.items():
        a = annual_means(rec)
        if len(a) < MIN_YEARS:
            continue
        x = np.log(a)  # log flow: years differ by factors, not amounts
        sh = shuffled_hs(x)
        h, bar = dfa_hurst(x), float(np.percentile(sh, 95))
        shuffles.append(sh)
        per[site] = {"name": SITES[site], "n_years": len(a), "H": round(h, 3),
                     "shuffle_95": round(bar, 3), "above_chance": bool(h > bar)}
    n_above = sum(1 for r in per.values() if r["above_chance"])
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "expect": "H above its own shuffle 95th percentile at >= half of gauges with >= 60 years (spec 032)",
        "n_gauges": len(per), "gauges_above_chance": n_above,
        "median_H": round(float(np.median([r["H"] for r in per.values()])), 3) if per else None,
        "pass": bool(per) and n_above >= len(per) / 2, "per_gauge": per,
        "pooled": pooled_test([r["H"] for r in per.values()], shuffles) if per else None,
    }


def write_figure(result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = sorted(result["per_gauge"].values(), key=lambda r: r["H"])
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    y = np.arange(len(rows))
    ax.barh(y, [r["shuffle_95"] for r in rows], color="#ddd", label="95% of shuffled copies")
    ax.plot([r["H"] for r in rows], y, "o", color="#b5482f", label="H of the real record")
    ax.axvline(0.5, color="#333", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['name']} ({r['n_years']} y)" for r in rows], fontsize=6)
    ax.set_xlabel("Hurst exponent (DFA) of annual log flow")
    ax.set_title(f"Hurst phenomenon: {result['gauges_above_chance']}/{result['n_gauges']} gauges "
                 f"above chance, median H = {result['median_H']}", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE)
    plt.close(fig)


def update_node(result: dict) -> None:
    import frontmatter
    post = frontmatter.load(NODE)
    checks = post.metadata.get("checks") or []
    if checks:
        checks[0]["last_run"] = result["run_at"]
        checks[0]["result"] = {
            "pass": result["pass"], "gauges_meeting_both": result["gauges_above_chance"],
            "n_gauges": result["n_gauges"], "median_H": result["median_H"],
            "snapshot": "canon/snapshots/results/hurst-phenomenon.json",
        }
    p = result.get("pooled")
    if p:
        entry = next((c for c in checks if c.get("id") == "western-gauges-hurst-pooled"), None)
        if entry is None:
            entry = {"id": "western-gauges-hurst-pooled", "runner": "canon/checks/hurst_phenomenon.py",
                     "data": {"adapter": "usgs-nwis", "method": "median DFA H across gauges vs pooled shuffles"},
                     "expect": {"median_H_above_shuffled_median_95": True}}
            checks.append(entry)
        entry["last_run"] = result["run_at"]
        entry["result"] = dict(p, snapshot="canon/snapshots/results/hurst-phenomenon.json")
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    records = {s: st.load_snapshot(s) for s in SITES}
    if not all(records.values()):
        raise SystemExit("missing snapshots")
    result = run(records)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    write_figure(result)
    update_node(result)
    for r in sorted(result["per_gauge"].values(), key=lambda r: -r["H"]):
        print(f"{r['name']:26s} n={r['n_years']:3d} H={r['H']:.2f} bar={r['shuffle_95']:.2f} {'ABOVE' if r['above_chance'] else ''}")
    print(f"{result['gauges_above_chance']}/{result['n_gauges']} above chance, median H={result['median_H']}, pass={result['pass']}")
    print(f"pooled (spec 033): {result['pooled']}")


if __name__ == "__main__":
    main()
