"""Check: streamflow recession law on USGS daily records (spec 024).

    uv run --package kinship-orchestrator python canon/checks/recession_law.py [--offline]

During dry spells a river's fall follows -dQ/dt = a * Q^b (Brutsaert and
Nieber 1977, Water Resources Research 13(3):637-643,
doi:10.1029/WR013i003p00637). For each gauge: extract recession days, fit b
and a on log-log axes, bootstrap recession *events* for a 95% CI on b, and
repeat per decade to see how the pattern is drifting.

Expectation, written before any run (spec 024): b in [1.0, 2.5] at a
majority of gauges. Do not widen it after seeing results.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NODE = ROOT / "canon" / "patterns" / "streamflow-recession-law.md"
SNAPSHOT = ROOT / "canon" / "snapshots" / "usgs"
RESULT = ROOT / "canon" / "snapshots" / "results" / "recession-law.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "recession-law.png"

# Two unregulated gauges first (no REGULATED flag in the USGS peak record,
# checked 2026-11-30), then three regulated ones.
SITES = {
    "USGS-11467200": {"name": "Austin Creek nr Cazadero", "regulated": False, "months": None},
    "USGS-11477000": {"name": "Eel River at Scotia", "regulated": False, "months": None},
    "USGS-11467000": {"name": "Russian River nr Guerneville", "regulated": True, "months": None},
    "USGS-11530500": {"name": "Klamath River nr Klamath", "regulated": True, "months": None},
    # Snowmelt feeds the Sacramento into summer; keep late-season recessions only.
    "USGS-11425500": {"name": "Sacramento River at Verona", "regulated": True, "months": {8, 9, 10}},
}
EXPECT_B = (1.0, 2.5)
MIN_RUN = 5          # consecutive falling days
SKIP_FIRST = 2       # drop early quickflow days of each run
MIN_DECADE_DAYS = 200


def extract_recessions(record: list[tuple[date, float]], months: set[int] | None = None,
                       min_run: int = MIN_RUN, skip_first: int = SKIP_FIRST) -> list[list[tuple[float, float]]]:
    """Recession events as lists of (Q, -dQ/dt) pairs.

    A run is consecutive calendar days with strictly falling, positive flow,
    at least ``min_run`` days long. The first ``skip_first`` steps are
    dropped. Each step gives Q = mean of the two days and -dQ/dt = Q[t] - Q[t+1].
    """
    events: list[list[tuple[float, float]]] = []
    run: list[tuple[date, float]] = []

    def close():
        if len(run) >= min_run:
            pts = []
            for (d0, q0), (_, q1) in list(zip(run, run[1:]))[skip_first:]:
                if months and d0.month not in months:
                    continue
                pts.append(((q0 + q1) / 2.0, q0 - q1))
            if pts:
                events.append(pts)

    prev = None
    for d, q in record:
        if q is None or q <= 0:
            close(); run = []; prev = None
            continue
        if prev and (d - prev[0]).days == 1 and q < prev[1]:
            if not run:
                run = [prev]
            run.append((d, q))
        else:
            close()
            run = []
        prev = (d, q)
    close()
    return events


def fit(points) -> tuple[float, float]:
    """OLS of log10(-dQ/dt) on log10(Q). Returns (a, b)."""
    arr = np.asarray(points, dtype=float)
    arr = arr[(arr[:, 0] > 0) & (arr[:, 1] > 0)]
    if len(arr) < 3:
        raise ValueError("need at least 3 recession points")
    b, log_a = np.polyfit(np.log10(arr[:, 0]), np.log10(arr[:, 1]), 1)
    return float(10 ** log_a), float(b)


def bootstrap_b(events, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(events), len(events))
        pts = [p for i in pick for p in events[i]]
        try:
            bs.append(fit(pts)[1])
        except ValueError:
            continue
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(lo), float(hi)


def by_decade(record, months=None) -> list[dict]:
    out = []
    years = sorted({d.year for d, _ in record})
    for start in range(years[0] // 10 * 10, years[-1] + 1, 10):
        sub = [(d, q) for d, q in record if start <= d.year < start + 10]
        pts = [p for ev in extract_recessions(sub, months) for p in ev]
        if len(pts) >= MIN_DECADE_DAYS:
            a, b = fit(pts)
            out.append({"decade": start, "a": round(a, 5), "b": round(b, 3), "n_days": len(pts)})
    return out


def drift_slope(decades: list[dict], n_boot: int = 1000, seed: int = 0) -> dict | None:
    """OLS slope of log10(a) per decade, with a bootstrap 95% CI over decades."""
    if len(decades) < 3:
        return None
    x = np.array([d["decade"] for d in decades], dtype=float) / 10.0
    y = np.log10([d["a"] for d in decades])
    slope = float(np.polyfit(x, y, 1)[0])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if len(set(i.tolist())) >= 2:
            bs.append(np.polyfit(x[i], y[i], 1)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"log10_a_per_decade": round(slope, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def analyse(site: str, record, months=None) -> dict:
    events = extract_recessions(record, months)
    pts = [p for ev in events for p in ev]
    a, b = fit(pts)
    lo, hi = bootstrap_b(events)
    decades = by_decade(record, months)
    return {
        "b": round(b, 3), "b_ci95": [round(lo, 3), round(hi, 3)], "a": round(a, 5),
        "n_days": len(pts), "n_events": len(events),
        "record": [record[0][0].isoformat(), record[-1][0].isoformat()],
        "by_decade": decades, "drift": drift_slope(decades),
        "_points": pts,
    }


def _snap_path(site: str) -> Path:
    return SNAPSHOT / f"{site}_00060.json.gz"


def save_snapshot(site, record) -> None:
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    with gzip.open(_snap_path(site), "wt") as f:
        json.dump([[d.isoformat(), v] for d, v in record], f, separators=(",", ":"))


def load_snapshot(site) -> list[tuple[date, float]] | None:
    p = _snap_path(site)
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        return [(date.fromisoformat(d), float(v)) for d, v in json.load(f)]


async def fetch(sites) -> dict:
    from usgs_nwis_mcp.adapter import USGSNWISAdapter
    adapter = USGSNWISAdapter()
    return {s: await adapter.get_daily_record(s) for s in sites}


def run(records: dict) -> dict:
    per_gauge = {}
    for site, rec in records.items():
        meta = SITES.get(site, {"name": site, "regulated": None, "months": None})
        res = analyse(site, rec, meta["months"])
        res.update(name=meta["name"], regulated=meta["regulated"],
                   months=sorted(meta["months"]) if meta["months"] else None)
        per_gauge[site] = res
    inside = sum(1 for r in per_gauge.values() if EXPECT_B[0] <= r["b"] <= EXPECT_B[1])
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sites": list(records), "expect_b_between": list(EXPECT_B),
        "gauges_in_range": inside, "per_gauge": per_gauge,
        "pass": bool(inside > len(per_gauge) / 2),
    }


def write_figure(result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sites = list(result["per_gauge"])
    fig, axes = plt.subplots(2, len(sites), figsize=(3.2 * len(sites), 6), dpi=110,
                             gridspec_kw={"height_ratios": [3, 1.3]})
    for i, site in enumerate(sites):
        r = result["per_gauge"][site]
        pts = np.asarray(r["_points"])
        ax = axes[0, i]
        ax.loglog(pts[:, 0], pts[:, 1], ".", ms=1, alpha=0.15, color="#3b6e8f")
        xs = np.logspace(np.log10(pts[:, 0].min()), np.log10(pts[:, 0].max()), 50)
        ax.loglog(xs, r["a"] * xs ** r["b"], color="#b5482f", lw=1.5)
        lo, hi = r["b_ci95"]
        ax.set_title(f"{r['name']}\nb = {r['b']:.2f} ({lo:.2f}–{hi:.2f})"
                     f"{' · regulated' if r['regulated'] else ''}", fontsize=8)
        ax.set_xlabel("Q (cfs)", fontsize=7)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.set_ylabel("-dQ/dt (cfs/day)", fontsize=7)
        ax2 = axes[1, i]
        dec = r["by_decade"]
        if dec:
            ax2.plot([d["decade"] for d in dec], [d["b"] for d in dec], "o-", ms=3, color="#555")
        ax2.axhspan(*EXPECT_B, color="#d9a441", alpha=0.2, lw=0)
        ax2.set_ylabel("b by decade", fontsize=7)
        ax2.tick_params(labelsize=6)
    fig.suptitle("Streamflow recession law, -dQ/dt = a·Q^b (shaded: expected b range)", fontsize=9)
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
            "pass": result["pass"], "gauges_in_range": result["gauges_in_range"],
            "n_gauges": len(result["per_gauge"]),
            "per_gauge": {s: {"b": r["b"], "b_ci95": r["b_ci95"], "drift": r["drift"],
                              "by_decade": [{"decade": d["decade"], "a": d["a"], "b": d["b"]}
                                            for d in r["by_decade"]]}
                          for s, r in result["per_gauge"].items()},
            "snapshot": "canon/snapshots/results/recession-law.json",
        }
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--offline", action="store_true", help="use committed snapshots only")
    args = ap.parse_args()
    sites = [s.strip() for s in args.sites.split(",") if s.strip()]
    if args.offline:
        records = {s: load_snapshot(s) for s in sites}
        missing = [s for s, r in records.items() if not r]
        if missing:
            raise SystemExit(f"No snapshot for {', '.join(missing)}")
    else:
        records = asyncio.run(fetch(sites))
        for s, r in records.items():
            save_snapshot(s, r)
    result = run(records)
    public = json.loads(json.dumps(result))
    for r in public["per_gauge"].values():
        r.pop("_points", None)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(public, indent=2) + "\n")
    write_figure(result)
    update_node(result)
    for s, r in result["per_gauge"].items():
        d = r["drift"]
        print(f"{s} {r['name']}: b={r['b']} CI{r['b_ci95']} events={r['n_events']} "
              f"drift(log10 a/decade)={d['log10_a_per_decade'] if d else '-'} {d['ci95'] if d else ''}")
    print(f"pass={result['pass']} ({result['gauges_in_range']}/{len(result['per_gauge'])} in range)")


if __name__ == "__main__":
    main()
