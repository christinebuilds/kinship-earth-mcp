"""Check: earlier snowmelt streamflow timing at unregulated Sierra gauges (spec 025).

    uv run --package kinship-orchestrator python canon/checks/snowmelt_timing.py [--offline]

Center of timing (CT): flow-weighted mean day of the water year (Oct 1 = day 1).
Stewart, Cayan & Dettinger (2005), Journal of Climate 18(8):1136-1155,
doi:10.1175/JCLI3321.1, report CT moving 1-4 weeks earlier over 1948-2002.

Expectation, written before any run (spec 025): over water years 1950 to the
latest complete year, the Theil-Sen slope of CT is negative at a majority of
gauges. Do not change it after seeing results.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NODE = ROOT / "canon" / "patterns" / "earlier-snowmelt-streamflow-timing.md"
RESULT = ROOT / "canon" / "snapshots" / "results" / "snowmelt-timing.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "snowmelt-timing.png"

SITES = {
    "USGS-11264500": "Merced R at Happy Isles",
    "USGS-11266500": "Merced R at Pohono Bridge",
    "USGS-11237500": "Pitman Creek",
    "USGS-11315000": "Cole Creek",
    "USGS-10336676": "Ward Creek (Tahoe)",
}
FIRST_WY = 1950
MIN_DAYS = 360

# Reuse the gzip snapshot helpers from the recession check (spec 024).
_spec = importlib.util.spec_from_file_location("recession_law", Path(__file__).with_name("recession_law.py"))
_rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rl)
save_snapshot, load_snapshot = _rl.save_snapshot, _rl.load_snapshot


def water_year(d: date) -> int:
    return d.year + 1 if d.month >= 10 else d.year


def day_of_water_year(d: date) -> int:
    return (d - date(water_year(d) - 1, 10, 1)).days + 1


def center_of_timing(record: list[tuple[date, float]], min_days: int = MIN_DAYS) -> dict[int, float]:
    """{water year: CT in days} for years with at least ``min_days`` values and positive flow."""
    by_wy: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for d, q in record:
        if q is not None and q >= 0:
            by_wy[water_year(d)].append((day_of_water_year(d), q))
    out = {}
    for wy, vals in by_wy.items():
        total = sum(q for _, q in vals)
        if len(vals) >= min_days and total > 0:
            out[wy] = sum(t * q for t, q in vals) / total
    return out


def theil_sen(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    i, j = np.triu_indices(len(x), k=1)
    dx = x[j] - x[i]
    keep = dx != 0
    return float(np.median((y[j] - y[i])[keep] / dx[keep]))


def ols_ci(x, y, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    slope = float(np.polyfit(x, y, 1)[0])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        k = rng.integers(0, len(x), len(x))
        if len(set(k.tolist())) > 2:
            bs.append(np.polyfit(x[k], y[k], 1)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return slope, float(lo), float(hi)


def analyse(record) -> dict:
    ct = {wy: v for wy, v in center_of_timing(record).items() if wy >= FIRST_WY}
    years = sorted(ct)
    x, y = years, [ct[w] for w in years]
    ts = theil_sen(x, y)
    ols, lo, hi = ols_ci(x, y)
    decades = defaultdict(list)
    for w in years:
        decades[w // 10 * 10].append(ct[w])
    return {
        "years": [years[0], years[-1]], "n_years": len(years),
        "theil_sen_days_per_decade": round(ts * 10, 2),
        "ols_days_per_decade": round(ols * 10, 2),
        "ols_ci95_days_per_decade": [round(lo * 10, 2), round(hi * 10, 2)],
        "ci_excludes_zero": bool(hi < 0 or lo > 0),
        "mean_ct_by_decade": {str(k): round(float(np.mean(v)), 1) for k, v in sorted(decades.items())},
        "_ct": {str(w): round(ct[w], 2) for w in years},
    }


def run(records: dict) -> dict:
    per = {}
    for site, rec in records.items():
        r = analyse(rec)
        r["name"] = SITES.get(site, site)
        per[site] = r
    earlier = sum(1 for r in per.values() if r["theil_sen_days_per_decade"] < 0)
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "first_water_year": FIRST_WY, "expect": "Theil-Sen slope < 0 at a majority of gauges",
        "gauges_earlier": earlier, "per_gauge": per, "pass": bool(earlier > len(per) / 2),
    }


def write_figure(result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sites = list(result["per_gauge"])
    fig, axes = plt.subplots(1, len(sites), figsize=(3.2 * len(sites), 3.4), dpi=110, sharey=True)
    for ax, site in zip(np.atleast_1d(axes), sites):
        r = result["per_gauge"][site]
        xs = np.array([int(k) for k in r["_ct"]])
        ys = np.array(list(r["_ct"].values()))
        ax.plot(xs, ys, ".", ms=3, color="#3b6e8f")
        slope = r["theil_sen_days_per_decade"] / 10
        mid_x, mid_y = np.median(xs), np.median(ys)
        ax.plot(xs, mid_y + slope * (xs - mid_x), color="#b5482f", lw=1.5)
        for dec, m in r["mean_ct_by_decade"].items():
            ax.plot([int(dec), int(dec) + 9], [m, m], color="#555", lw=1)
        lo, hi = r["ols_ci95_days_per_decade"]
        ax.set_title(f"{r['name']}\n{r['theil_sen_days_per_decade']:+.1f} d/decade "
                     f"(OLS CI {lo:+.1f} to {hi:+.1f})", fontsize=8)
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[0].set_ylabel("Center of timing (day of water year)", fontsize=8)
    fig.suptitle("Center of snowmelt streamflow timing (lower = earlier); red: Theil–Sen, grey: decade means",
                 fontsize=9)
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
            "pass": result["pass"], "gauges_earlier": result["gauges_earlier"],
            "n_gauges": len(result["per_gauge"]),
            "per_gauge": {s: {k: r[k] for k in ("years", "theil_sen_days_per_decade",
                                                 "ols_ci95_days_per_decade", "ci_excludes_zero",
                                                 "mean_ct_by_decade")}
                          for s, r in result["per_gauge"].items()},
            "snapshot": "canon/snapshots/results/snowmelt-timing.json",
        }
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    sites = [s.strip() for s in args.sites.split(",") if s.strip()]
    if args.offline:
        records = {s: load_snapshot(s) for s in sites}
        if not all(records.values()):
            raise SystemExit("missing snapshot(s)")
    else:
        from usgs_nwis_mcp.adapter import USGSNWISAdapter
        a = USGSNWISAdapter()
        records = {s: asyncio.run(a.get_daily_record(s)) for s in sites}
        for s, r in records.items():
            save_snapshot(s, r)
    result = run(records)
    public = json.loads(json.dumps(result))
    for r in public["per_gauge"].values():
        r.pop("_ct", None)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(public, indent=2) + "\n")
    write_figure(result)
    update_node(result)
    for s, r in result["per_gauge"].items():
        print(f"{s} {r['name']}: {r['years']} n={r['n_years']} TS={r['theil_sen_days_per_decade']} d/dec "
              f"OLS CI {r['ols_ci95_days_per_decade']} excl0={r['ci_excludes_zero']}")
    print(f"pass={result['pass']} ({result['gauges_earlier']}/{len(result['per_gauge'])} earlier)")


if __name__ == "__main__":
    main()
