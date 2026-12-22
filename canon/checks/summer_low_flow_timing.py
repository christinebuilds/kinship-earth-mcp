"""Check: early melt, earlier summer low point (spec 037).

    uv run --package kinship-orchestrator python canon/checks/summer_low_flow_timing.py

Low-point date: day of year of the lowest 7-day mean flow, Jun 1 - Nov 30 of
the calendar year a water year ends in. Compared with that year's center of
timing (CT).

Expectation, written before any run: Spearman(CT, low-point date) > 0 with
one-sided permutation p < 0.05 at >= 10 of the 19 snowmelt gauges.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
RES = ROOT / "canon" / "snapshots" / "results"
NODE = ROOT / "canon" / "patterns" / "summer-low-flow-timing.md"
RESULT = RES / "summer-low-flow-timing.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "summer-low-flow-timing.png"
MELT_FILES = ["melt-timing-summer-flow.json", "melt-timing-summer-flow-west.json",
              "melt-timing-summer-flow-rainsnow.json"]
FIRST_WY = 1950
MIN_WINDOW_DAYS = 170
N_PERM = 2000
NEED = 10


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = _load("snowmelt_timing", "snowmelt_timing.py")
bm = _load("baseflow_melt_buffer", "baseflow_melt_buffer.py")


def low_point_dates(record) -> dict[int, int]:
    """{calendar year: day of year of the lowest 7-day mean flow, Jun 1 - Nov 30}."""
    by: dict[int, dict[date, float]] = {}
    for d, q in record:
        if q is not None and q >= 0 and 6 <= d.month <= 11:
            by.setdefault(d.year, {})[d] = float(q)
    out = {}
    for y, days in by.items():
        if len(days) < MIN_WINDOW_DAYS:
            continue
        ds = sorted(days)
        best, best_d = None, None
        for i in range(len(ds) - 6):
            if (ds[i + 6] - ds[i]).days != 6:
                continue
            m = sum(days[ds[k]] for k in range(i, i + 7)) / 7
            if best is None or m < best:
                best, best_d = m, ds[i + 3]
        if best_d is not None:
            out[y] = best_d.timetuple().tm_yday
    return out


def gauge_test(ct: dict[int, float], low: dict[int, int], n_perm: int = N_PERM) -> dict | None:
    yrs = sorted(y for y in ct if y in low and y >= FIRST_WY)
    if len(yrs) < 20:
        return None
    x = [ct[y] for y in yrs]
    y = [low[y] for y in yrs]
    rho = bm.spearman(x, y)
    # one-sided for positive: flip sign and reuse the negative-tail test
    p = bm.perm_p_negative(x, [-v for v in y], n_perm)
    return {"n_years": len(yrs), "spearman": round(rho, 3), "p_one_sided": round(p, 4),
            "meets": bool(rho > 0 and p < 0.05),
            "median_low_doy": int(np.median(y)),
            "days_per_10_days_ct": round(10 * st.theil_sen(x, y), 1)}


def melt_sites() -> dict[str, str]:
    out = {}
    for f in MELT_FILES:
        for site, r in json.loads((RES / f).read_text())["per_gauge"].items():
            out.setdefault(site, r.get("name", site))
    return out


def run(records: dict, names: dict, n_perm: int = N_PERM, need: int = NEED) -> dict:
    per = {}
    for site, rec in records.items():
        r = gauge_test(st.center_of_timing(rec), low_point_dates(rec), n_perm)
        if r:
            per[site] = dict(r, name=names.get(site, site))
    n_meet = sum(r["meets"] for r in per.values())
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "expect": f"Spearman(CT, low-point date) > 0, one-sided p < 0.05 at >= {need} gauges (spec 037)",
        "n_gauges": len(per), "gauges_meeting": n_meet,
        "gauges_positive": sum(r["spearman"] > 0 for r in per.values()),
        "pass": n_meet >= need, "per_gauge": per,
    }


def write_figure(result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = sorted(result["per_gauge"].values(), key=lambda r: r["spearman"])
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    yy = np.arange(len(rows))
    ax.barh(yy, [r["spearman"] for r in rows],
            color=["#2f6fb5" if r["meets"] else "#bbb" for r in rows])
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels([r["name"] for r in rows], fontsize=6)
    ax.set_xlabel("Rank correlation: melt timing vs date of summer low point")
    ax.set_title(f"Early melt, earlier low point: {result['gauges_meeting']}/{result['n_gauges']} "
                 "gauges clear (blue)", fontsize=9)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE)
    plt.close(fig)


def update_node(result: dict) -> None:
    import frontmatter
    post = frontmatter.load(NODE)
    for c in post.metadata.get("checks") or []:
        if c.get("id") == "melt-gauges-lowflow-date":
            c["last_run"] = result["run_at"]
            c["result"] = {"pass": result["pass"], "gauges_meeting_both": result["gauges_meeting"],
                           "n_gauges": result["n_gauges"],
                           "snapshot": "canon/snapshots/results/summer-low-flow-timing.json"}
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    names = melt_sites()
    records = {s: st.load_snapshot(s) for s in names}
    if not all(records.values()):
        raise SystemExit("missing snapshots")
    result = run(records, names)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    write_figure(result)
    if NODE.exists():
        update_node(result)
    for r in sorted(result["per_gauge"].values(), key=lambda r: -r["spearman"]):
        print(f"{r['name']:26s} n={r['n_years']:3d} rho={r['spearman']:+.2f} p={r['p_one_sided']:.3f} "
              f"median_doy={r['median_low_doy']} slope={r['days_per_10_days_ct']} {'MEETS' if r['meets'] else ''}")
    print(f"{result['gauges_meeting']}/{result['n_gauges']} meet, {result['gauges_positive']} positive, pass={result['pass']}")


if __name__ == "__main__":
    main()
