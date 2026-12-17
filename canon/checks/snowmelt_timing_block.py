"""Snowmelt timing trends with a moving-block bootstrap (spec 034).

    uv run --package kinship-orchestrator python canon/checks/snowmelt_timing_block.py

Expectation, written before any run: of the 6 gauges whose ordinary
interval excluded zero, at least 4 still do with 5-year blocks.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = _load("st", "snowmelt_timing.py")
west = _load("west", "snowmelt_timing_west.py")
SITES = {**st.SITES, **west.SITES}
RESULT = st.ROOT / "canon" / "snapshots" / "results" / "snowmelt-timing-block.json"
CHECK_ID = "ct-trend-block-bootstrap"
PREVIOUSLY_EXCLUDED_ZERO = ["USGS-11264500", "USGS-12358500", "USGS-06191500",
                            "USGS-13185000", "USGS-13317000", "USGS-12451000"]
N_BOOT = 1000


def block_bootstrap_ci(x, y, block: int, n_boot: int | None = None, seed: int = 0) -> tuple[float, float]:
    n_boot = N_BOOT if n_boot is None else n_boot
    x, y = np.asarray(x, float), np.asarray(y, float)
    slope, icept = np.polyfit(x, y, 1)
    fitted = icept + slope * x
    resid = y - fitted
    n = len(y)
    starts_max = n - block
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = []
        while len(idx) < n:
            s = int(rng.integers(0, starts_max + 1))
            idx.extend(range(s, s + block))
        r = resid[np.array(idx[:n])]
        out.append(np.polyfit(x, fitted + r, 1)[0])
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def run(records: dict) -> dict:
    per = {}
    for site, rec in records.items():
        ct = {wy: v for wy, v in st.center_of_timing(rec).items() if wy >= st.FIRST_WY}
        years = sorted(ct)
        x, y = np.array(years, float), np.array([ct[w] for w in years])
        slope = float(np.polyfit(x, y, 1)[0])
        _, lo_i, hi_i = st.ols_ci(x, y)
        lo1, hi1 = block_bootstrap_ci(x, y, 1)   # same residual method, independent years
        lo5, hi5 = block_bootstrap_ci(x, y, 5)
        lo10, hi10 = block_bootstrap_ci(x, y, 10)
        per[site] = {
            "name": SITES[site], "n_years": len(years),
            "ols_days_per_decade": round(slope * 10, 2),
            "iid_ci95": [round(lo_i * 10, 2), round(hi_i * 10, 2)],
            "block1_ci95": [round(lo1 * 10, 2), round(hi1 * 10, 2)],
            "block5_ci95": [round(lo5 * 10, 2), round(hi5 * 10, 2)],
            "block10_ci95": [round(lo10 * 10, 2), round(hi10 * 10, 2)],
            "block5_excludes_zero": bool(hi5 < 0 or lo5 > 0),
        }
    kept = [s for s in PREVIOUSLY_EXCLUDED_ZERO if per[s]["block5_excludes_zero"]]
    widen = [(r["block5_ci95"][1] - r["block5_ci95"][0]) / (r["block1_ci95"][1] - r["block1_ci95"][0])
             for r in per.values()]
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "expect": ">= 4 of the 6 previously-significant gauges still exclude zero with 5-year blocks (spec 034)",
        "previously_significant": len(PREVIOUSLY_EXCLUDED_ZERO), "still_significant": len(kept),
        "negative_point_estimates": sum(1 for r in per.values() if r["ols_days_per_decade"] < 0),
        "n_gauges": len(per), "pass": len(kept) >= 4, "per_gauge": per,
        "median_widening_block5_vs_block1": round(float(np.median(widen)), 2),
        "note": ("iid_ci95 is the original pairs bootstrap (spec 025/027); block1_ci95 is the same "
                 "residual method as the block intervals with independent years, the fair comparison."),
    }


def update_node(result: dict) -> None:
    import frontmatter
    post = frontmatter.load(st.NODE)
    checks = post.metadata.setdefault("checks", [])
    entry = next((c for c in checks if c.get("id") == CHECK_ID), None)
    if entry is None:
        entry = {"id": CHECK_ID, "runner": "canon/checks/snowmelt_timing_block.py",
                 "data": {"adapter": "usgs-nwis", "method": "moving-block bootstrap, 5- and 10-year blocks"},
                 "expect": {"of_previously_significant": 6, "still_significant_at_least": 4}}
        checks.append(entry)
    entry["last_run"] = result["run_at"]
    entry["result"] = {"pass": result["pass"], "still_significant": result["still_significant"],
                       "previously_significant": result["previously_significant"],
                       "negative_point_estimates": result["negative_point_estimates"],
                       "n_gauges": result["n_gauges"],
                       "snapshot": "canon/snapshots/results/snowmelt-timing-block.json"}
    st.NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    records = {s: st.load_snapshot(s) for s in SITES}
    if not all(records.values()):
        raise SystemExit("missing snapshots")
    result = run(records)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    update_node(result)
    for s, r in result["per_gauge"].items():
        w1 = r['block1_ci95'][1] - r['block1_ci95'][0]
        w5 = r['block5_ci95'][1] - r['block5_ci95'][0]
        print(f"{r['name']:26s} {r['ols_days_per_decade']:+.2f} b1{r['block1_ci95']} b5{r['block5_ci95']} widen x{w5 / w1:.2f}")
    print(f"still significant {result['still_significant']}/{result['previously_significant']}, "
          f"negative {result['negative_point_estimates']}/{result['n_gauges']}, pass={result['pass']}")


if __name__ == "__main__":
    main()
