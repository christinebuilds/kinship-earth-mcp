"""Second check for earlier snowmelt timing: unregulated rivers beyond the Sierra (spec 027).

    uv run --package kinship-orchestrator python canon/checks/snowmelt_timing_west.py [--offline]

Same method as snowmelt_timing.py (spec 025). Expectation, written before any
run: Theil-Sen slope of center of timing negative at >= 5 of 8 gauges.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("snowmelt_timing", Path(__file__).with_name("snowmelt_timing.py"))
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)

ROOT = st.ROOT
RESULT = ROOT / "canon" / "snapshots" / "results" / "snowmelt-timing-west.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "snowmelt-timing-west.png"
CHECK_ID = "west-ct-trend"
SITES = {
    "USGS-12358500": "MF Flathead (MT)",
    "USGS-06191500": "Yellowstone (MT)",
    "USGS-13185000": "Boise (ID)",
    "USGS-13317000": "Salmon (ID)",
    "USGS-09361500": "Animas (CO)",
    "USGS-09112500": "East River (CO)",
    "USGS-12451000": "Stehekin (WA)",
    "USGS-10128500": "Weber (UT)",
}


def run(records: dict) -> dict:
    st.SITES.update(SITES)  # names for the figure and result
    result = st.run(records)
    result["expect"] = "Theil-Sen slope < 0 at >= 5 of 8 gauges (spec 027)"
    result["pass"] = result["gauges_earlier"] >= 5
    return result


def update_node(result: dict) -> None:
    import frontmatter
    post = frontmatter.load(st.NODE)
    checks = post.metadata.setdefault("checks", [])
    entry = next((c for c in checks if c.get("id") == CHECK_ID), None)
    if entry is None:
        entry = {"id": CHECK_ID, "runner": "canon/checks/snowmelt_timing_west.py",
                 "data": {"adapter": "usgs-nwis", "parameter": "00060", "statistic": "00003"},
                 "expect": {"theil_sen_slope": "negative", "at_least_gauges": 5, "of_gauges": 8,
                            "from_water_year": 1950}}
        checks.append(entry)
    entry["last_run"] = result["run_at"]
    entry["result"] = {
        "pass": result["pass"], "gauges_earlier": result["gauges_earlier"],
        "n_gauges": len(result["per_gauge"]),
        "ci_excludes_zero": sum(1 for r in result["per_gauge"].values() if r["ci_excludes_zero"]),
        "per_gauge": {s: {"theil_sen_days_per_decade": r["theil_sen_days_per_decade"],
                          "ols_ci95_days_per_decade": r["ols_ci95_days_per_decade"]}
                      for s, r in result["per_gauge"].items()},
        "snapshot": "canon/snapshots/results/snowmelt-timing-west.json",
    }
    st.NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    if args.offline:
        records = {s: st.load_snapshot(s) for s in SITES}
        if not all(records.values()):
            raise SystemExit("missing snapshot(s)")
    else:
        from usgs_nwis_mcp.adapter import USGSNWISAdapter
        a = USGSNWISAdapter()
        records = {s: asyncio.run(a.get_daily_record(s)) for s in SITES}
        for s, r in records.items():
            st.save_snapshot(s, r)
    result = run(records)
    public = json.loads(json.dumps(result))
    for r in public["per_gauge"].values():
        r.pop("_ct", None)
    RESULT.write_text(json.dumps(public, indent=2) + "\n")
    st.FIGURE = FIGURE
    st.write_figure(result)
    update_node(result)
    for s, r in result["per_gauge"].items():
        print(f"{s} {r['name']}: {r['years']} TS={r['theil_sen_days_per_decade']} d/dec "
              f"CI {r['ols_ci95_days_per_decade']} excl0={r['ci_excludes_zero']}")
    print(f"pass={result['pass']} ({result['gauges_earlier']}/{len(result['per_gauge'])} earlier)")


if __name__ == "__main__":
    main()
