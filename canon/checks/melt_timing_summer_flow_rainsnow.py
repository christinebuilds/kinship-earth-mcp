"""The melt-timing link at rain-and-snow rivers (spec 029).

    uv run --package kinship-orchestrator python canon/checks/melt_timing_summer_flow_rainsnow.py [--offline]

Expectation, written before any run: CT coefficient > 0 in training and
out-of-sample RMSE lower with timing than without, at >= 4 of 6 gauges.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


link = _load("mtsf", "melt_timing_summer_flow.py")
SITES = {
    "USGS-11335000": "Cosumnes (CA)",
    "USGS-11413000": "N Yuba (CA)",
    "USGS-12134500": "Skykomish (WA)",
    "USGS-12167000": "NF Stillaguamish (WA)",
    "USGS-14222500": "EF Lewis (WA)",
    "USGS-14113000": "Klickitat (WA)",
}
RESULT = link.ROOT / "canon" / "snapshots" / "results" / "melt-timing-summer-flow-rainsnow.json"
FIGURE = link.ROOT / "canon" / "snapshots" / "figures" / "melt-timing-summer-flow-rainsnow.png"
CHECK_ID = "rainsnow-ct-latesummer-oos"


def run(records: dict) -> dict:
    link.st.SITES.update(SITES)
    result = link.run(records)
    result["expect"] = "CT coef > 0 in training and RMSE_B < RMSE_A, at >= 4 of 6 gauges (spec 029)"
    result["pass"] = result["gauges_meeting_both"] >= 4
    return result


def update_node(result: dict) -> None:
    import frontmatter
    post = frontmatter.load(link.NODE)
    checks = post.metadata.setdefault("checks", [])
    entry = next((c for c in checks if c.get("id") == CHECK_ID), None)
    if entry is None:
        entry = {"id": CHECK_ID, "runner": "canon/checks/melt_timing_summer_flow_rainsnow.py",
                 "data": {"adapter": "usgs-nwis", "parameter": "00060", "statistic": "00003"},
                 "expect": {"ct_coefficient": "positive", "beats_volume_only_out_of_sample": True,
                            "at_least_gauges": 4, "of_gauges": 6, "split_water_year": 1990}}
        checks.append(entry)
    entry["last_run"] = result["run_at"]
    entry["result"] = {
        "pass": result["pass"], "gauges_meeting_both": result["gauges_meeting_both"],
        "n_gauges": len(result["per_gauge"]),
        "per_gauge": {s: {k: r[k] for k in ("ct_coef_per_10_days", "rmse_A", "rmse_B", "improvement_pct")}
                      for s, r in result["per_gauge"].items()},
        "snapshot": "canon/snapshots/results/melt-timing-summer-flow-rainsnow.json",
    }
    link.NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    import asyncio
    import sys
    if "--offline" in sys.argv:
        records = {s: link.st.load_snapshot(s) for s in SITES}
        if not all(records.values()):
            raise SystemExit("missing snapshot(s)")
    else:
        from usgs_nwis_mcp.adapter import USGSNWISAdapter
        a = USGSNWISAdapter()
        records = {s: asyncio.run(a.get_daily_record(s)) for s in SITES}
        for s, r in records.items():
            link.st.save_snapshot(s, r)
    result = run(records)
    public = json.loads(json.dumps(result))
    for r in public["per_gauge"].values():
        r.pop("_test", None)
    RESULT.write_text(json.dumps(public, indent=2) + "\n")
    link.FIGURE = FIGURE
    link.write_figure(result)
    update_node(result)
    for s, r in result["per_gauge"].items():
        print(f"{s} {r['name']}: ct/10d={r['ct_coef_per_10_days']} RMSE {r['rmse_A']}->{r['rmse_B']} "
              f"({r['improvement_pct']:+}%) train={r['n_train']} test={r['n_test']}")
    print(f"pass={result['pass']} ({result['gauges_meeting_both']}/{len(result['per_gauge'])} meet both)")


if __name__ == "__main__":
    main()
