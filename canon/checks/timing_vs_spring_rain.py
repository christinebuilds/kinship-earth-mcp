"""Is it late melt or late rain? Timing vs April-June rain at rain-and-snow rivers (spec 030).

    uv run --package kinship-orchestrator python canon/checks/timing_vs_spring_rain.py [--offline]

    D: log(AugSep) ~ log(volume) + log(AprJun rain)
    C: D + CT
Train water years <= 1990, test after.

Expectation, written before any run: timing adds beyond spring rain if, at
>= 4 of 6 gauges, CT's coefficient in C is positive in training AND C beats D
out of sample. Rain is ERA5 rain_sum at the gauge point (a ~25 km grid cell,
not a basin average).
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


link = _load("mtsf", "melt_timing_summer_flow.py")
rs = _load("mtsf_rs", "melt_timing_summer_flow_rainsnow.py")
SITES = rs.SITES
ROOT = link.ROOT
ERA5_DIR = ROOT / "canon" / "snapshots" / "era5"
RESULT = ROOT / "canon" / "snapshots" / "results" / "timing-vs-spring-rain.json"
CHECK_ID = "rainsnow-timing-beyond-spring-rain"
SPLIT = link.SPLIT_WY


# ---------- data ----------

def _era5_path(site):
    return ERA5_DIR / f"{site}_rain.json.gz"


def load_rain(site) -> dict[str, float] | None:
    p = _era5_path(site)
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        return json.load(f)["rain_mm"]


def fetch_rain(site) -> dict[str, float]:
    import httpx
    feats = httpx.get("https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items",
                      params={"monitoring_location_number": site.removeprefix("USGS-"), "f": "json"},
                      timeout=60).json()["features"]
    lon, lat = feats[0]["geometry"]["coordinates"][:2]
    end = date.today().replace(day=1).isoformat()
    resp = httpx.get("https://archive-api.open-meteo.com/v1/archive",
                     params={"latitude": round(lat, 4), "longitude": round(lon, 4),
                             "start_date": "1940-01-01", "end_date": end,
                             "daily": "rain_sum", "timezone": "UTC"}, timeout=180)
    resp.raise_for_status()
    d = resp.json()["daily"]
    rain = {t: v for t, v in zip(d["time"], d["rain_sum"]) if v is not None}
    ERA5_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(_era5_path(site), "wt") as f:
        json.dump({"lat": lat, "lon": lon, "source": "Open-Meteo archive, ERA5 rain_sum",
                   "rain_mm": rain}, f, separators=(",", ":"))
    return rain


def spring_rain_by_wy(rain: dict[str, float]) -> dict[int, float]:
    """April 1 - June 30 rain total per water year (Apr-Jun fall in the water year's calendar year)."""
    out: dict[int, float] = {}
    counts: dict[int, int] = {}
    for t, v in rain.items():
        y, m = int(t[:4]), int(t[5:7])
        if 4 <= m <= 6:
            out[y] = out.get(y, 0.0) + v
            counts[y] = counts.get(y, 0) + 1
    return {y: v for y, v in out.items() if counts[y] >= 88}


# ---------- models ----------

def _fit_predict(Xtr, ytr, Xte):
    beta, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
    return beta, Xte @ beta


def evaluate(rows: list[dict], split: int = SPLIT) -> dict:
    """rows: wy, ct, volume, augsep, spring_rain (mm)."""
    rows = [r for r in rows if r["spring_rain"] > 0]
    tr = [r for r in rows if r["wy"] <= split]
    te = [r for r in rows if r["wy"] > split]
    if len(tr) < 10 or len(te) < 10:
        raise ValueError("need at least 10 training and 10 test years")

    def X(rs_, with_ct):
        cols = [np.ones(len(rs_)), np.log([r["volume"] for r in rs_]),
                np.log([r["spring_rain"] for r in rs_])]
        if with_ct:
            cols.append([r["ct"] for r in rs_])
        return np.column_stack(cols)

    ytr = np.log([r["augsep"] for r in tr])
    yte = np.log([r["augsep"] for r in te])
    _, pD = _fit_predict(X(tr, False), ytr, X(te, False))
    bC, pC = _fit_predict(X(tr, True), ytr, X(te, True))
    rD = float(np.sqrt(np.mean((pD - yte) ** 2)))
    rC = float(np.sqrt(np.mean((pC - yte) ** 2)))
    return {
        "n_train": len(tr), "n_test": len(te),
        "ct_coef_per_10_days": round(float(bC[3]) * 10, 4),
        "rain_coef": round(float(bC[2]), 4),
        "rmse_D": round(rD, 4), "rmse_C": round(rC, 4),
        "improvement_pct": round(100 * (rD - rC) / rD, 1),
        "ct_adds": bool(bC[3] > 0 and rC < rD),
    }


def run(flow_records: dict, rain: dict) -> dict:
    per = {}
    for site, rec in flow_records.items():
        spring = spring_rain_by_wy(rain[site])
        rows = [dict(r, spring_rain=spring[r["wy"]]) for r in link.yearly_table(rec) if r["wy"] in spring]
        res = evaluate(rows)
        res["name"] = SITES[site]
        per[site] = res
    n = sum(1 for r in per.values() if r["ct_adds"])
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "expect": "CT coef > 0 and C beats D out of sample at >= 4 of 6 gauges (spec 030)",
        "gauges_timing_adds": n, "per_gauge": per, "pass": n >= 4,
        "caveat": "Rain is ERA5 at the gauge point, not a basin average.",
    }


def update_node(result: dict) -> None:
    import frontmatter
    post = frontmatter.load(link.NODE)
    checks = post.metadata.setdefault("checks", [])
    entry = next((c for c in checks if c.get("id") == CHECK_ID), None)
    if entry is None:
        entry = {"id": CHECK_ID, "runner": "canon/checks/timing_vs_spring_rain.py",
                 "data": {"adapter": "usgs-nwis+era5", "rain": "ERA5 rain_sum Apr-Jun at gauge point"},
                 "expect": {"ct_adds_beyond_spring_rain": True, "at_least_gauges": 4, "of_gauges": 6,
                            "split_water_year": SPLIT}}
        checks.append(entry)
    entry["last_run"] = result["run_at"]
    entry["result"] = {
        "pass": result["pass"], "gauges_meeting_both": result["gauges_timing_adds"],
        "n_gauges": len(result["per_gauge"]),
        "per_gauge": {s: {k: r[k] for k in ("ct_coef_per_10_days", "rmse_D", "rmse_C", "improvement_pct")}
                      for s, r in result["per_gauge"].items()},
        "snapshot": "canon/snapshots/results/timing-vs-spring-rain.json",
    }
    link.NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    offline = "--offline" in sys.argv
    flows = {s: link.st.load_snapshot(s) for s in SITES}
    if not all(flows.values()):
        raise SystemExit("missing flow snapshots; run melt_timing_summer_flow_rainsnow.py first")
    rain = {}
    for s in SITES:
        rain[s] = load_rain(s)
        if rain[s] is None:
            if offline:
                raise SystemExit(f"missing ERA5 snapshot for {s}")
            rain[s] = fetch_rain(s)
            time.sleep(2)  # be gentle with the archive's rate limit
    result = run(flows, rain)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    update_node(result)
    for s, r in result["per_gauge"].items():
        print(f"{s} {r['name']}: ct/10d={r['ct_coef_per_10_days']} rain_coef={r['rain_coef']} "
              f"RMSE D={r['rmse_D']} C={r['rmse_C']} ({r['improvement_pct']:+}%) n={r['n_train']}/{r['n_test']}")
    print(f"pass={result['pass']} ({result['gauges_timing_adds']}/{len(result['per_gauge'])} timing adds beyond rain)")


if __name__ == "__main__":
    main()
