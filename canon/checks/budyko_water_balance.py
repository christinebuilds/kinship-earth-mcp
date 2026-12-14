"""Check: catchment water balance follows dryness (Budyko-type curve; spec 031).

    uv run --package kinship-orchestrator python canon/checks/budyko_water_balance.py [--offline]

E/P = (1 + w*D) / (1 + w*D + 1/D), D = PET/P  (Zhang et al. 2004, WRR 40,
doi:10.1029/2003WR002710). E = P - Q. Water years 1981-2020.

Expectation, written before any run: (1) 0 <= E/P <= min(1, D) at >= 15 of
21 gauges; (2) among gauges inside the limits, the fitted single-w curve
explains >= 50% of variance in E/P. Caveat: P and PET are ERA5 at the gauge
point, not basin averages.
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
ROOT = HERE.parents[1]
NODE = ROOT / "canon" / "patterns" / "budyko-water-balance.md"
ERA5_DIR = ROOT / "canon" / "snapshots" / "era5"
RESULT = ROOT / "canon" / "snapshots" / "results" / "budyko-water-balance.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "budyko-water-balance.png"
WY0, WY1 = 1981, 2020
MIN_IN_LIMITS = 15

_spec = importlib.util.spec_from_file_location("st", HERE / "snowmelt_timing.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)

SITES = {
    "USGS-11467200": "Austin Creek (CA)", "USGS-11477000": "Eel at Scotia (CA)",
    "USGS-11264500": "Merced, Happy Isles (CA)", "USGS-11266500": "Merced, Pohono (CA)",
    "USGS-11237500": "Pitman Creek (CA)", "USGS-11315000": "Cole Creek (CA)",
    "USGS-10336676": "Ward Creek (CA)", "USGS-12358500": "MF Flathead (MT)",
    "USGS-06191500": "Yellowstone (MT)", "USGS-13185000": "Boise (ID)",
    "USGS-13317000": "Salmon (ID)", "USGS-09361500": "Animas (CO)",
    "USGS-09112500": "East River (CO)", "USGS-12451000": "Stehekin (WA)",
    "USGS-10128500": "Weber (UT)", "USGS-11335000": "Cosumnes (CA)",
    "USGS-11413000": "N Yuba (CA)", "USGS-12134500": "Skykomish (WA)",
    "USGS-12167000": "NF Stillaguamish (WA)", "USGS-14222500": "EF Lewis (WA)",
    "USGS-14113000": "Klickitat (WA)",
}
CFS_TO_M3S = 0.0283168
SQMI_TO_M2 = 2.58999e6


def zhang_curve(D, w):
    D = np.asarray(D, float)
    return (1 + w * D) / (1 + w * D + 1 / D)


def fit_w(D, EP) -> tuple[float, float]:
    """Grid-search w in [0.1, 10] minimising squared error; returns (w, r2)."""
    D, EP = np.asarray(D, float), np.asarray(EP, float)
    grid = np.exp(np.linspace(np.log(0.1), np.log(10), 400))
    sse = [float(np.sum((zhang_curve(D, w) - EP) ** 2)) for w in grid]
    w = float(grid[int(np.argmin(sse))])
    ss_tot = float(np.sum((EP - EP.mean()) ** 2))
    r2 = 1 - min(sse) / ss_tot if ss_tot > 0 else float("nan")
    return w, r2


def q_depth_mm_per_year(record, area_sqmi: float) -> float | None:
    by_wy: dict[int, list[float]] = {}
    for d, q in record:
        wy = st.water_year(d)
        if WY0 <= wy <= WY1 and q is not None and q >= 0:
            by_wy.setdefault(wy, []).append(q)
    years = [np.mean(v) for v in by_wy.values() if len(v) >= 360]
    if len(years) < 30:
        return None
    m3s = float(np.mean(years)) * CFS_TO_M3S
    return m3s * 86400 * 365.25 / (area_sqmi * SQMI_TO_M2) * 1000


def _era5_path(site):
    return ERA5_DIR / f"{site}_pet_p.json.gz"


def load_climate(site):
    p = _era5_path(site)
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        return json.load(f)


def fetch_climate(site) -> dict:
    import httpx
    props = httpx.get("https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items",
                      params={"monitoring_location_number": site.removeprefix("USGS-"), "f": "json"},
                      timeout=60).json()["features"][0]
    lon, lat = props["geometry"]["coordinates"][:2]
    area = props["properties"].get("drainage_area")
    for attempt in range(4):
        try:
            resp = httpx.get("https://archive-api.open-meteo.com/v1/archive",
                             params={"latitude": round(lat, 4), "longitude": round(lon, 4),
                                     "start_date": f"{WY0 - 1}-10-01", "end_date": f"{WY1}-09-30",
                                     "daily": "precipitation_sum,et0_fao_evapotranspiration",
                                     "timezone": "UTC"}, timeout=180)
        except httpx.TransportError:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
            continue
        if resp.status_code != 429:
            break
        time.sleep(10 * (attempt + 1))
    resp.raise_for_status()
    d = resp.json()["daily"]
    years = WY1 - WY0 + 1
    p = sum(v for v in d["precipitation_sum"] if v is not None) / years
    pet = sum(v for v in d["et0_fao_evapotranspiration"] if v is not None) / years
    out = {"lat": lat, "lon": lon, "drainage_area_sqmi": area,
           "p_mm_per_year": round(p, 1), "pet_mm_per_year": round(pet, 1),
           "source": "Open-Meteo archive, ERA5 at gauge point", "water_years": [WY0, WY1]}
    ERA5_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(_era5_path(site), "wt") as f:
        json.dump(out, f)
    return out


def run(flows: dict, climate: dict) -> dict:
    per = {}
    for site, rec in flows.items():
        c = climate[site]
        q = q_depth_mm_per_year(rec, c["drainage_area_sqmi"]) if c.get("drainage_area_sqmi") else None
        if q is None:
            continue
        P, PET = c["p_mm_per_year"], c["pet_mm_per_year"]
        EP, D = (P - q) / P, PET / P
        per[site] = {"name": SITES[site], "P": P, "PET": PET, "Q": round(q, 1),
                     "E_over_P": round(EP, 3), "dryness_D": round(D, 3),
                     "in_limits": bool(0 <= EP <= min(1.0, D))}
    inside = [r for r in per.values() if r["in_limits"]]
    w, r2 = fit_w([r["dryness_D"] for r in inside], [r["E_over_P"] for r in inside]) if len(inside) >= 3 else (None, None)
    limits_ok = len(inside) >= MIN_IN_LIMITS
    curve_ok = r2 is not None and r2 >= 0.5
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "water_years": [WY0, WY1],
        "expect": "0<=E/P<=min(1,D) at >=15 of 21 gauges, and fitted Zhang curve R2 >= 0.5 (spec 031)",
        "n_gauges": len(per), "gauges_in_limits": len(inside),
        "w": round(w, 3) if w else None, "r2": round(r2, 3) if r2 is not None else None,
        "limits_ok": limits_ok, "curve_ok": curve_ok, "pass": bool(limits_ok and curve_ok),
        "per_gauge": per,
        "caveat": "P and PET are ERA5 at the gauge point, not basin averages.",
    }


def write_figure(result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=120)
    xs = np.linspace(0.05, 3, 200)
    ax.plot(xs, np.minimum(1, xs), color="#333", lw=1, label="energy / water limits")
    ax.axhline(0, color="#999", lw=0.8)
    if result["w"]:
        ax.plot(xs, zhang_curve(xs, result["w"]), color="#b5482f", lw=1.5,
                label=f"Zhang curve, w = {result['w']:.2f}")
    for r in result["per_gauge"].values():
        ax.plot(r["dryness_D"], r["E_over_P"], "o", ms=5,
                color="#3b6e8f" if r["in_limits"] else "#d9a441")
        ax.annotate(r["name"].split(" (")[0], (r["dryness_D"], r["E_over_P"]), fontsize=5,
                    xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("Dryness D = PET / P")
    ax.set_ylabel("Evaporative share E / P")
    r2 = result["r2"]
    ax.set_title(f"Catchment water balance vs dryness, WY {WY0}–{WY1}\n"
                 f"{result['gauges_in_limits']}/{result['n_gauges']} inside limits"
                 f"{f', R² = {r2:.2f}' if r2 is not None else ''} (orange: outside limits)", fontsize=8)
    ax.legend(fontsize=7)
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
            "pass": result["pass"], "gauges_in_limits": result["gauges_in_limits"],
            "n_gauges": result["n_gauges"], "w": result["w"], "r2": result["r2"],
            "snapshot": "canon/snapshots/results/budyko-water-balance.json",
        }
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    offline = "--offline" in sys.argv
    flows = {s: st.load_snapshot(s) for s in SITES}
    if not all(flows.values()):
        raise SystemExit("missing flow snapshots")
    climate = {}
    for s in SITES:
        climate[s] = load_climate(s)
        if climate[s] is None:
            if offline:
                raise SystemExit(f"missing ERA5 snapshot for {s}")
            climate[s] = fetch_climate(s)
            time.sleep(2)
    result = run(flows, climate)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    write_figure(result)
    update_node(result)
    for s, r in result["per_gauge"].items():
        print(f"{r['name']:26s} P={r['P']:7.0f} PET={r['PET']:6.0f} Q={r['Q']:6.0f} "
              f"E/P={r['E_over_P']:+.2f} D={r['dryness_D']:.2f} in={r['in_limits']}")
    print(f"in limits {result['gauges_in_limits']}/{result['n_gauges']}, w={result['w']}, "
          f"R2={result['r2']}, pass={result['pass']}")


if __name__ == "__main__":
    main()
