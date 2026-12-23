"""Check: warmer springs, earlier melt (spec 038).

    uv run --package kinship-orchestrator python canon/checks/spring_warmth_melt_timing.py [--fetch]

March-May mean ERA5 temperature at each gauge vs that water year's center of
timing (CT).

Expectation, written before any run: Spearman(temp, CT) < 0 with one-sided
permutation p < 0.05 at >= 10 of the 19 snowmelt gauges.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
ERA5 = ROOT / "canon" / "snapshots" / "era5"
RES = ROOT / "canon" / "snapshots" / "results"
NODE = ROOT / "canon" / "patterns" / "spring-snowmelt-warming.md"
RESULT = RES / "spring-warmth-melt-timing.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "spring-warmth-melt-timing.png"
FIRST_WY = 1950
N_PERM = 2000
NEED = 10


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = _load("snowmelt_timing", "snowmelt_timing.py")
bm = _load("baseflow_melt_buffer", "baseflow_melt_buffer.py")
sl = _load("summer_low_flow_timing", "summer_low_flow_timing.py")


def monthly_means(times, values) -> dict[str, float]:
    """{'YYYY-MM': mean} for months with at least 25 daily values."""
    acc: dict[str, list[float]] = {}
    for t, v in zip(times, values):
        if v is not None:
            acc.setdefault(t[:7], []).append(float(v))
    return {m: round(sum(v) / len(v), 2) for m, v in acc.items() if len(v) >= 25}


def spring_temp(monthly: dict[str, float]) -> dict[int, float]:
    out = {}
    for y in sorted({int(m[:4]) for m in monthly}):
        ks = [f"{y}-03", f"{y}-04", f"{y}-05"]
        if all(k in monthly for k in ks):
            out[y] = sum(monthly[k] for k in ks) / 3
    return out


def _path(site):
    return ERA5 / f"{site}_tmean.json.gz"


def load_tmean(site):
    p = _path(site)
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        return json.load(f)["tmean_monthly_c"]


def fetch_tmean(site) -> dict[str, float]:
    import httpx
    with gzip.open(ERA5 / f"{site}_pet_p.json.gz", "rt") as f:
        meta = json.load(f)
    lat, lon = meta["lat"], meta["lon"]
    for attempt in range(5):
        try:
            r = httpx.get("https://archive-api.open-meteo.com/v1/archive",
                          params={"latitude": round(lat, 4), "longitude": round(lon, 4),
                                  "start_date": "1950-01-01", "end_date": "2025-12-31",
                                  "daily": "temperature_2m_mean", "timezone": "UTC"}, timeout=180)
            if r.status_code == 429:
                time.sleep(30 * (attempt + 1))
                continue
            r.raise_for_status()
            break
        except httpx.TransportError:
            time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit(f"ERA5 fetch failed for {site}")
    d = r.json()["daily"]
    m = monthly_means(d["time"], d["temperature_2m_mean"])
    with gzip.open(_path(site), "wt") as f:
        json.dump({"lat": lat, "lon": lon, "source": "Open-Meteo archive, ERA5 temperature_2m_mean, monthly means",
                   "tmean_monthly_c": m}, f, separators=(",", ":"))
    return m


def _detrend(years, v):
    b = np.polyfit(years, v, 1)
    return np.asarray(v) - np.polyval(b, years)


def gauge_test(ct: dict[int, float], temp: dict[int, float], n_perm: int = N_PERM) -> dict | None:
    yrs = sorted(y for y in ct if y in temp and y >= FIRST_WY)
    if len(yrs) < 20:
        return None
    x = [temp[y] for y in yrs]
    y = [ct[y] for y in yrs]
    rho = bm.spearman(x, y)
    p = bm.perm_p_negative(x, y, n_perm)
    rho_dt = bm.spearman(_detrend(yrs, x), _detrend(yrs, y))
    return {"n_years": len(yrs), "spearman": round(rho, 3), "p_one_sided": round(p, 4),
            "meets": bool(rho < 0 and p < 0.05),
            "days_per_degC": round(st.theil_sen(x, y), 1),
            "spearman_detrended": round(rho_dt, 3)}


def run(records: dict, temps: dict, names: dict, n_perm: int = N_PERM, need: int = NEED) -> dict:
    per = {}
    for site, rec in records.items():
        r = gauge_test(st.center_of_timing(rec), spring_temp(temps[site]), n_perm)
        if r:
            per[site] = dict(r, name=names.get(site, site))
    n_meet = sum(r["meets"] for r in per.values())
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "expect": f"Spearman(Mar-May temp, CT) < 0, one-sided p < 0.05 at >= {need} gauges (spec 038)",
        "n_gauges": len(per), "gauges_meeting": n_meet,
        "gauges_negative": sum(r["spearman"] < 0 for r in per.values()),
        "gauges_negative_detrended": sum(r["spearman_detrended"] < 0 for r in per.values()),
        "median_days_per_degC": round(float(np.median([r["days_per_degC"] for r in per.values()])), 1) if per else None,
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
            color=["#b5482f" if r["meets"] else "#bbb" for r in rows])
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels([r["name"] for r in rows], fontsize=6)
    ax.set_xlabel("Rank correlation: March-May temperature vs melt timing")
    ax.set_title(f"Warmer springs, earlier melt: {result['gauges_meeting']}/{result['n_gauges']} "
                 "gauges clear (red)", fontsize=9)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE)
    plt.close(fig)


def update_node(result: dict) -> None:
    import frontmatter
    post = frontmatter.load(NODE)
    for c in post.metadata.get("checks") or []:
        if c.get("id") == "melt-gauges-spring-temp":
            c["last_run"] = result["run_at"]
            c["result"] = {"pass": result["pass"], "gauges_meeting_both": result["gauges_meeting"],
                           "n_gauges": result["n_gauges"],
                           "snapshot": "canon/snapshots/results/spring-warmth-melt-timing.json"}
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    names = sl.melt_sites()
    temps = {}
    for s in names:
        t = load_tmean(s)
        if t is None:
            if "--fetch" not in sys.argv:
                raise SystemExit(f"no temperature snapshot for {s}; run with --fetch")
            t = fetch_tmean(s)
            time.sleep(2)
        temps[s] = t
    records = {s: st.load_snapshot(s) for s in names}
    result = run(records, temps, names)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    write_figure(result)
    if NODE.exists():
        update_node(result)
    for r in sorted(result["per_gauge"].values(), key=lambda r: r["spearman"]):
        print(f"{r['name']:26s} n={r['n_years']:3d} rho={r['spearman']:+.2f} p={r['p_one_sided']:.3f} "
              f"d/C={r['days_per_degC']} detr={r['spearman_detrended']:+.2f} {'MEETS' if r['meets'] else ''}")
    print(f"{result['gauges_meeting']}/{result['n_gauges']} meet, {result['gauges_negative']} negative, "
          f"{result['gauges_negative_detrended']} negative detrended, median {result['median_days_per_degC']} d/C, "
          f"pass={result['pass']}")


if __name__ == "__main__":
    main()
