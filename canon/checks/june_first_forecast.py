"""Check: a June 1 forecast of late-summer flow (spec 040).

    uv run --package kinship-orchestrator python canon/checks/june_first_forecast.py

P0: log(AugSep) ~ log(Oct-May volume);  P1: + Mar-May temperature.
Train 1950-1990, test 1991 onward.

Expectation, written before any run: at >= 10 of 19 snowmelt gauges, the
temperature coefficient is negative in training AND P1's test RMSE < P0's.
"""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
NODE = ROOT / "canon" / "patterns" / "spring-snowmelt-warming.md"
RESULT = ROOT / "canon" / "snapshots" / "results" / "june-first-forecast.json"
CHECK_ID = "june1-forecast-augsep-oos"
FIRST_WY, SPLIT_WY = 1950, 1990
NEED = 10


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sw = _load("spring_warmth_melt_timing", "spring_warmth_melt_timing.py")
st, sl = sw.st, sw.sl


def table(record, spring: dict[int, float]) -> list[dict]:
    vol, n, late = defaultdict(float), defaultdict(int), defaultdict(list)
    for d, q in record:
        if q is None or q < 0:
            continue
        wy = st.water_year(d)
        if d.month >= 10 or d.month <= 5:
            vol[wy] += q
            n[wy] += 1
        elif d.month in (8, 9):
            late[wy].append(q)
    rows = []
    for wy in sorted(vol):
        if wy < FIRST_WY or n[wy] < 240 or wy not in spring or len(late.get(wy, [])) < 55:
            continue
        m = float(np.mean(late[wy]))
        if m > 0 and vol[wy] > 0:
            rows.append({"wy": wy, "V": vol[wy], "T": spring[wy], "L": m})
    return rows


def evaluate(rows: list[dict], split: int = SPLIT_WY, with_year: bool = False) -> dict | None:
    tr = [r for r in rows if r["wy"] <= split]
    te = [r for r in rows if r["wy"] > split]
    if len(tr) < 10 or len(te) < 10:
        return None

    def X(rs, with_t):
        cols = [np.ones(len(rs)), np.log([r["V"] for r in rs])]
        if with_year:
            cols.append(np.array([r["wy"] - 1990.0 for r in rs]))
        if with_t:
            cols.append(np.array([r["T"] for r in rs]))
        return np.column_stack(cols)

    ytr, yte = np.log([r["L"] for r in tr]), np.log([r["L"] for r in te])
    out = {"n_train": len(tr), "n_test": len(te)}
    for name, wt in (("P0", False), ("P1", True)):
        beta, *_ = np.linalg.lstsq(X(tr, wt), ytr, rcond=None)
        out[f"rmse_{name}"] = round(float(np.sqrt(np.mean((X(te, wt) @ beta - yte) ** 2))), 4)
        if wt:
            out["t_coef"] = float(beta[-1])
    out["pct_per_degC"] = round(100 * (np.exp(out.pop("t_coef")) - 1), 1)
    out["pct_per_degC"] = float(out["pct_per_degC"])
    out["t_negative"] = bool(out["pct_per_degC"] < 0)
    out["p1_beats_p0"] = bool(out["rmse_P1"] < out["rmse_P0"])
    out["meets"] = bool(out["t_negative"] and out["p1_beats_p0"])
    out["improvement_pct"] = round(100 * (out["rmse_P0"] - out["rmse_P1"]) / out["rmse_P0"], 1)
    return out


def evaluate_rolling(rows: list[dict], first: int = SPLIT_WY + 1, window: int = 30,
                     min_rows: int = 25) -> dict | None:
    """Refit P0 and P1 each year on the preceding ``window`` water years; forecast that year."""
    by = {r["wy"]: r for r in rows}
    err0, err1, coefs = [], [], []
    for wy in sorted(by):
        if wy < first:
            continue
        tr = [by[y] for y in range(wy - window, wy) if y in by]
        if len(tr) < min_rows:
            continue
        ytr = np.log([r["L"] for r in tr])
        lv = np.log([r["V"] for r in tr])
        X0 = np.column_stack([np.ones(len(tr)), lv])
        X1 = np.column_stack([X0, [r["T"] for r in tr]])
        b0, *_ = np.linalg.lstsq(X0, ytr, rcond=None)
        b1, *_ = np.linalg.lstsq(X1, ytr, rcond=None)
        r = by[wy]
        x0 = np.array([1.0, np.log(r["V"])])
        obs = np.log(r["L"])
        err0.append(float(x0 @ b0 - obs))
        err1.append(float(np.append(x0, r["T"]) @ b1 - obs))
        coefs.append(float(b1[2]))
    if len(err0) < 10:
        return None
    r0, r1 = float(np.sqrt(np.mean(np.square(err0)))), float(np.sqrt(np.mean(np.square(err1))))
    med = float(np.median(coefs))
    return {"n_forecasts": len(err0), "rmse_P0": round(r0, 4), "rmse_P1": round(r1, 4),
            "pct_per_degC": round(float(100 * (np.exp(med) - 1)), 1),
            "t_negative": bool(med < 0), "p1_beats_p0": bool(r1 < r0),
            "meets": bool(med < 0 and r1 < r0),
            "improvement_pct": round(100 * (r0 - r1) / r0, 1)}


def run(records: dict, springs: dict, names: dict, need: int = NEED, with_year: bool = False) -> dict:
    per = {}
    for site, rec in records.items():
        rows = table(rec, springs[site])
        r = evaluate_rolling(rows) if with_year == "rolling" else evaluate(rows, with_year=bool(with_year))
        if r:
            per[site] = dict(r, name=names.get(site, site))
    n_meet = sum(r["meets"] for r in per.values())
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "expect": (f"rolling 30-year refit: P1 RMSE < P0 and median temp coef < 0 at >= {need} gauges (spec 042)"
                   if with_year == "rolling" else
                   f"with year in both models: temp coef < 0 and Q1 test RMSE < Q0 at >= {need} gauges (spec 041)"
                   if with_year else
                   f"temp coef < 0 in training and P1 test RMSE < P0 at >= {need} gauges (spec 040)"),
        "n_gauges": len(per), "gauges_meeting": n_meet,
        "median_improvement_pct": round(float(np.median([r["improvement_pct"] for r in per.values()])), 1) if per else None,
        "median_pct_per_degC": round(float(np.median([r["pct_per_degC"] for r in per.values()])), 1) if per else None,
        "pass": n_meet >= need, "per_gauge": per,
    }


def update_node(result: dict, check_id: str = CHECK_ID, snapshot: str = "june-first-forecast.json",
                method: str = "out-of-sample: log Aug-Sep flow ~ log Oct-May volume (+ Mar-May temp)") -> None:
    import frontmatter
    post = frontmatter.load(NODE)
    checks = post.metadata.get("checks") or []
    entry = next((c for c in checks if c.get("id") == check_id), None)
    if entry is None:
        entry = {"id": check_id, "runner": "canon/checks/june_first_forecast.py",
                 "data": {"adapter": "usgs-nwis+era5", "method": method},
                 "expect": {"gauges_meeting": "at least 10 of 19 snowmelt gauges"}}
        checks.append(entry)
    entry["last_run"] = result["run_at"]
    entry["result"] = {"pass": result["pass"], "gauges_meeting_both": result["gauges_meeting"],
                       "n_gauges": result["n_gauges"],
                       "snapshot": f"canon/snapshots/results/{snapshot}"}
    post.metadata["checks"] = checks
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    import sys
    trend = "--trend" in sys.argv
    rolling = "--rolling" in sys.argv
    names = sl.melt_sites()
    springs = {s: sw.spring_temp(sw.load_tmean(s)) for s in names}
    records = {s: st.load_snapshot(s) for s in names}
    result = run(records, springs, names, with_year="rolling" if rolling else trend)
    if rolling:
        (RESULT.parent / "june-first-forecast-rolling.json").write_text(json.dumps(result, indent=2) + "\n")
        update_node(result, "june1-forecast-rolling", "june-first-forecast-rolling.json",
                    "rolling 30-year refit each year 1991 on: log Aug-Sep ~ log Oct-May volume (+ Mar-May temp)")
    elif trend:
        (RESULT.parent / "june-first-forecast-trend.json").write_text(json.dumps(result, indent=2) + "\n")
        update_node(result, "june1-forecast-beyond-trend", "june-first-forecast-trend.json",
                    "out-of-sample, year term in both models: log Aug-Sep ~ log Oct-May volume + year (+ Mar-May temp)")
    else:
        RESULT.write_text(json.dumps(result, indent=2) + "\n")
        update_node(result)
    for r in sorted(result["per_gauge"].values(), key=lambda r: -r["improvement_pct"]):
        print(f"{r['name']:26s} {r['pct_per_degC']:+6.1f}%/C  P0={r['rmse_P0']:.3f} P1={r['rmse_P1']:.3f} "
              f"impr={r['improvement_pct']:+.1f}% {'MEETS' if r['meets'] else ''}")
    print(f"{result['gauges_meeting']}/{result['n_gauges']} meet, median impr {result['median_improvement_pct']}%, "
          f"median {result['median_pct_per_degC']}%/C, pass={result['pass']}")


if __name__ == "__main__":
    main()
