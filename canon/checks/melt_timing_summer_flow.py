"""Check: does earlier snowmelt timing predict lower late-summer flow? (spec 026)

    uv run --package kinship-orchestrator python canon/checks/melt_timing_summer_flow.py

The first "what usually follows" link in the canon, tested on years the model
never saw. For each gauge and water year: center of timing (CT), annual
volume, and mean August-September flow.

    Model A: log(AugSep) ~ log(volume)
    Model B: log(AugSep) ~ log(volume) + CT

Fit on water years <= 1990, test on later years.

Expectation, written before any run (spec 026): at a majority of gauges, the
CT coefficient in B is positive in training AND B's out-of-sample RMSE is
lower than A's. Do not change it after seeing results.
"""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NODE = ROOT / "canon" / "patterns" / "earlier-melt-lower-late-summer-flow.md"
RESULT = ROOT / "canon" / "snapshots" / "results" / "melt-timing-summer-flow.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "melt-timing-summer-flow.png"
SPLIT_WY = 1990

_spec = importlib.util.spec_from_file_location("snowmelt_timing", Path(__file__).with_name("snowmelt_timing.py"))
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)


def yearly_table(record) -> list[dict]:
    """One row per complete water year: wy, ct, volume (sum of daily cfs), augsep mean."""
    ct = st.center_of_timing(record)
    vol, late = defaultdict(float), defaultdict(list)
    for d, q in record:
        if q is None or q < 0:
            continue
        wy = st.water_year(d)
        vol[wy] += q
        if d.month in (8, 9):
            late[wy].append(q)
    rows = []
    for wy in sorted(ct):
        if late.get(wy) and vol[wy] > 0:
            m = float(np.mean(late[wy]))
            if m > 0:
                rows.append({"wy": wy, "ct": ct[wy], "volume": vol[wy], "augsep": m})
    return rows


def _design(rows, with_ct: bool):
    cols = [np.ones(len(rows)), np.log([r["volume"] for r in rows])]
    if with_ct:
        cols.append(np.array([r["ct"] for r in rows]))
    return np.column_stack(cols)


def evaluate(rows: list[dict], split: int = SPLIT_WY) -> dict:
    train = [r for r in rows if r["wy"] <= split]
    test = [r for r in rows if r["wy"] > split]
    if len(train) < 10 or len(test) < 10:
        raise ValueError("need at least 10 training and 10 test years")
    y_tr = np.log([r["augsep"] for r in train])
    y_te = np.log([r["augsep"] for r in test])
    out = {"n_train": len(train), "n_test": len(test),
           "train_years": [train[0]["wy"], train[-1]["wy"]], "test_years": [test[0]["wy"], test[-1]["wy"]]}
    preds = {}
    for name, with_ct in (("A", False), ("B", True)):
        beta, *_ = np.linalg.lstsq(_design(train, with_ct), y_tr, rcond=None)
        pred = _design(test, with_ct) @ beta
        preds[name] = pred
        out[f"rmse_{name}"] = round(float(np.sqrt(np.mean((pred - y_te) ** 2))), 4)
        if with_ct:
            out["ct_coef_per_10_days"] = round(float(beta[2]) * 10, 4)
    out["ct_coef_positive"] = out["ct_coef_per_10_days"] > 0
    out["b_beats_a"] = out["rmse_B"] < out["rmse_A"]
    out["improvement_pct"] = round(100 * (out["rmse_A"] - out["rmse_B"]) / out["rmse_A"], 1)
    out["_test"] = {"wy": [r["wy"] for r in test], "obs": y_te.tolist(),
                    "A": preds["A"].tolist(), "B": preds["B"].tolist()}
    return out


def run(records: dict) -> dict:
    per = {}
    for site, rec in records.items():
        r = evaluate(yearly_table(rec))
        r["name"] = st.SITES.get(site, site)
        per[site] = r
    both = sum(1 for r in per.values() if r["ct_coef_positive"] and r["b_beats_a"])
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split_water_year": SPLIT_WY,
        "expect": "CT coefficient > 0 in training and RMSE_B < RMSE_A out of sample, at a majority of gauges",
        "gauges_meeting_both": both, "per_gauge": per, "pass": bool(both > len(per) / 2),
    }


def write_figure(result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sites = list(result["per_gauge"])
    fig, axes = plt.subplots(1, len(sites), figsize=(3.2 * len(sites), 3.3), dpi=110)
    for ax, site in zip(np.atleast_1d(axes), sites):
        r = result["per_gauge"][site]
        t = r["_test"]
        ax.plot(t["obs"], t["A"], "o", ms=3, color="#999", label="volume only")
        ax.plot(t["obs"], t["B"], "o", ms=3, color="#b5482f", label="+ timing")
        lo, hi = min(t["obs"] + t["A"] + t["B"]), max(t["obs"] + t["A"] + t["B"])
        ax.plot([lo, hi], [lo, hi], color="#333", lw=0.8)
        ax.set_title(f"{r['name']}\nRMSE {r['rmse_A']:.2f} → {r['rmse_B']:.2f} "
                     f"({r['improvement_pct']:+.0f}%)", fontsize=8)
        ax.set_xlabel("observed log Aug–Sep flow", fontsize=7)
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[0].set_ylabel("predicted (test years)", fontsize=7)
    np.atleast_1d(axes)[0].legend(fontsize=6)
    fig.suptitle(f"Does melt timing add to late-summer flow prediction? Trained ≤{SPLIT_WY}, tested after",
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
            "pass": result["pass"], "gauges_meeting_both": result["gauges_meeting_both"],
            "n_gauges": len(result["per_gauge"]),
            "per_gauge": {s: {k: r[k] for k in ("ct_coef_per_10_days", "rmse_A", "rmse_B",
                                                 "improvement_pct", "n_train", "n_test")}
                          for s, r in result["per_gauge"].items()},
            "snapshot": "canon/snapshots/results/melt-timing-summer-flow.json",
        }
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    records = {s: st.load_snapshot(s) for s in st.SITES}
    if not all(records.values()):
        raise SystemExit("missing snapshots; run canon/checks/snowmelt_timing.py first")
    result = run(records)
    public = json.loads(json.dumps(result))
    for r in public["per_gauge"].values():
        r.pop("_test", None)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(public, indent=2) + "\n")
    write_figure(result)
    update_node(result)
    for s, r in result["per_gauge"].items():
        print(f"{s} {r['name']}: ct_coef/10d={r['ct_coef_per_10_days']} RMSE A={r['rmse_A']} "
              f"B={r['rmse_B']} ({r['improvement_pct']:+}%) train={r['n_train']} test={r['n_test']}")
    print(f"pass={result['pass']} ({result['gauges_meeting_both']}/{len(result['per_gauge'])} meet both)")


if __name__ == "__main__":
    main()
