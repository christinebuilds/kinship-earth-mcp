"""Check: the baseflow index is a stable trait of a basin (spec 035).

    uv run --package kinship-orchestrator python canon/checks/baseflow_index.py

Lyne & Hollick (1979) filter, alpha 0.925, three passes. Annual BFI =
baseflow / total flow per water year.

Expectation, written before any run: ICC(1) of annual BFI across gauges
>= 0.6 AND split-half Spearman of gauge mean BFI >= 0.8.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
NODE = ROOT / "canon" / "patterns" / "baseflow-groundwater-storage.md"
RESULT = ROOT / "canon" / "snapshots" / "results" / "baseflow-index.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "baseflow-index.png"
ALPHA = 0.925
MIN_YEARS = 30
ICC_BAR = 0.6
SPLIT_BAR = 0.8


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bw = _load("budyko", "budyko_water_balance.py")
st = bw.st
SITES = bw.SITES


def _pass(q: np.ndarray, alpha: float) -> np.ndarray:
    """One Lyne-Hollick pass; returns baseflow, bounded by 0 and q."""
    qf = np.zeros_like(q)
    for i in range(1, len(q)):
        qf[i] = alpha * qf[i - 1] + (1 + alpha) / 2 * (q[i] - q[i - 1])
        qf[i] = min(max(qf[i], 0.0), q[i])
    return q - qf


def lyne_hollick(q, alpha: float = ALPHA) -> np.ndarray:
    q = np.asarray(q, float)
    b = _pass(q, alpha)
    b = _pass(b[::-1], alpha)[::-1]
    return np.minimum(_pass(b, alpha), q)


def annual_bfi(record) -> dict[int, float]:
    """Filter each complete water year's daily flow; BFI per water year."""
    by: dict[int, list[float]] = {}
    for d, q in sorted(record):
        if q is not None and q >= 0:
            by.setdefault(st.water_year(d), []).append(float(q))
    out = {}
    for wy, qs in by.items():
        if len(qs) < 360 or sum(qs) <= 0:
            continue
        out[wy] = float(lyne_hollick(qs).sum() / sum(qs))
    return out


def spearman(a, b) -> float:
    """Spearman rank correlation (no ties expected in continuous BFI)."""
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def icc1(groups: list[list[float]]) -> float:
    """One-way random-effects ICC(1) for unequal group sizes."""
    k = len(groups)
    ns = np.array([len(g) for g in groups], float)
    N = ns.sum()
    grand = np.concatenate(groups).mean()
    msb = sum(n * (np.mean(g) - grand) ** 2 for n, g in zip(ns, groups)) / (k - 1)
    msw = sum(((np.asarray(g) - np.mean(g)) ** 2).sum() for g in groups) / (N - k)
    n0 = (N - (ns ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def run(records: dict) -> dict:
    per, groups, halves = {}, [], []
    for site, rec in records.items():
        b = annual_bfi(rec)
        if len(b) < MIN_YEARS:
            continue
        vals = [b[wy] for wy in sorted(b)]
        groups.append(vals)
        h = len(vals) // 2
        halves.append((np.mean(vals[:h]), np.mean(vals[h:])))
        per[site] = {"name": SITES.get(site, site), "n_years": len(vals),
                     "mean_bfi": round(float(np.mean(vals)), 3),
                     "sd_bfi": round(float(np.std(vals, ddof=1)), 3)}
    icc = icc1(groups) if len(groups) >= 3 else None
    rho = spearman([a for a, _ in halves], [b for _, b in halves]) if len(halves) >= 3 else None
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "expect": f"ICC(1) of annual BFI >= {ICC_BAR} and split-half Spearman >= {SPLIT_BAR} (spec 035)",
        "n_gauges": len(per),
        "icc": round(icc, 3) if icc is not None else None,
        "split_half_spearman": round(rho, 3) if rho is not None else None,
        "pass": bool(icc is not None and rho is not None and icc >= ICC_BAR and rho >= SPLIT_BAR),
        "per_gauge": per,
    }


def write_figure(result: dict, records: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sites = sorted(result["per_gauge"], key=lambda s: result["per_gauge"][s]["mean_bfi"])
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    data = [list(annual_bfi(records[s]).values()) for s in sites]
    ax.boxplot(data, vert=False, widths=0.6, showfliers=False)
    ax.set_yticks(range(1, len(sites) + 1))
    ax.set_yticklabels([result["per_gauge"][s]["name"] for s in sites], fontsize=6)
    ax.set_xlabel("Baseflow index (share of the year's flow from slow storage)")
    ax.set_title(f"Baseflow index by river: ICC = {result['icc']}, "
                 f"split-half rank r = {result['split_half_spearman']}", fontsize=9)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE)
    plt.close(fig)


def update_node(result: dict) -> None:
    import frontmatter
    post = frontmatter.load(NODE)
    checks = post.metadata.get("checks") or []
    entry = next((c for c in checks if c.get("id") == "western-gauges-bfi-stability"), None)
    if entry is not None:
        entry["last_run"] = result["run_at"]
        entry["result"] = {"pass": result["pass"], "n_gauges": result["n_gauges"],
                           "icc": result["icc"], "split_half_spearman": result["split_half_spearman"],
                           "snapshot": "canon/snapshots/results/baseflow-index.json"}
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    records = {s: st.load_snapshot(s) for s in SITES}
    if not all(records.values()):
        raise SystemExit("missing snapshots")
    result = run(records)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    write_figure(result, records)
    update_node(result)
    for r in sorted(result["per_gauge"].values(), key=lambda r: -r["mean_bfi"]):
        print(f"{r['name']:26s} n={r['n_years']:3d} BFI={r['mean_bfi']:.2f} sd={r['sd_bfi']:.3f}")
    print(f"ICC={result['icc']} split-half rho={result['split_half_spearman']} pass={result['pass']}")


if __name__ == "__main__":
    main()
