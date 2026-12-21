"""Check: do high-baseflow rivers feel early melt less? (spec 036)

    uv run --package kinship-orchestrator python canon/checks/baseflow_melt_buffer.py

Joins each gauge's melt-timing sensitivity (log Aug-Sep flow per 10 days of
melt timing, specs 026-029) with its baseflow index (spec 035).

Expectation, written before any run: Spearman(BFI, sensitivity) < 0 and
one-sided permutation p < 0.05.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "canon" / "snapshots" / "results"
NODE = ROOT / "canon" / "patterns" / "baseflow-groundwater-storage.md"
RESULT = RES / "baseflow-melt-buffer.json"
FIGURE = ROOT / "canon" / "snapshots" / "figures" / "baseflow-melt-buffer.png"
MELT_FILES = ["melt-timing-summer-flow.json", "melt-timing-summer-flow-west.json",
              "melt-timing-summer-flow-rainsnow.json"]
N_PERM = 10_000


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def perm_p_negative(a, b, n: int = N_PERM, seed: int = 0) -> float:
    """One-sided p: share of shuffles with rho <= observed."""
    rng = np.random.default_rng(seed)
    obs = spearman(a, b)
    b = np.asarray(b)
    hits = sum(spearman(a, rng.permutation(b)) <= obs for _ in range(n))
    return (hits + 1) / (n + 1)


def join(melt_results: list[dict], bfi_result: dict) -> dict:
    out = {}
    for res in melt_results:
        for site, r in res["per_gauge"].items():
            if site in out or site not in bfi_result["per_gauge"]:
                continue
            out[site] = {"name": r.get("name", site),
                         "sensitivity": r["ct_coef_per_10_days"],
                         "bfi": bfi_result["per_gauge"][site]["mean_bfi"]}
    return out


def run(melt_results: list[dict], bfi_result: dict, n_perm: int = N_PERM) -> dict:
    j = join(melt_results, bfi_result)
    a = [v["bfi"] for v in j.values()]
    b = [v["sensitivity"] for v in j.values()]
    rho = spearman(a, b) if len(j) >= 3 else None
    p = perm_p_negative(a, b, n_perm) if rho is not None else None
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "expect": "Spearman(BFI, melt sensitivity) < 0 and one-sided permutation p < 0.05 (spec 036)",
        "n_gauges": len(j),
        "spearman": round(rho, 3) if rho is not None else None,
        "p_one_sided": round(p, 4) if p is not None else None,
        "pass": bool(rho is not None and rho < 0 and p < 0.05),
        "per_gauge": j,
    }


def write_figure(result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = result["per_gauge"].values()
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=120)
    ax.scatter([v["bfi"] for v in g], [v["sensitivity"] for v in g], color="#2f6fb5")
    for v in g:
        ax.annotate(v["name"], (v["bfi"], v["sensitivity"]), fontsize=5, xytext=(3, 2),
                    textcoords="offset points")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xlabel("Baseflow index (share of flow from slow storage)")
    ax.set_ylabel("Change in log Aug-Sep flow per 10 days later melt")
    ax.set_title(f"Does slow storage buffer early melt? Spearman {result['spearman']}, "
                 f"p = {result['p_one_sided']} (n = {result['n_gauges']})", fontsize=9)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE)
    plt.close(fig)


def update_node(result: dict) -> None:
    import frontmatter
    post = frontmatter.load(NODE)
    checks = post.metadata.get("checks") or []
    entry = next((c for c in checks if c.get("id") == "bfi-buffers-melt-link"), None)
    if entry is None:
        entry = {"id": "bfi-buffers-melt-link", "runner": "canon/checks/baseflow_melt_buffer.py",
                 "data": {"adapter": "usgs-nwis",
                          "method": "Spearman of BFI vs melt-timing coefficient, permutation test"},
                 "expect": {"spearman_negative": True, "p_one_sided_below": 0.05}}
        checks.append(entry)
    entry["last_run"] = result["run_at"]
    entry["result"] = {"pass": result["pass"], "n_gauges": result["n_gauges"],
                       "spearman": result["spearman"], "p_one_sided": result["p_one_sided"],
                       "snapshot": "canon/snapshots/results/baseflow-melt-buffer.json"}
    post.metadata["checks"] = checks
    NODE.write_text(frontmatter.dumps(post) + "\n")


def main() -> None:
    melt = [json.loads((RES / f).read_text()) for f in MELT_FILES]
    bfi = json.loads((RES / "baseflow-index.json").read_text())
    result = run(melt, bfi)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    write_figure(result)
    update_node(result)
    for v in sorted(result["per_gauge"].values(), key=lambda v: v["bfi"]):
        print(f"{v['name']:26s} BFI={v['bfi']:.2f} sens={v['sensitivity']:+.3f}")
    print(f"n={result['n_gauges']} rho={result['spearman']} p={result['p_one_sided']} pass={result['pass']}")


if __name__ == "__main__":
    main()
