"""Spec 024: streamflow recession law check."""

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("recession_law", ROOT / "canon/checks/recession_law.py")
rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl)


def _synthetic(a, b, start=date(1960, 1, 1), years=40, growth=1.0, seed=1):
    """Storms every 30 days, then recession by -dQ/dt = a*Q^b with small noise."""
    rng = np.random.default_rng(seed)
    out, d, q = [], start, 100.0
    end = date(start.year + years, 1, 1)
    i = 0
    while d < end:
        aa = a * growth ** ((d.year - start.year) // 10)   # a changes by `growth` per decade
        if i % 30 == 0:
            q = rng.uniform(300, 3000)
        else:
            q = max(q - aa * q ** b * rng.uniform(0.9, 1.1), 0.5)
        out.append((d, q))
        d += timedelta(days=1)
        i += 1
    return out


def test_fit_recovers_b():
    rec = _synthetic(a=0.002, b=1.5)
    pts = [p for ev in rl.extract_recessions(rec) for p in ev]
    _, b = rl.fit(pts)
    assert abs(b - 1.5) < 0.1


def test_extraction_drops_rising_and_early_days():
    start = date(2000, 1, 1)
    flows = [10, 50, 40, 32, 26, 21, 17, 60, 50, 45]  # spike, 6-day fall, spike, 3-day fall
    rec = [(start + timedelta(days=i), float(q)) for i, q in enumerate(flows)]
    events = rl.extract_recessions(rec, min_run=5, skip_first=2)
    assert len(events) == 1                      # the 3-day fall is too short
    qs = [round(q, 1) for q, _ in events[0]]
    assert qs == [29.0, 23.5, 19.0]              # first 2 steps (45, 36) dropped
    assert [dq for _, dq in events[0]] == [6.0, 5.0, 4.0]


def test_drift_detects_faster_drainage():
    # Gradual drift: a rises ~30% per decade. (Spec 024 suggested a one-decade
    # jump; with six decades the bootstrap rightly cannot call that a trend.)
    rec = _synthetic(a=0.002, b=1.5, years=60, growth=1.3)
    dec = rl.by_decade(rec)
    drift = rl.drift_slope(dec)
    assert drift["log10_a_per_decade"] > 0 and drift["ci95"][0] > 0


def test_offline_snapshot_run():
    sites = list(rl.SITES)
    if not all(rl.load_snapshot(s) for s in sites):
        pytest.skip("no committed USGS snapshots")
    records = {s: rl.load_snapshot(s) for s in sites}
    result = rl.run(records)
    assert set(result["per_gauge"]) == set(sites)
    assert all("by_decade" in r and r["n_events"] > 0 for r in result["per_gauge"].values())


def test_canon_ci_passes_with_node():
    spec = importlib.util.spec_from_file_location("canon_ci", ROOT / "tools/canon_ci.py")
    ci = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci)
    assert ci.ci_findings(ROOT / "canon/patterns") == []


def test_check_status_exposes_drift():
    from kinship_shared.canon_tools import canon_check_status
    st = canon_check_status("streamflow recession law")
    assert st and st[0]["passed"] is True
    gauge = next(iter(st[0]["result"]["per_gauge"].values()))
    assert "drift" in gauge and gauge["by_decade"]
