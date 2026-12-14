"""Spec 031: Budyko-type water balance check."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("budyko", ROOT / "canon/checks/budyko_water_balance.py")
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)


def test_curve_respects_limits():
    # Water limit (E/P < 1) holds for every w. The energy limit (E/P <= D) holds
    # for w <= 1; for larger w the form slightly exceeds it at very low D, a known
    # property of this one-parameter curve.
    D = np.linspace(0.05, 5, 200)
    for w in (0.5, 1, 2, 5):
        ep = b.zhang_curve(D, w)
        assert np.all(ep > 0) and np.all(ep < 1)
        if w <= 1:
            assert np.all(ep <= D + 1e-9)


def test_fit_recovers_w():
    rng = np.random.default_rng(0)
    D = rng.uniform(0.3, 3, 40)
    ep = b.zhang_curve(D, 2.0) + rng.normal(0, 0.01, 40)
    w, r2 = b.fit_w(D, ep)
    assert abs(w - 2.0) < 0.3 and r2 > 0.9


def test_q_depth_units():
    from datetime import date, timedelta
    # 1 cfs constant over 1 sq mi for 40 years = 0.0283168 m3/s over 2.59e6 m2
    rec, d = [], date(1980, 10, 1)
    while d <= date(2020, 9, 30):
        rec.append((d, 1.0))
        d += timedelta(days=1)
    mm = b.q_depth_mm_per_year(rec, 1.0)
    assert abs(mm - 0.0283168 * 86400 * 365.25 / 2.58999e6 * 1000) < 0.01


def test_offline_run_records_result():
    flows = {s: b.st.load_snapshot(s) for s in b.SITES}
    clim = {s: b.load_climate(s) for s in b.SITES}
    if not all(flows.values()) or not all(clim.values()):
        pytest.skip("no committed snapshots")
    res = b.run(flows, clim)
    assert res["n_gauges"] >= 15 and "pass" in res
