"""Tests for the baseflow index check (spec 035)."""

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import numpy as np

_p = Path(__file__).parents[1] / "baseflow_index.py"
_s = importlib.util.spec_from_file_location("baseflow_index", _p)
bi = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bi)


def test_filter_bounds_and_constant_flow():
    rng = np.random.default_rng(1)
    q = 10 + rng.gamma(0.5, 20, 400)
    b = bi.lyne_hollick(q)
    assert np.all(b >= 0) and np.all(b <= q + 1e-9)
    assert np.allclose(bi.lyne_hollick(np.full(100, 5.0)), 5.0)


def test_icc_separated_vs_noise():
    rng = np.random.default_rng(2)
    sep = [list(m + rng.normal(0, 0.02, 40)) for m in (0.2, 0.4, 0.6, 0.8)]
    noise = [list(0.5 + rng.normal(0, 0.05, 40)) for _ in range(4)]
    assert bi.icc1(sep) > 0.9
    assert bi.icc1(noise) < 0.2


def _gauge(base, years, rng):
    rec, d = [], date(1950, 10, 1)
    for _ in range(365 * years):
        storm = rng.gamma(0.3, 30) if rng.random() < 0.1 else 0.0
        rec.append((d, base + storm))
        d += timedelta(days=1)
    return rec


def test_offline_run_passes_on_distinct_gauges():
    rng = np.random.default_rng(3)
    recs = {f"G{i}": _gauge(b, 32, rng) for i, b in enumerate((0.5, 3, 10, 30))}
    r = bi.run(recs)
    assert r["n_gauges"] == 4
    assert r["icc"] > 0.6 and r["split_half_spearman"] >= 0.8 and r["pass"]
