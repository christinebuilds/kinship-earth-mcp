"""Spec 032: Hurst phenomenon check."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("hurst", ROOT / "canon/checks/hurst_phenomenon.py")
h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h)


def test_white_noise_near_half_and_below_bar():
    x = np.random.default_rng(1).normal(size=2000)
    H = h.dfa_hurst(x)
    assert abs(H - 0.5) < 0.08
    assert H < h.shuffle_bar(x, n=100)


def test_persistent_series_above_bar():
    rng = np.random.default_rng(2)
    x = np.zeros(2000)
    for i in range(1, 2000):           # strongly persistent AR(1)
        x[i] = 0.97 * x[i - 1] + rng.normal()
    H = h.dfa_hurst(x)
    assert H > 0.8 and H > h.shuffle_bar(x, n=100)


def test_offline_run():
    recs = {s: h.st.load_snapshot(s) for s in h.SITES}
    if not all(recs.values()):
        pytest.skip("no committed snapshots")
    h.N_SHUFFLE = 50   # keep the test quick; the committed result uses 1,000
    res = h.run(recs)
    assert res["n_gauges"] >= 15 and all(r["n_years"] >= 60 for r in res["per_gauge"].values())


def _ar1(phi, n, rng):
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    return x


def test_pooled_test_null_and_mild_persistence():
    rng = np.random.default_rng(5)
    noise = [rng.normal(size=100) for _ in range(19)]
    hs = [h.dfa_hurst(x) for x in noise]
    sh = [h.shuffled_hs(x, n=60, seed=i) for i, x in enumerate(noise)]
    assert h.pooled_test(hs, sh)["pass"] is False

    mild = [_ar1(0.4, 100, rng) for _ in range(19)]
    hs = [h.dfa_hurst(x) for x in mild]
    sh = [h.shuffled_hs(x, n=60, seed=i) for i, x in enumerate(mild)]
    bars = [np.percentile(s, 95) for s in sh]
    assert sum(a > b for a, b in zip(hs, bars)) < 19          # not every river clears its own bar
    assert h.pooled_test(hs, sh)["pass"] is True
