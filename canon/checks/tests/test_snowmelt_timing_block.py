"""Spec 034: moving-block bootstrap for trend intervals."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("stb", ROOT / "canon/checks/snowmelt_timing_block.py")
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)


def _width(ci):
    return ci[1] - ci[0]


def test_persistent_residuals_widen_interval():
    rng = np.random.default_rng(0)
    x = np.arange(1950, 2026, dtype=float)
    e = np.zeros(len(x))
    for i in range(1, len(x)):
        e[i] = 0.8 * e[i - 1] + rng.normal()
    y = -0.1 * x + 3 * e
    assert _width(b.block_bootstrap_ci(x, y, 5, n_boot=300)) > 1.3 * _width(b.block_bootstrap_ci(x, y, 1, n_boot=300))


def test_independent_residuals_similar_width():
    rng = np.random.default_rng(1)
    x = np.arange(1950, 2026, dtype=float)
    y = -0.1 * x + rng.normal(0, 3, len(x))
    ratio = _width(b.block_bootstrap_ci(x, y, 5, n_boot=300)) / _width(b.block_bootstrap_ci(x, y, 1, n_boot=300))
    assert 0.7 < ratio < 1.3


def test_offline_run():
    recs = {s: b.st.load_snapshot(s) for s in b.SITES}
    if not all(recs.values()):
        pytest.skip("no committed snapshots")
    b.N_BOOT = 50
    assert b.run(recs)["n_gauges"] == 13
