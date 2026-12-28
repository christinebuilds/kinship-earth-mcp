"""Tests for the river Taylor's law check (spec 039)."""

import importlib.util
from pathlib import Path

import numpy as np

_p = Path(__file__).parents[1] / "taylors_law_rivers.py"
_s = importlib.util.spec_from_file_location("taylors_law_rivers", _p)
tl = importlib.util.module_from_spec(_s)
_s.loader.exec_module(tl)


def test_fit_recovers_exponent():
    rng = np.random.default_rng(0)
    m = np.logspace(1, 4, 21)
    v = 0.5 * m ** 1.5 * np.exp(rng.normal(0, 0.1, 21))
    f = tl.fit(m, v, 300)
    assert abs(f["b"] - 1.5) < 0.1 and f["b_ci95"][0] >= 1 and f["b_ci95"][1] <= 2 and f["r2"] > 0.9


def test_constant_variance_fails_bounds():
    rng = np.random.default_rng(1)
    m = np.logspace(1, 4, 21)
    v = 100 * np.exp(rng.normal(0, 0.1, 21))
    f = tl.fit(m, v, 300)
    assert f["b_ci95"][0] < 1
