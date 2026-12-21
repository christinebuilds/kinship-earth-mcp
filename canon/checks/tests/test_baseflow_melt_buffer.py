"""Tests for the baseflow-buffers-melt check (spec 036)."""

import importlib.util
from pathlib import Path

import numpy as np

_p = Path(__file__).parents[1] / "baseflow_melt_buffer.py"
_s = importlib.util.spec_from_file_location("baseflow_melt_buffer", _p)
bm = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bm)


def test_permutation_p_strong_vs_noise():
    rng = np.random.default_rng(0)
    x = np.linspace(0.3, 0.8, 20)
    assert bm.perm_p_negative(x, -x + rng.normal(0, 0.02, 20), n=500) < 0.01
    assert bm.perm_p_negative(x, rng.normal(0, 1, 20), n=500) > 0.05


def test_join_first_file_wins_and_needs_bfi():
    a = {"per_gauge": {"G1": {"name": "one", "ct_coef_per_10_days": 0.1}}}
    b = {"per_gauge": {"G1": {"name": "one", "ct_coef_per_10_days": 0.9},
                       "G2": {"name": "two", "ct_coef_per_10_days": 0.2}}}
    bfi = {"per_gauge": {"G1": {"mean_bfi": 0.5}}}
    j = bm.join([a, b], bfi)
    assert list(j) == ["G1"] and j["G1"]["sensitivity"] == 0.1
