"""Tests for the June 1 late-summer forecast check (spec 040)."""

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import numpy as np

_p = Path(__file__).parents[1] / "june_first_forecast.py"
_s = importlib.util.spec_from_file_location("june_first_forecast", _p)
jf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(jf)


def _year(wy, early, late, drop_days=0):
    rec, d = [], date(wy - 1, 10, 1)
    while d < date(wy, 10, 1):
        q = early if (d.month >= 10 or d.month <= 5) else late
        rec.append((d, q))
        d += timedelta(days=1)
    return rec[drop_days:]


def test_table_needs_oct_may_days():
    assert len(jf.table(_year(1960, 10, 2), {1960: 5.0})) == 1
    assert jf.table(_year(1960, 10, 2, drop_days=10), {1960: 5.0}) == []


def test_warmth_lowers_late_flow_is_detected():
    rng = np.random.default_rng(0)
    rec, spring = [], {}
    for wy in range(1950, 2021):
        v = rng.lognormal(3, 0.3)
        t = 5 + rng.normal(0, 1) + 0.02 * (wy - 1950)
        late = v * 0.1 * np.exp(-0.15 * (t - 5) + rng.normal(0, 0.05))
        rec += _year(wy, v, late)
        spring[wy] = t
    r = jf.evaluate(jf.table(rec, spring))
    assert r["meets"] and r["pct_per_degC"] < -5


def test_trend_only_gauge_does_not_meet_with_year():
    rng = np.random.default_rng(2)
    rec, spring = [], {}
    for wy in range(1950, 2021):
        v = rng.lognormal(3, 0.3)
        t = 5 + rng.normal(0, 1)
        late = v * 0.1 * np.exp(-0.01 * (wy - 1950) + rng.normal(0, 0.05))
        rec += _year(wy, v, late)
        spring[wy] = t
    r = jf.evaluate(jf.table(rec, spring), with_year=True)
    assert not r["meets"]


def _drifting(seed, warmth_effect):
    rng = np.random.default_rng(seed)
    rec, spring = [], {}
    for wy in range(1950, 2021):
        v = rng.lognormal(3, 0.3)
        t = 5 + rng.normal(0, 1) + 0.03 * (wy - 1950)
        late = v * 0.1 * np.exp(-0.01 * (wy - 1950) - warmth_effect * (t - 5) + rng.normal(0, 0.05))
        rec += _year(wy, v, late)
        spring[wy] = t
    return jf.table(rec, spring)


def test_rolling_detects_warmth_not_drift_alone():
    assert jf.evaluate_rolling(_drifting(3, 0.15))["meets"]
    assert not jf.evaluate_rolling(_drifting(4, 0.0))["meets"]
