"""Tests for the spring warmth vs melt timing check (spec 038)."""

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import numpy as np

_p = Path(__file__).parents[1] / "spring_warmth_melt_timing.py"
_s = importlib.util.spec_from_file_location("spring_warmth_melt_timing", _p)
sw = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sw)


def test_monthly_and_spring_need_full_months():
    times, vals, d = [], [], date(2001, 1, 1)
    while d.year == 2001:
        times.append(d.isoformat())
        vals.append(float(d.month))
        d += timedelta(days=1)
    m = sw.monthly_means(times, vals)
    assert m["2001-04"] == 4.0
    assert sw.spring_temp(m)[2001] == 4.0
    del m["2001-05"]
    assert 2001 not in sw.spring_temp(m)


def test_gauge_test_negative_vs_noise():
    rng = np.random.default_rng(0)
    yrs = range(1950, 1990)
    temp = {y: 5 + rng.normal(0, 1) for y in yrs}
    ct = {y: 220 - 6 * temp[y] + rng.normal(0, 2) for y in yrs}
    noise = {y: 220 + rng.normal(0, 10) for y in yrs}
    assert sw.gauge_test(ct, temp, 500)["meets"]
    assert not sw.gauge_test(noise, temp, 500)["meets"]
