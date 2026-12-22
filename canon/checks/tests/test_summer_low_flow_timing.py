"""Tests for the summer low-point timing check (spec 037)."""

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import numpy as np

_p = Path(__file__).parents[1] / "summer_low_flow_timing.py"
_s = importlib.util.spec_from_file_location("summer_low_flow_timing", _p)
sl = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sl)


def test_low_point_found_mid_window():
    rec, d = [], date(2001, 1, 1)
    while d.year == 2001:
        rec.append((d, abs((d - date(2001, 9, 10)).days) + 1.0))
        d += timedelta(days=1)
    assert sl.low_point_dates(rec)[2001] == date(2001, 9, 10).timetuple().tm_yday


def test_gauge_test_tracks_vs_noise():
    rng = np.random.default_rng(0)
    yrs = range(1950, 1990)
    ct = {y: 200 + rng.normal(0, 10) for y in yrs}
    tracks = {y: int(150 + ct[y] / 2 + rng.normal(0, 2)) for y in yrs}
    noise = {y: int(250 + rng.normal(0, 20)) for y in yrs}
    assert sl.gauge_test(ct, tracks, 500)["meets"]
    assert not sl.gauge_test(ct, noise, 500)["meets"]
