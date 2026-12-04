"""Spec 025: earlier snowmelt timing check."""

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("snowmelt_timing", ROOT / "canon/checks/snowmelt_timing.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)


def _year(wy, peak_day, base=0.0):
    start = date(wy - 1, 10, 1)
    n = (date(wy, 10, 1) - start).days
    return [(start + timedelta(days=i), (100.0 if i + 1 == peak_day else base)) for i in range(n)]


def test_ct_single_day():
    ct = st.center_of_timing(_year(2000, 200))
    assert ct == {2000: 200.0}


def test_water_year_boundary():
    assert st.water_year(date(2000, 9, 30)) == 2000
    assert st.water_year(date(2000, 10, 1)) == 2001
    assert st.day_of_water_year(date(2000, 10, 1)) == 1


def test_theil_sen_slope_and_outlier():
    rng = np.random.default_rng(3)
    x = np.arange(1950, 2025)
    y = 250 - 0.15 * (x - 1950) + rng.normal(0, 3, len(x))
    assert abs(st.theil_sen(x, y) + 0.15) < 0.05
    y[-1] = 2000  # one wild year
    assert abs(st.theil_sen(x, y) + 0.15) < 0.05


def test_short_years_dropped():
    rec = _year(2000, 150)[:300] + _year(2001, 150)
    assert set(st.center_of_timing(rec)) == {2001}


def test_offline_snapshot_and_ci():
    records = {s: st.load_snapshot(s) for s in st.SITES}
    if not all(records.values()):
        pytest.skip("no committed USGS snapshots")
    result = st.run(records)
    assert set(result["per_gauge"]) == set(st.SITES)
    spec = importlib.util.spec_from_file_location("canon_ci", ROOT / "tools/canon_ci.py")
    ci = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci)
    assert ci.ci_findings(ROOT / "canon/patterns") == []


def test_west_check_is_independent_and_runs_offline():
    spec = importlib.util.spec_from_file_location("west", ROOT / "canon/checks/snowmelt_timing_west.py")
    west = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(west)
    sierra = {"USGS-11264500", "USGS-11266500", "USGS-11237500", "USGS-11315000", "USGS-10336676"}
    assert not (set(west.SITES) & sierra)
    records = {s: st.load_snapshot(s) for s in west.SITES}
    if not all(records.values()):
        pytest.skip("no committed snapshots")
    assert len(west.run(records)["per_gauge"]) == 8
