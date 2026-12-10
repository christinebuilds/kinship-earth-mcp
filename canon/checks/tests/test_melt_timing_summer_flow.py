"""Spec 026: earlier melt -> lower late-summer flow, tested out of sample."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("mtsf", ROOT / "canon/checks/melt_timing_summer_flow.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def _rows(link: float, seed=0, years=range(1950, 2026)):
    rng = np.random.default_rng(seed)
    rows = []
    for wy in years:
        vol = float(np.exp(rng.normal(10, 0.4)))
        ct = float(rng.normal(220, 12))
        late = np.exp(-5 + 0.9 * np.log(vol) + link * ct + rng.normal(0, 0.1))
        rows.append({"wy": wy, "ct": ct, "volume": vol, "augsep": float(late)})
    return rows


def test_link_present_is_found_out_of_sample():
    r = m.evaluate(_rows(link=0.02))
    assert r["ct_coef_positive"] and r["b_beats_a"] and r["improvement_pct"] > 20


def test_link_absent_is_not_claimed():
    r = m.evaluate(_rows(link=0.0, seed=1))
    assert abs(r["improvement_pct"]) < 5   # adding CT does not help beyond noise


def test_split_is_disjoint():
    r = m.evaluate(_rows(link=0.01))
    assert r["train_years"][1] <= m.SPLIT_WY < r["test_years"][0]
    assert r["n_train"] + r["n_test"] == len(range(1950, 2026))


def test_offline_run_and_canon_ci():
    records = {s: m.st.load_snapshot(s) for s in m.st.SITES}
    if not all(records.values()):
        pytest.skip("no committed USGS snapshots")
    assert set(m.run(records)["per_gauge"]) == set(m.st.SITES)
    spec = importlib.util.spec_from_file_location("canon_ci", ROOT / "tools/canon_ci.py")
    ci = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci)
    assert ci.ci_findings(ROOT / "canon/patterns") == []


def test_west_link_check_runs_offline():
    spec = importlib.util.spec_from_file_location("mtsf_west", ROOT / "canon/checks/melt_timing_summer_flow_west.py")
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    records = {s: m.st.load_snapshot(s) for s in w.west.SITES}
    if not all(records.values()):
        pytest.skip("no committed snapshots")
    res = w.run(records)
    assert set(res["per_gauge"]) == set(w.west.SITES) and len(res["per_gauge"]) == 8


def test_rainsnow_link_check_runs_offline():
    spec = importlib.util.spec_from_file_location("mtsf_rs", ROOT / "canon/checks/melt_timing_summer_flow_rainsnow.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    records = {s: m.st.load_snapshot(s) for s in rs.SITES}
    if not all(records.values()):
        pytest.skip("no committed snapshots")
    res = rs.run(records)
    assert set(res["per_gauge"]) == set(rs.SITES) and len(res["per_gauge"]) == 6
