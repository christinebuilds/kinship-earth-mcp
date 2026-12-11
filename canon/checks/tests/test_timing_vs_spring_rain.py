"""Spec 030: does timing add beyond spring rain?"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("tvsr", ROOT / "canon/checks/timing_vs_spring_rain.py")
t = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t)


def _rows(ct_effect, rain_effect, ct_from_rain=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for wy in range(1950, 2026):
        vol = float(np.exp(rng.normal(10, 0.4)))
        rain = float(np.exp(rng.normal(5, 0.5)))
        ct = 220 + ct_from_rain * (np.log(rain) - 5) * 10 + rng.normal(0, 8)
        late = np.exp(-5 + 0.9 * np.log(vol) + rain_effect * np.log(rain) + ct_effect * ct + rng.normal(0, 0.1))
        rows.append({"wy": wy, "ct": float(ct), "volume": vol, "augsep": float(late), "spring_rain": rain})
    return rows


def test_timing_beyond_rain_is_found():
    r = t.evaluate(_rows(ct_effect=0.02, rain_effect=0.3))
    assert r["ct_adds"] and r["improvement_pct"] > 15


def test_timing_redundant_with_rain_is_not_claimed():
    # CT is driven by rain and has no effect of its own.
    r = t.evaluate(_rows(ct_effect=0.0, rain_effect=0.5, ct_from_rain=1.0, seed=2))
    assert abs(r["improvement_pct"]) < 5


def test_spring_rain_window():
    rain = {f"2000-{m:02d}-{d:02d}": 1.0 for m in range(1, 13) for d in range(1, 29)}
    rain.update({f"2000-{m:02d}-{d:02d}": 1.0 for m in (4, 5, 6) for d in (29, 30)})
    assert t.spring_rain_by_wy(rain) == {2000: 90.0}


def test_offline_run():
    flows = {s: t.link.st.load_snapshot(s) for s in t.SITES}
    rain = {s: t.load_rain(s) for s in t.SITES}
    if not all(flows.values()) or not all(rain.values()):
        pytest.skip("no committed snapshots")
    assert len(t.run(flows, rain)["per_gauge"]) == 6
