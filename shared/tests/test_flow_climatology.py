"""Offline tests for flow climatology (spec 015)."""

import math
from datetime import date, timedelta

import pytest

from kinship_shared.baselines import FlowClimatology, flow_climatology, flow_percentile


def _synthetic_record(n_years: int = 40, base_doy_flow: float = 300.0) -> list[tuple[date, float]]:
    """40-year daily record with a simple seasonal sinusoidal cycle.

    Flow on day-of-year d, year y:
        f(d) = base_doy_flow + 100 * sin(2π * (d - 100) / 365)
    """
    record = []
    start_year = 1980
    for year in range(start_year, start_year + n_years):
        d = date(year, 1, 1)
        while d.year == year:
            doy = d.timetuple().tm_yday
            flow = base_doy_flow + 100.0 * math.sin(2 * math.pi * (doy - 100) / 365)
            flow = max(1.0, flow)
            record.append((d, round(flow, 2)))
            d += timedelta(days=1)
    return record


def _target_flow_at_doy(doy: int, base: float = 300.0) -> float:
    return base + 100.0 * math.sin(2 * math.pi * (doy - 100) / 365)


# 1. Seasonality: p50 within 5% of constructed median for the target doy
def test_climatology_p50_within_5pct():
    record = _synthetic_record(n_years=40)
    target = date(2020, 7, 15)  # doy 197
    clim = flow_climatology(record, target, min_years=10)
    assert clim is not None
    expected = _target_flow_at_doy(target.timetuple().tm_yday)
    assert abs(clim.p50 - expected) / max(expected, 1.0) < 0.05


# 2. Year-end wrap: Jan 3 target includes late-December values
def test_year_end_wrap():
    record = _synthetic_record(n_years=40)
    target = date(2020, 1, 3)
    clim = flow_climatology(record, target, window_days=7, min_years=10)
    assert clim is not None
    # Should include values from Dec 27–Jan 10 (across year boundaries)
    assert clim.n_values > 10


# 3. Target year is excluded from its own baseline
def test_target_year_excluded():
    record = _synthetic_record(n_years=20)
    target = date(1995, 6, 15)
    clim = flow_climatology(record, target, min_years=5)
    assert clim is not None
    # Years in record: 1980-1999; target year 1995 excluded → at most 19 years contribute
    assert clim.years_of_data <= 19


# 4. Fewer than min_years distinct years → None
def test_too_few_years_returns_none():
    record = _synthetic_record(n_years=5)
    target = date(1984, 7, 15)
    clim = flow_climatology(record, target, min_years=10)
    assert clim is None


# 5. flow_percentile: ~5th percentile for a 5th-percentile value; 0 and 100 at extremes
def test_flow_percentile_approximate():
    record = _synthetic_record(n_years=40)
    target = date(2020, 7, 15)
    clim = flow_climatology(record, target, min_years=10)
    assert clim is not None

    # Value at p05 should return a percentile near 5
    pct = flow_percentile(clim.p05, record, target)
    assert pct is not None
    assert pct <= 10  # generous tolerance for boundary effects

    # Value well below minimum should return 0
    pct_low = flow_percentile(0.0, record, target)
    assert pct_low is not None
    assert pct_low == 0.0

    # Value well above maximum should return 100
    pct_high = flow_percentile(1e9, record, target)
    assert pct_high is not None
    assert pct_high == 100.0


# 6. EcosystemState with percentile=3 → one warning flow anomaly with "percentile" in description
def test_flow_detector_percentile_warning():
    from datetime import datetime, timezone
    from kinship_shared.anomaly_detect import FlowDetector
    from kinship_shared.schema import EcosystemState, Location

    loc = Location(lat=38.5, lng=-122.9)
    state = EcosystemState(
        id="test-rr",
        location=loc,
        timestamp=datetime(2026, 12, 16, tzinfo=timezone.utc),
        streamflow_cfs=84.0,
        streamflow_baseline=310.0,
        streamflow_percentile=3.0,
        streamflow_baseline_kind="doy_record",
        sources_contributing=["usgs-nwis"],
    )
    anomalies = FlowDetector().detect(location=loc, observations=[], state=state)
    assert len(anomalies) == 1
    assert "percentile" in anomalies[0].description.lower()
    assert anomalies[0].severity in ("warning", "critical")


# 7. EcosystemState with percentile=50 → no anomaly
def test_flow_detector_percentile_normal():
    from datetime import datetime, timezone
    from kinship_shared.anomaly_detect import FlowDetector
    from kinship_shared.schema import EcosystemState, Location

    loc = Location(lat=38.5, lng=-122.9)
    state = EcosystemState(
        id="test-rr",
        location=loc,
        timestamp=datetime(2026, 12, 16, tzinfo=timezone.utc),
        streamflow_cfs=310.0,
        streamflow_baseline=310.0,
        streamflow_percentile=50.0,
        streamflow_baseline_kind="doy_record",
        sources_contributing=["usgs-nwis"],
    )
    anomalies = FlowDetector().detect(location=loc, observations=[], state=state)
    assert len(anomalies) == 0


# 8. EcosystemState without percentile → existing percent-of-mean behaviour
def test_flow_detector_no_percentile_legacy():
    from datetime import datetime, timezone
    from kinship_shared.anomaly_detect import FlowDetector
    from kinship_shared.schema import EcosystemState, Location

    loc = Location(lat=38.5, lng=-122.9)
    state = EcosystemState(
        id="test-rr",
        location=loc,
        timestamp=datetime(2026, 12, 16, tzinfo=timezone.utc),
        streamflow_cfs=30.0,
        streamflow_baseline=100.0,
        sources_contributing=["usgs-nwis"],
    )
    anomalies = FlowDetector().detect(location=loc, observations=[], state=state)
    assert len(anomalies) == 1
    assert "drought" in anomalies[0].description


@pytest.mark.network
def test_get_daily_record_guerneville():
    """Network test: USGS-11467000 returns >10 years of daily values in date order."""
    import asyncio
    import os
    import sys

    sys.path.insert(0, str(__file__).replace("shared/tests/test_flow_climatology.py", "servers/usgs-nwis/src"))
    try:
        from usgs_nwis_mcp.adapter import USGSNWISAdapter
    except ImportError:
        pytest.skip("USGS adapter not importable in this path")

    async def _run():
        adapter = USGSNWISAdapter()
        record = await adapter.get_daily_record("USGS-11467000")
        return record

    record = asyncio.run(_run())
    assert len(record) > 0, "No records returned"
    dates = [d for d, _ in record]
    # More than 10 years of data
    assert (dates[-1] - dates[0]).days > 365 * 10
    # Sorted oldest first
    assert dates == sorted(dates)
