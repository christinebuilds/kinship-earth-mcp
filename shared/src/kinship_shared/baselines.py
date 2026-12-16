"""
Baseline computation for ecosystem monitoring.

Computes historical normals from ERA5 (climate) and USGS NWIS (hydrology)
to establish what 'normal' looks like for a location at a given time of year.
Baselines are the reference against which anomalies are detected.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Optional

from pydantic import BaseModel, Field


class BaselineValues(BaseModel):
    """Historical normal values for a location at a specific day-of-year."""

    location_id: str = Field(description="e.g. 'location:41.50_-70.70'")
    day_of_year: int = Field(ge=1, le=366)
    years_of_data: int = Field(default=0)

    temp_mean_c: Optional[float] = None
    temp_std_c: Optional[float] = None
    precip_mean_mm: Optional[float] = None
    precip_std_mm: Optional[float] = None
    temp_trend_c_per_decade: Optional[float] = None
    baseline_period: Optional[str] = None

    streamflow_mean_cfs: Optional[float] = None
    streamflow_std_cfs: Optional[float] = None

    species_richness_mean: Optional[int] = None
    ndvi_mean: Optional[float] = None
    ndvi_std: Optional[float] = None


class FlowClimatology(BaseModel):
    """Day-of-year flow distribution for a single USGS gauge."""

    site_id: str
    day_of_year: int
    window_days: int = 7
    years_of_data: int
    n_values: int
    p05: float
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    p95: float
    record_start: date
    record_end: date


def flow_climatology(
    record: list[tuple[date, float]],
    target: date,
    window_days: int = 7,
    min_years: int = 10,
) -> FlowClimatology | None:
    """Compute day-of-year flow distribution from a full daily record.

    Uses all values within ±window_days of target's day-of-year across all
    years, excluding the target year itself. Returns None if fewer than
    min_years distinct years contribute.
    """
    if not record:
        return None

    target_doy = target.timetuple().tm_yday
    target_year = target.year

    values: list[float] = []
    years_seen: set[int] = set()

    for obs_date, flow in record:
        if obs_date.year == target_year:
            continue
        obs_doy = obs_date.timetuple().tm_yday
        # Handle year-end wrap: compare with both original and shifted doy
        diff = abs(obs_doy - target_doy)
        # Wrap around 365-day year
        diff = min(diff, 366 - diff)
        if diff <= window_days:
            values.append(flow)
            years_seen.add(obs_date.year)

    if len(years_seen) < min_years:
        return None

    sorted_vals = sorted(values)
    n = len(sorted_vals)

    def _percentile(p: float) -> float:
        # Empirical CDF, linear interpolation
        if n == 1:
            return sorted_vals[0]
        idx = p / 100.0 * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])

    all_dates = [d for d, _ in record]
    return FlowClimatology(
        site_id="",
        day_of_year=target_doy,
        window_days=window_days,
        years_of_data=len(years_seen),
        n_values=n,
        p05=round(_percentile(5), 3),
        p10=round(_percentile(10), 3),
        p25=round(_percentile(25), 3),
        p50=round(_percentile(50), 3),
        p75=round(_percentile(75), 3),
        p90=round(_percentile(90), 3),
        p95=round(_percentile(95), 3),
        record_start=min(all_dates),
        record_end=max(all_dates),
    )


def flow_percentile(
    value: float,
    record: list[tuple[date, float]],
    target: date,
    window_days: int = 7,
) -> float | None:
    """Return the empirical percentile (0–100) of value in the day-of-year record.

    Uses all years including the target year for context matching.
    Returns None if the window has no values.
    """
    target_doy = target.timetuple().tm_yday
    values: list[float] = []
    for obs_date, flow in record:
        obs_doy = obs_date.timetuple().tm_yday
        diff = abs(obs_doy - target_doy)
        diff = min(diff, 366 - diff)
        if diff <= window_days:
            values.append(flow)

    if not values:
        return None

    sorted_vals = sorted(values)
    n = len(sorted_vals)
    below = sum(1 for v in sorted_vals if v < value)
    equal = sum(1 for v in sorted_vals if v == value)
    # Empirical percentile: fraction of values strictly below + half of ties
    pct = (below + 0.5 * equal) / n * 100.0
    return round(max(0.0, min(100.0, pct)), 1)


def compute_deviation(current: float, baseline_mean: float, baseline_std: float) -> float:
    """Compute z-score deviation from baseline. Capped at +/-3."""
    if baseline_std is None or baseline_std < 1e-6:
        diff = current - baseline_mean
        return max(-3.0, min(3.0, diff / max(abs(baseline_mean), 1e-6) * 3.0))
    return max(-3.0, min(3.0, (current - baseline_mean) / baseline_std))


def compute_health_score(deviations: list[float]) -> float:
    """Compute ecosystem health score (0-100) from deviations.

    100 = all signals at baseline. RMS-scaled so 2-sigma = score 50.
    """
    if not deviations:
        return 50.0
    rms = math.sqrt(sum(d * d for d in deviations) / len(deviations))
    score = max(0.0, min(100.0, 100.0 * (1.0 - rms / 4.0)))
    return round(score, 1)


def classify_trend(health_scores: list[float]) -> str:
    """Classify trend from recent health scores (most recent last)."""
    if len(health_scores) < 3:
        return "stable"
    recent = health_scores[-3:]
    slope = (recent[-1] - recent[0]) / 2.0

    if recent[-1] < 25:
        return "critical"
    elif slope > 3.0:
        return "improving"
    elif slope < -3.0:
        return "declining"
    return "stable"


async def compute_baselines_from_era5(
    era5_adapter,
    lat: float,
    lng: float,
    target_date: datetime,
    years_back: int = 30,
) -> BaselineValues:
    """Compute climate baselines from ERA5 historical data (default: 30-year normals)."""
    doy = target_date.timetuple().tm_yday
    location_id = f"location:{lat:.2f}_{lng:.2f}"

    # Fetch the full multi-year window in one call; slice by day-of-year after
    first_year = target_date.year - years_back
    last_year = target_date.year - 1
    start_dt = datetime(first_year, 1, 1) - timedelta(days=7)
    end_dt = datetime(last_year, 12, 31) + timedelta(days=7)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    # Per-year window means for trend calculation
    year_temp_means: list[tuple[int, float]] = []
    temps: list[float] = []
    precips: list[float] = []

    try:
        era5_data = await era5_adapter.get_daily(lat=lat, lng=lng, start_date=start_str, end_date=end_str)
        daily = era5_data.get("daily", {})
        time_series = daily.get("time", [])
        temp_series = daily.get("temperature_2m_mean", [])
        precip_series = daily.get("precipitation_sum", [])

        # Slice to ±7 days of target doy across all years
        year_temps: dict[int, list[float]] = {}
        for i, t_str in enumerate(time_series):
            try:
                obs_date = datetime.strptime(t_str, "%Y-%m-%d")
            except (ValueError, TypeError):
                continue
            obs_doy = obs_date.timetuple().tm_yday
            diff = abs(obs_doy - doy)
            diff = min(diff, 366 - diff)
            if diff <= 7:
                yr = obs_date.year
                if i < len(temp_series) and temp_series[i] is not None:
                    temps.append(temp_series[i])
                    year_temps.setdefault(yr, []).append(temp_series[i])
                if i < len(precip_series) and precip_series[i] is not None:
                    precips.append(precip_series[i])

        for yr, yr_vals in sorted(year_temps.items()):
            year_temp_means.append((yr, sum(yr_vals) / len(yr_vals)))

    except Exception:
        # Fall back to per-year calls if multi-year range is refused
        for year_offset in range(1, years_back + 1):
            year = target_date.year - year_offset
            center = datetime(year, 1, 1) + timedelta(days=doy - 1)
            start = (center - timedelta(days=7)).strftime("%Y-%m-%d")
            end = (center + timedelta(days=7)).strftime("%Y-%m-%d")
            try:
                era5_data = await era5_adapter.get_daily(lat=lat, lng=lng, start_date=start, end_date=end)
                daily = era5_data.get("daily", {})
                yr_temps = [v for v in daily.get("temperature_2m_mean", []) if v is not None]
                if yr_temps:
                    temps.extend(yr_temps)
                    year_temp_means.append((year, sum(yr_temps) / len(yr_temps)))
                precips.extend([v for v in daily.get("precipitation_sum", []) if v is not None])
            except Exception:
                continue

    baseline = BaselineValues(
        location_id=location_id,
        day_of_year=doy,
        years_of_data=years_back,
        baseline_period=f"{first_year}–{last_year}",
    )

    if temps:
        baseline.temp_mean_c = round(sum(temps) / len(temps), 2)
        if len(temps) > 1:
            mean = baseline.temp_mean_c
            baseline.temp_std_c = round(math.sqrt(sum((t - mean) ** 2 for t in temps) / (len(temps) - 1)), 2)

    if len(year_temp_means) >= 2:
        # OLS slope of yearly window means → trend per decade
        xs = [yr for yr, _ in year_temp_means]
        ys = [m for _, m in year_temp_means]
        n = len(xs)
        x_mean = sum(xs) / n
        y_mean = sum(ys) / n
        num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
        den = sum((x - x_mean) ** 2 for x in xs)
        if den > 0:
            slope_per_year = num / den
            baseline.temp_trend_c_per_decade = round(slope_per_year * 10, 3)

    if precips:
        baseline.precip_mean_mm = round(sum(precips) / len(precips), 2)
        if len(precips) > 1:
            mean = baseline.precip_mean_mm
            baseline.precip_std_mm = round(math.sqrt(sum((p - mean) ** 2 for p in precips) / (len(precips) - 1)), 2)

    return baseline


async def compute_baselines_from_usgs(
    usgs_adapter,
    lat: float,
    lng: float,
    target_date: datetime,
    radius_km: float = 50.0,
    min_years: int = 10,
    current_flow: float | None = None,
) -> dict:
    """Compute streamflow baselines from the nearest USGS gauge with enough history.

    Returns a dict with streamflow_mean_cfs (day-of-year median), streamflow_std_cfs
    (IQR-based), site_id, baseline_kind, and optionally streamflow_percentile and
    climatology. Returns {"baseline_kind": "insufficient_record"} if no gauge qualifies.
    """
    from .schema import SearchParams

    target_as_date = target_date.date() if hasattr(target_date, "date") else target_date

    # Discover nearby site IDs via a short recent-data search
    end = target_date.strftime("%Y-%m-%d")
    start = (target_date - timedelta(days=7)).strftime("%Y-%m-%d")
    site_ids_seen: list[str] = []
    try:
        recent_obs = await usgs_adapter.search(
            SearchParams(lat=lat, lng=lng, radius_km=radius_km, start_date=start, end_date=end, limit=20)
        )
        for obs in recent_obs:
            sid = obs.location.site_id
            if sid:
                canonical = sid if sid.startswith("USGS-") else f"USGS-{sid}"
                if canonical not in site_ids_seen:
                    site_ids_seen.append(canonical)
    except Exception:
        pass

    if not site_ids_seen:
        return {"baseline_kind": "insufficient_record"}

    # Try each site (nearest first) until one has enough history
    for site_id in site_ids_seen[:5]:
        try:
            record = await usgs_adapter.get_daily_record(site_id)
        except Exception:
            continue

        if not record:
            continue

        clim = flow_climatology(record, target_as_date, min_years=min_years)
        if clim is None:
            continue

        clim.site_id = site_id

        # Backward-compat keys: mean = p50, std = IQR/1.349 (normal-equivalent)
        result: dict = {
            "streamflow_mean_cfs": clim.p50,
            "streamflow_std_cfs": round((clim.p75 - clim.p25) / 1.349, 3),
            "site_id": site_id,
            "baseline_kind": "doy_record",
            "climatology": clim.model_dump(),
        }

        if current_flow is not None:
            pct = flow_percentile(current_flow, record, target_as_date)
            if pct is not None:
                result["streamflow_percentile"] = pct

        return result

    return {"baseline_kind": "insufficient_record"}
