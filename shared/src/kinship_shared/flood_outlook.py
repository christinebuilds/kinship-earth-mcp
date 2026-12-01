"""
Neighborhood flood outlook: pure logic (spec 023, offline half).

Turns an hourly rain series, a tide series and a flood-zone layer into a
plain outlook for one point. Data fetching lives elsewhere
(``flood_sources.py``, built when the hosts are reachable); everything here
runs on fixtures.

Street flooding follows short-window intensity, not weekly totals, so the
rule works on 3-hour sums. The threshold is a stated starting point to be
scored (``tools/flood_scorecard.py``), not a claim.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Optional

from pydantic import BaseModel, Field

NOT_OFFICIAL = "Not an official flood warning; check the National Weather Service and your city."
DEFAULT_INTENSITY_MM_3H = 12.7  # 0.5 in over 3 hours


class RainWindow(BaseModel):
    start: datetime
    end: datetime
    total_mm: float
    max_1h_mm: float
    max_3h_mm: float
    high_tide_overlap: Optional[bool] = None  # None when no tide station


class TideSeries(BaseModel):
    station_id: str
    highs: list[tuple[datetime, float]] = Field(description="Predicted high tides (time, height ft)")
    mhhw_ft: float = Field(description="Mean higher high water at the station, same datum")


class FloodZoneResult(BaseModel):
    known_layer: bool
    in_zone: Optional[bool] = None
    layer: Optional[str] = None
    layer_updated: Optional[str] = None


class FloodOutlook(BaseModel):
    lat: float
    lon: float
    days: int
    total_mm: float
    windows: list[RainWindow]
    peak: Optional[RainWindow] = None
    flood_zone: FloodZoneResult
    rule_fires: Optional[bool] = None
    rule: str
    summary: str
    sources: list[dict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Rain windows
# --------------------------------------------------------------------------

def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def rain_windows(rain: list[tuple[datetime, float]], hours: int = 6,
                 tides: Optional[TideSeries] = None) -> list[RainWindow]:
    """Group an hourly series (time = start of the hour, mm) into fixed
    windows aligned to 00/06/12/18 UTC. ``max_3h_mm`` is the largest
    3-hour running sum that ends inside the window (it may start in the
    previous window, because a storm does not respect window edges)."""
    series = sorted((_utc(t), max(0.0, float(v or 0.0))) for t, v in rain)
    if not series:
        return []
    by_hour = dict(series)
    out: list[RainWindow] = []
    first = series[0][0]
    start = first.replace(hour=first.hour - first.hour % hours, minute=0, second=0, microsecond=0)
    last = series[-1][0]
    while start <= last:
        end = start + timedelta(hours=hours)
        hrs = [start + timedelta(hours=k) for k in range(hours)]
        vals = [by_hour.get(h, 0.0) for h in hrs]
        three = [sum(by_hour.get(h - timedelta(hours=j), 0.0) for j in range(3)) for h in hrs]
        out.append(RainWindow(
            start=start, end=end, total_mm=round(sum(vals), 2),
            max_1h_mm=round(max(vals), 2), max_3h_mm=round(max(three), 2),
            high_tide_overlap=high_tide_overlap(start, end, tides) if tides else None,
        ))
        start = end
    return out


def high_tide_overlap(start: datetime, end: datetime, tides: TideSeries,
                      margin_hours: float = 2.0) -> bool:
    """True when a predicted high above MHHW falls within ``margin_hours``
    of any hour of the window."""
    m = timedelta(hours=margin_hours)
    return any(h >= tides.mhhw_ft and start - m <= _utc(t) <= end + m for t, h in tides.highs)


# --------------------------------------------------------------------------
# Flood zone (stdlib point-in-polygon, GeoJSON lon/lat order)
# --------------------------------------------------------------------------

def _in_ring(lon: float, lat: float, ring: list) -> bool:
    inside = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i][0], ring[i][1]
        x2, y2 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
        if (y1 > lat) != (y2 > lat):
            x_at = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < x_at:
                inside = not inside
    return inside


def point_in_geometry(lat: float, lon: float, geometry: dict) -> bool:
    """Polygon or MultiPolygon, holes respected (ray casting)."""
    kind = geometry.get("type")
    polys = [geometry["coordinates"]] if kind == "Polygon" else \
        geometry["coordinates"] if kind == "MultiPolygon" else []
    for rings in polys:
        if rings and _in_ring(lon, lat, rings[0]) and not any(_in_ring(lon, lat, h) for h in rings[1:]):
            return True
    return False


def zone_of(lat: float, lon: float, features: Iterable[dict]) -> Optional[dict]:
    for f in features:
        geom = f.get("geometry")
        if geom and point_in_geometry(lat, lon, geom):
            return f
    return None


def flood_zone_result(lat: float, lon: float, features: Optional[list[dict]],
                      layer: str = "", layer_updated: Optional[str] = None) -> FloodZoneResult:
    """``features=None`` means no open layer covers this place: never guess."""
    if features is None:
        return FloodZoneResult(known_layer=False)
    return FloodZoneResult(known_layer=True, in_zone=zone_of(lat, lon, features) is not None,
                           layer=layer or None, layer_updated=layer_updated)


# --------------------------------------------------------------------------
# The rule and the outlook
# --------------------------------------------------------------------------

def _fmt_in(mm: float) -> str:
    return f"{mm / 25.4:.1f} in"


def build_outlook(lat: float, lon: float, rain: list[tuple[datetime, float]],
                  tides: Optional[TideSeries], zone: FloodZoneResult, days: int = 7,
                  intensity_mm_3h: float = DEFAULT_INTENSITY_MM_3H,
                  sources: Optional[list[dict]] = None) -> FloodOutlook:
    windows = rain_windows(rain, tides=tides)
    total = round(sum(w.total_mm for w in windows), 2)
    peak = max(windows, key=lambda w: (w.max_3h_mm, w.total_mm)) if windows else None
    rule = (f"Fires when the point is in a mapped flood zone and some 3-hour stretch brings "
            f"at least {intensity_mm_3h:g} mm ({_fmt_in(intensity_mm_3h)}). A starting threshold to be "
            f"scored, not a tested claim.")
    notes = [NOT_OFFICIAL]
    if not zone.known_layer:
        fires = None
        notes.append("No open flood-zone map covers this place, so the rule cannot be applied here.")
    elif not windows:
        fires = None
        notes.append("No rain forecast was available.")
    else:
        fires = bool(zone.in_zone and peak and peak.max_3h_mm >= intensity_mm_3h)
    if tides is None:
        notes.append("No tide station within range; tide overlap not assessed.")

    if peak is None or peak.total_mm == 0:
        summary = "No rain in the forecast window."
    else:
        when = peak.start.strftime("%a %d %b, %H:%M UTC")
        tide_bit = (" during high tide" if peak.high_tide_overlap else
                    "" if peak.high_tide_overlap is None else ", not at high tide")
        summary = f"Heaviest rain around {when}: about {_fmt_in(peak.max_3h_mm)} in 3 hours{tide_bit}."
        if zone.known_layer:
            summary += (" This spot is in the mapped flood zone, so street flooding is possible."
                        if zone.in_zone else " This spot is outside the mapped flood zone.")
    return FloodOutlook(lat=lat, lon=lon, days=days, total_mm=total, windows=windows, peak=peak,
                        flood_zone=zone, rule_fires=fires, rule=rule, summary=summary,
                        sources=sources or [], notes=notes)


# --------------------------------------------------------------------------
# 311 reports → reference events, with no personal detail kept
# --------------------------------------------------------------------------

def aggregate_reports(records: Iterable[dict], features: list[dict], zone_key: str = "id",
                      lat_key: str = "lat", lon_key: str = "long",
                      time_key: str = "requested_datetime") -> dict[tuple[str, date], int]:
    """Count flooding reports per (flood-zone id, day). Addresses, case text
    and exact coordinates are dropped; only the count per zone-day leaves
    this function. Reports outside every zone are counted under 'outside'."""
    counts: Counter = Counter()
    for r in records:
        try:
            lat, lon = float(r[lat_key]), float(r[lon_key])
            day = datetime.fromisoformat(str(r[time_key]).replace("Z", "+00:00")).date()
        except (KeyError, TypeError, ValueError):
            continue
        f = zone_of(lat, lon, features)
        zid = str((f or {}).get("properties", {}).get(zone_key, (f or {}).get("id", "zone"))) if f else "outside"
        counts[(zid, day)] += 1
    return dict(counts)
