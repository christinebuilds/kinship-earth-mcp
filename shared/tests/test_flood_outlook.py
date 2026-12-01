"""Spec 023 (offline half): flood outlook logic on fixtures."""

from datetime import date, datetime, timedelta, timezone

from kinship_shared.flood_outlook import (
    TideSeries, aggregate_reports, build_outlook, flood_zone_result,
    high_tide_overlap, point_in_geometry, rain_windows,
)

T0 = datetime(2026, 12, 3, 0, tzinfo=timezone.utc)


def hourly(values, start=T0):
    return [(start + timedelta(hours=i), v) for i, v in enumerate(values)]


SQUARE = {"type": "Polygon", "coordinates": [
    [[-122.42, 37.76], [-122.40, 37.76], [-122.40, 37.78], [-122.42, 37.78], [-122.42, 37.76]],
    [[-122.415, 37.765], [-122.405, 37.765], [-122.405, 37.775], [-122.415, 37.775], [-122.415, 37.765]],
]}
ZONE = [{"type": "Feature", "properties": {"id": "z1"}, "geometry": SQUARE}]
IN_ZONE = (37.761, -122.419)     # inside the outer ring, outside the hole
IN_HOLE = (37.770, -122.410)


def test_windows_and_maxima():
    # 12 hours: storm of 2, 6, 5 mm straddling the 06:00 boundary (hours 5-7).
    rain = hourly([0, 0, 0, 0, 0, 2, 6, 5, 0, 0, 0, 0])
    w = rain_windows(rain)
    assert [x.start.hour for x in w] == [0, 6]
    assert w[0].total_mm == 2 and w[0].max_1h_mm == 2
    assert w[1].total_mm == 11 and w[1].max_1h_mm == 6
    assert w[1].max_3h_mm == 13       # 2+6+5, starting in the previous window


def test_high_tide_overlap():
    tides = TideSeries(station_id="9414290", mhhw_ft=5.8, highs=[
        (T0 + timedelta(hours=8), 6.1),    # above MHHW, near window 06-12
        (T0 + timedelta(hours=20), 5.0),   # below MHHW
    ])
    assert high_tide_overlap(T0 + timedelta(hours=6), T0 + timedelta(hours=12), tides) is True
    assert high_tide_overlap(T0 + timedelta(hours=18), T0 + timedelta(hours=24), tides) is False
    assert high_tide_overlap(T0, T0 + timedelta(hours=3), tides) is False  # 5 h away


def test_point_in_polygon_with_hole():
    assert point_in_geometry(*IN_ZONE, SQUARE) is True
    assert point_in_geometry(*IN_HOLE, SQUARE) is False
    assert point_in_geometry(37.79, -122.41, SQUARE) is False
    multi = {"type": "MultiPolygon", "coordinates": [SQUARE["coordinates"]]}
    assert point_in_geometry(*IN_ZONE, multi) is True


def test_outside_known_layer_never_guesses():
    out = build_outlook(40.0, -100.0, hourly([10, 10, 10]), None, flood_zone_result(40.0, -100.0, None))
    assert out.flood_zone.known_layer is False and out.rule_fires is None
    assert any("No open flood-zone map" in n for n in out.notes)
    assert any("Not an official flood warning" in n for n in out.notes)


def test_rule_needs_zone_and_intensity():
    heavy = hourly([0, 5, 5, 5, 0, 0])    # 15 mm in 3 h
    light = hourly([0, 2, 2, 2, 0, 0])    # 6 mm in 3 h
    in_z = flood_zone_result(*IN_ZONE, ZONE, layer="SFPUC 100-year storm")
    out_z = flood_zone_result(*IN_HOLE, ZONE, layer="SFPUC 100-year storm")
    assert build_outlook(*IN_ZONE, heavy, None, in_z).rule_fires is True
    assert build_outlook(*IN_ZONE, light, None, in_z).rule_fires is False
    assert build_outlook(*IN_HOLE, heavy, None, out_z).rule_fires is False
    o = build_outlook(*IN_ZONE, heavy, None, in_z)
    assert "in the mapped flood zone" in o.summary and "0.6 in" in o.summary


def test_311_aggregation_keeps_only_zone_day_counts():
    records = [
        {"lat": "37.761", "long": "-122.419", "requested_datetime": "2026-01-05T10:00:00",
         "address": "123 Example St", "description": "water in street"},
        {"lat": "37.7612", "long": "-122.4188", "requested_datetime": "2026-01-05T11:30:00",
         "address": "125 Example St", "description": "flooding"},
        {"lat": "37.79", "long": "-122.41", "requested_datetime": "2026-01-06T09:00:00"},
        {"lat": "bad", "long": "-122.41", "requested_datetime": "2026-01-06T09:00:00"},
    ]
    agg = aggregate_reports(records, ZONE)
    assert agg == {("z1", date(2026, 1, 5)): 2, ("outside", date(2026, 1, 6)): 1}
    flat = repr(agg)
    assert "Example St" not in flat and "flooding" not in flat and "37.761" not in flat
