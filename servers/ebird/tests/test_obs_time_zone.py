"""Issue #19: eBird obsDt is local time at the observation, not UTC (offline)."""

from datetime import datetime, timedelta, timezone

from ebird_mcp.adapter import EBirdAdapter

SF_RECORD = {
    "speciesCode": "cedwax", "comName": "Cedar Waxwing", "sciName": "Bombycilla cedrorum",
    "locId": "L1", "locName": "Mission Creek", "lat": 37.770, "lng": -122.393,
    "obsDt": "2026-12-03 08:52", "howMany": 12, "subId": "S1", "obsValid": True,
}


def _obs(record):
    return EBirdAdapter(api_key="dummy")._record_to_observation(record)


def test_daytime_local_time_is_kept_as_local_instant():
    obs = _obs(SF_RECORD)
    assert obs.observed_at.utcoffset() == timedelta(hours=-8)       # PST in December
    assert (obs.observed_at.hour, obs.observed_at.minute) == (8, 52)
    assert obs.observed_at.astimezone(timezone.utc) == datetime(2026, 12, 3, 16, 52, tzinfo=timezone.utc)


def test_daylight_saving_offset():
    rec = dict(SF_RECORD, obsDt="2026-07-04 07:15")
    assert _obs(rec).observed_at.utcoffset() == timedelta(hours=-7)  # PDT


def test_other_zone_and_date_only():
    rec = dict(SF_RECORD, lat=40.78, lng=-73.97, obsDt="2026-12-03")  # New York, date only
    obs = _obs(rec)
    assert obs.observed_at.utcoffset() == timedelta(hours=-5)
    assert obs.observed_at.date().isoformat() == "2026-12-03"
