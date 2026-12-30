# Spec 040: A June 1 Forecast of Late-Summer Flow

> Phase 6 — turns specs 026–030 and 038 into something a person could use on
> June 1. Network: none (committed USGS and ERA5 snapshots). Written
> 2026-12-30, before any run.

## Why

The melt-timing link (specs 026–029) used the whole year's volume and the
year's center of timing, neither of which is known until autumn. By June 1 a
rancher or a fire district knows two things: how much water the river has
carried since October, and whether the spring was warm. Spec 038 showed warm
springs bring the melt earlier. The question here: does spring warmth, known
on June 1, improve a forecast of August–September flow beyond the water
already seen, in years the model never saw?

## Test (written before any run)

Gauges: the 19 snowmelt rivers (melt-link result files). Per water year Y:
- `V`: total daily flow Oct 1 (Y−1) to May 31 (Y), at least 240 days present
- `T`: March–May mean ERA5 temperature (spec 038 snapshots)
- `L`: mean Aug–Sep flow in Y

Models, fitted by least squares on water years 1950–1990, tested on 1991
onward:
- P0: log L ~ log V
- P1: log L ~ log V + T

**Pass** if, at 10 or more of the 19 gauges, the T coefficient in P1 is
negative in training AND P1's test RMSE is lower than P0's.

Reported, not part of pass/fail: improvement in test RMSE (%), and the T
coefficient as % change in late-summer flow per 1 °C.

Caveats stated first: same point-temperature caveat as spec 038. V counts
water already gone, so P0 is itself only a rough forecast; the test asks
only whether temperature adds to it.

## Build

- `canon/checks/june_first_forecast.py`; result
  `canon/snapshots/results/june-first-forecast.json`; check
  `id: june1-forecast-augsep-oos` appended to `spring-snowmelt-warming`.
- Tests: the table builder needs ≥ 240 Oct–May days; on synthetic gauges
  where warmth lowers late flow, P1 beats P0.
