# Spec 030: Is It Late Melt or Late Rain? Timing vs Spring Rain at Rain-and-Snow Rivers

> Phase 6 — follow-up to spec 029's caution. Network: api.waterdata.usgs.gov (snapshots
> exist) and archive-api.open-meteo.com (ERA5 reanalysis, reachable). Written 2026-12-11, before any run.

## Question

At the six spec-029 rivers, does the center of timing (CT) still improve
late-summer flow predictions **after** April–June rain is accounted for? If
yes, timing carries information beyond spring rain (late melt, storage). If
no, the spec-029 result was mostly spring rain.

## Models (same split: train water years ≤ 1990, test after)

- D: log(Aug–Sep flow) ~ log(annual volume) + log(Apr–Jun rain)
- C: D + CT

Rain: ERA5 `rain_sum` (rain only, not snowfall) from the Open-Meteo archive at
the gauge's coordinates, summed April 1 – June 30 of the water year.
Caveat stated up front: ERA5 is a ~25 km grid at one point, not a basin
average, so it is a rough proxy for basin rain.

## Expectation (do not change after the run)

**Timing adds beyond rain** if at ≥ 4 of 6 gauges the CT coefficient in C is
positive in training **and** C beats D out of sample. Otherwise record that
spring rain explains most of the spec-029 link at these rivers.

## Build

`canon/checks/timing_vs_spring_rain.py`; ERA5 snapshots under
`canon/snapshots/era5/`; result JSON; written to node
`earlier-melt-lower-late-summer-flow` as `checks[3]`
(`id: rainsnow-timing-beyond-spring-rain`); one synthetic test (CT matters
beyond rain → found; CT redundant with rain → not claimed) and one offline run test.
