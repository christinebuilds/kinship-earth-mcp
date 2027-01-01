# Spec 042: The June 1 Forecast on a Rolling Window

> Phase 6 — a fairer year-to-year test after spec 041 failed. Network: none.
> Written 2027-01-01, before any run.

## Why

Spec 040: spring warmth improves a June 1 forecast of late-summer flow at
19/19 rivers. Spec 041: with a straight-line year term in both models it
helps at only 5/19, but a line carried 30 years past its data is itself a
poor forecaster, so that test may have been unfair to both models. The
usual operational answer is a rolling refit: each year, fit on only the
recent past and forecast the next year. A slow drift is absorbed by the
refitted intercept, so any remaining gain from temperature comes from this
year's spring being warmer or cooler than recent years.

## Test (written before any run)

Same 19 gauges, same table as spec 040 (Oct–May volume V, Mar–May
temperature T, Aug–Sep mean flow L). For each water year Y from 1991 onward:
fit P0 (log L ~ log V) and P1 (log L ~ log V + T) on the water years
Y−30 … Y−1 that have data (at least 25 of them), then forecast Y.

**Pass** if, at 10 or more of the 19 gauges, P1's RMSE over the forecast
years is lower than P0's AND the median T coefficient across that gauge's
windows is negative.

Reported, not part of pass/fail: improvement (%), median % per °C.

Caveats stated first: overlapping windows reuse years, so the yearly
forecasts are not independent. This test is chosen after seeing spec 041;
its result is weighed alongside 040 and 041, not in place of them.

## Build

`canon/checks/june_first_forecast.py --rolling`; result
`canon/snapshots/results/june-first-forecast-rolling.json`; check
`id: june1-forecast-rolling` on `spring-snowmelt-warming`. One test: on a
synthetic gauge where warmth lowers late flow around a drifting mean, P1
meets; where only the mean drifts, it does not.
