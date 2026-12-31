# Spec 041: Does the June 1 Forecast Survive the Trend?

> Phase 6 — follow-up to spec 040, testing its own stated caveat. Network:
> none. Written 2026-12-31, before any run.

## Why

Spec 040 found that spring warmth improves a June 1 forecast of late-summer
flow at all 19 snowmelt rivers. Its caveat: the test years (1991 on) are
warmer than the training years, so part of the skill could come from a
shared long-term drift rather than from this year's spring. If so, the
forecast would say "late summers are getting drier" but not "this year will
be dry". This test gives the baseline the trend too.

## Test (written before any run)

Same gauges, years, data and split as spec 040. Models:
- Q0: log L ~ log V + year
- Q1: log L ~ log V + year + T

**Pass** if, at 10 or more of the 19 gauges, the T coefficient in Q1 is
negative in training AND Q1's test RMSE is lower than Q0's.

Reported, not part of pass/fail: improvement (%) and % change per °C, next
to spec 040's numbers.

Caveat stated first: a linear year term extrapolated 30 years past the
training period can itself forecast badly; if Q0 is poor, Q1 can beat it
for that reason alone. Q0's error is reported next to spec 040's P0 so the
reader can see it.

## Build

Extend `canon/checks/june_first_forecast.py` with a `with_year` option;
result `canon/snapshots/results/june-first-forecast-trend.json`; check
`id: june1-forecast-beyond-trend` on `spring-snowmelt-warming`. One test:
on a synthetic gauge where late flow depends only on a trend (not on T),
Q1 does not meet.
