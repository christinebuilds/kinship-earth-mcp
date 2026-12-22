# Spec 037: Early Melt, Earlier Summer Low Point

> Phase 6 — stub `summer-low-flow-timing`, linked from
> `earlier-snowmelt-streamflow-timing`. Network: none (committed USGS
> snapshots). Written 2026-12-22, before any run.

## Why

For a fire district or a rancher the date the river bottoms out matters as
much as how low it gets: that is when pools disconnect, pumps lose suction
and fish get stranded. The pattern to check: in years when the snow melts
early, the river reaches its summer low point earlier too. Earlier low flows
in snowmelt rivers are reported by e.g. Kormos et al. (2016, Water Resources
Research 52:4990-5007, doi:10.1002/2015WR018125) for the Pacific Northwest.

## Test (written before any run)

Gauges: the 19 snowmelt rivers in the three melt-link result files
(`melt-timing-summer-flow*.json`). For each water year Y with a center of
timing (CT, ≥ 360 days): the low-point date is the day of year on which the
7-day mean flow is lowest between June 1 and November 30 of calendar year Y
(at least 170 of those 183 days present). Water years 1950 onward.

**Pass** if, at 10 or more of the 19 gauges, the Spearman correlation
between CT and the low-point date is positive with a one-sided permutation
p < 0.05 (2,000 shuffles, seed 0).

Reported, not part of pass/fail: each gauge's median low-point date and
how many days it moves per 10 days of CT (Theil–Sen).

Caveats stated first: early fall rain can end the summer recession at
rain-and-snow rivers, so the low point there can be set by the first storm
rather than by the melt. Diversions upstream of a few gauges are small but
not zero.

## Build

- `canon/checks/summer_low_flow_timing.py`; result
  `canon/snapshots/results/summer-low-flow-timing.json`, figure, node
  `canon/patterns/summer-low-flow-timing.md` (conjecture) with `checks[0]`
  (`id: melt-gauges-lowflow-date`); remove the id from `_stubs.yaml`.
- Tests: the 7-day low-point finder on a synthetic year; the per-gauge
  test passes on a synthetic gauge whose low point tracks CT and fails on
  noise.
- Regenerate the scorecard; `tools/canon_ci.py` must pass.
