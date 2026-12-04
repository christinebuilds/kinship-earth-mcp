# Spec 027: Second Check for Earlier Snowmelt Timing — Beyond the Sierra

> Phase 6 — The Canon. Asked for by the reviewer (Radar `kinship-review-snowmelt-timing`,
> 2026-12-04: keep `conjecture` until a broader check exists).
> Priority: P1 · Effort: under 1 session · Network: api.waterdata.usgs.gov (reachable)
> Written 2026-12-04, before any run.

## Gauges

Unregulated snowmelt rivers outside the Sierra Nevada, chosen from USGS peak
records with no REGULATED or UNKNOWNREGULATION qualifier and daily records
reaching 2026 (checked 2026-12-04):

| Gauge | Name |
|---|---|
| USGS-12358500 | Middle Fork Flathead R nr West Glacier, MT |
| USGS-06191500 | Yellowstone R at Corwin Springs, MT |
| USGS-13185000 | Boise R nr Twin Springs, ID |
| USGS-13317000 | Salmon R at White Bird, ID |
| USGS-09361500 | Animas R at Durango, CO |
| USGS-09112500 | East R at Almont, CO |
| USGS-12451000 | Stehekin R at Stehekin, WA |
| USGS-10128500 | Weber R nr Oakley, UT |

Dropped: Rio Grande nr Del Norte (regulated), Selway nr Lowell (no daily
series listed), SF Shoshone nr Valley (record ends 2022).

## Expectation (do not change after the run)

Same method as spec 025 (center of timing per water year from 1950; Theil–Sen
slope). **Pass** if the Theil–Sen slope is negative at a majority (≥ 5 of 8)
of these gauges. Report per-gauge OLS bootstrap CIs and how many exclude zero.

## Build

`canon/checks/snowmelt_timing_west.py`, reusing spec 025's functions; result
`canon/snapshots/results/snowmelt-timing-west.json`, figure
`canon/snapshots/figures/snowmelt-timing-west.png`; written to the node as
`checks[1]` (`id: west-ct-trend`). One test: the runner's site list has no
overlap with spec 025's and the offline run completes from snapshots.
