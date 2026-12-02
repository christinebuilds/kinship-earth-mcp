# Spec 025: Canon Node — Earlier Snowmelt Streamflow Timing

> Phase 6 — The Canon, rivers first (docs/DIRECTION.md: "patterns, not laws; track drift")
> Priority: P1
> Estimated effort: 1 session
> Dependency: Specs 015 (`get_daily_record`), 024 (snapshot helpers, check-runner pattern)
> Network: `api.waterdata.usgs.gov` only (reachable). Written and built 2026-12-02.

## The pattern

In snowmelt-fed rivers of western North America, the date by which half of a
water year's flow has passed (the **center of timing**, CT) has moved
earlier since the mid-20th century, as snow melts sooner.

Origin: Stewart, Cayan & Dettinger (2005), *Journal of Climate* 18(8):1136–1155,
doi:10.1175/JCLI3321.1 (USGS publication 70029010; opened 2026-12-02 via its
USGS record). They report regionally coherent shifts of 1–4 weeks earlier
over 1948–2002 at 302 gauges.

This is the canon's first pattern **about drift itself**: the claim is a
direction of change, not a constant.

## Gauges (unregulated, Sierra Nevada snowmelt)

Chosen from USGS records with no REGULATED or UNKNOWNREGULATION qualifier in
the peak-flow record (checked 2026-12-02):

| Gauge | Name | Daily record |
|---|---|---|
| USGS-11264500 | Merced R at Happy Isles Bridge nr Yosemite | 1915– |
| USGS-11266500 | Merced R at Pohono Bridge nr Yosemite | 1916– |
| USGS-11237500 | Pitman C below Tamarack C | 1927–2025 |
| USGS-11315000 | Cole C nr Salt Springs Dam | 1927–2025 |
| USGS-10336676 | Ward C at Hwy 89 nr Tahoe Pines | 1972– |

## Expectation (written before any run; do not change after)

Over water years 1950 to the latest complete year (or the record start, if
later), the Theil–Sen slope of CT against water year is **negative at a
majority of gauges**. Report the OLS slope and a bootstrap 95% CI too, and
say plainly where the CI includes zero.

## What to Build — `canon/checks/snowmelt_timing.py`

1. Records via `get_daily_record`; snapshots in `canon/snapshots/usgs/`
   (same helpers as spec 024); `--offline` reads them.
2. Water year = Oct 1 – Sep 30. Keep years with ≥ 360 daily values.
3. CT = flow-weighted mean day of the water year (day 1 = Oct 1).
4. Per gauge: Theil–Sen slope (days per decade, numpy, median of pairwise
   slopes), OLS slope with a 1,000-resample bootstrap CI over years, mean CT
   by decade, and n years.
5. Result `canon/snapshots/results/snowmelt-timing.json`; figure
   `canon/snapshots/figures/snowmelt-timing.png` (CT by year per gauge, with
   the Theil–Sen line, and decade means).
6. Update the node's `checks[0]` as in spec 024.

## Node — `canon/patterns/earlier-snowmelt-streamflow-timing.md`

`kind: empirical_law`, `status: conjecture`, `layer: ecosystem`. Regime:
snowmelt-dominated, unregulated rivers in western North America.
Exceptions: rain-dominated rivers (CT moves with storm timing), regulated
rivers. Edges: `INFORMS` → `streamflow-recession-law` (earlier melt
lengthens the summer recession); `INFORMS` → stub `summer-low-flow-timing`;
`REQUIRES` → stub `spring-snowmelt-warming` (`confidence: conjectural`).
Body: plain language, including what earlier timing means downstream
(longer dry season, earlier fire season along channels, less late-summer
water for stock).

## Tests — `canon/checks/tests/test_snowmelt_timing.py`

1. CT of a synthetic year with all flow on one day equals that day.
2. Water-year assignment: Sep 30 and Oct 1 fall in different water years.
3. Theil–Sen recovers a known slope on noisy synthetic data and resists one outlier.
4. Years with < 360 values are dropped.
5. Offline snapshot run completes (skip if no snapshot); canon CI passes.

## Do Not

- Do not change the expectation after seeing results.
- Do not include regulated gauges.
- Do not mark the node `supported`.
