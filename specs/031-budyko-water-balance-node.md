# Spec 031: Canon Node — Catchment Water Balance Follows Dryness (Budyko-type curve)

> Phase 6 — The Canon. Network: api.waterdata.usgs.gov (flow snapshots exist) and
> archive-api.open-meteo.com (ERA5). Written 2026-12-14, before any run.

## The pattern

Over the long run, the share of a catchment's precipitation that evaporates
(E/P, with E = P − Q) rises with its dryness (PET/P) along a single curve,
bounded by the water limit (E ≤ P) and the energy limit (E ≤ PET). Zhang,
Hickel, Dawes, Chiew, Western & Briggs (2004), *Water Resources Research* 40,
doi:10.1029/2003WR002710 (opened via EarthRef and zendy records 2026-12-14),
fit one-parameter form E/P = (1 + w·D) / (1 + w·D + 1/D), D = PET/P, to 470+
catchments.

## Data

21 unregulated gauges with committed snapshots (specs 024–029). Water years
1981–2020. Q depth from daily mean flow and USGS drainage area. P and PET
(`precipitation_sum`, `et0_fao_evapotranspiration`) from ERA5 at the gauge
point. **Caveat, stated before the run:** one ~25 km grid cell at the gauge is
not a basin average; ERA5 is known to under-represent mountain precipitation,
which pushes E/P down and can even make it negative.

## Expectation (do not change after the run)

1. **Limits:** at ≥ 15 of 21 gauges, 0 ≤ E/P ≤ min(1, D).
2. **Curve:** among gauges inside the limits, the fitted single-w Zhang curve
   explains ≥ 50% of the variance in E/P.

**Pass** = both. If (1) fails, the result is recorded as "point-scale ERA5
cannot test this pattern", not as evidence against the pattern.

## Build

`canon/checks/budyko_water_balance.py`, ERA5 snapshots
(`canon/snapshots/era5/{site}_pet_p.json.gz`), result JSON, figure (E/P vs D
with limits and fitted curve), node
`canon/patterns/budyko-water-balance.md` (`status: conjecture`, edges
`ANALOG_OF` → stub `energy-water-limitation` (field: physics),
`INFORMS` → `streamflow-recession-law`). Tests: curve function limits;
w recovered from synthetic points; offline run.
