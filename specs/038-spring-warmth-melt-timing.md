# Spec 038: Warmer Springs, Earlier Melt

> Phase 6 — stub `spring-snowmelt-warming`, the proposed driver behind
> `earlier-snowmelt-streamflow-timing`. Network: Open-Meteo ERA5 archive
> (reachable) once, then committed snapshots. Written 2026-12-23, before
> any run.

## Why

The canon shows melt coming earlier over decades (specs 025, 027, 034). The
usual explanation is warming: a warm spring melts the snow sooner. Checking
it year by year (not just as a shared trend) tells us whether spring
temperature is something a ranch or a fire district can watch as a signal.
Stewart, Cayan & Dettinger (2005, J. Climate 18:1136-1155,
doi:10.1175/JCLI3321.1) tie earlier timing to spring temperature across
western North America.

## Test (written before any run)

Gauges: the 19 snowmelt rivers in the three melt-link result files.
Temperature: ERA5 `temperature_2m_mean` (Open-Meteo archive) at the gauge
point; March–May mean of monthly means, years with all three months.
Water years 1950 onward with a center of timing (CT, ≥ 360 days).

**Pass** if, at 10 or more of the 19 gauges, the Spearman correlation
between March–May temperature and CT is negative with a one-sided
permutation p < 0.05 (2,000 shuffles, seed 0).

Reported, not part of pass/fail: days of CT per 1 °C (Theil–Sen), and the
same correlation after removing a linear trend from both series (does the
link hold year to year, beyond the shared long-term drift?).

Caveats stated first: the gauge point sits below most of the snowpack, so
its temperature stands in for the basin's; year-to-year anomalies are
broad in space, which is why that is usually acceptable. Warm springs can
also be dry springs, so temperature and snowpack are not independent.

## Build

- `canon/checks/spring_warmth_melt_timing.py`: fetch and cache monthly mean
  temperature per gauge to `canon/snapshots/era5/{site}_tmean.json.gz`,
  then the test; result `canon/snapshots/results/spring-warmth-melt-timing.json`,
  figure, node `canon/patterns/spring-snowmelt-warming.md` (conjecture) with
  `checks[0]` (`id: melt-gauges-spring-temp`); remove the stub id.
- Tests: monthly aggregation and Mar–May mean need all three months; the
  per-gauge test meets on a synthetic negative relation and not on noise.
