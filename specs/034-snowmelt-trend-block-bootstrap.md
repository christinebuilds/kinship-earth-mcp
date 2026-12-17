# Spec 034: Snowmelt Timing Trends, Allowing for Clustered Years

> Phase 6 — spec 033 found wet and dry years cluster (pooled Hurst test passed).
> The snowmelt-timing intervals (specs 025, 027) assumed independent years.
> Network: none. Written 2026-12-17, before any run.

## Method

For each of the 13 snowmelt gauges, center of timing from water year 1950
(spec 025). Fit the OLS trend, then rebuild 1,000 series by adding
**moving blocks of 5 consecutive residual years** back onto the fitted
trend; refit each. The 2.5–97.5 percentiles give a block-bootstrap 95%
interval. Also report 10-year blocks as a sensitivity check.

## Expectation (do not change after the run)

Six gauges' ordinary intervals excluded zero (Merced at Happy Isles,
MF Flathead, Yellowstone, Boise, Salmon, Stehekin). The trend claim is
**robust to clustering** if at least 4 of those 6 still exclude zero with
5-year blocks. Either way, report all 13 gauges and both block lengths, and
how many of 13 have a negative point estimate (unchanged by resampling).

## Build

`canon/checks/snowmelt_timing_block.py`; result JSON; node
`earlier-snowmelt-streamflow-timing` gains `checks[2]`
(`id: ct-trend-block-bootstrap`). Tests: on independent noise, block and
ordinary intervals agree roughly; on a strongly persistent series, block
intervals are wider.
