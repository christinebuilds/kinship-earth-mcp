# Spec 032: Canon Node — The Hurst Phenomenon (wet and dry years cluster)

> Phase 6 — The Canon. Network: none (committed USGS snapshots). Written 2026-12-15, before any run.

## The pattern

In long river records, runs of wet years and runs of dry years are longer
than independent year-to-year chance would produce: the annual-flow series
has long memory, with a Hurst exponent H above 0.5. Origin: H. E. Hurst
(1951), "Long-term storage capacity of reservoirs", *Transactions of the
ASCE* 116:770–799, doi:10.1061/TACEAT.0006518 (from Nile records; confirmed
via Structurae, 2026-12-15).

## Method

Annual mean flow per complete water year (≥ 360 days) at the committed,
unregulated gauges with ≥ 60 complete years. H by detrended fluctuation
analysis (DFA-1) on the annual series, window sizes 4 to n/4. Because short
series bias DFA, each gauge's H is compared with 1,000 shuffled copies of
its own series (same values, no order): the shuffled 95th percentile is that
gauge's bar for "more clustering than chance".

## Expectation (do not change after the run)

**Pass** if at ≥ half of the qualifying gauges, H exceeds the 95th
percentile of its own shuffled surrogates. Report each gauge's H and bar.

## Build

`canon/checks/hurst_phenomenon.py`; result JSON and figure; node
`canon/patterns/hurst-phenomenon.md` (`status: conjecture`; edges
`ANALOG_OF` → `fluctuation-scaling-physics` (field: physics, existing stub),
`ANALOG_OF` → stub `long-memory-finance` (field: finance), `INFORMS` →
`earlier-snowmelt-streamflow-timing` (long memory widens the uncertainty of
any trend, `confidence: conjectural`)). Tests: white noise gives H near 0.5
and fails the bar; a strongly persistent synthetic series passes; offline run.
