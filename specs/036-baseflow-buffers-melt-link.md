# Spec 036: Does Slow Storage Buffer the Early-Melt Effect?

> Phase 6 — open question on `baseflow-groundwater-storage` (spec 035) and on
> `earlier-melt-lower-late-summer-flow` (specs 026–029). Network: none
> (committed results only). Written 2026-12-21, before any run.

## Why

The melt link says an earlier melt means less August–September flow. A river
fed by deep, slow storage should feel that less, in relative terms: the
groundwater keeps running whether the snow went early or late. If true, the
baseflow index tells a rancher or fire district how much an early spring
should worry them. The opposite is also argued in the literature: Tague &
Grant (2009, Water Resources Research 45, W07421,
doi:10.1029/2008WR007179) found groundwater-fed Cascade rivers lose *more*
summer flow in absolute terms. Our coefficient is on log flow (relative
change), where buffering is the expected direction.

## Test (written before any run)

Gauges: every gauge in the three melt-link results
(`melt-timing-summer-flow.json`, `-west.json`, `-rainsnow.json`) that also
has a BFI in `baseflow-index.json`. Sensitivity = that gauge's
`ct_coef_per_10_days` (change in log Aug–Sep flow per 10 days later melt,
fitted on water years ≤ 1990). A gauge listed in more than one file uses the
first file in that order.

**Pass** if the Spearman correlation between mean BFI and sensitivity is
negative AND a one-sided permutation test (10,000 shuffles, seed 0) gives
p < 0.05.

Caveats stated first: about 19 rivers, so power is low and a fail is weak
evidence against the idea. Rivers in a region share climate, so they are
not independent. BFI on snowmelt rivers partly measures slow melt, which
overlaps with what melt timing measures.

## Build

- `canon/checks/baseflow_melt_buffer.py`: loads the four result files,
  joins, computes Spearman and the permutation p; writes
  `canon/snapshots/results/baseflow-melt-buffer.json`, a scatter figure, and
  `checks[1]` (`id: bfi-buffers-melt-link`) on the baseflow node; an INFORMS
  edge already links the two nodes.
- Tests: the permutation p is small for a strong negative synthetic
  relation and large for noise; the join uses first-file precedence.
