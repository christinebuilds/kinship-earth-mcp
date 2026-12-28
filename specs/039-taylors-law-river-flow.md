# Spec 039: Taylor's Power Law in River Flow (cross-field check)

> Phase 6 — a second, runnable check for `taylors-power-law`, whose bird-count
> check (spec 018) still waits on the NEON token. Network: none (committed
> USGS snapshots). Written 2026-12-28, before any run.

## Why

Taylor's law says variance grows as a power of the mean, with an exponent
between 1 and 2, and Eisler, Bartos & Kertész (2008, Adv. Phys. 57:89,
doi:10.1080/00018730801893043) list it across fields far from ecology. If it
holds for rivers, a bigger river's year-to-year swings can be predicted
from its size alone, which matters for "is this normal for here?" at a
gauge with a short record. It also tests whether the canon's cross-field
edges mean anything.

Expectation in plain terms: exponent 2 would mean every river swings by the
same fraction of its mean; below 2 means big rivers swing proportionally
less (they average over more weather). We expect between 1 and 2.

## Test (written before any run)

Gauges: the 21 unregulated gauges with committed daily snapshots
(`budyko_water_balance.SITES`). For each gauge: annual mean flow (cfs) per
complete water year (≥ 360 days), all years; its mean M and variance V
(ddof 1). Fit log10 V = log10 a + b log10 M by least squares across gauges.

**Pass** if both: the 95% pairs-bootstrap interval of b (2,000 resamples of
gauges, seed 0) lies inside [1, 2], and R² ≥ 0.8.

Caveats stated first: one point per river, so 21 points; rivers differ in
climate as well as size, and arid rivers swing more, which can tilt b. This
is a check on the analog edge, not on the ecological claim, and it is
labelled that way on the node.

## Build

- `canon/checks/taylors_law_rivers.py`; result
  `canon/snapshots/results/taylors-law-rivers.json`, figure, and a check
  `id: usgs-annual-flow-tpl-crossfield` appended to `taylors-power-law`
  (status unchanged; the NEON check stays the ecological test).
- Tests: on synthetic gauges with variance = 0.5·mean^1.5 the fit recovers
  b ≈ 1.5 and passes; with constant variance it fails.
