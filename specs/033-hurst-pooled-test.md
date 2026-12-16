# Spec 033: A Pooled Test for the Hurst Phenomenon

> Phase 6 — follow-up to spec 032, whose per-river test failed (3/19) while all 19
> rivers had H > 0.5. That observation was after the fact; this test is written
> down before it runs. Network: none. Written 2026-12-16.

## Test

Same 19 gauges, same DFA-1 on annual log flow. Statistic: the **median H
across gauges**. Null: shuffle every gauge's series independently (order
destroyed, values kept), recompute each H, take the median; repeat 1,000
times.

**Pass** if the observed median H exceeds the 95th percentile of the
shuffled medians. Also report the observed count of gauges with H > 0.5
against the shuffled distribution of that count, as a second, descriptive
number (not part of pass/fail).

Caveat stated first: rivers in the same region share climate, so they are
not independent of each other. The shuffle null removes clustering in time
within each river, which is what the pattern is about; it does not make
the rivers independent of each other, so this is not 19 separate
confirmations.

## Build

Extend `canon/checks/hurst_phenomenon.py` with a pooled test reusing each
gauge's 1,000 shuffled H values; written to the node as `checks[1]`
(`id: western-gauges-hurst-pooled`). One test: on synthetic white-noise
rivers the pooled test does not pass; on mildly persistent rivers
(each below its per-river bar) it does.
