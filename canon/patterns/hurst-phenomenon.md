---
aliases:
- long-term persistence
- long memory in river flow
- Hurst effect
- Joseph effect
care_status: public
checks:
- data:
    adapter: usgs-nwis
    method: DFA-1 on annual log flow vs 1,000 shuffles
  expect:
    above_shuffle_95: at least half of gauges with >= 60 years
  id: western-gauges-hurst
  last_run: '2026-12-15T18:54:33+00:00'
  result:
    gauges_meeting_both: 3
    median_H: 0.622
    n_gauges: 19
    pass: false
    snapshot: canon/snapshots/results/hurst-phenomenon.json
  runner: canon/checks/hurst_phenomenon.py
contributors:
- christinesu
edges:
- field: physics
  note: fractional Gaussian noise; the same scaling of fluctuations
  to: fluctuation-scaling-physics
  type: ANALOG_OF
- field: finance
  note: long memory in volatility; Mandelbrot carried Hurst's idea there
  to: long-memory-finance
  type: ANALOG_OF
- confidence: conjectural
  note: long memory widens the uncertainty of any trend fitted to river records
  to: earlier-snowmelt-streamflow-timing
  type: INFORMS
evidence:
- doi: 10.1061/TACEAT.0006518
  note: Nile and other long records
  ref: Hurst 1951, Transactions of the ASCE 116:770-799
  role: origin
  type: paper
- product: daily mean discharge (00060/00003)
  role: check
  source: usgs-nwis
  type: dataset
id: hurst-phenomenon
kind: empirical_law
known_exceptions:
- short records, where the exponent cannot be told from 0.5
- rivers dominated by a single trend (a trend inflates H unless removed)
layer: ecosystem
name: Hurst phenomenon
open_questions:
- Is the clustering a property of climate (ocean cycles), of catchment storage, or
  both?
regime:
  conditions:
  - annual flow at unregulated rivers
  - long records (60+ years); short series bias the estimate
  scales:
  - catchment
  - decades to centuries
  taxa: []
statement_formal: Rescaled range or fluctuation of annual flow grows as n^H with H
  > 0.5
statement_plain: 'In long river records, wet years tend to follow wet years and dry
  years follow dry years, in runs longer than chance would give.

  '
status: conjecture
variables:
- meaning: Hurst exponent
  symbol: H
  typical: 0.5 for independent years; ~0.7 in Hurst's records
  unit: dimensionless
---

**Status note.** `conjecture` in this canon until checked and reviewed.

## What it says

Harold Hurst spent decades sizing reservoirs for the Nile and found that the
river's good and bad years came in runs: a dry decade, then a wet one, more
often than if each year were a coin toss. Measured as an exponent, H, a
river with independent years has H = 0.5; Hurst's records came out nearer
0.7. A reservoir sized as if years were independent runs dry in the long
droughts that clustering produces.

## Why it matters here

Every trend this canon fits to river records (earlier snowmelt, faster or
slower drainage) assumes the years scatter independently around the trend.
If they cluster, real uncertainty is wider than the simple intervals say.
This node is the canon's check on its own statistics.

## How it is checked

Annual flows at the canon's unregulated gauges with 60 years or more. Each
river's exponent is compared with the same flows shuffled into random order
a thousand times: if the real order clusters more than 95% of the shuffles,
the river shows the effect.

## First result (2026-12-15): the check failed

The test written beforehand asked whether, at half or more of the 19 rivers
with 60+ years, the real order of wet and dry years clusters more than 95%
of shuffled copies. Only three did (Klickitat, Salmon, Yellowstone), so the
check fails, and it is recorded as a fail.

One thing the test did not ask, noted here as an after-the-fact observation
and not counted: all 19 rivers came out above 0.5 (median 0.62), the
direction Hurst described. With about a hundred years each, this method
cannot tell 0.62 from chance at any one river (shuffled copies reach about
0.70), so a fairer test would pool rivers or use a method with less
small-sample bias. That is a new test to write down first, not a reason to
change this one.
