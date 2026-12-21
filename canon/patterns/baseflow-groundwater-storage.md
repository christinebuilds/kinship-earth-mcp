---
aliases:
- baseflow index
- BFI
- groundwater share of streamflow
care_status: public
checks:
- data:
    adapter: usgs-nwis
    method: Lyne-Hollick filter (alpha 0.925, 3 passes); ICC(1) of annual BFI and
      split-half rank correlation
  expect:
    icc_at_least: 0.6
    split_half_spearman_at_least: 0.8
  id: western-gauges-bfi-stability
  last_run: '2026-12-18T18:50:29+00:00'
  result:
    icc: 0.857
    n_gauges: 21
    pass: true
    snapshot: canon/snapshots/results/baseflow-index.json
    split_half_spearman: 0.988
  runner: canon/checks/baseflow_index.py
- data:
    adapter: usgs-nwis
    method: Spearman of BFI vs melt-timing coefficient, permutation test
  expect:
    p_one_sided_below: 0.05
    spearman_negative: true
  id: bfi-buffers-melt-link
  last_run: '2026-12-21T18:49:34+00:00'
  result:
    n_gauges: 19
    p_one_sided: 0.1025
    pass: false
    snapshot: canon/snapshots/results/baseflow-melt-buffer.json
    spearman: -0.304
  runner: canon/checks/baseflow_melt_buffer.py
contributors:
- christinesu
edges:
- confidence: conjectural
  note: high-BFI rivers should lose less late-summer flow after an early melt
  to: earlier-melt-lower-late-summer-flow
  type: INFORMS
- note: slow storage is what makes flow carry over from year to year
  to: hurst-phenomenon
  type: INFORMS
evidence:
- note: baseflow index defined for UK low-flow estimation
  ref: Institute of Hydrology 1980, Low Flow Studies, report 1
  role: origin
  type: paper
- note: recursive digital filter used here
  ref: Lyne and Hollick 1979, Hydrology and Water Resources Symposium, Institution
    of Engineers Australia
  role: support
  type: paper
- doi: 10.1016/S0022-1694(00)00340-1
  note: review of low-flow hydrology; BFI as a catchment signature
  ref: Smakhtin 2001, Journal of Hydrology 240:147-186
  role: support
  type: paper
- product: daily mean discharge (00060/00003)
  role: check
  source: usgs-nwis
  type: dataset
id: baseflow-groundwater-storage
kind: empirical_law
known_exceptions:
- the index depends on the filter and its parameter; compare rivers only under the
  same filter
- snowmelt rivers score high partly because melt is slow, not only from groundwater
- dams and diversions change it; checked on unregulated gauges only
layer: ecosystem
name: Baseflow index is a basin trait
open_questions:
- How much of a high index is groundwater and how much is slow snowmelt?
- Does the index predict how much late-summer flow a river loses after a dry winter?
regime:
  conditions:
  - unregulated rivers, daily flow
  - complete water years (360+ days)
  scales:
  - catchment
  - years to decades
  taxa: []
statement_formal: Between-basin variance of annual baseflow index far exceeds within-basin
  year-to-year variance (high intraclass correlation)
statement_plain: 'The share of a river''s flow that comes from slow storage (groundwater,
  deep soil, slow melt) is a steady trait of the river. Rivers differ from each other
  much more than a river differs from itself year to year.

  '
status: conjecture
variables:
- meaning: baseflow index, baseflow divided by total flow over a water year
  symbol: BFI
  typical: 0.2 (flashy rain-fed creeks) to 0.8 (spring-fed rivers)
  unit: dimensionless
---

**Status note.** `conjecture` in this canon until checked and reviewed.

## What it says

Some rivers are fed mostly by water that soaked in and drains out slowly;
others mostly by rain running straight off the land. The baseflow index is
the share of a year's flow that is the slow part. The pattern: that share is
a fixed character of a river, set by its rocks, soils and snow, and it
barely moves from wet years to dry ones.

## Why it matters here

"What usually follows a dry winter?" has a different answer for each kind of
river. A high-index river keeps running through late summer on stored water;
a low-index creek drops fast. If the index is steady, one number per river,
computed from its own record, tells a rancher or a fire district which kind
they live on.

## How it is checked

Daily flow at the canon's 21 unregulated western gauges. A standard digital
filter splits each day's flow into quick and slow parts; the index is the
slow share per water year. Written down before the run (spec 035): pass if
at least 60% of the year-to-year variation in the index lies between rivers
rather than within them (ICC), and if ranking rivers by their first-half
index gives nearly the same order as the second half (rank correlation at
least 0.8).

## First result (2026-12-18): passes

All 21 rivers qualified (30 to 122 years each). 86% of the variation lies
between rivers (ICC 0.86), and the ranking by first half against second half
is almost identical (rank correlation 0.99). Indexes run from 0.25 at
Austin Creek, a rain-fed Russian River tributary, to 0.76 on the Klickitat,
which drains porous volcanic rock. A typical river's index moves only
about 0.04 from year to year.

Caveat: the filter is a convention, not a measurement of groundwater, and
on snowmelt rivers some of the "slow" water is slow melt.

## Does slow storage soften an early melt? (2026-12-21): not shown

Written down before it ran (spec 036): across the 19 snowmelt rivers, do
rivers with a higher index lose a smaller share of their late-summer flow
when the melt comes early? Pass needed a negative rank correlation with
p below 0.05. The direction came out as expected (−0.30: the Klickitat,
Salmon and Boise, high-index rivers, are among the least sensitive), but
p = 0.10, so the check fails and is recorded as a fail. With 19 rivers the
test had little power; a fail here is weak evidence against the idea, not
evidence for the opposite.
