---
aliases:
- low-flow timing
- date of the summer minimum
care_status: public
checks:
- data:
    adapter: usgs-nwis
    method: Spearman of center of timing vs date of lowest 7-day mean flow (Jun-Nov),
      permutation test per gauge
  expect:
    gauges_meeting: at least 10 of 19 snowmelt gauges
  id: melt-gauges-lowflow-date
  last_run: '2026-12-22T18:50:10+00:00'
  result:
    gauges_meeting_both: 9
    n_gauges: 19
    pass: false
    snapshot: canon/snapshots/results/summer-low-flow-timing.json
  runner: canon/checks/summer_low_flow_timing.py
contributors:
- christinesu
edges:
- note: the low point comes at the end of the recession that follows the melt
  to: streamflow-recession-law
  type: INFORMS
- confidence: conjectural
  note: slow storage may stretch the recession and push the low point later
  to: baseflow-groundwater-storage
  type: INFORMS
evidence:
- doi: 10.1002/2015WR018125
  note: earlier and lower summer low flows in Pacific Northwest rivers
  ref: Kormos et al. 2016, Water Resources Research 52:4990-5007
  role: support
  type: paper
- product: daily mean discharge (00060/00003)
  role: check
  source: usgs-nwis
  type: dataset
id: summer-low-flow-timing
kind: empirical_law
known_exceptions:
- rain-and-snow rivers, where the first fall storm can end the recession before it
  bottoms out
- cold rivers whose lowest flow comes under winter ice, after the June-November window
layer: ecosystem
name: Early melt, earlier summer low point
open_questions:
- Is the low point at the Yellowstone and Flathead set by winter cold rather than
  by the melt?
- Would a window fitted to each river's own season change the result?
regime:
  conditions:
  - snowmelt and rain-and-snow rivers, unregulated
  - water years 1950 onward
  scales:
  - catchment
  - one season
  taxa: []
statement_formal: The day of the minimum 7-day mean flow (Jun-Nov) increases with
  the water year's center of timing
statement_plain: 'In years when the snow melts early, the river reaches its late-summer
  low point earlier too.

  '
status: conjecture
variables:
- meaning: center of timing, the flow-weighted mean day of the water year
  symbol: CT
  unit: day of water year
- meaning: day of year of the lowest 7-day mean flow between June 1 and November 30
  symbol: D_low
  unit: day of year
---

**Status note.** `conjecture` in this canon until checked and reviewed.

## What it says

After the melt, a river drains its stored water and slowly drops until fall
rain or winter cold resets it. If the melt comes early, the draining starts
early, so the bottom should come earlier too.

## Why it matters here

The low point is when pools disconnect, pumps lose suction, fish get
stranded and dry fuels line the banks. A fire district or a rancher planning
water for stock wants to know whether an early spring means the crunch
comes in August instead of October.

## How it is checked

19 snowmelt rivers, water years 1950 onward. For each year, the low point is
the middle of the lowest seven-day stretch between June 1 and November 30.
Written down before the run (spec 037): pass if, at 10 or more rivers, the
low point comes significantly earlier in early-melt years (positive rank
correlation, one-sided p < 0.05).

## First result (2026-12-22): fails by one river

9 of 19 rivers cleared the bar, one short of the 10 required, so the check
fails and is recorded as a fail. The effect is strong where it shows: at
the Boise and Salmon the low point moves 10 to 14 days for every 10 days of
melt timing, and at Pitman and Ward Creeks about 5 to 6. 16 of 19 rivers lean
the expected way.

Observed after the fact, not counted: the three rivers leaning the other
way (Yellowstone, Flathead, East Fork Lewis) include the two coldest, whose
median low point falls in mid to late November, at the edge of the window.
Their real low may come under winter ice, which this window cannot see.
Testing that needs a new, written-down test, not a change to this one.
