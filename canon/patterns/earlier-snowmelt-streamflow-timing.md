---
aliases:
- earlier center of timing
- earlier spring runoff
- streamflow timing shift
care_status: public
checks:
- data:
    adapter: usgs-nwis
    parameter: '00060'
    statistic: '00003'
  expect:
    from_water_year: 1950
    majority_of_gauges: true
    theil_sen_slope: negative
  id: sierra-ct-trend
  last_run: '2026-12-02T18:50:40+00:00'
  result:
    gauges_earlier: 5
    n_gauges: 5
    pass: true
    per_gauge:
      USGS-10336676:
        ci_excludes_zero: false
        mean_ct_by_decade:
          '1970': 211.9
          '1980': 200.1
          '1990': 211.5
          '2000': 210.2
          '2010': 198.5
          '2020': 199.8
        ols_ci95_days_per_decade:
        - -5.46
        - 1.71
        theil_sen_days_per_decade: -1.27
        years:
        - 1973
        - 2026
      USGS-11237500:
        ci_excludes_zero: false
        mean_ct_by_decade:
          '1950': 212.5
          '1960': 215.2
          '1970': 214.2
          '1980': 205.9
          '1990': 215.2
          '2000': 211.9
          '2010': 205.4
          '2020': 205.9
        ols_ci95_days_per_decade:
        - -3.12
        - 1.25
        theil_sen_days_per_decade: -1.58
        years:
        - 1950
        - 2025
      USGS-11264500:
        ci_excludes_zero: true
        mean_ct_by_decade:
          '1950': 226.5
          '1960': 226.1
          '1970': 226.5
          '1980': 221.5
          '1990': 226.4
          '2000': 221.7
          '2010': 217.7
          '2020': 213.2
        ols_ci95_days_per_decade:
        - -3.22
        - -0.01
        theil_sen_days_per_decade: -1.79
        years:
        - 1950
        - 2026
      USGS-11266500:
        ci_excludes_zero: false
        mean_ct_by_decade:
          '1950': 219.2
          '1960': 218.9
          '1970': 218.9
          '1980': 213.9
          '1990': 220.2
          '2000': 216.0
          '2010': 211.1
          '2020': 206.8
        ols_ci95_days_per_decade:
        - -3.03
        - 0.34
        theil_sen_days_per_decade: -1.57
        years:
        - 1950
        - 2026
      USGS-11315000:
        ci_excludes_zero: false
        mean_ct_by_decade:
          '1950': 201.0
          '1960': 198.7
          '1970': 199.2
          '1980': 190.6
          '1990': 200.2
          '2000': 197.8
          '2010': 189.1
          '2020': 191.4
        ols_ci95_days_per_decade:
        - -3.57
        - 1.11
        theil_sen_days_per_decade: -1.55
        years:
        - 1950
        - 2025
    snapshot: canon/snapshots/results/snowmelt-timing.json
  runner: canon/checks/snowmelt_timing.py
- data:
    adapter: usgs-nwis
    parameter: '00060'
    statistic: '00003'
  expect:
    at_least_gauges: 5
    from_water_year: 1950
    of_gauges: 8
    theil_sen_slope: negative
  id: west-ct-trend
  last_run: '2026-12-04T18:49:53+00:00'
  result:
    ci_excludes_zero: 5
    gauges_earlier: 8
    n_gauges: 8
    pass: true
    per_gauge:
      USGS-06191500:
        ols_ci95_days_per_decade:
        - -2.08
        - -0.39
        theil_sen_days_per_decade: -1.44
      USGS-09112500:
        ols_ci95_days_per_decade:
        - -2.64
        - 0.1
        theil_sen_days_per_decade: -0.91
      USGS-09361500:
        ols_ci95_days_per_decade:
        - -2.65
        - 0.4
        theil_sen_days_per_decade: -0.64
      USGS-10128500:
        ols_ci95_days_per_decade:
        - -1.91
        - 0.07
        theil_sen_days_per_decade: -1.05
      USGS-12358500:
        ols_ci95_days_per_decade:
        - -2.95
        - -0.31
        theil_sen_days_per_decade: -1.39
      USGS-12451000:
        ols_ci95_days_per_decade:
        - -4.23
        - -1.51
        theil_sen_days_per_decade: -2.62
      USGS-13185000:
        ols_ci95_days_per_decade:
        - -2.48
        - -0.76
        theil_sen_days_per_decade: -1.44
      USGS-13317000:
        ols_ci95_days_per_decade:
        - -2.3
        - -0.57
        theil_sen_days_per_decade: -1.44
    snapshot: canon/snapshots/results/snowmelt-timing-west.json
  runner: canon/checks/snowmelt_timing_west.py
- data:
    adapter: usgs-nwis
    method: moving-block bootstrap, 5- and 10-year blocks
  expect:
    of_previously_significant: 6
    still_significant_at_least: 4
  id: ct-trend-block-bootstrap
  last_run: '2026-12-17T18:50:19+00:00'
  result:
    n_gauges: 13
    negative_point_estimates: 13
    pass: true
    previously_significant: 6
    snapshot: canon/snapshots/results/snowmelt-timing-block.json
    still_significant: 6
  runner: canon/checks/snowmelt_timing_block.py
contributors:
- christinesu
edges:
- note: earlier melt lengthens the summer recession
  to: streamflow-recession-law
  type: INFORMS
- to: summer-low-flow-timing
  type: INFORMS
- confidence: conjectural
  to: spring-snowmelt-warming
  type: REQUIRES
evidence:
- doi: 10.1175/JCLI3321.1
  note: 302 gauges, 1948-2002; 1-4 weeks earlier
  ref: Stewart, Cayan & Dettinger 2005, Journal of Climate 18(8):1136-1155
  role: origin
  type: paper
- product: daily mean discharge (00060/00003)
  role: check
  source: usgs-nwis
  type: dataset
id: earlier-snowmelt-streamflow-timing
kind: empirical_law
known_exceptions:
- rain-dominated rivers, where timing follows storms rather than melt
- regulated rivers, where releases set timing
- short records, where a few wet or dry years dominate the trend
layer: ecosystem
name: Earlier snowmelt streamflow timing
open_questions:
- How much of the shift is warming, and how much is decade-scale Pacific variability?
regime:
  conditions:
  - snowmelt-dominated rivers
  - unregulated rivers; reservoirs reshape timing
  scales:
  - catchment
  - region
  taxa: []
statement_formal: d(CT)/dt < 0, where CT = flow-weighted mean day of the water year
statement_plain: 'In snowmelt-fed rivers of western North America, the date by which
  half of a year''s flow has passed has been moving earlier since the mid-1900s, as
  snow melts sooner.

  '
status: conjecture
variables:
- meaning: center of timing (flow-weighted mean day of the water year)
  symbol: CT
  unit: days after 30 September
---

**Status note.** Marked `conjecture` in this canon until a human reviewer
signs off. This is the canon's first pattern about change itself: the claim
is a direction of drift, not a constant.

## What it says

Add up a river's flow over a water year (October to September) and find the
day by which half of it has gone by: the center of timing. For rivers fed by
mountain snow, that day has been coming earlier. Stewart, Cayan and
Dettinger (2005) found it across most of western North America, typically
one to four weeks earlier between 1948 and 2002.

## Why people believe it

The shift shows up at hundreds of gauges at once, in a pattern that matches
warmer springs rather than local changes, and the same paper ties it to
temperature more than to how much snow fell.

## Where it breaks

Rain-fed rivers peak with storms, so their timing says nothing about snow.
Dams move water on their own schedule, so this check uses only gauges with
no regulation flag. A trend over a few decades can be swamped by a run of
wet or dry years, so the check reports its uncertainty, not just a slope.

## First result (2026-12-02)

At all five unregulated Sierra gauges checked, the center of timing moved
earlier from 1950 on: by 1.3 to 1.8 days per decade, about two weeks over
the period. That meets the expectation written down before the run (earlier
at a majority of gauges). But the year-to-year swings are large, and only at
the Merced at Happy Isles does the 95% interval clearly exclude no change;
at the other four, no trend is also consistent with the data on its own.
The agreement across all five is stronger evidence than any one gauge.

## Second check (2026-12-04)

The reviewer kept this pattern as `conjecture` until a broader check
existed. Eight more unregulated snowmelt rivers, in Montana, Idaho,
Colorado, Washington and Utah, were chosen and the expectation written down
(earlier at 5 or more of 8) before any data were read. All eight moved
earlier since 1950, by 0.6 to 2.6 days per decade, and at five of them the
95% interval excludes no change. Across both checks: 13 of 13 gauges earlier.

## Allowing for clustered years (2026-12-17)

River flow volume clusters in wet and dry runs (the Hurst node, pooled
test). If timing clustered too, the trend intervals here would be too
narrow. Written down first: rebuild each record from 5-year blocks and see
whether the six gauges that were clear stay clear. All six did, and all 13
trends stay negative. Timing itself turned out slightly anti-persistent
(an early-melt year tends to be followed by a later one; median
year-to-year correlation of the leftovers −0.2), so block intervals came out
about 20% narrower, not wider. The original intervals were, if anything,
cautious.

## What it means downstream

When the melt comes early, the long dry stretch after it starts early too:
creeks run low sooner for stock water, the channel-side vegetation dries
sooner (an earlier fire season for districts along rivers), and there is
less cold water left for fish in late summer. It feeds the recession law
directly: an earlier start means a longer summer recession.
