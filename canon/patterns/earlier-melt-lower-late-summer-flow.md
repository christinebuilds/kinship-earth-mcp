---
aliases:
- melt timing predicts late-summer flow
care_status: public
checks:
- data:
    adapter: usgs-nwis
    parameter: '00060'
    statistic: '00003'
  expect:
    beats_volume_only_out_of_sample: true
    ct_coefficient: positive
    majority_of_gauges: true
    split_water_year: 1990
  id: sierra-ct-latesummer-oos
  last_run: '2026-12-03T18:50:36+00:00'
  result:
    gauges_meeting_both: 5
    n_gauges: 5
    pass: true
    per_gauge:
      USGS-10336676:
        ct_coef_per_10_days: 0.023
        improvement_pct: 2.1
        n_test: 34
        n_train: 18
        rmse_A: 0.8933
        rmse_B: 0.8743
      USGS-11237500:
        ct_coef_per_10_days: 0.1062
        improvement_pct: 5.6
        n_test: 35
        n_train: 62
        rmse_A: 0.7731
        rmse_B: 0.7299
      USGS-11264500:
        ct_coef_per_10_days: 0.1105
        improvement_pct: 8.5
        n_test: 36
        n_train: 75
        rmse_A: 0.5556
        rmse_B: 0.5081
      USGS-11266500:
        ct_coef_per_10_days: 0.0811
        improvement_pct: 8.9
        n_test: 36
        n_train: 74
        rmse_A: 0.4752
        rmse_B: 0.4329
      USGS-11315000:
        ct_coef_per_10_days: 0.0109
        improvement_pct: 1.1
        n_test: 35
        n_train: 62
        rmse_A: 0.8993
        rmse_B: 0.8891
    snapshot: canon/snapshots/results/melt-timing-summer-flow.json
  runner: canon/checks/melt_timing_summer_flow.py
- data:
    adapter: usgs-nwis
    parameter: '00060'
    statistic: '00003'
  expect:
    at_least_gauges: 5
    beats_volume_only_out_of_sample: true
    ct_coefficient: positive
    of_gauges: 8
    split_water_year: 1990
  id: west-ct-latesummer-oos
  last_run: '2026-12-08T18:48:45+00:00'
  result:
    gauges_meeting_both: 7
    n_gauges: 8
    pass: true
    per_gauge:
      USGS-06191500:
        ct_coef_per_10_days: 0.0938
        improvement_pct: 23.3
        rmse_A: 0.2064
        rmse_B: 0.1584
      USGS-09112500:
        ct_coef_per_10_days: 0.1433
        improvement_pct: 14.5
        rmse_A: 0.2138
        rmse_B: 0.1827
      USGS-09361500:
        ct_coef_per_10_days: 0.1662
        improvement_pct: -3.1
        rmse_A: 0.3585
        rmse_B: 0.3695
      USGS-10128500:
        ct_coef_per_10_days: 0.1197
        improvement_pct: 9.8
        rmse_A: 0.2422
        rmse_B: 0.2184
      USGS-12358500:
        ct_coef_per_10_days: 0.0763
        improvement_pct: 20.9
        rmse_A: 0.3149
        rmse_B: 0.249
      USGS-12451000:
        ct_coef_per_10_days: 0.0664
        improvement_pct: 25.5
        rmse_A: 0.3161
        rmse_B: 0.2355
      USGS-13185000:
        ct_coef_per_10_days: 0.0573
        improvement_pct: 21.3
        rmse_A: 0.1295
        rmse_B: 0.1019
      USGS-13317000:
        ct_coef_per_10_days: 0.0523
        improvement_pct: 22.0
        rmse_A: 0.1352
        rmse_B: 0.1055
    snapshot: canon/snapshots/results/melt-timing-summer-flow-west.json
  runner: canon/checks/melt_timing_summer_flow_west.py
- data:
    adapter: usgs-nwis
    parameter: '00060'
    statistic: '00003'
  expect:
    at_least_gauges: 4
    beats_volume_only_out_of_sample: true
    ct_coefficient: positive
    of_gauges: 6
    split_water_year: 1990
  id: rainsnow-ct-latesummer-oos
  last_run: '2026-12-10T18:50:25+00:00'
  result:
    gauges_meeting_both: 6
    n_gauges: 6
    pass: true
    per_gauge:
      USGS-11335000:
        ct_coef_per_10_days: 0.1602
        improvement_pct: 5.4
        rmse_A: 1.3567
        rmse_B: 1.2841
      USGS-11413000:
        ct_coef_per_10_days: 0.0473
        improvement_pct: 34.4
        rmse_A: 0.1531
        rmse_B: 0.1005
      USGS-12134500:
        ct_coef_per_10_days: 0.1087
        improvement_pct: 25.6
        rmse_A: 0.5147
        rmse_B: 0.3829
      USGS-12167000:
        ct_coef_per_10_days: 0.1487
        improvement_pct: 17.6
        rmse_A: 0.4761
        rmse_B: 0.3924
      USGS-14113000:
        ct_coef_per_10_days: 0.0331
        improvement_pct: 12.3
        rmse_A: 0.0949
        rmse_B: 0.0832
      USGS-14222500:
        ct_coef_per_10_days: 0.1772
        improvement_pct: 8.5
        rmse_A: 0.4485
        rmse_B: 0.4105
    snapshot: canon/snapshots/results/melt-timing-summer-flow-rainsnow.json
  runner: canon/checks/melt_timing_summer_flow_rainsnow.py
- data:
    adapter: usgs-nwis+era5
    rain: ERA5 rain_sum Apr-Jun at gauge point
  expect:
    at_least_gauges: 4
    ct_adds_beyond_spring_rain: true
    of_gauges: 6
    split_water_year: 1990
  id: rainsnow-timing-beyond-spring-rain
  last_run: '2026-12-11T18:50:31+00:00'
  result:
    gauges_meeting_both: 6
    n_gauges: 6
    pass: true
    per_gauge:
      USGS-11335000:
        ct_coef_per_10_days: 0.1554
        improvement_pct: 5.0
        rmse_C: 1.3339
        rmse_D: 1.4039
      USGS-11413000:
        ct_coef_per_10_days: 0.0517
        improvement_pct: 31.0
        rmse_C: 0.1077
        rmse_D: 0.1562
      USGS-12134500:
        ct_coef_per_10_days: 0.1176
        improvement_pct: 25.4
        rmse_C: 0.4022
        rmse_D: 0.5394
      USGS-12167000:
        ct_coef_per_10_days: 0.1562
        improvement_pct: 17.5
        rmse_C: 0.4194
        rmse_D: 0.5085
      USGS-14113000:
        ct_coef_per_10_days: 0.0362
        improvement_pct: 12.4
        rmse_C: 0.0825
        rmse_D: 0.0943
      USGS-14222500:
        ct_coef_per_10_days: 0.1503
        improvement_pct: 8.1
        rmse_C: 0.4529
        rmse_D: 0.4928
    snapshot: canon/snapshots/results/timing-vs-spring-rain.json
  runner: canon/checks/timing_vs_spring_rain.py
contributors:
- christinesu
edges:
- note: a consequence of the timing shift, if it holds
  to: earlier-snowmelt-streamflow-timing
  type: DERIVES_FROM
- note: an earlier start means a longer summer recession
  to: streamflow-recession-law
  type: INFORMS
evidence:
- product: daily mean discharge (00060/00003)
  role: check
  source: usgs-nwis
  type: dataset
id: earlier-melt-lower-late-summer-flow
kind: empirical_law
known_exceptions:
- rain-dominated rivers
- regulated rivers, where releases set summer flow
layer: ecosystem
name: Earlier melt, lower late-summer flow
open_questions:
- Does the link hold at rain-and-snow rivers lower in the range, where ranchers and
  fire districts are?
regime:
  conditions:
  - snowmelt-dominated, unregulated rivers
  - the link is tested on years the fit never saw (trained to 1990, tested after)
  scales:
  - catchment
  taxa: []
statement_formal: log Q_AugSep = c0 + c1·log V + c2·CT, with c2 > 0
statement_plain: 'At a snowmelt river, a year whose flow comes earlier runs lower
  in August and September than a year with the same total water but later timing.

  '
status: conjecture
variables:
- meaning: center of timing (flow-weighted mean day of the water year)
  symbol: CT
  unit: days
- meaning: annual flow volume
  symbol: V
  unit: sum of daily mean cfs
- meaning: mean August-September flow
  symbol: Q_AugSep
  unit: cfs
---

**Status note.** `conjecture`. This is the canon's first "what usually
follows" link, and it was written down, with its test, before the data were
looked at.

## What it says

Two years can carry the same total water down a river. If one year's flow
came early, because snow melted sooner, that year tends to run lower in
August and September than the year whose melt came later. Volume is held
fixed on purpose: dry years both melt early and run low, and a link that
only said "dry years are dry" would be no use.

## How it was tested

For each of five undammed Sierra snowmelt gauges, a simple model was fitted
to the years up to 1990 and then asked to predict late-summer flow in the
years after, which it had never seen. The comparison is between a model that
knows only the year's total water and one that also knows when it came.

## First result (2026-12-03)

At all five gauges, later timing went with more late-summer water in the
training years, and adding timing improved predictions for the unseen years
after 1990. The gains are modest: 1% to 9% less error than knowing the
year's total water alone. At the Merced, ten days' later timing went with
roughly 12% more August–September flow. The link is real but small at these
gauges; total water still does most of the work.

## Second check (2026-12-08)

The same test, written down first, at eight more snowmelt rivers in
Montana, Idaho, Colorado, Washington and Utah. Seven of eight passed both
parts, and the gains were larger than in the Sierra: knowing the timing cut
the error for unseen years by 10% to 26%. The Animas at Durango was the
exception: later timing still went with more late-summer water in the
training years, but adding timing did not improve its predictions after
1990.

## Third check: rain-and-snow rivers (2026-12-10)

Six unregulated rivers lower in the range, fed by both rain and snow
(Cosumnes and North Yuba in California; Skykomish, North Fork
Stillaguamish, East Fork Lewis and Klickitat in Washington). The
prediction written beforehand was that the link would be weaker here. It
was not: all six passed, with 5% to 34% less error on unseen years.

A caution on meaning. At these rivers a later center of timing can come
from late spring rain as well as late melt, so here the pattern is about
when the year's water arrives, not about snow alone. The name of this node
describes the snowmelt rivers it was found at.

## Is it late melt or late rain? (2026-12-11)

To test the caution above, April–June rain (from the ERA5 reanalysis at
each gauge) was added to both models, with the test written down first.
Timing still improved predictions for unseen years at all six rain-and-snow
rivers, by 5% to 31%, about as much as without the rain term. So the link
is not just late spring rain in disguise; timing carries something more,
most likely late melt and water held in snow and soil. Caveat: the rain is
one ~25 km grid cell at the gauge, not an average over the basin.

## What it would mean

If the link holds, the timing of the spring melt gives a few months' notice
of how low a river will run at the end of summer: useful for stock water,
for irrigation planning, and for fire districts that draw from creeks. It
does not say why melt came early, and it has not been tested on rain-fed
rivers.
