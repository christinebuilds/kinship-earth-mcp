---
aliases:
- warm spring, early melt
- temperature control of melt timing
care_status: public
checks:
- data:
    adapter: usgs-nwis+era5
    method: Spearman of Mar-May ERA5 temperature at the gauge vs center of timing,
      permutation test per gauge
  expect:
    gauges_meeting: at least 10 of 19 snowmelt gauges
  id: melt-gauges-spring-temp
  last_run: '2026-12-29T18:58:29+00:00'
  result:
    gauges_meeting_both: 18
    n_gauges: 19
    pass: true
    snapshot: canon/snapshots/results/spring-warmth-melt-timing.json
  runner: canon/checks/spring_warmth_melt_timing.py
- data:
    adapter: usgs-nwis+era5
    method: 'out-of-sample: log Aug-Sep flow ~ log Oct-May volume (+ Mar-May temp)'
  expect:
    gauges_meeting: at least 10 of 19 snowmelt gauges
  id: june1-forecast-augsep-oos
  last_run: '2026-12-31T18:49:31+00:00'
  result:
    gauges_meeting_both: 19
    n_gauges: 19
    pass: true
    snapshot: canon/snapshots/results/june-first-forecast.json
  runner: canon/checks/june_first_forecast.py
- data:
    adapter: usgs-nwis+era5
    method: 'out-of-sample, year term in both models: log Aug-Sep ~ log Oct-May volume
      + year (+ Mar-May temp)'
  expect:
    gauges_meeting: at least 10 of 19 snowmelt gauges
  id: june1-forecast-beyond-trend
  last_run: '2026-12-31T18:49:17+00:00'
  result:
    gauges_meeting_both: 5
    n_gauges: 19
    pass: false
    snapshot: canon/snapshots/results/june-first-forecast-trend.json
  runner: canon/checks/june_first_forecast.py
- data:
    adapter: usgs-nwis+era5
    method: 'rolling 30-year refit each year 1991 on: log Aug-Sep ~ log Oct-May volume
      (+ Mar-May temp)'
  expect:
    gauges_meeting: at least 10 of 19 snowmelt gauges
  id: june1-forecast-rolling
  last_run: '2027-01-01T18:49:35+00:00'
  result:
    gauges_meeting_both: 17
    n_gauges: 19
    pass: true
    snapshot: canon/snapshots/results/june-first-forecast-rolling.json
  runner: canon/checks/june_first_forecast.py
contributors:
- christinesu
edges:
- note: year-to-year driver of the timing that has shifted earlier over decades
  to: earlier-snowmelt-streamflow-timing
  type: INFORMS
- confidence: conjectural
  note: a warm spring may also bring the summer low point forward
  to: summer-low-flow-timing
  type: INFORMS
evidence:
- doi: 10.1175/JCLI3321.1
  note: earlier timing across western North America tied to spring temperature
  ref: Stewart, Cayan and Dettinger 2005, Journal of Climate 18:1136-1155
  role: origin
  type: paper
- product: daily mean discharge (00060/00003)
  role: check
  source: usgs-nwis
  type: dataset
- note: temperature_2m_mean via the Open-Meteo archive, at the gauge point
  product: ERA5 reanalysis
  role: check
  source: era5
  type: dataset
id: spring-snowmelt-warming
kind: empirical_law
known_exceptions:
- rain-dominated rivers, where timing follows winter storms rather than melt
- temperature at the gauge stands in for the snowpack's, which sits higher
layer: ecosystem
name: Warmer springs, earlier melt
open_questions:
- How much of the effect is warmth melting snow sooner, and how much is warm springs
  being low-snow years?
regime:
  conditions:
  - snowmelt and rain-and-snow rivers, unregulated
  - water years 1950 onward
  scales:
  - catchment
  - one season
  taxa: []
statement_formal: Center of timing decreases with March-May mean air temperature
statement_plain: 'In years with a warm spring, the snow melts and the river peaks
  earlier.

  '
status: conjecture
variables:
- meaning: March-May mean air temperature at the gauge (ERA5)
  symbol: T_spring
  unit: degC
- meaning: center of timing, the flow-weighted mean day of the water year
  symbol: CT
  unit: day of water year
---

**Status note.** `conjecture` in this canon until checked and reviewed.

## What it says

Snow melts when it gets warm. A warm March to May brings the melt, and the
river's yearly pulse of water, forward; a cold spring holds it back.

## Why it matters here

Spring temperature is known weeks before the summer it shapes. If it moves
the melt this reliably, a rancher or a fire district can read a warm April
as an early warning: earlier melt, and (per the linked patterns) less water
in late summer.

## How it is checked

19 snowmelt rivers, water years 1950 onward. For each year, the March–May
mean temperature at the gauge (ERA5 reanalysis) against that year's center of
timing. Written down before the run (spec 038): pass if, at 10 or more
rivers, warmer springs come with significantly earlier timing (negative rank
correlation, one-sided p < 0.05).

## First result (2026-12-29): passes

18 of 19 rivers clear the bar, and all 19 lean the expected way. The typical
river runs about 6 days earlier for each 1 °C of spring warmth (median 5.7;
Ward Creek at Tahoe 9). With the long-term trend removed from both
temperature and timing, all 19 still lean the same way, so the link works
year to year, not only as a shared drift. The one river that misses, the East
Fork Lewis, is the most rain-fed of the set.

Caveat: warm springs and small snowpacks go together, so this does not
separate the two causes.

## A June 1 forecast (2026-12-30): passes at all 19 rivers

What a person actually knows on June 1 is how much water the river has
carried since October and whether the spring was warm. Written down before
the run (spec 040): fit on 1950–1990, then forecast August–September flow
for 1991 onward, years the model never saw. Pass if adding spring
temperature to the water-so-far forecast lowers the error at 10 or more
rivers, with warmth pointing toward less water.

It does at all 19. The forecast error drops by a median 17% (up to 40% on
the North Yuba and Boise), and each 1 °C of spring warmth means about 15%
less late-summer flow at the typical river, for the same water so far.
In plain terms: on June 1, a warm spring is a usable warning of a low
August.

Caveat: this is the same point temperature as above, and 1991 onward is
warmer than the training years, so part of the skill may come from the
shared trend. That is still a forecast made only from information on hand
by June 1.

## The same forecast, with the trend allowed for (2026-12-31): fails

The June 1 result above carried a caveat: the test years are warmer than the
training years, so the skill might come from the long-term drift rather than
from this year's spring. Written down before the run (spec 041): give both
forecasts a straight-line year term and ask again whether spring warmth
helps at 10 or more rivers. It helps at only 5 of 19, so the check fails and
is recorded as a fail.

What this means for the June 1 forecast: it works, but this test cannot yet
show how much of its skill is "this spring was warm" and how much is "late
summers have been getting drier". Until that is settled, it should be shown
as a forecast that includes the trend, not as proof that one warm April
predicts one low August.

Noted after the fact, not counted: warmth still pointed toward less water at
all 19 rivers in the training years, and the year-only baseline itself
forecast worse than spec 040's at many rivers (a straight line carried 30
years past its data). A fairer design, such as fitting on a moving window or
detrending both series first, would need a new test written down first.

## The same forecast, refitted every year (2027-01-01): passes

The straight-line test above may have been unfair to both forecasts, since a
line carried 30 years past its data forecasts badly on its own. The usual
fix in practice is to refit every year on only the last 30 years, so a slow
drift is absorbed and any gain from temperature has to come from this spring
being warmer or cooler than recent ones. Written down before the run (spec
042): pass if warmth improves the rolling forecast at 10 or more rivers.

It does at 17 of 19, with a median 14% lower error (35% on the North Yuba,
33% on the Weber), about 15% less late-summer flow per 1 °C. The two misses,
the North Fork Stillaguamish and East Fork Lewis, are the most rain-fed
rivers in the set, where snow matters least.

How to weigh the three results together: the forecast works (spec 040); a
crude trend adjustment erased it (spec 041); a standard rolling refit brings
it back (spec 042). Spec 042's design was chosen after 041's failure, so it
is not as strong as a test set in advance of everything. Together they
point to real year-to-year skill, best at snow-dominated rivers.
