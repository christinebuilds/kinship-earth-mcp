---
aliases:
- recession analysis
- Brutsaert-Nieber recession
- storage-discharge relation
care_status: public
checks:
- data:
    adapter: usgs-nwis
    parameter: '00060'
    statistic: '00003'
  expect:
    b_between:
    - 1.0
    - 2.5
    majority_of_gauges: true
  id: usgs-recession
  last_run: '2026-11-30T18:52:18+00:00'
  result:
    gauges_in_range: 5
    n_gauges: 5
    pass: true
    per_gauge:
      USGS-11425500:
        b: 1.164
        b_ci95:
        - 0.953
        - 1.367
        by_decade:
        - a: 0.00013
          b: 1.568
          decade: 1980
        - a: 0.03245
          b: 0.965
          decade: 1990
        - a: 0.00027
          b: 1.455
          decade: 2000
        - a: 0.00689
          b: 1.096
          decade: 2010
        drift:
          ci95:
          - -2.0799
          - 2.3973
          log10_a_per_decade: 0.3093
      USGS-11467000:
        b: 1.391
        b_ci95:
        - 1.362
        - 1.422
        by_decade:
        - a: 0.0026
          b: 1.462
          decade: 1940
        - a: 0.00243
          b: 1.461
          decade: 1950
        - a: 0.00255
          b: 1.47
          decade: 1960
        - a: 0.02142
          b: 1.182
          decade: 1970
        - a: 0.00221
          b: 1.482
          decade: 1980
        - a: 0.00465
          b: 1.38
          decade: 1990
        - a: 0.0027
          b: 1.459
          decade: 2000
        - a: 0.00354
          b: 1.409
          decade: 2010
        - a: 0.00534
          b: 1.35
          decade: 2020
        drift:
          ci95:
          - -0.067
          - 0.0516
          log10_a_per_decade: 0.0188
      USGS-11467200:
        b: 1.134
        b_ci95:
        - 1.096
        - 1.172
        by_decade:
        - a: 0.03273
          b: 1.222
          decade: 1960
        - a: 0.03904
          b: 1.135
          decade: 2000
        - a: 0.05003
          b: 1.084
          decade: 2010
        - a: 0.03506
          b: 1.155
          decade: 2020
        drift:
          ci95:
          - -0.1544
          - 0.1077
          log10_a_per_decade: 0.0153
      USGS-11477000:
        b: 1.296
        b_ci95:
        - 1.285
        - 1.307
        by_decade:
        - a: 0.00918
          b: 1.285
          decade: 1910
        - a: 0.01307
          b: 1.253
          decade: 1920
        - a: 0.01599
          b: 1.221
          decade: 1930
        - a: 0.00537
          b: 1.326
          decade: 1940
        - a: 0.00682
          b: 1.284
          decade: 1950
        - a: 0.00503
          b: 1.318
          decade: 1960
        - a: 0.00731
          b: 1.29
          decade: 1970
        - a: 0.00495
          b: 1.326
          decade: 1980
        - a: 0.00727
          b: 1.282
          decade: 1990
        - a: 0.0075
          b: 1.282
          decade: 2000
        - a: 0.00628
          b: 1.302
          decade: 2010
        - a: 0.00513
          b: 1.318
          decade: 2020
        drift:
          ci95:
          - -0.048
          - -0.0031
          log10_a_per_decade: -0.0264
      USGS-11530500:
        b: 1.542
        b_ci95:
        - 1.518
        - 1.569
        by_decade:
        - a: 0.01668
          b: 1.126
          decade: 1910
        - a: 0.08388
          b: 0.959
          decade: 1920
        - a: 0.00832
          b: 1.189
          decade: 1950
        - a: 0.00014
          b: 1.596
          decade: 1960
        - a: 0.00027
          b: 1.529
          decade: 1970
        - a: 0.00014
          b: 1.587
          decade: 1980
        - a: 0.00029
          b: 1.518
          decade: 1990
        - a: 8.0e-05
          b: 1.658
          decade: 2000
        - a: 8.0e-05
          b: 1.668
          decade: 2010
        - a: 0.00011
          b: 1.63
          decade: 2020
        drift:
          ci95:
          - -0.3674
          - -0.082
          log10_a_per_decade: -0.2659
    snapshot: canon/snapshots/results/recession-law.json
  runner: canon/checks/recession_law.py
contributors:
- christinesu
edges:
- note: recession flow is groundwater draining to the river
  to: baseflow-groundwater-storage
  type: INFORMS
- field: physics
  note: storage–discharge as a nonlinear reservoir
  to: nonlinear-reservoir-drainage
  type: ANALOG_OF
- confidence: conjectural
  note: both are power laws whose exponent is argued to be partly a fitting artefact
  to: taylors-power-law
  type: INFORMS
evidence:
- doi: 10.1029/WR013i003p00637
  ref: Brutsaert & Nieber 1977, Water Resources Research 13(3):637-643
  role: origin
  type: paper
- product: daily mean discharge (00060/00003)
  role: check
  source: usgs-nwis
  type: dataset
- note: first human reviewer; marked supported
  ref: 'Domain review: christinesu, 2026-12-02 (Project Radar decision kinship-review-recession-law)'
  role: support
  type: expert
id: streamflow-recession-law
kind: empirical_law
known_exceptions:
- snowmelt-fed recessions, which are sustained by melt rather than groundwater
- regulated reaches, where releases set summer flow
- b depends on how recession days are chosen and how the slope is fitted; this is
  the main critique in the literature
layer: ecosystem
name: Streamflow recession law
open_questions:
- How much of b is the aquifer, and how much is the method used to pick recession
  days?
- Is a rising in late summer at California gauges, and if so is it drought, pumping
  or land use?
regime:
  conditions:
  - recession periods only (no rain, no snowmelt input)
  - unregulated or lightly regulated rivers; dam releases break it
  scales:
  - catchment
  taxa: []
statement_formal: -dQ/dt = a · Q^b during recession periods
statement_plain: 'In dry spells a river falls by an amount that grows as a power of
  its flow: -dQ/dt = a · Q^b, with b usually between about 1 and 2 for a whole catchment,
  and a setting how fast it drains.

  '
status: supported
variables:
- meaning: daily mean streamflow
  symbol: Q
  unit: cubic feet per second
- meaning: recession exponent
  symbol: b
  typical: about 1–2
  unit: dimensionless
- meaning: recession coefficient (drainage speed)
  symbol: a
  unit: depends on b
---

**Status note.** Marked `supported` on 2026-12-02 by the canon's first
human reviewer, after its check passed at all five gauges inside a range
written down before the run. If a later run fails, CI asks for it to move to
`contested`.

## What it says

When the rain stops, a river does not empty at a steady rate. A full river
drops fast; a low one drops slowly, because what is left is groundwater
seeping out of the hillsides. Plot each day's drop against that day's flow
on log–log axes and recession days fall near a straight line. Its slope is
*b*; its height, *a*, says how quickly the catchment drains.

## Why people use it

Brutsaert and Nieber (1977) showed that this simple form, read from daily
flow records alone, describes the groundwater stores feeding a river, and
that its parameters relate to the size of the basin and its stream network.
It needs no sensors beyond a stream gauge, which makes it a natural first
river pattern for an open-data project.

## Where it breaks

Snowmelt keeps rivers up for reasons that have nothing to do with
groundwater, so this canon's check keeps only August–October recessions at
the Sacramento gauge. Dams set summer flow on regulated rivers; three of the
five checked gauges are regulated, two (Austin Creek and the Eel at Scotia)
are not, and the result reports them separately. The exponent also moves
with the method used to choose recession days, so it should be compared
only between results made the same way. Low flows are reported in whole
units, so the smallest daily drops come in steps; the fit still runs through
them, but the low end deserves less trust than the middle.

## First result (2026-11-30)

All five gauges gave *b* between 1.13 and 1.54, inside the range written
down before the run (1.0–2.5). On drift, *a* fell over the decades at the
Klamath (strongly) and the Eel (slightly): those rivers drain more slowly
than they used to. Austin Creek and the Russian River show no clear change.
The Klamath's *b* also steps up after the 1950s; why is an open question for
a reviewer, not something this check can say.

## Why drift matters

The check fits *a* and *b* by decade. If *a* rises, the river is draining
faster after storms and running lower by late summer: earlier dry creeks for
a rancher's stock water, and drier fuels along the channel for a fire
district. A drifting *a* is the kind of change this canon is built to notice.
