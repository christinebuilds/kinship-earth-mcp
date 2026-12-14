---
aliases:
- Budyko curve
- Budyko framework
- Zhang curve
- evaporative index vs aridity index
care_status: public
checks:
- data:
    adapter: usgs-nwis+era5
    water_years:
    - 1981
    - 2020
  expect:
    curve_r2_at_least: 0.5
    in_limits_at_least: 15
    of_gauges: 21
  id: western-gauges-budyko
  last_run: '2026-12-14T18:54:39+00:00'
  result:
    gauges_in_limits: 18
    n_gauges: 20
    pass: false
    r2: -1.521
    snapshot: canon/snapshots/results/budyko-water-balance.json
    w: 0.1
  runner: canon/checks/budyko_water_balance.py
contributors:
- christinesu
edges:
- field: physics
  note: a supply-and-demand limit, like a reaction limited by the scarcer reagent
  to: energy-water-limitation
  type: ANALOG_OF
- note: what doesn't evaporate becomes the storage that recession drains
  to: streamflow-recession-law
  type: INFORMS
evidence:
- doi: 10.1029/2003WR002710
  note: one-parameter curve fitted to 470+ catchments
  ref: Zhang, Hickel, Dawes, Chiew, Western & Briggs 2004, Water Resources Research
    40
  role: origin
  type: paper
- product: daily discharge; ERA5 precipitation and FAO-56 reference ET
  role: check
  source: usgs-nwis+era5
  type: dataset
id: budyko-water-balance
kind: empirical_law
known_exceptions:
- catchments that gain or lose groundwater across their boundaries
- heavily irrigated or regulated catchments
- snow-dominated basins where precipitation is badly measured
layer: ecosystem
name: Catchment water balance follows dryness
open_questions:
- Is w a property of vegetation, soils, or of how rain arrives through the year?
regime:
  conditions:
  - long-term means (decades), where storage change is negligible
  - basin-average P and PET; point values are a rough stand-in
  scales:
  - catchment
  - long-term mean
  taxa: []
statement_formal: E/P = (1 + w·D) / (1 + w·D + 1/D), D = PET/P, with E/P ≤ min(1,
  D)
statement_plain: 'Over many years, the share of a catchment''s rain and snow that
  goes back to the air rather than down the river rises with how dry its climate is,
  along one curve, never exceeding the water available or the energy to evaporate
  it.

  '
status: conjecture
variables:
- meaning: long-term evaporation (P − Q)
  symbol: E
  unit: mm/year
- meaning: long-term precipitation
  symbol: P
  unit: mm/year
- meaning: potential evapotranspiration (evaporative demand)
  symbol: PET
  unit: mm/year
- meaning: dryness index PET/P
  symbol: D
  unit: dimensionless
- meaning: catchment parameter (plant-available water)
  symbol: w
  unit: dimensionless
---

**Status note.** `conjecture` in this canon until checked with basin-average
data and reviewed. The pattern is long established in hydrology; the
question here is whether the canon's open data can see it.

## What it says

Rain and snow that fall on a catchment either leave down the river or go back
to the air. In wet, cool places most of it runs off; in dry, warm places most
evaporates. Plot the evaporated share against the climate's dryness (how much
water the air could take, divided by how much falls) and catchments line up
along one curve. They cannot go above the water available, or above the
energy available to evaporate it.

## How it is checked here

Twenty-one undammed western rivers, water years 1981–2020: river flow from
USGS gauges, rain and evaporative demand from the ERA5 weather record at each
gauge. The check was written down before it ran, including a rule for what a
failure would mean.

## The weak point

ERA5 at one grid cell near the gauge is not the rain that falls over the
whole mountain basin above it, and reanalyses are known to miss mountain
precipitation. If that makes rivers appear to carry more water than fell,
the check says the data cannot test the pattern, rather than calling the
pattern wrong.

## First result (2026-12-14): the check failed

Two parts were written down before the run. The first passed: 18 of 20
gauges sat inside the physical limits (Austin Creek had too few complete
years and was left out; the Skykomish and East Fork Lewis carried more water
than ERA5 says fell on them). The second failed: the single curve explained
none of the spread between gauges, and its parameter ran to the edge of the
search range. Most points sit well below the curve: by these numbers the
rivers lose far less to evaporation than their dryness predicts.

The likeliest reason is the weak point named in advance: one grid cell of
ERA5 near the gauge misses much of the snow and rain on the mountains above
it, so precipitation is too low and evaporation (P − Q) comes out too small.
But the test said this counts as a fail, and it stays a fail. The pattern
itself is not refuted; this canon's data could not confirm it. A fair retest
needs basin-average precipitation (for example PRISM or Daymet over each
watershed boundary) and is noted as the next step.
