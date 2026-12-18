# Spec 035: Baseflow Index as a Basin Trait

> Phase 6 — pattern node from the stub list (`baseflow-groundwater-storage`).
> Network: none (committed USGS daily snapshots). Written 2026-12-18.

## Why

"What usually follows a dry winter?" depends on how much of a river comes
from slow storage (groundwater, deep soil) rather than straight off the land.
Hydrologists summarize that as the baseflow index (BFI): the share of a
year's flow that is baseflow. The pattern to check: BFI is a stable trait of
a basin. Rivers differ from each other far more than a river differs from
itself year to year. If it holds, one number per river tells a rancher or a
fire district how well late-summer flow will hold up.

Origin: Institute of Hydrology (1980), *Low Flow Studies* report 1;
Lyne & Hollick (1979) digital filter; Smakhtin (2001), J. Hydrol.
240:147-186, doi:10.1016/S0022-1694(00)00340-1 (low-flow review).

## Test (written before any run)

Data: the 21 unregulated gauges with committed daily snapshots
(`budyko_water_balance.SITES`). Water years with ≥ 360 days; gauges with
≥ 30 such years.

Method: Lyne–Hollick filter, alpha = 0.925, three passes (forward,
backward, forward), baseflow capped at total flow. Annual BFI = baseflow
sum / flow sum for each water year.

**Pass** if both:
1. ICC(1) of annual BFI across gauges (one-way random effects: share of
   variance that lies between gauges) ≥ 0.6.
2. Spearman correlation of each gauge's mean BFI in the first half of its
   years vs the second half ≥ 0.8.

Reported, not part of pass/fail: each gauge's mean BFI and its year-to-year
standard deviation.

Caveat stated first: the filter's BFI depends on its parameter, so values
are comparable between rivers only under the same filter. Snowmelt rivers
get a high BFI partly because melt is slow, not only from groundwater.

## Build

- `canon/checks/baseflow_index.py`: filter, annual BFI, ICC, split-half
  test; writes `canon/snapshots/results/baseflow-index.json`, a figure, and
  `checks[0]` (`id: western-gauges-bfi-stability`) on the node.
- `canon/patterns/baseflow-groundwater-storage.md` (status `conjecture`);
  remove the id from `_stubs.yaml`.
- Tests: the filter conserves volume (baseflow ≤ flow, constant flow gives
  BFI = 1); ICC is near 1 for well-separated groups and near 0 for noise;
  an offline run on three synthetic gauges.
- Regenerate `canon/SCORECARD.md`; `tools/canon_ci.py` must pass.
