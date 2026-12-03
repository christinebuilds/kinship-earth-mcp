# Spec 026: First "What Usually Follows" Link — Earlier Melt, Lower Late-Summer Flow

> Phase 6 — DIRECTION.md design principle 2: "Cross-system links are chains with time
> lags. Each link is tested on years the model never saw."
> Priority: P1 · Effort: 1 session · Network: none (uses spec 025's committed USGS snapshots)
> Written and built 2026-12-03.

## The claim

At snowmelt rivers, a year whose flow comes **earlier** (lower center of
timing, CT) has **lower August–September flow** than a year of the same total
volume with later timing. The volume control matters: dry years both melt
early and run low, so without it the link would only restate "dry years are
dry".

## Expectation (written before any run; do not change after)

At each of the five spec-025 gauges, fit on water years ≤ 1990 and test on
water years > 1990:

- Model A: log(Aug–Sep mean flow) ~ log(annual volume)
- Model B: Model A + CT

**Pass** if, at a majority of gauges, (1) the CT coefficient in Model B is
positive in the training years, and (2) Model B's out-of-sample RMSE on the
test years is lower than Model A's. Report both conditions per gauge.

## Build

- `canon/checks/melt_timing_summer_flow.py`: per water year, CT (reuse
  `snowmelt_timing.center_of_timing`), annual volume, Aug–Sep mean flow;
  OLS fits with numpy; train/test split at 1990; result JSON, figure
  (test-year predicted vs observed, A and B), node update.
- Node `canon/patterns/earlier-melt-lower-late-summer-flow.md`:
  `kind: empirical_law`, `status: conjecture`, edges `DERIVES_FROM` →
  `earlier-snowmelt-streamflow-timing`, `INFORMS` → `streamflow-recession-law`.
  Body says plainly that this is a tested link, how it was tested, and what
  it would and would not mean for a rancher or fire district.

## Tests

1. Synthetic data where late flow depends on CT given volume: B beats A out of sample and the CT coefficient is positive.
2. Synthetic data where it does not: B does not beat A by more than noise; the check reports it.
3. Train/test split never puts a year in both sets.
4. Canon CI passes with the new node.
