# Spec 028: Second Check for the Melt-Timing Link — Western Rivers

> Phase 6 — "what usually follows" links need confirmation beyond the sites they were found at
> (DIRECTION.md principle 4). Network: none (spec 027 snapshots). Written 2026-12-08, before any run.

Same method and split as spec 026 (train water years ≤ 1990, test after;
Model A volume only, Model B volume + center of timing), applied to the 8
spec-027 gauges in MT, ID, CO, WA, UT.

**Expectation (do not change after the run):** at ≥ 5 of 8 gauges, the CT
coefficient is positive in training **and** Model B beats Model A out of
sample. Written to the node `earlier-melt-lower-late-summer-flow` as
`checks[1]` (`id: west-ct-latesummer-oos`). Runner:
`canon/checks/melt_timing_summer_flow_west.py`. One test: offline run
completes and uses only the 8 western gauges.
