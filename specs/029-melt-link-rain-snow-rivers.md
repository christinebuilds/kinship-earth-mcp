# Spec 029: The Melt-Timing Link at Rain-and-Snow Rivers

> Phase 6 — the open question on node `earlier-melt-lower-late-summer-flow`: does the
> link hold lower in the range, where ranchers and fire districts are?
> Network: api.waterdata.usgs.gov (reachable). Written 2026-12-10, before any run.

## Gauges (no REGULATED flag in the USGS peak record; checked 2026-12-10)

| Gauge | Name |
|---|---|
| USGS-11335000 | Cosumnes R at Michigan Bar, CA |
| USGS-11413000 | N Yuba R below Goodyears Bar, CA |
| USGS-12134500 | Skykomish R nr Gold Bar, WA |
| USGS-12167000 | NF Stillaguamish R nr Arlington, WA |
| USGS-14222500 | East Fork Lewis R nr Heisson, WA |
| USGS-14113000 | Klickitat R nr Pitt, WA |

Left out: Cedar R nr Cedar Falls (water-supply operations upstream not ruled
out), Sacramento R at Freeport (regulated).

## Expectation (do not change after the run)

Same method and split as specs 026 and 028. **Pass** if at ≥ 4 of 6 gauges
the CT coefficient is positive in training **and** timing improves
out-of-sample error. Stated prediction: the link will be **weaker** here than
at snowmelt rivers, because in rain-fed years the center of timing follows
storms, not melt. A fail is a useful result and goes on the node as
`refuted_in_regime` evidence for rain-dominated rivers, not hidden.

## Build

`canon/checks/melt_timing_summer_flow_rainsnow.py` (reuses spec 026), written
to the node as `checks[2]` (`id: rainsnow-ct-latesummer-oos`); snapshots for
the 6 gauges; one offline test.
