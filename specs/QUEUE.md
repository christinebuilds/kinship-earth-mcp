# Spec Queue — Autonomous Nightly Sessions

> This file is the source of truth for what the nightly autonomous session should work on.
> Each session reads this file, picks the next `ready` spec, executes it, and marks it `done`.

## How It Works

1. Session starts, reads this file
2. Finds the first spec with status `ready`
3. Reads that spec file for detailed instructions
4. Executes the spec: build, test, commit, push
5. Updates this file: marks spec as `done`, adds completion notes
6. Opens a PR or pushes to the feature branch
7. Writes a burn-down summary as a commit message

## Queue Status

| # | Spec File | Status | Target Date | Completed | Notes |
|---|-----------|--------|-------------|-----------|-------|
| 1 | `001-conversation-storage.md` | done | 2026-04-16 | 2026-04-15 | Phase 3.2 |
| 2 | `002-auth-proxy.md` | done | 2026-04-17 | 2026-04-15 | Phase 3.1 |
| 3 | `003-auth-integration.md` | done | 2026-04-18 | 2026-04-15 | Phase 3.1 + 3.2 |
| 4 | `004-workflow-tools.md` | done | 2026-04-19 | 2026-04-15 | Phase 2.2 |
| 5 | `005-visualization-hints.md` | done | 2026-04-20 | 2026-04-15 | Phase 2.3 |
| 6 | `006-graph-scaffold.md` | done | 2026-04-21 | 2026-04-15 | Phase 4.1 |
| 7 | `007-graph-pipeline.md` | done | 2026-04-22 | 2026-04-15 | Phase 4.1 |
| 8 | `008-memory-tools.md` | done | 2026-04-16 | 2026-04-15 | Phase 4.2 |
| 9 | `009-supabase-proxy.md` | done | 2026-04-16 | 2026-04-15 | Phase 3.1 + 3.3 |
| 10 | `010-memory-ranking.md` | done | 2026-04-16 | 2026-04-15 | Phase 4.3 + integration |
| 11 | `011-ecosystem-state.md` | done | 2026-05-12 | 2026-05-11 | Phase 5.1 |
| 12 | `012-anomaly-detection.md` | done | 2026-05-13 | 2026-05-11 | Phase 5.2 |
| 13 | `013-event-synthesis.md` | done | 2026-05-14 | 2026-10-31 | Phase 5.3 |
| 14 | `014-new-data-sources.md` | done | 2026-05-15 | 2026-11-05 | Phase 5.4 |
| 15 | `015-honest-baselines.md` | done | 2026-11-13 | 2026-11-14 | Phase 6. Per-gauge day-of-year flow record (USGS daily paging + 7-day disk cache, gauge chosen from time-series-metadata), 30-yr ERA5 normals in one call with trend, state_builder wired, README note. Live: Russian River at Guerneville, 87 years of record. Mission Creek has no gauge (Radar decision filed) |
| 16 | `016-history-replay-scorecard.md` | blocked | 2026-11-14 | | Phase 6. Engine, scoring, CLI, report, figures done. 11 sourced flood peaks committed (USGS peak records). Blocked: no drought events — their sources are on hosts the runner cannot reach; Radar decision `kinship-scorecard-drought-sources`. Scorecard not published yet |
| 17 | `017-canon-schema.md` | done | 2026-11-15 | 2026-11-12 | Phase 6 — pattern files + graph extension (docs/CANON.md). Built early under old number 015; INFORMS edge type added 2026-11-13 |
| 18 | `018-first-node-taylor.md` | blocked | 2026-11-16 | | Phase 6. Built 2026-11-20: NEON get_product_data (cached), check runner with bootstrap CI + figure, node file (status conjecture until reviewed), stubs, 3 tests, graph load verified. Blocked: NEON data endpoint returns 403 without an API token (Radar `kinship-neon-token`). `ecology_memory_recall` cannot search patterns by name; left to spec 020 |
| 19 | `019-satellite-source-cards.md` | blocked | 2026-11-24 | | Written 2026-11-24. Source cards + MODIS greenness adapter. Blocked: every satellite host refused (modis.ornl.gov and others listed in the spec) |
| 22 | `022-neighborhood-companion.md` | done | 2026-11-14 | 2026-11-14 | Alongside river work: `ecology_whats_changed`, arrivals and departures near home. Not yet tried against live iNaturalist (host blocked for the runner) |
| 23 | `023-neighborhood-flood-outlook.md` | blocked | 2026-11-23 | | Queued by Christine 2026-11-28. Offline half done 2026-12-01: `flood_outlook.py` (rain windows, tide overlap, point-in-polygon, rule, summary, 311 aggregation) + 6 tests. Left: `flood_sources.py` adapters, MCP tool, scorecard — need api.open-meteo.com, api.tidesandcurrents.noaa.gov, data.sfgov.org |
| 24 | `024-recession-law-node.md` | done | 2026-11-27 | 2026-11-30 | Second canon node, first river pattern. Check passed 5/5 gauges (b 1.13–1.54); a falling at Klamath and Eel. Status conjecture pending review (Radar `kinship-review-recession-law`) |
| 25 | `025-earlier-snowmelt-timing-node.md` | done | 2026-12-02 | 2026-12-02 | Third canon node (drift as the pattern). 5/5 unregulated Sierra gauges earlier by 1.3–1.8 d/decade since 1950; CI excludes 0 at 1 gauge. Status conjecture |
| 26 | `026-earlier-melt-late-summer-flow.md` | done | 2026-12-03 | 2026-12-03 | First "what usually follows" link, tested out of sample (train ≤1990). 5/5 gauges: timing coefficient positive and out-of-sample error lower, by 1–9% |
| 27 | `027-snowmelt-timing-second-check.md` | done | 2026-12-04 | 2026-12-04 | Second check for snowmelt timing, 8 unregulated rivers in MT/ID/CO/WA/UT: 8/8 earlier, 5 with CI excluding 0. Reviewer re-asked (Radar `kinship-review-snowmelt-timing-2`) |
| 28 | `028-melt-link-western-check.md` | done | 2026-12-08 | 2026-12-08 | Second check for the melt-timing link: 7/8 western rivers pass out of sample (gains 10–26%); Animas fails |
| 29 | `029-melt-link-rain-snow-rivers.md` | done | 2026-12-10 | 2026-12-10 | Link at 6 rain-and-snow rivers: 6/6 pass (5–34% better out of sample). Predicted weaker; it was not |
| 30 | `030-timing-vs-spring-rain.md` | done | 2026-12-11 | 2026-12-11 | Timing adds beyond Apr–Jun rain at 6/6 rain-and-snow rivers (5–31%); ERA5 point rain caveat |
| 31 | `031-budyko-water-balance-node.md` | done | 2026-12-14 | 2026-12-14 | New node, check FAILED as pre-registered: 18/20 inside limits, but curve R² < 0 (point ERA5 likely misses mountain precipitation). Retest needs basin-average P (PRISM/Daymet) |
| 32 | `032-hurst-phenomenon-node.md` | done | 2026-12-15 | 2026-12-15 | New node, check FAILED as pre-registered: 3/19 rivers above their shuffle bar. Not counted: all 19 have H > 0.5 (median 0.62); per-river DFA is low-powered at ~100 years |
| 33 | `033-hurst-pooled-test.md` | done | 2026-12-16 | 2026-12-16 | Pooled Hurst test passes: median H 0.62 vs shuffled 95% 0.60; 19/19 above 0.5 vs shuffled 95% of 17 |
| 34 | `034-snowmelt-trend-block-bootstrap.md` | done | 2026-12-17 | 2026-12-17 | Block bootstrap: 6/6 still exclude zero; 13/13 negative. Timing residuals anti-persistent (lag-1 −0.2), so intervals ~20% narrower; original intervals were cautious |
| 35 | `035-baseflow-index-basin-trait.md` | done | 2026-12-18 | 2026-12-18 | Baseflow index node: ICC 0.86, split-half rank r 0.99 across 21 gauges, PASS. BFI 0.25 (Austin Creek) to 0.76 (Klickitat) |
| 36 | `036-baseflow-buffers-melt-link.md` | done | 2026-12-21 | 2026-12-21 | Does high BFI soften the early-melt effect? Spearman −0.30 (expected direction), p = 0.10, FAIL as pre-registered; n = 19, low power |
| 37 | `037-summer-low-flow-timing.md` | done | 2026-12-22 | 2026-12-22 | Early melt, earlier low point: 9/19 gauges clear (needed 10), FAIL as pre-registered; 16/19 positive; Boise/Salmon 10–14 days per 10 days of melt timing |
| 38 | `038-spring-warmth-melt-timing.md` | done | 2026-12-23 | 2026-12-29 | Warmer springs, earlier melt: 18/19 gauges, all 19 negative (also detrended), median −5.7 days per °C, PASS. Fetch had been blocked 12-23 to 12-28 by Open-Meteo's daily limit |
| 39 | `039-taylors-law-river-flow.md` | done | 2026-12-28 | 2026-12-28 | Cross-field Taylor's law on annual flow, 21 rivers: b = 1.69 (95% 1.51–1.87), R² 0.94, PASS. Node stays conjecture; NEON bird check still the ecological test |
| 40 | `040-june-first-late-summer-forecast.md` | done | 2026-12-30 | 2026-12-30 | June 1 forecast: adding Mar–May temperature to Oct–May volume beats volume alone out of sample at 19/19 gauges; median error −17%; about −15% Aug–Sep flow per °C. PASS |
| 41 | `041-june-first-forecast-beyond-trend.md` | done | 2026-12-31 | 2026-12-31 | Same forecast with a year term in both models: warmth helps at 5/19, FAIL as pre-registered. June 1 skill not yet separable from the long-term drift; temp coefficient still negative at 19/19 in training |
| 42 | `042-june-first-forecast-rolling.md` | done | 2027-01-01 | 2027-01-01 | Rolling 30-year refit: warmth improves the June 1 forecast at 17/19 (median −14% error; misses are the two most rain-fed rivers), PASS. Design chosen after 041; weighed with 040/041 |
| 20 | `020-canon-mcp-tools.md` | done | 2026-11-24 | 2026-11-25 | Five canon tools + ecology_memory_recall(pattern=...); 15 tests. Fully offline |
| 21 | `021-canon-ci-and-contributing.md` | blocked | 2026-11-26 | | Parts 1–2 done 2026-11-26: tools/canon_ci.py, docs/CONTRIBUTING-canon.md, 6 tests. Part 3 (workflow files, incl. the approved CI split that unsticks PR #17) needs a session allowed to edit .github/workflows |

### Status Key
- `ready` — spec is written, detailed, and executable autonomously
- `queued` — placeholder, spec not yet written (session should skip and flag)
- `proposed` — spec written, waiting on Christine's decision to queue it
- `in_progress` — currently being worked on
- `done` — completed, committed, pushed
- `blocked` — cannot proceed, see notes

## Inventory

- **Specs ready:** 0, plus 3 blocked on network access
- **Specs queued (need writing):** 3
- **Specs done:** 24
- **Buffer:** 0 ready. 016, 018, 019 blocked on hosts or the NEON token; 021 part 3 needs workflow-edit permission; 023 proposed

> When buffer drops to 2 or fewer, the next interactive session should prioritize writing more specs.
