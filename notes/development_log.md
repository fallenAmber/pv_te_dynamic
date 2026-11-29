# Development log

Every decision, with its reason, on the day it is made (ground rule 4). Move this file to `notes/development_log.md` in the project repository once it is branched.

## 2026-11-29

**Split decided: development 2019–2020, held-out test 2021–2022.**

- The 12 network nodes are DKASC sites 3, 7, 8, 9A, 10, 11, 12, 13, 14, 16A, 17 and 18. The mapping comes from the source IDs in the DKASC download form; see `dkasc_node_map.md`.
- Every device fault in the 2021 DKASC notes is on a site outside the network: sites 33 and 34, and the metering trip on sites 23–38. The remaining 2021 entries are data outages.
- The data show two localized node faults in 2021–2022. Both were found by counting near-zero output while GHI was above 400 W/m²:
  - Site 8 (M4_A) failed abruptly on 2021-09-11 and recovered on 2022-04-30. This fault is not in the 2021 notes.
  - Site 10 (M7_A) dropped out intermittently from 2022-05-24, was at zero output 50% or more of the time from 2022-07-22, and reached 100% in Oct–Nov.
  - Site 12 (M5_B) had weak intermittent dropouts from 2022-06-11, on only 7 days with 20% or more zero output.
- The development years hold only site-wide outages (Nov 2019 HV outage, Jun 2020 power outage) and one undated node fault (site 17 inverter, replaced 2019-05-09).
- Added `Alice_Springs_2022.csv` from DKASC (accessed 2026-11-29) to `pv_te_monitoring/data/dkasc/`. Its header is identical to 2021's, and all 12 nodes have complete daytime coverage in 2019–2022.
- The weather station fault from 2020-03-06 to 2020-03-10 corrupts z. Exclude those windows from estimation and from the null.

**Caveat logged.** I looked at the held-out years only to date these faults, using output dropouts and nothing else. No TE, network or detector output for 2021–2022 has been viewed. The onset dates were chosen to define events, not to tune anything.

**Phase 1 build (same day).**

- **Repository.** Created `pv_te_dynamic/` as a new git repository. `pv_te_monitoring_updated` is not a repository of its own: it sits inside the home-folder repository, which has no commits. Its `src/` and `tests/test_corrections.py` were copied in unchanged to keep the prior validated TE code for the Phase 2 prior-result check. Four copied tests were dropped because they import journal scripts that were not copied. Raw data is symlinked from `pv_te_monitoring/data/`, not copied.
- **Environment.** `.venv` with Python 3.12, using the prior project's pinned numpy, pandas, scipy and matplotlib, plus pvlib 0.16.1, pyarrow and pytest.
- **Fixed node set.** The 12 nodes are fixed by DKASC source ID in the config, instead of the prior "top 12 by coverage", so adding 2022 cannot change the node set.
- **DKASC's PR column is not used.** It equals power ÷ (capacity × tilted irradiance), and the tilted pyranometer is missing for 68–100% of daytime bins in May–Oct 2019, 40% in Apr 2020, 34% in Feb 2021 and 28% in Jun 2022. During those gaps the PR column goes above 150% on every node at once. The prior pipeline clipped these values to 150, so the prior TE results carry identical saturated values across all nodes in those months; this includes the weeks around the Nov 2019 event.
  - Decision: active power is the required node signal. PR is recomputed from power and tilted irradiance where tilted irradiance is at least 50 W/m², and left missing elsewhere (`pr_complete` flag).
  - The node signal for TE (power, PR, or normalized power) is a Phase 2 feasibility decision.
- **Gap rule changed from the prior pipeline.** A gap is filled only if the whole gap is 4 rows or fewer and lies inside one day; longer gaps stay missing. The prior pipeline filled the first 4 rows of any gap. On the real data no power or temperature value needed filling, so this has no effect.
- **Result.** 57,130 daytime rows (2019: 14,665; 2020: 14,342; 2021: 13,991; 2022: 14,132), all daytime bins kept. 55,474 valid transitions. GHI and temperature cover 95–100% of astronomically daytime bins each year. `results/phase1/coverage_by_year.csv` has the full table.
- **Clear-sky index.** Ineichen with default turbidity reads about 10% low here: the median kt on 53 clear days is 1.10, flat across hours. Morning and afternoon are symmetric at zero timestamp offset (1.10 vs 1.08), so timestamps are local ACST. A constant scale does not affect equal-frequency bins or variability regimes, so it was left as is.
- **Weather-station fault (6–10 Mar 2020).** Only 17 daytime rows survive, all flagged `excluded`; the other days fall below the GHI filter.
- **Another node fault found in development.** Site 17 (M4_B) is at near-zero output from the first day of the data until its inverter replacement on 9 May 2019. Its onset is before the study period, so it counts for localization only.
- **Events.** `data/events.csv` lists 24 events with eligibility rules written into `preprocessing/build_events.py` before any TE or network output was viewed.
  - Usable for early warning: development E05 (Nov 2019 HV outage) and E12 (Jun 2020 grid outage), both site-wide; test E20 (site 8), E23 (site 10) and E24 (site 12), all local.
  - Usable for localization: E01 (development) and E20, E23, E24 (test).
- **Open issue for Phases 5–6.** The development years have no local fault with an observed onset, so the local-alarm parameters (κ, m, q) cannot be tuned on real development events. They need injected faults in development windows, which moves part of the fault injection from Phase 7 into Phase 6.

## 2026-11-29 (Phase 2)

- **Estimator.** `te/estimator.py`: plug-in conditional TE for all 132 pairs at once, I(x_i(n); x_j(n+1) | x_j(n), z(n+1)). It uses equal-frequency bins fitted within each window (ties share a bin) and valid transitions only. Effective TE = observed TE − surrogate mean. Benjamini–Hochberg is applied across the 132 pairs. Tests compare it with brute-force counting.
- **Surrogate method changed from the plan.** Whole-day circular shifts allow only D−1 distinct surrogates (13 for a 14-day window), so BH could never admit an edge. Replaced by day-block derangements: the source's days are permuted with no day left in place. Time of day is kept, so the source's daily shape is in the null while its alignment with the target and z is broken. Thousands of distinct surrogates are possible.
- **Synthetic validation** (`figures/synthetic_validation.png`; 30 runs, 28 days, 3 bins, S = 499). Three systems share an irradiance driver, with one true link 1→3.
  - Raw power: unconditional TE finds spurious edges on every pair (27–60% of runs), and conditional TE finds nothing, not even the true link. Three equal-frequency bins of raw power keep almost only the shared driver.
  - Power ÷ irradiance with conditioning: the true link is found in 100% of runs and the spurious pairs in 0–3%, except the reverse pair 3→1 at 13%, a leak from coarse binning. The report should state this.
- **Prior-result check** (`results/phase2/prior_result_check.json`). Unconditional TE, 6 bins, 2019–2021, Spearman correlation of net flow with the saved prior result:
  - A, the prior pipeline as it was: 43,044 rows reproduced, ρ = 0.93, same top source (M1_A).
  - B, A with the tilted-sensor outage rows dropped: ρ = 0.81.
  - C1, new master, power: ρ = 0.88.
  - C2, new master, power ÷ GHI: ρ = 0.73.
  - Verdict: the hierarchy reproduces. The clipped-PR artifact contributes to it but does not create it. No stop needed.
- **Node signal** (`results/phase2/feasibility_signal.csv`; 14 days, 3 bins, z = kt, S = 999).
  - Power: 0% edge density. Power ÷ GHI: 34%. PR from tilted irradiance: 2%, but only 36 of 50 windows have it.
  - On identical rows, power ÷ GHI still gives 36% against 11% for PR. Conditioning power ÷ GHI on the tilted/horizontal ratio drops it to 3%, so the extra edges come from a shared irradiance-geometry factor, not from the systems.
  - Diffuse irradiance (DHI) is complete in 2019–2022, including Jun 2022 when the tilted sensor is out. Conditioning power ÷ GHI on (kt, diffuse fraction) gives 2% at 14 days with all 50 windows.
  - DHI and diffuse fraction were added to the master. The new master hash is in the build metadata.
- **Grid** (`results/phase2/feasibility_grid_power_over_ghi.csv`; windows of 7, 14, 21 and 28 days × 2, 3 and 4 bins × four conditioning sets, S = 199, z-score density).
  - Diffuse-fraction conditioning only works with 3 or more bins; with 2 bins it is too coarse.
  - Adding temperature leaves 1.5 samples per cell or fewer at every window length.
  - With (kt, diffuse fraction) and 3 bins: 14 days gives 2.2 samples per cell and stability 0.25; 21 days gives 3.4 and 0.33; 28 days gives 4.5 and 0.44.
- **Decision gate (proposed, pending author sign-off).** Power ÷ GHI; 28-day windows with a 7-day step; 3 bins; z = (kt, diffuse fraction) at n+1; S = 2,999 day-block derangements; q = 0.05.
  - Confirmed with exact p-values on development data (26 windows): edge density 42%, stability ρ = 0.43, median plug-in bias 0.078 bits (removed by effective TE).
  - Cost is about 5 s per window, roughly 18 minutes per sequence.
  - Trade-off: 28-day windows coarsen lead-time resolution. The site 10 decline (about 2 months) fits; the abrupt site 8 failure will mostly test localization.

- **Phase 2 settings locked** (same day, author approved): power ÷ GHI, 28-day windows with a 7-day step, 3 bins, z = (kt, diffuse fraction), S = 2,999, q = 0.05. Tagged `phase2-estimator-locked`. This is not the Phase 6 pre-specification tag.

## 2026-11-29 (Phase 3)

- **Sequences built** with the locked settings (`results/networks/{cte,ute,pc}.npz`; each stores raw weights, effective weights, surrogate means, p-values, adjacency and transition counts per window).
  - 205 windows of 28 days, starting every 7 days from 2019-01-01. Each window is labelled by its end date.
  - 3 windows were skipped for having less than 70% of days present. They start 2021-01-12, 2021-01-19 and 2021-01-26 and cover the 27 Jan – 10 Feb 2021 data outage, leaving 202 windows.
  - The last window ends 2022-12-26, so 27–31 Dec 2022 fall in no window.
  - Runtime: conditional TE 7 min, unconditional TE 5 min, partial correlation 0.5 min, on 8 workers. Each window has its own seed.
  - A window that spans 2020/2021 is assigned to a split by its end date.
- **Partial-correlation network** (`networks/partial_corr.py`). Each series is regressed on the same z, quadratic with interactions; the residuals are correlated at lag 0. Significance uses the same day-block derangements, with the p-values averaged over the two directions, and BH across the 66 pairs. Tests check that the shared driver is removed and residual coupling is detected.
- **Check passed** (`results/phase3/edge_density_summary.csv`). Structural only, with no event-centred views.

  | Sequence | Dev median density | Test median density | Windows above 95% density |
  |---|---|---|---|
  | Conditional TE | 0.45 | 0.26 | 0 |
  | Unconditional TE | 0.85 | 0.80 | 9 (dev) |
  | Partial correlation | 0.92 | 0.83 | 46 (dev), 36 (test) |

  Conditioning roughly halves the TE edge density.
- **Finding.** The partial-correlation network is complete in 82 of 202 windows. Same-time residual correlation remains after regressing on z, which may be shared weather not captured by (kt, diffuse fraction) or shared soiling. Its topology will therefore carry little information, and its detector will rely on weight changes. This must be stated when comparing it with TE in Phase 5.

## 2026-11-29 (Phase 4, development windows only, 101 per sequence)

- **Outputs.**
  - Figures: `figures/phase4_node_heatmaps_{cte,ute,pc}.png` and `figures/phase4_global.png`.
  - Tables: `results/phase4/{global_null,degree_dominance,events,weather_check}.csv`.
  - Changes compare window t with t−4, so the two 28-day windows do not overlap.
  - Triangles and degree correlation use the undirected projection, as stated in `networks/metrics.py`.
- **Degree dominance (the professor's 12-node comment) is confirmed.**
  - Conditional TE triangle counts lie inside the 95% band of a degree-preserving null in 86% of windows. The observed series tracks the null mean with R² = 0.985.
  - Degree–degree correlation lies inside its null band in 88% of windows.
  - Unconditional TE gives the same picture (90%, R² = 0.98). Partial correlation gives 55% for triangles, but it is mostly complete.
  - So the higher-order structure here is what the degree sequence implies.
  - Strength adds little beyond degree for conditional TE: R² of the strength change on the degree change is 0.87 (in) and 0.90 (out).
  - Incident-edge turnover is partly separate: R² = 0.56 on the absolute degree change, and 27% of turnover is edge swaps at unchanged degree.
- **Seasonal regime (new finding).** Conditional TE density follows the weather regime: about 0.1–0.2 in Dec–Mar and 0.5–0.8 in Apr–Oct, in both years.
  - Spearman correlation with window mean clear-sky index is +0.61, with diffuse fraction −0.57, with temperature −0.50, with kt variability −0.35.
  - Clearer, cooler windows carry more detectable coupling.
  - Implication for Phase 5: the weather-stratified null should be able to define regimes by kt level or diffuse fraction, not only kt variability. The choice is made on development data in Phase 6, as the plan says.
- **Events** (robust z above 3 against event-free development windows, maximum over the windows whose end falls in the 28 days after onset):

  | Event | Expected | Conditional TE | Unconditional TE | Partial correlation |
  |---|---|---|---|---|
  | E01 site 17 inverter replaced (M4_B) | local | spread: M4_B plus 3 others | spread: M4_B plus 2 | **localized: M4_B only** |
  | E05/E06 HV outage + cleaning (Nov 2019, overlapping) | site-wide | spread: 4 nodes | spread: 11 nodes, global turnover z = 4.6 | absent |
  | E12 grid outage (Jun 2020) | site-wide | localized: M6_B only | spread: 4 nodes | absent |

  Caveat: the Nov 2019 change coincides with the seasonal density drop, which recurs in Nov 2020 with no event, so it cannot be attributed to E05/E06. The two site-wide outages are mostly data gaps of 2–7 days inside 28-day windows.
- **Expected signatures, verdict on development data.**
  - Row 1 (local fault → the affected node changes): partly supported. The right node is flagged in all three sequences, but TE also flags other nodes. Only one local development event exists, and it is a recovery, not a fault.
  - Row 2 (site-wide → many nodes change together): weakly supported for unconditional TE, inconclusive for conditional TE (E12 shows one node).
  - Row 3 (weather change → change in unconditional TE and partial correlation, little in conditional TE): **rejected as stated**. The level of conditional TE density depends strongly on the weather regime. The 4-week changes track weather changes weakly in every sequence (|ρ| ≤ 0.23), and no more weakly for conditional TE than for the others.
- **Decision gate.** Degree and strength carry most of the structural variation, so the detector uses the node-level local score as planned: equal weights on the standardized absolute changes in in- and out-degree, in- and out-strength, and incident turnover. The weights are not tuned (ground rule).
  - Degree and strength are highly collinear (R² of about 0.9), so the score effectively double-weights degree. The Phase 7 feature ablation (degree only, strength only, turnover only, combined) tests this.
  - Turnover stays in because it carries information beyond degree.
  - Carried to Phase 5: regime definitions to compare are kt variability (as planned), kt level and diffuse fraction.

## 2026-11-29 (Phase 5)

- **Detector** (`detection/core.py`). Every method produces a raw score l[t, i] and then goes through the same regime assignment, weather-stratified null (moving-block bootstrap, 4-window blocks) and alarm rules. κ, m, q, H and the regime definition are left for Phase 6.
  - Local score: equal-weight sum of robust-z changes in in- and out-degree, in- and out-strength, and incident turnover between consecutive windows (t−1 → t, 7 days apart). Each component is standardized per node over event-free development windows.
  - Plan ambiguity resolved: a site-wide alarm fires when at least q nodes exceed κ. Otherwise, local alarms fire for nodes above κ for m consecutive windows. Site-level methods alarm when s > κ for m consecutive windows.
  - Regime definitions available to Phase 6: kt variability (as planned), kt level and diffuse fraction (from Phase 4), with 2 or 3 regimes at development quantiles.
- **Null baseline.** 62 of the 101 development windows are event-free. Windows overlapping any event that touches the network, or the preceding window's span, are excluded; data-only outages and the planned cleaning are excluded too.
- **Methods** (`detection/build_scores.py` → `results/detection/raw_scores.npz`):
  - `proposed`: conditional TE.
  - `pc_network`: the identical detector on partial correlation.
  - `ute_network`: the identical detector on unconditional TE, for the Phase 7 ablation.
  - `pairwise_dte`: the prior-pipeline pairwise ΔTE on unconditional TE; each node's score is the maximum robust-z over its incident pairs.
  - `pr`: weather-corrected PR drop, following Dierauf et al. γ = −0.004/°C (generic), NOCT 45 °C, T_typ is the irradiance-weighted development mean. The reference is the median PR of windows 28–56 days earlier. Where the tilted sensor is out (12.9% of rows), irradiance on the tilt is modelled from GHI and DHI by isotropic transposition, fitted to the sensor on development rows (tilt 16°, azimuth 350°, median error 17 W/m²).
  - `graph_distance`: Frobenius distance between consecutive conditional-TE effective-weight matrices.
  - `graphscope`: compact MDL re-implementation (`baselines/graphscope.py`).
- **GraphScope gate.** 22 change points in 101 development windows, so the segmentation is not trivial at 12 nodes. GraphScope is kept and Barnett & Onnela is not needed. It is parameter-free, so it has no κ to select. It changes segment about every 4.6 weeks on development data, which suggests it will tend to alarm on weather and seasonal changes.
- **Tests:** 41 pass, covering alarm rules, regimes, the null, the local score and GraphScope on a synthetic change.
- **Smoke test:** placeholder thresholds were run on development data only to confirm the pipeline runs for every method. These counts are not results.

## 2026-11-29 (Phase 6, before the held-out run)

- **Fault injection** (`detection/inject.py`, `results/detection/injected/`). 18 scenarios in event-free development periods: 3 fault types (30% step loss; gradual derating to 30% over 42 days; intermittent 1–3 h midday zero-output blocks on 20% → 80% of days) × 3 nodes (M1_A, M3_A, M6_A, on different meters and in no held-out event) × 2 onsets (2019-07-15, 2020-09-01). Each fault lasts 56 days.
  - All 3 sequences were recomputed for the affected windows with the original per-window seeds, and all scores were rebuilt. Injected windows were removed from that scenario's null baseline. Runtime 19 min.
- **Evaluation definitions** (`evaluation/metrics.py`).
  - Detection: an alarm in [onset − H, onset + 28 d]. Lead = onset − first alarm.
  - Localized: the first alarm is local and on the affected node.
  - False alarms: alarm episodes that start outside every event interval, per event-free month.
  - **H is fixed at 28 days, not selected.** Selecting H by detections only ever picks the largest; this deviates from the plan.
  - **Injected faults count only alarms at or after onset.** An injected fault has no precursor, so an earlier alarm is a false alarm. I made this correction after a first selection run showed a median "lead" of +21 days on injected faults, which can only come from chance.
- **Selection rule** (`detection/select.py`, identical for all methods). Among settings with at most 0.5 false-alarm episodes per event-free development month, maximize detections over 20 targets (18 injected plus real E05 and E12). Ties go to fewer false alarms, then more localizations, then larger κ, then larger m. Grid: regime feature {kt variability, kt level, diffuse fraction} × {2, 3} regimes × κ {2, 2.5, 3, 3.5, 4} × m {1, 2, 3} × q {3, 4, 6}.
- **Selected** (`config/config.toml [detector.*]`, `results/phase6/`):

  | Method | Regime | κ | m | q | Detected (of 20) | False alarms per month | Injected faults localized (of 18) |
  |---|---|---|---|---|---|---|---|
  | Proposed (conditional TE) | kt level, 2 | 2.0 | 1 | 3 | 20 | 0.48 | 2 |
  | Partial-correlation network | diffuse fraction, 3 | 2.5 | 1 | 6 | 10 | 0.40 | 2 |
  | Unconditional-TE network | kt level, 3 | 2.0 | 2 | 3 | 20 | 0.32 | 0 |
  | Pairwise ΔTE | diffuse fraction, 2 | 2.5 | 1 | 3 | 20 | 0.24 | 2 |
  | Weather-corrected PR | kt variability, 2 | 2.5 | 1 | 3 | 20 | 0.00 | 12 |
  | Graph distance | kt level, 3 | 2.0 | 2 | – | 3 | 0.00 | – |
  | GraphScope (no parameters) | – | – | – | – | 18 | 0.89 | – |

- **Development finding, recorded before the held-out run.**
  - The proposed method meets the false-alarm ceiling only at the bottom of the κ grid. After injection, its standardized score on the injected node peaks at a median of 1.5–2.0, below κ, so its injected "detections" come from other nodes or site-wide alarms. It localizes 2 of 18.
  - PR scores the injected node at medians of 8–30 and localizes 12 of 18.
  - Mechanism: equal-frequency binning is scale-invariant. A constant loss across a whole window leaves the bin codes unchanged, so only windows that straddle the onset, or faults that change the dynamics, can register in TE.
  - On direct output-loss faults, the development evidence points to Outcome C. The held-out events (site 8 abrupt failure; sites 10 and 12 intermittent dropouts) are the real test.
- **Real-event detections must be read against chance.** At the selected false-alarm rates, the chance that a random alarm lands in an event's 56-day detection window is about 0.59 for the proposed method, 0.80 for GraphScope and 0 for PR. `evaluation/heldout.py` reports this as `chance_detection_prob`.
- **Held-out script** (`evaluation/heldout.py`) is written and dry-run on development data only. Lead times get a Wilcoxon test only if at least 6 matched events exist; otherwise they are reported descriptively. With 3 held-out events, the comparison will be descriptive.
- **Locked:** this commit, tag `v1.0-locked`, 2026-11-29. The held-out run waits for the author's sign-off.

## 2026-11-29 (Phase 6, held-out run)

- **Run once** at `v1.0-locked`, with the author's sign-off: `evaluation/heldout.py --period test`. Outputs are in `results/heldout/` and `figures/heldout_E20.png`, `heldout_E23.png`, `heldout_E24.png`. No setting was changed afterwards.
- **Pre-specified results.**
  - Every method except graph distance "detected" 3/3, but at chance probabilities of 0.55–0.91.
  - Localized: 0/3 for every method.
  - False alarms per month: proposed 1.30 (development 0.48), PR 0.43 (development 0.00).
  - Lead times are descriptive (n = 3).
- **Exploratory, added after the run** (`evaluation/exploratory_affected_node.py`): the affected node's own score.
  - PR crosses 6–16 days after onset on all three events and peaks at 15.0, 14.7 and 4.6.
  - The proposed method never crosses on sites 10 or 12 after onset, and crosses only weakly (2.48) for site 8, 51 days after onset.
- **E24 onset is mis-specified.** The data-derived 11 Jun 2022 comes after the DKASC note of site 12 intermittent faults from Feb 2022, and scores were already elevated before the recorded onset. It is left unchanged because the event list was pre-specified; this is stated in the report.
- **Outcome decision: C.** There is no improvement over PR. Network structure does change around events, but the proposed detector adds no practical warning, and localization (Outcome B) is not supported. Conditioning did not reduce held-out false alarms: the unconditional-TE network had 0.65 per month against 1.30 for conditional TE. Per-event notes are in `results/heldout/event_notes.md`.

## 2026-11-29 (Phase 7 extensions, post-lock, locked settings only)

All Phase 7 work comes after the lock. It changes no pre-specified setting and is reported as additional analysis. The conditioning ablation moved into Phase 6 and is reported there.

- **Estimator change (backward compatible).** `te/estimator.py` gained a `lag` argument with default 1, needed for the lag sensitivity. A re-run of a stored conditional-TE window reproduces it exactly (TE and p-values), and a brute-force test covers lag 2.
- **Null ablation** (`results/phase7/null_ablation.csv`): one global null against the locked weather-stratified null, with the same κ, m and q.
  - Stratification never reduced held-out false alarms. Proposed: 1.30 vs 1.30 per month. Partial correlation: 1.09 stratified vs 0.22 global. Unconditional TE: 0.65 vs 0.22. PR: 0.43 vs 0.22.
  - The weather-stratified null does not earn its place.
- **Held-out fault injection** (`extensions/inject_heldout.py`, `injection_eval.py`, `figures/phase7_fault_injection_response.png`). 27 scenarios: step, gradual and intermittent faults × 10, 30 and 50% severity × M1_A, M3_A, M6_A, onset 2021-04-15, S = 2,999.
  - A first run at S = 999 was stopped. Fewer surrogates in the injected windows alone would have changed BH edge admission there and faked a structural change.
  - Detection counts are uninformative: every method except graph distance "detects" 27/27 because held-out false-alarm rates are about 1 per month. The figure therefore shows the affected system's response against the same systems and dates without injection.
  - Proposed: 3.3–4.5 at every severity, against 3.45 without injection, so **no fault signal**. It localizes 0/27.
  - PR: 3–31, rising with severity, against 1.9. Partial correlation: up to 4.8, against 0.5. Unconditional TE: up to 5.7 for gradual faults, against 1.75.
  - Localized at 30–50% severity: PR in most scenarios, partial correlation in 8 of 18, pairwise ΔTE in 8 of 18, proposed in 0.
- **Feature ablation** (`results/phase7/feature_ablation.csv`), locked κ and regime.
  - Turnover only: the lowest false alarms (0.87 per month held-out) and the only variant that localizes any injected faults (8/27).
  - Degree only, strength only and combined: 0/27.
  - None responds to the real held-out events (affected-node maximum ≤ 3.5).
  - Incident-edge turnover carries what little fault-specific signal the conditional-TE network has.
- **Sensitivity** (`results/phase7/sensitivity.csv`), one setting at a time, S = 999. The base at S = 999 matches S = 2,999 (density 0.43 vs 0.45).
  - Lag 2 and 3 lower density to 0.17 and 0.08, so coupling is mostly at lag 1.
  - Bins 4 and z + temperature give empty networks (density 0), confirming the Phase 2 feasibility limits. Their large E20 scores are an artifact of standardizing changes in an empty network.
  - No variant responds consistently to the three held-out events, so Outcome C is robust to these settings.
- **PVDAQ replication** (`results/phase7/pvdaq_replication.json`, `figures/phase7_pvdaq_density.png`). 5 systems, 2018–2020, 100 windows. Conditioning uses an empirical clear-sky index because the site has no diffuse sensor.
  - Weather-regime dependence replicates: conditional-TE density correlates with the window's clear-sky index (ρ = +0.44, against +0.61 at DKASC).
  - Density peaks in each site's clear, dry season: Jun–Aug at Las Vegas, the southern winter at Alice Springs.
  - Triangles lie inside the degree-preserving null in 100% of windows, which is nearly automatic with 5 nodes.
  - R² of strength change on degree change is 0.59.
