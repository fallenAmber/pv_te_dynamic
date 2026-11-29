# Held-out evaluation: results, per-event notes, outcome decision

Run once on 2026-11-29 at tag `v1.0-locked` (`evaluation/heldout.py --period test`). Settings come from `config/config.toml`. Pre-specified results are in `summary.csv`, `event_results.csv` and `lead_time_tests.csv`. The affected-node check (`exploratory_affected_node.csv`) was added after the run, so it is labelled exploratory.

## Pre-specified results (3 events, 4.6 event-free months)

| Method | Detected | Localized | Median lead (days) | False alarms per month | Chance detection probability |
|---|---|---|---|---|---|
| Conditional TE network (proposed) | 3/3 | 0/3 | +26 | 1.30 | 0.91 |
| Partial-correlation network | 3/3 | 0/3 | +22 | 1.09 | 0.87 |
| Unconditional TE network (ablation) | 3/3 | 0/3 | +8 | 0.65 | 0.70 |
| Pairwise ΔTE (prior) | 3/3 | 0/3 | +8 | 0.43 | 0.55 |
| Weather-corrected PR | 3/3 | 0/3 | +19 | 0.43 | 0.55 |
| GraphScope | 3/3 | 0/3 | +19 | 0.87 | 0.80 |
| Graph distance | 0/3 | – | – | 0.00 | 0.00 |

- **Lead times** are compared descriptively (3 matched events < 6, as pre-specified).
- **False-alarm rates rose** in the held-out years: the proposed method from 0.48 to 1.30 per month, and PR from 0.00 to 0.43.
- **"Detected" means nothing on its own here.** For every method except graph distance, a random alarm would have a 55–91% chance of landing in a 56-day detection window at these false-alarm rates, so 3/3 is close to what chance gives.
- **No method's first alarm was a local alarm on the affected node.**

## Exploratory: the affected node's own score (locked κ)

| Event | Method | First crossing (days relative to onset; − = after) | Max s, 12 weeks before | Max s, 8 weeks after |
|---|---|---|---|---|
| E20 site 8 (M4_A), abrupt failure 2021-09-11 | proposed | −51 | 1.98 | 2.48 |
| | PR | −9 | 1.90 | **15.02** |
| | partial correlation | −23 | 0.86 | 11.31 |
| | pairwise ΔTE | −9 | 0.40 | 3.95 |
| E23 site 10 (M7_A), worsening dropouts from 2022-05-24 | proposed | never | 1.19 | 0.17 |
| | PR | −6 | 1.92 | **14.74** |
| | pairwise ΔTE | +1 | 4.38 | 6.19 |
| | partial correlation | +22 (before onset only) | 2.71 | 0.87 |
| E24 site 12 (M5_B), weak dropouts from 2022-06-11 | proposed | never after onset | 5.10 | 1.31 |
| | PR | −16 | 12.32 | 4.62 |
| | partial correlation | +19 | 10.28 | 0.72 |

## Per-event notes

**E20, site 8 abrupt inverter failure.** Output went to almost zero overnight and stayed there for 7 months.
- PR responded on the right node within 9 days and rose to 15 standard units.
- Partial correlation responded once, strongly (11.3), about 5 weeks after onset.
- The proposed score on M4_A barely moved. A node at constant near-zero output has all-tied ranks, so it falls into a single equal-frequency bin and simply drops out of the TE network. The change shows up only in the two or three windows that straddle the onset, and it was too small against the weather-driven variation in the other nodes.
- The proposed method's alarms in the window were site-wide or on other nodes.

**E23, site 10 worsening intermittent dropouts.** This is the event early warning was meant for: a gradual decline with midday dropouts.
- PR crossed its threshold 6 days after the first dropouts and kept rising as the dropouts became frequent.
- The proposed score on M7_A stayed near zero throughout. Its alarms before onset were on other nodes, about the time of the site 8 recovery (30 Apr 2022).
- Pairwise ΔTE on M7_A reached 4.4 one day before onset. This is a single case at a 0.55 chance level, so it is not evidence of a precursor.

**E24, site 12 weak intermittent dropouts.** The onset is mis-specified.
- My data-derived onset (11 Jun 2022, the first day with at least 20% zero output) is later than the DKASC notes, which report site 12 "intermittent, middle of the day" from Feb 2022.
- PR (12.3), partial correlation (10.3) and the proposed score (5.1) were all elevated on M5_B in the 12 weeks before the recorded onset, which is consistent with the earlier date.
- The event list was fixed before the run, so it is not changed. E24 should be read as "already in progress at the recorded onset".

## Outcome decision: C

- **No improvement over PR.** On every held-out event, weather-corrected PR gives the clearest and earliest response on the affected system.
- **Network structure does change around these events** (partial correlation for site 8, and site-wide changes in all network sequences), but the proposed conditional-TE detector adds no practical warning.
- **Outcome B (localization) is not supported** for the proposed method: 0/3 by the pre-specified rule, and its affected-node score never responds to sites 10 and 12.
- **The mechanism was already seen on development data and logged before the run:** equal-frequency binning makes TE blind to a sustained change in output level, and a 12-node network at 28-day resolution gives degree and strength changes that are dominated by the weather regime.
- **What the network does show** is set out in `notes/development_log.md` (Phase 4): weather-regime dependence of information flow, and degree dominance of the 12-node structure.
- **Conditioning ablation:** the unconditional-TE network had fewer false alarms (0.65 vs 1.30 per month) and the same lack of localization. Conditioning did not reduce false alarms on held-out data.
