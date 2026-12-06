# Holdout decision analysis

Shadow-pilot the selected LightGBM queue at up to ten checks per location per day. Record which products staff would check, confirmed availability, feasible next actions and elapsed review time under the existing replenishment policy. The replay measures how many more cases the model finds with lead time. An intervention study can measure changes in availability and waste.

## Workload and operating trade-offs

| Maximum checks per location-day | Actual checks | Hits per 100 checks | Eligible events found |
| ---: | ---: | ---: | ---: |
| 5 | 31,394 | 53.68 | 16.5% |
| 10 | 62,513 | 49.03 | 30.0% |
| 15 | 92,798 | 45.35 | 41.1% |
| 20 | 121,301 | 42.58 | 50.5% |

The ten-check queue finds 30.0% of eligible events. Moving from ten to fifteen checks surfaced an additional 11,431 events for 30,285 extra checks, or 37.74 hits per 100 additional checks. Staff availability and feasible recovery windows should determine whether that expansion is worthwhile.

| Early-stockout penalty in hit equivalents | Risk-only multiclass utility per 100 | Lead-time-penalized utility per 100 |
| ---: | ---: | ---: |
| 0.0 | 49.03 | 48.92 |
| 0.25 | 47.57 | 47.61 |
| 0.5 | 46.10 | 46.30 |
| 1.0 | 43.17 | 43.68 |

The stricter queue avoided 389 early checks and found 73 fewer later stockouts than the risk-only multiclass queue. It would have higher measured utility if an early check costs more than **0.19 of one actionable-window hit**. Both queues are held fixed when the valuation changes. At the 0.25 penalty, the risk-only queue led the stricter queue 49.71 to 49.65 on selection, while the stricter queue led 47.61 to 47.57 on the holdout. Keep the prespecified policy as the pilot default and record both queues during the pilot. A retailer can measure how early cases disrupt reviews and use that evidence to choose a penalty for a later test.

## Stability and probability checks

| Holdout date | Extra hits per 100 vs. incumbent | Extra hits per 100 vs. historical rule |
| --- | ---: | ---: |
| 2024-06-26 | +0.84 | +5.25 |
| 2024-06-27 | +1.79 | +6.89 |
| 2024-06-28 | +0.59 | +7.31 |
| 2024-06-29 | +0.57 | +4.99 |
| 2024-06-30 | +1.41 | +4.45 |
| 2024-07-01 | +1.57 | +6.04 |
| 2024-07-02 | +1.70 | +7.41 |

The model's average action-window prediction was 31.3%, against a 30.8% observed rate across eligible rows. In the 70–80% bin, the mean forecast was 72.6% and 62.6% of 1,918 cases were hits. Use the score primarily to prioritize checks. Monitor probability reliability across more dates and stores before using thresholds for automatic decisions.

## What to measure in-store

A shadow pilot should measure on-time confirmed checks per 100 cases, feasible fixes found, time per review, and reasons an action was unavailable. If the retailer tests replenishment changes, randomize locations or non-overlapping location-weeks with the same check budget and assess outcomes by assigned policy. Track the first stockout within the decision window, total hours unavailable and discarded units. With standardized logs, blocked assignment by baseline incident rate and location-level inference can account for recurring outcomes in the same store.

The local evidence agent is a distinct experiment. Pair reviewers with comparable, outcome-blind cases across workflows. Time from opening the case to disposition, and grade evidence accuracy and the appropriateness of the selected check against a domain rubric. Compare against the deterministic review card. The original success target is at least 20% faster at equal or better correctness.

[Holdout counts and diagnostics](followup_metrics.json) · [Forecast examples](predictions.csv) · [Evaluation protocol](../followup_protocol.md)
