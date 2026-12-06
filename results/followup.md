# Holdout decision analysis

Use the selected LightGBM queue in a **shadow pilot** at the current ten-check budget. Record which products staff would check, confirmed availability, feasible next actions and elapsed review time while keeping replenishment policy in place. The replay has a measured improvement in finding cases with lead time. Any impact on availability or waste requires a separate retailer experiment.

## Workload and operating trade-offs

| Maximum checks per location-day | Actual checks | Hits per 100 checks | Eligible events found |
| ---: | ---: | ---: | ---: |
| 5 | 31,394 | 53.58 | 16.4% |
| 10 | 62,513 | 49.06 | 30.0% |
| 15 | 92,798 | 45.31 | 41.1% |
| 20 | 121,301 | 42.58 | 50.5% |

The ten-check queue finds 30.0% of eligible events. Moving from ten to fifteen checks surfaced an additional 11,376 events for 30,285 extra checks, or 37.56 hits per 100 extra checks. Staff availability and feasible recovery windows should determine whether that expansion is worthwhile.

| Early-stockout penalty in hit equivalents | Selected queue utility per 100 | Lead-time-penalized queue utility per 100 |
| ---: | ---: | ---: |
| 0.0 | 49.06 | 48.87 |
| 0.25 | 47.61 | 47.58 |
| 0.5 | 46.15 | 46.28 |
| 1.0 | 43.24 | 43.68 |

The two queues are held fixed when changing the valuation. With the stricter queue, 397 fewer early checks cost 120 action-window hits. Its break-even penalty is 120 ÷ 397, about 0.30 of a hit per early check. This is a workload trade-off observed on this holdout. The retailer can measure how often early cases disrupt a review and use that evidence to choose a penalty for a later test.

## Stability and probability checks

| Holdout date | Extra hits per 100 vs. incumbent | Extra hits per 100 vs. pooled rule |
| --- | ---: | ---: |
| 2024-06-26 | +0.37 | +5.18 |
| 2024-06-27 | +1.71 | +7.08 |
| 2024-06-28 | +0.67 | +7.50 |
| 2024-06-29 | +0.69 | +5.18 |
| 2024-06-30 | +1.80 | +4.67 |
| 2024-07-01 | +1.13 | +5.70 |
| 2024-07-02 | +1.51 | +7.24 |

The model's average action-window prediction was 31.2%, against a 30.8% observed rate across all eligible rows. Probabilities ran high at the upper end. For the 70–80% bin, the mean forecast was 72.6% and 62.8% of 1,807 cases were hits. Use the score primarily to prioritize checks. One week of data does not establish stable probabilities across seasons.

## What to measure in-store

A shadow pilot should measure on-time confirmed checks per 100 cases, feasible fixes found, time per review, and reasons an action was unavailable. If the retailer tests replenishment changes, randomize locations or non-overlapping location-weeks with the same check budget and assess outcomes by assigned policy. Track the first stockout within the decision window, total hours unavailable and discarded units. With standardized logs, blocked assignment by baseline incident rate and location-level inference can account for recurring outcomes in the same store.

The local evidence agent is a distinct experiment. Pair reviewers with comparable, outcome-blind cases across workflows. Time from opening the case to disposition, and grade evidence accuracy and the appropriateness of the selected check against a domain rubric. Compare against the deterministic review card. The original success target is at least 20% faster at equal or better correctness.

[Holdout counts and diagnostics](followup_metrics.json) · [First-location forecast queue](predictions.csv) · [Evaluation protocol](../followup_protocol.md)
