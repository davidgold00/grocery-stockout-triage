# Holdout decision analysis

Shadow-pilot the selected LightGBM queue at the same ten-check budget per location per day. Record which products staff would check, confirmed availability, feasible next actions and elapsed review time under the existing replenishment policy. The replay measures how many more cases the model finds with lead time. An intervention study can measure changes in availability and waste. [Labor-budget analysis](labor_budget.md)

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

## Where the queue helps

The risk-only and refit incumbent queues shared **51,629 of 62,513 checks**. The risk-only model replaced 10,884 incumbent cases. The added cases produced 5,151 actionable-window hits, compared with 4,394 for the dropped cases, and 191 fewer early stockouts. The model's improvement came from finding better cases for about one in six review slots.

More hits appeared at 466 locations, equal hits at 199, and fewer hits at 233. At 24 locations the decline was at least five hits per 100 checks. The gains were positive across the three groups of location-days defined using their recent local stockout rate. The schedule and cohort differences are exploratory and can inform monitoring during the pilot.

| Prior 14-day local stockout rate | Checks per policy | Extra hits per 100 vs. incumbent |
| --- | ---: | ---: |
| Below 29.4% | 14,969 | +0.91 |
| About 29.4% to 32.9% | 14,111 | +1.35 |
| At or above 32.9% | 33,433 | +1.29 |

If staff need longer to act, assess the same queue with a later first usable slot. The counts below use the first recorded flag and count any earlier flags as too early for the specified response time.

| Time needed after 09:00 | First usable slot | Risk-only hits | Stricter queue hits | Early cases avoided by stricter queue |
| --- | --- | ---: | ---: | ---: |
| 2 hours | 11:00 | 30,653 | 30,580 | 389 |
| 3 hours | 12:00 | 27,868 | 27,919 | 513 |
| 4 hours | 13:00 | 25,296 | 25,417 | 583 |
| 6 hours | 15:00 | 21,021 | 21,217 | 658 |

For shifts that typically need at least three hours, lead with the stricter queue in the shadow pilot. At four hours, it also found 720 more usable hits and 616 fewer early cases than the refit incumbent. Record elapsed time to the next feasible action so the operation can test whether the longer response assumption holds. [Underlying counts](decision_audit.json)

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
