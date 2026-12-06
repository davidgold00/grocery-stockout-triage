# Getting more from a fixed stockout-check budget

**Shadow-pilot LightGBM at the current ten-check cap.** On the June 26–July 2, 2024 holdout, the two model queues each used 62,513 checks across 898 locations. LightGBM surfaced 30,653 stockouts in the 11:00–20:00 slots, **757 more** than the refit previous model. It also flagged **191 fewer** cases already out of stock by 10:00.

## Where the gain came from

| Checks at the ten-check cap | Checks | Later stockouts flagged | Later hits per 100 checks |
| --- | ---: | ---: | ---: |
| Shared by both models | 51,629 | 25,502 | 49.39 |
| Added by LightGBM | 10,884 | 5,151 | 47.33 |
| Replaced from the previous queue | 10,884 | 4,394 | 40.37 |

Each added check took the place of one previously selected check on the same location-day. The new picks returned **6.96 more later hits per 100 replaced checks**. Spread across the full queue, the gain was **1.21 per 100 checks**. [Swap audit](decision_audit.json)

## How many checks should a shift plan?

| Cap per location-day | Actual checks per policy | Later hits with LightGBM | Later hits with the refit model | Later hits with the pooled rule |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 31,394 | 16,852 | 16,340 | 14,961 |
| 9 | 56,337 | 28,091 | 27,374 | 24,629 |
| 10 | 62,513 | 30,653 | 29,896 | 26,872 |
| 11 | 68,656 | 33,100 | 32,344 | 29,049 |
| 15 | 92,798 | 42,084 | 41,182 | 37,312 |
| 20 | 121,301 | 51,651 | 50,748 | 46,317 |

- **Keep ten checks for the pilot.** Ten is the smallest tested LightGBM cap that reaches the refit model’s ten-check output. Cutting the LightGBM cap to nine would have missed 1,805 later hits relative to that benchmark.
- **Use the yield of the next slot to evaluate an expansion.** The eleventh slot added 2,447 later hits and 368 early cases over 6,143 extra checks, for **39.83 later hits per 100 additional checks**.
- **Track whether the extra signals are usable.** Keep the cap equal and log check duration, confirmed stock, and the next feasible action. The workload measure here is count of checks. A live trial can measure time, prevention, and waste.

The [full budget curve](labor_budget.json) shows every cap from 1 to 20 and the marginal yield of each slot. [Replay source](../followup.py) · [Validation details](../followup_protocol.md)
