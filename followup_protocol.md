# Publisher holdout protocol

At 09:00, choose up to ten products per location for an availability check. Eligible products were observed in stock in the 08:00 slot and have at least seven prior recorded days in the preceding 14 calendar days. A hit means the first subsequent flagged stockout falls in the 11:00–20:00 slots. A first flag at 09:00 or 10:00 consumes an early check. The hourly labels give nominal lead time.

## Time split

| Stage | Dates in 2024 | Use |
| --- | --- | --- |
| Initial fit | Through May 26 | Fit all statistical policies |
| Policy selection | May 27–June 9 | Freeze one challenger and one transparent rule |
| Refit | Through June 9 | Update the incumbent and challengers at the same cutoff |
| Calibration | June 10–25 | Fit one temperature per LightGBM classifier |
| Publisher follow-up | After June 25 | Replay the frozen policies and conditional gate |

Both publisher files are checked by SHA-256 and checked for adjacent ranges, duplicate location–product–date rows and complete hourly arrays. Rows are sorted by location, product and date before splitting so the estimators see the same order on each run, including when they subsample training rows to construct feature bins. Fit and calibration never read labels from the final block. Earlier holdout dates become lagged observations when predicting later holdout dates, as they would in a daily operation. The binary classifier's temperature scaling preserves its ranking. Multiclass temperature scaling preserves the sum of the three outcome probabilities and changes individual risk estimates. Policy definitions and the calibration procedure are fixed before the final replay.

## What the models know

DuckDB uses slots 06:00–08:00 for same-day inputs. It constructs calendar-day windows ending on the previous date for sales, stockout history, and cross-location and cross-SKU priors. Earlier discounted prices are present as normalized discount rates. Current-day weather, promotions, complete-day sales, and outcomes are outside the predictors. Anonymized location and product IDs join histories and break score ties. The estimators do not use the raw location and product IDs. The dataset contains normalized sales and an availability flag. It has no usable unit economics, inventory quantities, replenishment schedules or intervention outcomes.

## Policies and workload

- The two original rules use recent broad-window and 11:00–20:00 flag frequency. A pooled rule combines a location–SKU's history on comparable days with a SKU-wide prior weighted like five observations.
- The incumbent uses the original histogram gradient booster, refit through June 9. It ranks by predicted 11:00–20:00 risk.
- The binary LightGBM model adds 7-day trends, comparable-day counts, SKU and location priors, matching weekdays and more morning detail. Its score is the predicted action-window probability.
- The multiclass LightGBM model estimates no hit in either window, an action-window hit, and an early stockout as mutually exclusive outcomes. Its risk-only policy ranks by action-window probability. Its lead-time-aware policy ranks by `P(action window) − 0.25 × P(early)`.

All policies take the same top-`k` checks within each location-day. With additive expected value, equal review cost and a fixed check budget, this ranks cases directly by their estimated contribution to the objective. The 0.25 weight gives four early checks the same penalty as one actionable-window hit. It is an explicit project convention. The report shows what happens to the same queues under weights of 0, 0.25, 0.5 and 1, and how changing the capacity affects hits and coverage. Currency valuation would require retailer data.

Select by `hits − 0.25 × early checks` per 100 checks on May 27–June 9. Report checks, hits, early checks, event coverage, each date's lift, paired store-bootstrap intervals and probability reliability on the publisher holdout. The store intervals are conditional on this one week and do not account for shocks shared by locations. They do not establish performance across seasons or retailers.

Recommend a shadow pilot for the challenger only if it adds at least five hits per 100 checks versus the selected transparent rule, and the lower bounds on adjusted utility lift are positive versus both that rule and the refit incumbent. Otherwise retain the incumbent and gather more data. A shadow pilot logs the forecasts, review time, confirmed availability, feasible action and subsequent outcomes while preserving the existing replenishment process. Measuring prevented stockouts and waste requires intervention data and randomized assignment, ideally by non-overlapping store-day or store-week clusters to limit spillover.

The original replay remains archived separately. Its older feature query left row order unspecified. CI requires the original rules to reproduce their counts exactly and the original model's actionable and early rates to reproduce within 0.20 percentage points. The ordered follow-up must reproduce the published counts and policy decisions exactly under the pinned workflow.

## Decision diagnostics

The follow-up also audits the fixed ten-check queues. A case swap is a location, date and SKU that appears in exactly one of the selected and incumbent queues. Compare the records entering and leaving the queue. Their net hits and early cases reconcile with the aggregate difference at the same workload.

The budget analysis takes the first 1 through 20 cases from each frozen ranking on each location-day. It counts the checks actually available at each cap, the cumulative hits and early stockouts, and the contribution of the last slot. The report also records the smallest uniform cap where the selected queue matches the refit model's total hits at its ten-check cap. This is a descriptive comparison on the same holdout. Check counts measure workload volume. Measuring labor minutes would require recording check duration in a pilot.

For the response-time scenarios, the first flagged slot between 09:00 and 20:00 is an evaluation label. Count hits starting in the 11:00, 12:00, 13:00 and 15:00 slots while holding all queues fixed. Flags before each scenario's start count as too early. This evaluates whether the published ranking still finds usable cases if the operation has a longer response time.

Group location-days by the previous 14 calendar days' local hit rate among products observed in stock at 08:00. Set the thirds using one vote per location-day on June 10–25. Audit subgroup results on the holdout with those cut points. These groups and the across-location counts describe variation during the replay and inform where to monitor the pilot.

## Case review

The export contains predecision evidence for six anonymized locations on the first holdout day. The rank and action-window probability come from the selected policy. The early probability comes from the multiclass model. The two local drivers are exact LightGBM contribution values for the raw action score and can be positive or negative. They can explain why the model scored a particular case and cannot establish why a product ran out. A unit of contribution is neither a probability point nor a unit of demand. The separately written grading file is excluded from version control and published workflow artifacts.

The same location-days are also exported under the alternate multiclass ranking so reviewers can compare queues before seeing outcomes. The deterministic review card can be opened for either one. The optional model proposes an allowed disposition with a forecast and an observed context citation. The application renders the cited values from the input case. A [machine-only experiment](results/review_audit.md) checks whether proposals are valid and records model time. A blinded reviewer study can measure time to disposition, evidence accuracy and agreement with a prespecified operational rubric.
