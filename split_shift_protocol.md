# Morning versus noon stockout checks

**Decision:** Should a grocery operations manager spend the location's ten daily
investigation slots at 09:00, or reserve part of the same budget for noon?
An investigation is a review of one SKU, not a restock on the shelf.

## Result: Missed the historical warning target; keep the morning-only queue.

Validation selected **7 checks at 09:00 and 3 at noon**,
using `multiclass` for the morning and `multiclass` for noon.
The split ML queue detected **30,084** actionable stockouts versus
**30,681** morning-only (**-1.95%**, target **+10%**).
The paired 95% store-bootstrap interval for the difference was
**-750 to -438** warnings, conditional on this week.

| Queue | Allocated slots | Actual checks | Actionable warnings | Too soon |
|---|---:|---:|---:|---:|
| Morning ML | 62,513 | 62,513 | 30,681 | 3,563 |
| Split ML | 62,513 | 62,511 | 30,084 | 3,925 |
| Split historical rate | 62,513 | 62,509 | 25,953 | 3,144 |

All policies used the same actual number of slots on **6,279 of 6,284** store-days.
Within those days, morning ML found **30,665** warnings, split ML **30,069**, and the split rate **25,940**.
The split model beat the split historical rule by **4,131** actionable
warnings, but it trailed the morning model on **all seven days** and
produced **362 more** flags with too little lead time. Keep the morning
queue for this use case rather than reserving noon slots.

See [aggregate replay results](results/split_shift.json) for daily and validation counts.

## What counts as a warning

- Start with the same pool as the original study: in stock at 08:00 with seven
  or more preceding observations in the last 14 days. Noon also requires no
  observed stockout from 09:00 through 11:00. Recoveries are not treated as new
  episodes. A SKU never gets checked twice on the same store-day.
- A hit is the first recorded outage after a check, if it falls in hours 11–20
  for an AM check or 14–20 for a noon check. Outages in the first two hourly
  bins after a check (09–10 or 12–13) are reported as too soon. A noon check
  cannot get credit for an AM outage. Lead is nominal, not exact elapsed time.
- Give each policy ten slots or the smaller AM candidate count. Don't move an
  unusable noon slot back to the already-past morning. Count unused slots
  against the policy and separately report realized checks and the comparison
  on store-days where all policies used the same number of slots. This subset
  is a sensitivity check, since its membership is known only retrospectively.

## Three comparisons, one budget

1. **Morning ML:** all checks at 09:00, using the classifier with the most
   validation hits among the histogram booster and the three existing
   LightGBM scores (binary, multiclass, and near-risk-penalized multiclass).
2. **Split ML:** the same morning score for the first 3, 5, or 7 checks, then
   a separately fitted noon model ranks the remaining pool. Choose the split
   and noon scorer by validation hits. The noon version uses comparable
   inputs through 11:00 (such as 09–11 sales, 11:00 sales, and cumulative
   06–11 outage flags); its lagged outcome rates use matched noon windows.
   Some columns retain the original morning feature names for compatibility.
3. **Split historical rate:** the same chosen split, but rank by the pooled
   14-day rate of actionable outages conditional on that shift's eligibility.
   This tests whether the split ML queue adds value over a simple split.

The prior-day lookbacks exclude the current day. There are no decision-day
daily totals, later inventory observations,
discounts, or weather in the feature vectors. The models may update rolling
histories during the replay using completed prior days, without retraining.

## Time ordering and success bar

Fit initially through May 26, 2024; choose policies only on May 27–June 9.
Refit through June 25 without changing the selected models, split, or target.
Replay June 26–July 2 on the publisher's chronological evaluation file.
This is a new endpoint on a period already used for an earlier morning-only
study. It is not an untouched confirmation dataset.

Success requires at least **10% more unique actionable warnings** than morning
ML at the same allocated budget, plus a positive lower bound for the paired
store-bootstrap warning difference. The bootstrap holds the replay dates
fixed; it is not evidence of performance over a new season. Report the
matched-actual-count subset, unused slots, too-soon alerts and daily results
whether or not the gate passes. A 10% gain here would still justify external
validation, not production scheduling.

Use the public [Dingdong FreshRetailNet-50K archive](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)
and the existing dependencies. Both publisher files are checksum-verified.

```sh
mkdir -p data
curl -fL https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/train.parquet -o data/train.parquet
curl -fL https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/eval.parquet -o data/eval.parquet
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 python split_shift.py
python -m unittest -v
```

The optional existing review assistant does not drive queue selection. This
replay tests warning prioritization, not prevented stockouts, replenishment
feasibility, staff minutes saved, or language-model value.
