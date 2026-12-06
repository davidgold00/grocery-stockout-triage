# Fresh Grocery Stockout Triage

**Which products should a grocery operations manager check at 09:00?** Rank products still in stock in the 08:00 slot, then give each location up to ten checks with time to verify availability and the next planned replenishment.

## Decision

**Shadow-pilot the calibrated three-outcome model at ten checks per location per day.** It found **705 more stockouts with usable lead time** and selected **242 fewer too-early cases** than the refit original model on the later publisher holdout, June 26–July 2, 2024. All policies used the same 62,513 checks across 898 locations.

| Policy | Action-window hits | Hits per 100 checks | Early stockouts per 100 |
| --- | ---: | ---: | ---: |
| Selected LightGBM policy | 30,672 | 49.06 | 5.82 |
| LightGBM with early-stockout penalty | 30,552 | 48.87 | 5.19 |
| Binary LightGBM | 30,504 | 48.80 | 6.09 |
| Refit original model | 29,967 | 47.94 | 6.21 |
| Pooled historical rule | 26,872 | 42.99 | 4.77 |

The gain over the refit original was **+1.13 hits per 100 checks** (95% paired store interval +0.91 to +1.35, conditional on these dates). The model improved on all seven dates. It also found **3,800 more hits than the strongest historical rule**, with 659 extra early checks. It covered 30.0% of eligible action-window events. [Full holdout results](results/followup_metrics.json) · [Verified replay](https://github.com/davidgold00/grocery-stockout-triage/actions/runs/47601922422)

The policy selected on May 27–June 9 ranked by the predicted chance of an 11:00–20:00 stockout. Its stricter alternative gave up 120 later hits and avoided 397 early checks on the holdout. The stricter queue would have higher measured utility if an early check costs more than **0.30 of an actionable-window hit**. At five checks per day, the selected queue found 53.58 hits per 100 checks and covered 16.4% of eligible events. At twenty, it found 42.58 per 100 and covered 50.5%. [Decision analysis](results/followup.md)

## Why lead time changes the decision

A product can look urgent because it is likely to run out before a manager has time to act. The replay distinguishes an early stockout in the 09:00–10:00 slots from an actionable-window hit in the 11:00–20:00 slots. The same number of checks goes to every policy on each location-day. The lead-time-aware policy can prioritize cases by the expected value of one review slot, with an explicit penalty for early events.

The data come from Dingdong's [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), which contains real anonymized fresh-retail sales and hourly availability records. Models use morning sales and availability plus prior days' histories, including pooled SKU and location-level rates. They exclude same-day promotional and weather fields and any sales or stockout indicators after the 08:00 slot. The data contain normalized sales and availability flags. Measuring orders saved, lost sales, labor savings or the effect of changing replenishment requires a retailer pilot.

## Open a real forecast

The [outcome-blind queue](results/predictions.csv) shows ranked cases with two stockout probabilities, recent evidence and the strongest contributors to the model's raw action score. Treat the probability as an estimate for the replay cohort. Each contribution explains a model score and carries no causal interpretation. On June 26, SKU 600 ranked first at location 0, with a 63.6% estimated 11:00–20:00 risk and 1.5% estimated 09:00–10:00 risk.

```sh
python review.py F001 --cases results/predictions.csv --mode card
```

The optional local [review agent](review.py) can retrieve the risk, morning evidence, history and prior promotion records, then propose a check and show the cited values. It abstains on invalid responses or model failures. It cannot order goods or update the queue. The forecast replay measures prioritization. A separate blinded comparison is needed to measure how the review agent affects time or correctness.

```sh
python review.py F001 --cases results/predictions.csv --mode agent --model qwen2.5:3b
```

## Reproduce

Use Python 3.12. Both Parquet files are checked against the publisher's SHA-256 values.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/train.parquet -o data/train.parquet
curl -fL https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/eval.parquet -o data/eval.parquet
python -m unittest -v
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 python followup.py --out .tmp/replay
```

The output includes the full case fixture, a local outcome key and machine-readable evaluation. The [holdout protocol](followup_protocol.md) specifies feature availability, model selection, operating scenarios and the pilot decision rule. The original June 10–25 replay remains reproducible with `python backtest.py --out .tmp/original`. Its model found 54.34 later stockouts per 100 checks versus 48.02 for the same-window rule. June 10–25 was used for calibration in the follow-up. [Original results](results/metrics.json) · [Original protocol](protocol.md)

**Data credit** Dingdong-Inc, FreshRetailNet-50K v1.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [Wang et al. (2025)](https://arxiv.org/abs/2505.16319). The project derives prediction features, outcome windows and case examples from the public records.
