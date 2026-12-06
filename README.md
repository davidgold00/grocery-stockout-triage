# Fresh Grocery Stockout Triage

**Which products should a grocery operations manager check at 09:00?** Rank products still in stock in the 08:00 slot, then give each location up to ten checks with time to verify availability and the next planned replenishment.

## Decision

**Shadow-pilot the selected LightGBM queue at up to ten checks per location per day.** It found **757 more stockouts with nominal lead time** and selected **191 fewer too-early cases** than the refit original model on the publisher holdout, June 26–July 2, 2024. All policies used the same 62,513 checks across 898 locations.

| Policy | Action-window hits | Hits per 100 checks | Early stockouts per 100 |
| --- | ---: | ---: | ---: |
| LightGBM ranked by actionable-window risk **(selected)** | 30,653 | 49.03 | 5.86 |
| LightGBM with early-stockout penalty | 30,580 | 48.92 | 5.24 |
| Binary LightGBM | 30,495 | 48.78 | 6.11 |
| Refit original model | 29,896 | 47.82 | 6.17 |
| Pooled historical rule | 26,872 | 42.99 | 4.77 |

The gain over the refit original was **+1.21 hits per 100 checks** (95% paired store interval +0.99 to +1.44, conditional on these dates). The selected policy improved on all seven dates. It found **3,781 more hits than the strongest historical rule**, with 683 more too-early cases. It covered 30.0% of eligible action-window events. [Full holdout results](results/followup_metrics.json) · [Verified replay](https://github.com/davidgold00/grocery-stockout-triage/actions/runs/47603173135)

The stricter queue avoided 389 early checks and found 73 fewer later stockouts than the risk-only multiclass queue. It would have higher measured utility if an early check costs more than **0.19 of one actionable-window hit**. At the project's 0.25 penalty, risk-only led on the earlier selection dates and the stricter queue led by 0.04 hit equivalents per 100 on the holdout. Keep the prespecified risk-only policy for the pilot and log both queues to measure which better fits staff workload. At five checks per day, the selected queue found 53.68 hits per 100 checks and covered 16.5% of eligible events. At twenty, it found 42.58 per 100 and covered 50.5%. [Decision analysis](results/followup.md)

**Match the queue to the time staff need to act.** At every tested cutoff of three hours or more, the stricter queue delivered both more usable hits and fewer early cases than the risk-only queue. At four hours it found **121 more usable hits** and avoided **583 early cases** at the same workload. Treat the stricter queue as the shadow-pilot candidate for slower shifts, and record actual time to a feasible action. [Lead-time and location audit](results/followup.md#where-the-queue-helps)

## Why lead time changes the decision

A product can look urgent because it is likely to run out before a manager has time to act. The replay distinguishes an early stockout in the 09:00–10:00 slots from an actionable-window hit in the 11:00–20:00 slots. The same number of checks goes to every policy on each location-day. The lead-time-aware policy can prioritize cases by the expected value of one review slot, with an explicit penalty for early events.

The data come from Dingdong's [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), which contains real anonymized fresh-retail sales and hourly availability records. Models use morning sales and availability plus prior days' histories, including pooled SKU and location-level rates. They exclude same-day promotional and weather fields and any sales or stockout indicators after the 08:00 slot. The data contain normalized sales and availability flags. Measuring orders saved, lost sales, labor savings or the effect of changing replenishment requires a retailer pilot.

## Open a real forecast

The [outcome-blind queues](results/predictions.csv) show 60 ranked cases with two stockout probabilities, recent evidence and the strongest contributors to the model's raw action score. Treat the probability as an estimate for the replay cohort. Each contribution explains a model score and carries no causal interpretation. On June 26, SKU 600 ranked first at location 0, with a 63.0% estimated 11:00–20:00 risk and 1.5% estimated 09:00–10:00 risk.

```sh
python review.py F001 --cases results/predictions.csv --mode card
```

The [alternate forecast queue](results/alternate_predictions.csv) shows the stricter policy for the same location-days. Open its top case with `python review.py A001 --cases results/alternate_predictions.csv --mode card`.

The deterministic card is the default for review. The optional local model produced a valid forecast and context citation on **18 of 18** cases with a one-call schema, compared with **0 of 18** for the original tool-request workflow. It proposed the same replenishment check in all 18 cases. Leave the model optional and use a blinded reviewer study to test whether it helps people make better or faster decisions. [Local model audit](results/review_audit.md)

```sh
python review.py F002 --cases results/predictions.csv --mode evidence-first --model qwen2.5:3b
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

The output includes both forecast fixtures, separate local outcome keys, machine-readable evaluation and a [fixed-queue audit](results/decision_audit.json). The [holdout protocol](followup_protocol.md) specifies feature availability, model selection, operating scenarios and the pilot decision rule. The original June 10–25 replay remains reproducible with `python backtest.py --out .tmp/original`. Its model found 54.34 later stockouts per 100 checks versus 48.02 for the same-window rule. June 10–25 was used for calibration in the follow-up. [Original results](results/metrics.json) · [Original protocol](protocol.md)

**Data credit** Dingdong-Inc, FreshRetailNet-50K v1.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [Wang et al. (2025)](https://arxiv.org/abs/2505.16319). The project derives prediction features, outcome windows and case examples from the public records.
