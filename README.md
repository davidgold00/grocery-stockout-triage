# Fresh Grocery Stockout Triage

**Split-shift experiment:** 7 morning checks plus 3 at noon flagged **1.95% fewer** actionable stockouts versus the morning-only model at the same allocated budget. Missed the historical warning target; keep the morning-only queue. [Result and replay instructions](split_shift_protocol.md).

Fresh grocery teams have limited time for inventory checks. Each shift needs to prioritize products that are likely to run out while there is still time to verify stock or arrange replenishment. This project uses machine learning to allocate a fixed number of checks to those products.

**Same 62,513 checks. 757 more stockouts flagged with time to act.** In a historical replay across 898 locations, the model found **49.03 later stockouts per 100 checks**, up from **47.82** for the refit previous model. It also flagged **191 fewer cases that ran out too early**.

[Review the labor-budget analysis](results/labor_budget.md) · [Follow the AI workflow](#ai-workflow) · [Open a real review card](#open-a-real-review-card)

## What improved at the same workload

Each policy gets up to **ten checks per location per day**. The workload is measured in checks. A hit is a product whose first observed stockout comes in the 11:00–20:00 slots, at least two hours after the 09:00 review by the hourly labels.

| Queue | Later stockouts flagged | Hits per 100 checks | Cases that ran out at 09:00–10:00 |
| --- | ---: | ---: | ---: |
| **LightGBM queue** | **30,653** | **49.03** | **3,665** |
| Refit previous model | 29,896 | 47.82 | 3,856 |
| Pooled historical rule | 26,872 | 42.99 | 2,982 |

LightGBM changed **10,884 checks**, about one in six. Its new picks contained **5,151** later stockouts. The picks they replaced contained **4,394**. Those swaps account for the 757 additional hits at the same workload. The gain was **1.21 hits per 100 checks** over the refit model, with a 95% paired store interval of **0.99 to 1.44** conditional on the replay dates.

The replay uses June 26–July 2, 2024 from Dingdong’s anonymized online fresh-grocery network. The public data contain hourly sales and stock flags. A retailer pilot would measure the time spent checking, feasible interventions, and the resulting change in availability. [Data source](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) · [Evaluation and limitations](results/followup.md)

## What the budget buys

The full replay tests caps from **one to twenty checks per location-day**. Ten was the lowest cap at which LightGBM reached the previous model’s ten-check hit total. At nine, LightGBM surfaced **1,805 fewer** later stockouts than the previous model at ten. Adding an eleventh slot to the LightGBM queue surfaced **2,447 extra hits across 6,143 additional checks**. This gives staff a benchmark for the return on a larger check budget.

The recommended starting point is a **shadow pilot at the existing ten-check budget**, logging confirmed availability, time to check, and the next feasible action. The replay measures how often that budget finds stockouts with time to investigate. [Full budget curve](results/labor_budget.json)

## AI workflow

```mermaid
flowchart LR
    input["Sales and stock history through 08:00"] --> model["LightGBM estimates early and later risk"]
    model --> queue["Rank and cap checks per location"]
    model --> evidence["Explain each selected score"]
    queue --> cards["Staff review the selected cases"]
    evidence --> cards
```

1. **Build the 08:00 snapshot.** Use morning sales and stock flags and prior product and location histories for eligible products still in stock. [Feature code](stockout_features.py)
2. **Predict stockout timing.** Calibrated LightGBM estimates early risk (09:00–10:00), later risk (11:00–20:00), and the chance of neither event. The model is fit and calibrated before the publisher holdout. [Model and evaluation code](followup.py) · [Protocol](followup_protocol.md)
3. **Allocate the checks.** Rank by later risk for the two-hour response window. A stricter queue subtracts a penalty for early risk. At the four-hour cutoff it surfaced 121 more usable cases and 583 fewer too-early cases than the standard LightGBM queue. [Lead-time audit](results/followup.md#where-the-queue-helps)
4. **Review with evidence.** The card shows time-window probabilities, observed signals, and the strongest contributors to the model score. Staff can verify current stock and the next planned replenishment. [Review code](review.py)

## Open a real review card

On June 26, SKU 600 ranked first at location 0. The forecast was **63.0% later risk** and **1.5% early risk**. Recent SKU stockouts across locations and the last observed stockout flag increased its score. The published case runs with Python’s standard library.

```sh
python review.py F001 --cases results/predictions.csv --mode card
```

[Standard queue](results/predictions.csv) · [Stricter queue for the same location-days](results/alternate_predictions.csv)

The deterministic card is the default. An optional local Qwen model proposes a check and cites the forecast plus one observed field. It returned 18 valid, cited proposals on 18 replay cases and suggested the same replenishment check each time. A blinded study would measure whether its suggestions improve staff decisions or review time. [Local model benchmark and traces](results/review_audit.md)

## Reproduce the results

Use Python 3.12. The replay checks the input hashes and writes both forecast queues, the holdout metrics, and the labor-budget curve.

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

[Holdout metrics](results/followup_metrics.json) · [Decision audit](results/decision_audit.json) · [Original replay](results/metrics.json)

Data credit goes to Dingdong-Inc for FreshRetailNet-50K v1.0, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Wang et al. (2025)](https://arxiv.org/abs/2505.16319)
