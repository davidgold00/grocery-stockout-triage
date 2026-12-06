# Fresh Grocery Stockout Triage

**It’s 9 a.m. You have time to check ten products. Which ones are likely to run out while you still have time to act?**

This project uses hourly sales and stock history to predict when products may run out and put the best candidates in a manager’s review queue. In a historical replay of **62,513 checks at 898 locations**, the AI-ranked queue found **757 more stockouts with at least two hours of nominal lead time** and flagged **191 fewer cases that ran out too soon**, compared with a refit of the previous model at the same workload.

[Try a real forecast](#try-a-real-forecast) · [See how the AI changes the queue](#how-the-ai-changes-the-queue) · [Reproduce the results](#reproduce-the-results)

## What changed at the same workload

| Queue | Stockouts found in the 11:00–20:00 window | Hits per 100 checks | Cases that ran out at 09:00–10:00 |
| --- | ---: | ---: | ---: |
| **LightGBM ranked by later stockout risk** | **30,653** | **49.03** | 3,665 |
| Refit previous model | 29,896 | 47.82 | 3,856 |
| Strongest historical rule | 26,872 | 42.99 | 2,982 |

The gain came from **changing about one in six checks**. The new model replaced 10,884 cases from the previous queue. The cases it added captured 5,151 later stockouts. The cases it dropped captured 4,394. The historical rule ranks products by recent stockout rates using local and same-SKU history. The model captured 3,781 more later stockouts than that rule and flagged 683 more early cases.

This was a replay of June 26–July 2, 2024 from one retailer’s anonymized [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) data. The gain over the refit model was **1.21 hits per 100 checks**, with a 95% paired store interval of **0.99 to 1.44** conditional on those dates. A retailer pilot would measure the effect of acting on those flags. [Results and limitations](results/followup.md) · [Verified replay](https://github.com/davidgold00/grocery-stockout-triage/actions/runs/47614514963)

## How the AI changes the queue

[Feature code](stockout_features.py) builds a snapshot from sales and stock flags available through 08:00, plus recent histories for each product and location. The [calibrated LightGBM model](followup.py) estimates three outcomes for products still in stock at 08:00 with sufficient prior data. They can run out early (09:00–10:00), run out later (11:00–20:00), or have neither event in those windows.

```mermaid
flowchart LR
    snapshot["Sales and stock history through 08:00"] --> model["LightGBM predicts early and later stockout risk"]
    model --> fast["Two hours. Rank by later risk"]
    model --> slow["Slower response. Penalize early risk"]
    fast --> review["Manager reviews up to ten products"]
    slow --> review
```

At 09:00, the ranking policy fills the review budget with the highest-scoring products for each location. The stricter policy subtracts 0.25 times the early-stockout probability from the later-stockout probability. This makes it easier to reserve checks for products with time to act.

**Pilot the risk-only queue for a two-hour response. Test the stricter queue when staff need longer.** The stricter queue found more usable cases and fewer early cases at all three longer cutoffs tested. At four hours, it found **121 more usable cases** and flagged **583 fewer too-early cases** than the risk-only queue at the same workload. In a shadow pilot, log what staff would check, what action was feasible, and how long it took to reach that action. [Lead-time audit](results/followup.md#where-the-queue-helps)

## Try a real forecast

On June 26, **SKU 600 ranked first at location 0**. LightGBM estimated a **63.0%** chance of a later stockout and a **1.5%** chance of an early one. The card shows what pushed its score up, including the SKU’s recent stockout rate across locations and its last recorded stockout. The reviewer can check current availability and verify the next planned replenishment.

From the repository root, the [review card](review.py) runs with Python’s standard library using the published CSV.

```sh
python review.py F001 --cases results/predictions.csv --mode card
```

[Risk-only queue](results/predictions.csv) · [Stricter queue for the same location-days](results/alternate_predictions.csv)

The card is the default pilot workflow. The optional **local Qwen reviewer** receives the permitted case evidence, proposes one check, and cites a forecast and an observed field. The application validates both citations and displays their source values. On 18 replay cases, the constrained workflow produced **18 valid, cited proposals** versus **0** for the original tool-request workflow. It suggested checking replenishment on all 18. A blinded reviewer study would measure whether those suggestions improve decisions or save staff time. [Local AI benchmark and traces](results/review_audit.md)

Run the optional reviewer with Ollama running and `qwen2.5:3b` available locally.

```sh
python review.py F002 --cases results/predictions.csv --mode evidence-first --model qwen2.5:3b
```

## Reproduce the results

Use Python 3.12. The [holdout protocol](followup_protocol.md) documents the time splits, input verification and equal check budgets. The replay writes both forecast queues, separate local outcome keys, [holdout metrics](results/followup_metrics.json), and the [decision audit](results/decision_audit.json).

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

[Original replay](results/metrics.json) · [Original protocol](protocol.md)

Data credit goes to Dingdong-Inc for FreshRetailNet-50K v1.0, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Wang et al. (2025)](https://arxiv.org/abs/2505.16319)
