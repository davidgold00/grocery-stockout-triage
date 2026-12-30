# Fresh Grocery Stockout Triage

**Which 10 products should a grocery operations manager check at 9 a.m.?** Rank products that were still in stock at 8 a.m. so the same number of checks finds more products that run out later, while there is still time to investigate.

## Result: 6.3 more impending stockouts per 100 checks

| Queue | Observed later stockouts | Checks | Hits per 100 checks |
|---|---:|---:|---:|
| Predictive ranking | 77,668 | 142,922 | 54.34 |
| Recent same-window stockout rate | 68,634 | 142,922 | 48.02 |
| Recent broad-window stockout rate | 67,786 | 142,922 | 47.43 |

The predictive queue found **9,034 more recorded stockouts** than the stronger simple rule in the June 10–25, 2024 replay. The difference was **6.32 per 100 checks** (95% store-bootstrap interval: 6.04 to 6.62, conditional on these dates). Precision was higher at 809 of 898 locations. At the same capacity, the model covered 30.5% of all eligible events versus 27.0% for the benchmark. It also selected more products that stocked out too soon to count (9,414 versus 6,465). See the [counts and period breakdown](results/metrics.json) and [evaluation protocol](protocol.md).

These are **retrospective prioritization results** from one retailer's anonymized fulfillment locations, not stockouts prevented, savings, or evidence that the system generalizes to a different retailer. Hourly annotations give nominal lead time, not a precise onset. The model does not observe replenishment feasibility, costs, unfilled demand, waste, or the effect of manager action. Most eligible events still go unflagged at this capacity.

## Data and decision

- **Observed:** [Dingdong's FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), real anonymized fresh-retail records with hourly availability and normalized sales. No synthetic training or test sales.
- **Decision:** At 09:00, allocate up to 10 checks per location across products recorded in stock at 08:00. A hit is a first subsequent stockout in the 11:00–20:00 slots.
- **Predictive layer:** A histogram gradient booster uses only data through 08:00 and lagged history. Decision-day weather, promotions, and complete-day sales do not enter. Both rules and the model get the same check capacity; rule selection uses a separate validation period.
- **AI review layer:** An optional local language model looks up bounded evidence for a queued case, requests the blocks it needs, and returns a cited recommendation or abstains. It cannot change the ranking, change inventory, or infer a proven cause. A person decides what to do. This layer did not produce the backtest gain, and its reviewer value is **not yet measured**.

## Try the review workflow without a data download

From the repository root, Python 3.12 and the saved review cases are enough:

```sh
python review.py
python review.py R001
```

The first command lists 60 saved cases. The second opens the manual review for R001 with the queue score (0.627), morning sales, recent stockout history and prior discount/promotion fields. The score ranks risk; it is not a confirmed inventory count or a guaranteed probability. The analyst can inspect the evidence before choosing whether to check the shelf, investigate replenishment or monitor. No model server or credentials are required.

## Follow-up experiments

The first two draft studies use the publisher's later June 26–July 2, 2024 evaluation file. A third tests masked local history on disjoint store groups. Their results do not replace the June 10–25 headline above.

- [Single-shift model comparison](https://github.com/davidgold00/grocery-stockout-triage/pull/1): at 62,513 checks, LightGBM flagged 757 more later stockouts than the refit previous model.
- [Split-shift replay](https://github.com/davidgold00/grocery-stockout-triage/pull/2): reserving three of ten slots for noon flagged 30,084 later stockouts versus 30,681 for the morning-only comparator (1.95% fewer), missing the +10% target. Keep the morning-only schedule. This is a different endpoint on an already-used evaluation week, not a new independent holdout.

- [Masked-location transfer replay](https://github.com/davidgold00/grocery-stockout-triage/blob/b32d6315a4788ddabd9cbf3a591a08990dd65c8c/TRANSFER_REPLAY.md): across 28,388 equal checks at 178 held-out stores, expanded transfer flagged 15,109 later stockouts versus 14,743 for the simpler short-history model (+2.48%). It missed the +10% target and selected 199 additional too-soon events. Retain the simpler comparator. This masks existing histories rather than observing new openings. [Draft PR](https://github.com/davidgold00/grocery-stockout-triage/pull/3)

None of these drafts has been merged into the main implementation. None establishes prevented stockouts or faster human review.

## Reproduce

Use Python 3.12. Download the original training parquet directly rather than committing the source file.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/train.parquet -o data/train.parquet
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 python backtest.py
python -m unittest -v
python review.py R001
```

The run checks the publisher file's SHA-256, then exports aggregate results, predecision review cases and a separate local outcome key. For a smoke run use `python backtest.py --sample --out /tmp/stockout-smoke` to avoid overwriting full-run results.

With a local Ollama server running and the model present, try `python review.py R001 --mode agent --model qwen2.5:3b`. Without a model, baseline mode exposes the same evidence for manual review. If the agent is requested but the local server is unreachable, times out, or returns an invalid response envelope, the CLI reports `agent_unavailable` and returns the manual evidence without a model proposal. If the model exhausts its bounded requests without a valid proposal, the CLI returns an abstention and the same complete manual evidence. Tool requests and proposals permit only the documented fields and distinct retrieved citations. The free-text reason still requires semantic review by a person. The tests verify tool restrictions, citations and abstention with scripted responses, not model accuracy. To test actual AI value, counterbalance real cases across both workflows and compare correct dispositions, supported claims and elapsed review time. The predeclared target is 20% faster at no loss in correctness. An independent review study and a retailer pilot are distinct next steps.

**Data credit:** Dingdong-Inc, FreshRetailNet-50K v1.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); [Wang et al. (2025)](https://arxiv.org/abs/2505.16319). The replay derives features, outcomes and review examples from the publisher file.
