# Can a grocery queue work with less than seven days of local history?

**Retain the simpler short-history ML ranking.** Across 178 entirely held-out locations and 28,388 actual checks, the expanded transfer model found 15,109 later stockouts versus 14,743 for the best validation-selected short-history baseline: 366 more (+2.48%, below the +10% target). It also selected 199 more stockouts too soon for the two-hour lead-time rule. Neither release condition passed.

| Decision policy | Checks | Later hits | Hits per 100 | Too soon |
|---|---:|---:|---:|---:|
| Pooled SKU/category rate | 28,388 | 14,167 | 49.90 | 1,514 |
| Shrunk local rate | 28,388 | 14,400 | 50.73 | 1,461 |
| Short-history ML (selected comparator) | 28,388 | 14,743 | 51.93 | 1,665 |
| Expanded transfer ML | 28,388 | 15,109 | 53.22 | 1,864 |

Paired store bootstrap: +1.29 hits per 100 checks, conditional 95% interval +0.92 to +1.64. On the first day without local history the expanded model found 2,940 vs 2,902 later stockouts in 5,322 checks; too-soon counts were 337 vs 327. With 1–6 prior local days it found 12,169 vs 11,841 hits with 23,066 checks; too-soon counts were 1,527 vs 1,338.

## Protocol

The publisher's pinned 90-day panel (4,500,000 rows; 50,000 location/product pairs, each with 90 unique dates and one stable category; 898 locations; all 24-hour stock-status arrays binary) is real, not simulated. The cold start is **masked history**, not a new opening. Independent groups are predetermined by store ID modulo ten: 0–3 supply donor history; 4–6 fit the model through May 26; 7 selects the stronger baseline May 27–June 9; 8–9 form the June 10–25 test. Fit/validation/test contain 270/90/178 stores. Earlier exposure to the same June dates means this is a different new-group endpoint, not an untouched temporal confirmation.

Each calendar week (Monday start) resets local history, including on the first Monday of the test period. Earlier local observations are unavailable even when recorded in the data. Prior donor rates use only days strictly before the decision day, from the disjoint donor group. Donor product/category membership is constant in the verified complete panel; on each day zero eligible donors still yield a row so same-day eligibility cannot determine feature availability. Category rate backs off to zero when no earlier observations exist; the SKU estimate shrinks towards the category with 20 pseudo-observations, local hits towards the pooled rate with seven. Fit both models using the same histogram booster settings and target. The richer model adds donor recent-period rate, count, mean morning sales, broader stockouts and too-soon fraction, plus available local sales and stockout context. No current-day aggregates, realized promotional/weather data, store or product IDs enter either model. Prior local context may include days not eligible for that day's queue.

Same 08:00 availability, decision time and outcome windows as the main experiment, same deterministic SKU tie-break, up to ten checks per store-day. Binary stockout slots 09:00–10:00 disqualify a hit; 11:00–20:00 is the actionable window. Train/tune/test labels are separate; no outcome from the same day enters features. Baseline chosen solely by validation hit count. This compares a stronger baseline which already transfers pooled rates to unfamiliar locations against richer transfer. We do not compare to the original model's seven-day minimum, which would exclude all these masked rows. The 10% relative improvement and no-extra-too-soon gate are fixed. Subgroups use actual selected candidates; all rows in a store-day share the same history length in this complete panel.

No claim of prevented stockouts, staffing gains, savings, external retailer generalization, or new-opening causality. AI reviewer workflow unchanged; review time is still unmeasured. Do not promote these weights into production.

## Reproduce

Python 3.12 with the pinned requirements; download the publisher file as described in the main README. No raw rows or new model artifacts are committed.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python transfer_replay.py --data data/train.parquet --out /tmp/transfer.json
cmp /tmp/transfer.json results/transfer.json
python -m unittest -v
```

Tests mutate hidden local history, current donor outcomes and other held-out locations and assert unchanged predecision features. Deterministic input ordering before model fitting yielded byte-identical outputs on two complete runs. Exact paired budget equality is asserted per store-day in the real replay. Source: [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K).
