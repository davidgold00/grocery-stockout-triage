import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

EXPECTED_SHA = "6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d"
FEATURES = ["category", "dow", "early_sales", "early_oos", "early_sales_avg",
            "day_sales_avg", "recent_oos", "recent_window", "prior_oos",
            "prior_discount", "prior_promo", "prior_rain"]
SQL = """
with base as (
 select store_id, product_id, first_category_id category, cast(dt as date) obs_date,
        list_sum(hours_sale[7:9]) early_sales,
        list_sum(hours_stock_status[7:9]) early_oos,
        hours_stock_status[9]=0 eligible,
        list_sum(hours_stock_status[10:11])>0 near,
        list_sum(hours_stock_status[10:23])>0 broad_oos,
        (list_sum(hours_stock_status[10:11])=0
          and list_sum(hours_stock_status[12:21])>0) y,
        sale_amount, discount, activity_flag, precpt
 from read_parquet(?)
 where (store_id % ?) < ?
), lagged as (
 select *,
        avg(early_sales) over w early_sales_avg,
        avg(sale_amount) over w day_sales_avg,
        avg(cast(broad_oos as int)) over w recent_oos,
        avg(cast(y as int)) over w recent_window,
        lag(cast(broad_oos as int)) over p prior_oos,
        lag(discount) over p prior_discount,
        lag(activity_flag) over p prior_promo,
        lag(precpt) over p prior_rain,
        count(*) over w n_history
 from base
 window p as (partition by store_id, product_id order by obs_date),
        w as (partition by store_id, product_id order by obs_date
              range between interval 14 day preceding and interval 1 day preceding)
)
select store_id, product_id, obs_date as "day", category, dayofweek(obs_date) dow,
       early_sales, early_oos, early_sales_avg, day_sales_avg, recent_oos,
       recent_window, prior_oos, prior_discount, prior_promo, prior_rain, y, near
from lagged where eligible and n_history >= 7
"""


def load(path, sample=False):
    with duckdb.connect(config={"threads": "4", "memory_limit": "2GB"}) as db:
        return db.execute(SQL, [str(path), 10 if sample else 1, 3 if sample else 1]).df()


def queue(frame, score, capacity=10):
    return (frame.assign(score=np.asarray(score))
            .sort_values(["store_id", "day", "score", "product_id"],
                         ascending=[True, True, False, True])
            .groupby(["store_id", "day"], sort=False).head(capacity))


def metrics(q, eligible):
    return {"checks": len(q), "hits": int(q.y.sum()),
            "hits_per_100": float(100*q.y.mean()), "near": int(q.near.sum()),
            "eligible_events": int(eligible.y.sum()),
            "event_coverage": float(q.y.sum()/eligible.y.sum())}


def paired(a, b):
    sums = [q.groupby("store_id").y.agg(["sum", "count"]) for q in [a, b]]
    if not sums[0]["count"].equals(sums[1]["count"]):
        raise ValueError("Policies must have identical check counts per store")
    delta = (sums[0]["sum"] - sums[1]["sum"]).to_numpy()
    counts = sums[0]["count"].to_numpy()
    pick = np.random.default_rng(2026).integers(len(delta), size=(3000, len(delta)))
    return list(np.quantile(100*delta[pick].sum(axis=1)/counts[pick].sum(axis=1), [.025, .975]))


def run(path, out, sample):
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if digest != EXPECTED_SHA:
        raise ValueError("Input digest does not match the pinned publisher file")
    frame = load(path, sample)
    if frame.duplicated(["store_id","product_id","day"]).any():
        raise ValueError("Duplicate product/location/date rows")
    train = frame[frame.day.le("2024-05-26")]
    valid = frame[frame.day.between("2024-05-27","2024-06-09")]
    test = frame[frame.day.ge("2024-06-10")]
    model = HistGradientBoostingClassifier(max_iter=120, learning_rate=.1,
            max_leaf_nodes=15, min_samples_leaf=100, early_stopping=False, random_state=2026)
    model.fit(train[FEATURES], train.y)
    baselines = ["recent_oos", "recent_window"]
    val_rates = {f: float(queue(valid, valid[f]).y.mean()) for f in baselines}
    winner = max(val_rates, key=val_rates.get)
    scores = model.predict_proba(test[FEATURES])[:,1]
    comparison = {"predictive": queue(test, scores),
                  **{f: queue(test, test[f]) for f in baselines}}
    outcomes = {k: metrics(v, test) for k,v in comparison.items()}
    gain = outcomes["predictive"]["hits_per_100"]-outcomes[winner]["hits_per_100"]
    interval = paired(comparison["predictive"], comparison[winner])
    weeks = {}
    for week, (lo, hi) in enumerate([
            ("2024-06-10","2024-06-16"), ("2024-06-17","2024-06-23"),
            ("2024-06-24","2024-06-25")], 1):
        weeks[f"{lo}/{hi}"] = {k: {"hits": int(v[v.day.between(lo,hi)].y.sum()),
                                    "checks": int(v.day.between(lo,hi).sum())}
                               for k,v in comparison.items()}
    by_store = [comparison[k].groupby("store_id").y.mean() for k in ["predictive",winner]]
    wins = int((by_store[0] > by_store[1]).sum())
    result = {"data_sha256": digest, "sample": sample,
              "rows": {"train":len(train),"validation":len(valid),"test":len(test)},
              "locations": int(test.store_id.nunique()), "dates": int(test.day.nunique()),
              "validation_precision": val_rates, "baseline": winner,
              "test": outcomes, "gain_per_100": gain, "conditional_store_bootstrap_95": interval,
              "locations_improved": wins, "weeks": weeks,
              "practical_gate_passed": bool(gain >= 5 and interval[0] > 0)}
    out.mkdir(parents=True, exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    # Export real replay cases, with outcomes held in a separate grading file.
    earliest = comparison["predictive"].day.min()
    example = comparison["predictive"][comparison["predictive"].day.eq(earliest)]
    stores = sorted(example.store_id.unique())[:6]
    example = example[example.store_id.isin(stores)].copy()
    example["case_id"] = [f"R{i:03}" for i in range(1,len(example)+1)]
    evidence = ["case_id", "store_id", "product_id", "day", "score", "early_sales",
                "early_sales_avg","recent_window","prior_oos","prior_discount","prior_promo"]
    example[evidence].to_csv(out/"review_cases.csv",index=False)
    example[["case_id","y","near"]].to_csv(out/"review_outcomes.csv",index=False)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/train.parquet"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--sample", action="store_true")
    a=p.parse_args()
    run(a.data,a.out,a.sample)
