"""Compare 09:00-only and 09:00/noon queues on a frozen temporal replay."""
import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from backtest import EXPECTED_SHA, queue
from followup import history_scores, fit_challengers, fit_incumbent, score_batch
from stockout_features import EVAL_SHA, SQL, verify_digest

GROUP = ["store_id", "day"]
KEY = GROUP + ["product_id"]
SPLITS = (3, 5, 7)
MODELS = ("incumbent", "pooled_binary", "multiclass", "multiclass_near_aware")
TARGET = 0.10
PERIODS = dict(fit_end="2024-05-26", validation=["2024-05-27", "2024-06-09"],
               refit_end="2024-06-25", replay=["2024-06-26", "2024-07-02"])


def shift_sql(hour):
    if hour == 9:
        return SQL
    if hour != 12:
        raise ValueError("Expected 09:00 or noon")
    # Preserve the original morning pool, excluding SKUs with any 09–11 outage.
    # DuckDB list offsets are one-based; 12 is the 11:00 observation.
    pairs = {
        "hours_sale[7:9]": "hours_sale[10:12]",
        "hours_sale[9]": "hours_sale[12]",
        "hours_stock_status[7:9]": "hours_stock_status[7:12]",
        "hours_stock_status[9] = 0 as eligible": "list_sum(hours_stock_status[9:12]) = 0 as eligible",
        "hours_stock_status[10:11]": "hours_stock_status[13:14]",
        "hours_stock_status[10:23]": "hours_stock_status[13:23]",
        "hours_stock_status[12:21]": "hours_stock_status[15:21]",
        "list_position(hours_stock_status[10:21], 1) + 8": "list_position(hours_stock_status[13:21], 1) + 11",
    }
    sql = SQL
    for old, new in pairs.items():
        if old not in sql:
            raise ValueError(f"Upstream SQL changed: {old}")
        sql = sql.replace(old, new)
    return sql


def check_inputs(db, paths):
    bad = db.execute("""
        select count(*) from read_parquet(?)
        where coalesce(len(hours_sale), 0) <> 24 or list_count(hours_sale) <> 24
           or coalesce(len(hours_stock_status), 0) <> 24
           or list_count(hours_stock_status) <> 24 or list_min(hours_stock_status) < 0
           or list_max(hours_stock_status) > 1
    """, [paths]).fetchone()[0]
    duplicates = db.execute("""
        select 1 from read_parquet(?) group by store_id, dt, product_id having count(*) > 1 limit 1
    """, [paths]).fetchone()
    if bad or duplicates:
        raise ValueError("Invalid hourly coverage, stock flags or duplicate rows")


def rank(frame, scores, cap=10):
    return queue(frame, scores, cap)[KEY + ["y", "near"]].reset_index(drop=True)


def combine(am_rank, pm_rank, morning):
    am = am_rank.groupby(GROUP, sort=False).head(morning)
    # The top ten PM ranks suffice: at most 'morning' of them can be excluded.
    pm = pm_rank.merge(am[KEY].assign(_checked=True), on=KEY, how="left", sort=False)
    pm = pm[pm._checked.isna()].drop(columns="_checked").groupby(GROUP, sort=False).head(10 - morning)
    return pd.concat([am, pm], ignore_index=True), pm


def scores_for(frame, period, hour):
    fit = frame[frame.day.le(PERIODS["fit_end" if period == "validation" else "refit_end"])]
    batch = frame[frame.day.between(*PERIODS[period])].reset_index(drop=True)
    if fit.empty or batch.empty:
        raise ValueError(f"Empty fit/scoring period: {hour}, {period}")
    scores, _ = score_batch(batch, fit_incumbent(fit), *fit_challengers(fit))
    # All plausible AM policies compete on validation. Unselected columns never
    # enter the model input; same-day future flags retained only for scoring.
    ranked = {name: rank(batch, scores[name]) for name in MODELS + ("pooled_history",)}
    return ranked


def result(q, budget):
    return dict(checks=len(q), reserved_slots=budget, unused_slots=budget-len(q),
                actionable_hits=int(q.y.sum()), too_soon=int(q.near.sum()),
                hits_per_100_slots=float(100*q.y.sum()/budget))


def decide(am, pm):
    morning_model = max(MODELS, key=lambda key: am[key].y.sum())
    candidates = {}
    for m in SPLITS:
        for noon_model in MODELS:
            combined, _ = combine(am[morning_model], pm[noon_model], m)
            candidates[(m, noon_model)] = int(combined.y.sum())
    m, noon_model = max(candidates, key=candidates.get)
    table = [{"morning_checks": slots, "noon_model": model, "hits": hits}
             for (slots, model), hits in candidates.items()]
    return morning_model, m, noon_model, table


def measure(am, pm, morning_model, m, noon_model):
    incumbent = am[morning_model]
    eligible_days = incumbent.groupby(GROUP).size()
    budget = int(eligible_days.sum())
    def restrict(q):
        return q[q.set_index(GROUP).index.isin(eligible_days.index)]
    challenger, noon = combine(incumbent, restrict(pm[noon_model]), m)
    rule, _ = combine(am["pooled_history"], restrict(pm["pooled_history"]), m)
    # Small AM pools can only contribute their original cap, even at noon.
    def cap(q):
        group_position = q.groupby(GROUP, sort=False).cumcount().to_numpy()
        return q[group_position < eligible_days.reindex(q.set_index(GROUP).index).to_numpy()]
    challenger, rule = cap(challenger), cap(rule)
    for q in (incumbent, challenger, rule):
        if q.duplicated(KEY).any():
            raise ValueError("Duplicate SKU checks")
    base, lead, simple = (result(q, budget) for q in (incumbent, challenger, rule))
    lift = (lead["actionable_hits"] / base["actionable_hits"] - 1) if base["actionable_hits"] else None
    counts = pd.concat([q.groupby(GROUP).y.agg(["size", "sum"]).reindex(eligible_days.index, fill_value=0)
                        for q in (incumbent, challenger, rule)], axis=1, keys=["am", "split", "rule"])
    full = (counts[("am","size")] == counts[("split","size")]) & (counts[("am","size")] == counts[("rule","size")])
    daily = counts.groupby(level="day").sum()
    by_store = (counts[("split","sum")] - counts[("am","sum")]).groupby(level="store_id").sum().to_numpy()
    draws = np.random.default_rng(2026).integers(len(by_store), size=(3000, len(by_store)))
    ci = np.quantile(by_store[draws].sum(axis=1), [.025, .975]).tolist()
    return dict(morning_only=base, model_split=lead, history_split=simple, relative_lift=lift,
                target_met=lift is not None and lift >= TARGET and ci[0] > 0,
                paired_store_bootstrap_extra_hits_95=ci,
                all_equal_actual_checks=dict(store_days=int(full.sum()), total=int(len(full)),
                    checks=int(counts.loc[full, ("am","size")].sum()),
                    hits={k:int(counts.loc[full,(k,"sum")].sum()) for k in ("am","split","rule")}),
                daily={str(day.date()):{k:int(row[(k,"sum")]) for k in ("am","split","rule")}
                       for day, row in daily.iterrows()})


def load_rank(db, paths, hour, period, sample):
    frame = db.execute(shift_sql(hour), [paths, 20 if sample else 1, 3 if sample else 1]).df()
    if frame.duplicated(KEY).any() or frame[["y", "near"]].isna().any().any():
        raise ValueError("Invalid candidate rows")
    h = frame.first_stockout_hour
    if h.between(hour+2, 20).fillna(False).ne(frame.y).any() or h.between(hour,hour+1).fillna(False).ne(frame.near).any():
        raise ValueError("Invalid first-stockout window")
    return scores_for(frame, period, hour)


def run(train, evaluation, output, sample=False):
    digests = {"train": verify_digest(train, EXPECTED_SHA), "eval": verify_digest(evaluation, EVAL_SHA)}
    with duckdb.connect(config={"threads":"4","memory_limit":"2GB"}) as db:
        paths = [str(train), str(evaluation)]
        check_inputs(db, paths)
        am, pm = (load_rank(db, paths, hour, "validation", sample) for hour in (9, 12))
        morning_model, m, noon_model, selections = decide(am, pm)
        validation = measure(am, pm, morning_model, m, noon_model)
        am, pm = (load_rank(db, paths, hour, "replay", sample) for hour in (9, 12))
        replay = measure(am, pm, morning_model, m, noon_model)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(sample=sample, data_sha256=digests, periods=PERIODS,
        target_relative_gain=TARGET, selected=dict(morning_model=morning_model, morning_checks=m,
        noon_model=noon_model, noon_checks=10-m), validation_grid=selections,
        validation=validation, replay=replay), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.parquet"))
    parser.add_argument("--eval", type=Path, default=Path("data/eval.parquet"))
    parser.add_argument("--out", type=Path, default=Path("results/split_shift.json"))
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    run(args.train, args.eval, args.out, args.sample)
