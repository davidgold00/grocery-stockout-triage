"""Select policies on earlier data and replay the untouched publisher eval split."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from sklearn.ensemble import HistGradientBoostingClassifier

from backtest import FEATURES, metrics, queue
from decision_audit import build_decision_audit, labor_budget_frontier, same_exposure, with_queue_positions
from stockout_features import NEW_FEATURES, load_followup

CAPACITY = 10
NEAR_COST = 0.25
BASELINE_GATE = 5.0
TRAIN_END = "2024-05-26"
SELECT_START, SELECT_END = "2024-05-27", "2024-06-09"
CAL_START, CAL_END = "2024-06-10", "2024-06-25"
RULES = ("recent_oos", "recent_window", "pooled_history")
CHALLENGERS = ("pooled_binary", "multiclass", "multiclass_near_aware")


def fit_incumbent(frame):
    model = HistGradientBoostingClassifier(
        max_iter=120, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=100,
        early_stopping=False, random_state=2026,
    )
    return model.fit(frame[FEATURES], frame.y)


def fit_challengers(frame):
    from lightgbm import LGBMClassifier

    settings = dict(
        n_estimators=240, learning_rate=0.075, num_leaves=31, min_child_samples=150,
        colsample_bytree=0.9, reg_lambda=1.0, n_jobs=4, random_state=2026,
        deterministic=True, force_col_wise=True, verbosity=-1,
    )
    predictors = frame[NEW_FEATURES]
    categories = ["category", "dow"]
    binary = LGBMClassifier(**settings).fit(
        predictors, frame.y.astype(int), categorical_feature=categories,
    )
    multi = LGBMClassifier(**settings).fit(
        predictors, outcome(frame), categorical_feature=categories,
    )
    if list(multi.classes_) != [0, 1, 2]:
        raise ValueError("Training requires no-event, actionable and early examples")
    return binary, multi


def outcome(frame):
    return np.select([frame.y, frame.near], [1, 2], default=0)


def history_scores(frame):
    exposures = frame.eligible_history.to_numpy()
    observed = frame.eligible_window_14d.fillna(0).to_numpy()
    product = frame.product_window_14d.fillna(frame.store_window_14d).fillna(0).to_numpy()
    # Pool sparse local histories with five comparable prior observations per SKU.
    pooled = (exposures * observed + 5 * product) / (exposures + 5)
    return {"recent_oos": frame.recent_oos, "recent_window": frame.recent_window,
            "pooled_history": pooled}


def score_batch(frame, incumbent, binary, multi, temperature=1.0):
    predictors = frame[NEW_FEATURES]
    raw_multi = multi.booster_.predict(predictors, raw_score=True)
    probability = softmax(raw_multi / temperature, axis=1)
    p_action, p_near = probability[:, 1], probability[:, 2]
    scores = {
        **history_scores(frame),
        "incumbent": incumbent.predict_proba(frame[FEATURES])[:, 1],
        "pooled_binary": binary.booster_.predict(predictors),
        "multiclass": p_action,
        "multiclass_near_aware": p_action - NEAR_COST * p_near,
    }
    return scores, probability


def utility(results):
    return (100 * (results["hits"] - NEAR_COST * results["near"]) / results["checks"])


def summarize(selected, frame):
    result = metrics(selected, frame) if frame.y.any() else {
        "checks": len(selected), "hits": 0, "hits_per_100": 0.0,
        "near": int(selected.near.sum()), "eligible_events": 0, "event_coverage": None,
    }
    return result | {"near_per_100": 100 * selected.near.mean(),
                     "utility_per_100": utility(result)}


def take_queues(frame, scores, capacity=CAPACITY):
    return {name: queue(frame, score, capacity) for name, score in scores.items()}


def compare_queues(a, b):
    same_exposure(a, b)
    columns = ["y", "near"]
    store_a, store_b = [q.groupby("store_id")[columns].sum() for q in (a, b)]
    differences = (store_a - store_b).to_numpy(dtype=float)
    checks = a.groupby("store_id").size().to_numpy()
    picks = np.random.default_rng(2026).integers(len(checks), size=(3000, len(checks)))
    draws = differences[picks].sum(axis=1) * 100 / checks[picks].sum(axis=1)[:, None]
    daily = [q.groupby("day")[columns].mean() * 100 for q in (a, b)]
    day_diff = daily[0] - daily[1]
    return {
        "extra_hits": int(differences[:, 0].sum()),
        "hits_per_100_gain": float(100 * differences[:, 0].sum() / checks.sum()),
        "near_per_100_change": float(100 * differences[:, 1].sum() / checks.sum()),
        "conditional_store_bootstrap_hits_95": np.quantile(draws[:, 0], [.025, .975]).tolist(),
        "conditional_store_bootstrap_utility_95": np.quantile(
            draws[:, 0] - NEAR_COST * draws[:, 1], [.025, .975],
        ).tolist(),
        "locations_with_more_hits": int((differences[:, 0] > 0).sum()),
        "daily_hits_per_100_gain": {d.date().isoformat(): v for d, v in day_diff.y.items()},
    }


def fit_temperature(raw, labels):
    raw = np.asarray(raw)
    labels = np.asarray(labels)
    row = np.arange(len(labels))

    def loss(log_temperature):
        p = softmax(raw / np.exp(log_temperature), axis=1)
        return float(-np.log(p[row, labels].clip(1e-12)).mean())

    optimum = minimize_scalar(loss, bounds=(-1.5, 1.5), method="bounded")
    if not optimum.success:
        raise ValueError("Probability calibration failed")
    return float(np.exp(optimum.x))


def fit_binary_temperature(raw, labels):
    labels = np.asarray(labels, dtype=float)

    def loss(log_temperature):
        scaled = raw / np.exp(log_temperature)
        return float(np.mean(np.logaddexp(0, scaled) - labels * scaled))

    optimum = minimize_scalar(loss, bounds=(-1.5, 1.5), method="bounded")
    if not optimum.success:
        raise ValueError("Binary probability calibration failed")
    return float(np.exp(optimum.x))


def probability_audit(labels, scores):
    observed = np.asarray(labels, dtype=float)
    buckets = np.minimum((scores * 10).astype(int), 9)
    return {
        "brier": float(np.mean((observed - scores)**2)),
        "observed_rate": float(observed.mean()),
        "mean_prediction": float(scores.mean()),
        "bins": [
            {"low": i / 10, "high": (i + 1) / 10, "n": int(mask.sum()),
             "observed": float(observed[mask].mean()), "predicted": float(scores[mask].mean())}
            for i in range(10) if (mask := buckets == i).any()
        ],
    }


def recommend(challenger_vs_rule, challenger_vs_current):
    if (challenger_vs_rule["hits_per_100_gain"] >= BASELINE_GATE
        and challenger_vs_rule["conditional_store_bootstrap_utility_95"][0] > 0
        and challenger_vs_current["conditional_store_bootstrap_utility_95"][0] > 0):
        return "shadow_pilot_challenger"
    return "retain_incumbent_collect_more_data"


def model_drivers(cases, model, multiclass):
    """Get exact tree contributions to raw scores for a small set of cases."""
    values = model.booster_.predict(cases[NEW_FEATURES], pred_contrib=True)
    if multiclass:
        values = values.reshape(len(cases), 3, len(NEW_FEATURES) + 1)[:, 1, :]
    values = values[:, :-1]
    drivers = np.argsort(-np.abs(values), axis=1, kind="stable")[:, :2]
    return [
        [(NEW_FEATURES[index], row[index]) for index in indices]
        for row, indices in zip(values, drivers, strict=True)
    ]


def export_cases(out, selected, frame, p_action, p_near, name, model, *, alternate=False):
    # Take complete queues from six anonymized locations on the first replay day.
    first_day = selected[selected.day.eq(selected.day.min())]
    stores = sorted(first_day.store_id.unique())[:6]
    cases = first_day[first_day.store_id.isin(stores)].copy()
    positions = frame.index.get_indexer(cases.index)
    if (positions < 0).any():
        raise ValueError("Review cases must be in the scored frame")
    cases["rank"] = cases.groupby("store_id").cumcount() + 1
    prefix = "A" if alternate else "F"
    cases["case_id"] = [f"{prefix}{i:03d}" for i in range(1, len(cases) + 1)]
    cases["policy"] = name
    cases["p_action"] = p_action[positions]
    cases["p_near"] = p_near[positions]
    drivers = model_drivers(cases, model, multiclass=name != "pooled_binary")
    for i in range(2):
        cases[f"driver_{i + 1}"] = [row[i][0] for row in drivers]
        cases[f"driver_{i + 1}_raw_contribution"] = [row[i][1] for row in drivers]
    evidence = [
        "case_id", "store_id", "product_id", "day", "rank", "policy", "score",
        "p_action", "p_near", "early_sales", "early_sales_avg", "early_oos",
        "recent_window", "prior_oos", "prior_discount", "prior_promo",
        "eligible_history", "eligible_window_14d", "product_window_14d",
        "driver_1", "driver_1_raw_contribution", "driver_2", "driver_2_raw_contribution",
    ]
    filename = "alternate_predictions.csv" if alternate else "predictions.csv"
    outcomes = "alternate_outcomes.csv" if alternate else "followup_outcomes.csv"
    cases[evidence].to_csv(out / filename, index=False, float_format="%.6g")
    cases[["case_id", "y", "near"]].to_csv(out / outcomes, index=False)


def run(train, eval_file, out, sample):
    frame, digests, (eval_start, eval_end) = load_followup(train, eval_file, sample)
    fit = frame[frame.day.le(TRAIN_END)]
    selection = frame[frame.day.between(SELECT_START, SELECT_END)]
    calibration = frame[frame.day.between(CAL_START, CAL_END)]
    test = frame[frame.day.ge(eval_start.isoformat())].reset_index(drop=True)
    if min(len(fit), len(selection), len(calibration), len(test)) == 0:
        raise ValueError("Each interval needs eligible rows")
    incumbent = fit_incumbent(fit)
    binary, multi = fit_challengers(fit)
    scores, _ = score_batch(selection, incumbent, binary, multi)
    selection_results = {
        name: summarize(q, selection) for name, q in take_queues(selection, scores).items()
    }
    winner = max(CHALLENGERS, key=lambda name: selection_results[name]["utility_per_100"])
    rule = max(RULES, key=lambda name: selection_results[name]["utility_per_100"])
    # Same cutoff for the incumbent and refitted challengers. Calibration sees later dates.
    development = frame[frame.day.le(SELECT_END)]
    incumbent = fit_incumbent(development)
    binary, multi = fit_challengers(development)
    raw = multi.booster_.predict(calibration[NEW_FEATURES], raw_score=True)
    temperature = fit_temperature(raw, outcome(calibration))
    binary_raw = binary.booster_.predict(calibration[NEW_FEATURES], raw_score=True)
    binary_temperature = fit_binary_temperature(binary_raw, calibration.y)
    test_scores, p_multi = score_batch(test, incumbent, binary, multi, temperature)
    p_binary = expit(binary.booster_.predict(test[NEW_FEATURES], raw_score=True) / binary_temperature)
    test_scores["pooled_binary"] = p_binary
    queues = take_queues(test, test_scores)
    results = {name: summarize(q, test) for name, q in queues.items()}
    vs_rule = compare_queues(queues[winner], queues[rule])
    vs_current = compare_queues(queues[winner], queues["incumbent"])
    incumbent_vs_rule = compare_queues(queues["incumbent"], queues[rule])
    budget_policies = (winner, "incumbent", rule)
    largest_budget = 20
    ranked = {name: with_queue_positions(q) for name, q in take_queues(
        test, {k: test_scores[k] for k in budget_policies}, largest_budget,
    ).items()}
    sensitivity = {
        str(capacity): {name: summarize(q[q.queue_position.le(capacity)], test)
                        for name, q in ranked.items()}
        for capacity in (5, 10, 15, largest_budget)
    }
    labor = labor_budget_frontier(ranked, winner, CAPACITY, largest_budget)
    valuations = {
        str(cost): {
            name: 100 * (result["hits"] - cost * result["near"]) / result["checks"]
            for name, result in results.items()
        }
        for cost in (0.0, 0.25, 0.5, 1.0)
    }
    recommendation = "sample_run" if sample else recommend(vs_rule, vs_current)
    report = {
        "sample": sample, "data_sha256": digests,
        "feature_order": ["store_id", "product_id", "day"],
        "periods": {
            "initial_fit_through": TRAIN_END, "selection": [SELECT_START, SELECT_END],
            "refit_through": SELECT_END, "calibration": [CAL_START, CAL_END],
            "publisher_eval": [eval_start.isoformat(), eval_end.isoformat()],
        },
        "rows": {"initial_fit": len(fit), "selection": len(selection), "refit": len(development),
                 "calibration": len(calibration), "publisher_eval": len(test)},
        "locations": int(test.store_id.nunique()), "capacity": CAPACITY,
        "near_cost_in_hit_equivalents": NEAR_COST, "selection": selection_results,
        "selected_challenger": winner, "selected_rule": rule, "publisher_eval": results,
        "challenger_vs_rule": vs_rule, "challenger_vs_incumbent": vs_current,
        "incumbent_vs_rule": incumbent_vs_rule, "capacity_sensitivity": sensitivity,
        "fixed_queue_cost_sensitivity": valuations,
        "probability_calibration": {
            "multiclass_temperature": temperature, "binary_temperature": binary_temperature,
            "calibrated_binary_action": probability_audit(test.y, p_binary),
            "raw_multiclass_action": probability_audit(test.y, softmax(
                multi.booster_.predict(test[NEW_FEATURES], raw_score=True), axis=1,
            )[:, 1]),
            "calibrated_action": probability_audit(test.y, p_multi[:, 1]),
            "calibrated_near": probability_audit(test.near, p_multi[:, 2]),
        },
        "decision": recommendation,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "followup_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    audit = build_decision_audit(
        queues, winner, rule, calibration, report["periods"]["publisher_eval"], CAPACITY, sample,
    )
    (out / "decision_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    labor.update(period=report["periods"]["publisher_eval"], sample=sample)
    (out / "labor_budget.json").write_text(json.dumps(labor, indent=2, allow_nan=False) + "\n")
    is_binary = winner == "pooled_binary"
    export_cases(out, queues[winner], test, p_binary if is_binary else p_multi[:, 1],
                 p_multi[:, 2], winner, binary if is_binary else multi)
    alternate = "multiclass" if winner == "multiclass_near_aware" else "multiclass_near_aware"
    export_cases(out, queues[alternate], test, p_multi[:, 1], p_multi[:, 2],
                 alternate, multi, alternate=True)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.parquet"))
    parser.add_argument("--eval", type=Path, default=Path("data/eval.parquet"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    run(args.train, args.eval, args.out, args.sample)
