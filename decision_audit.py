"""Diagnose the published queues with fixed policies and no further fitting."""
import numpy as np

from stockout_features import KEY

LOCATION_DAY = ["day", "store_id"]
START_HOURS = (11, 12, 13, 15)
PRESSURE = "store_window_14d"


def same_exposure(a, b):
    counts = [q.groupby(LOCATION_DAY).size() for q in (a, b)]
    if not counts[0].equals(counts[1]):
        raise ValueError("Policy comparison must use identical checks per location-day")


def counts(selected):
    return {"checks": len(selected), "hits": int(selected.y.sum()), "early": int(selected.near.sum())}


def swap_audit(challenger, incumbent):
    same_exposure(challenger, incumbent)
    a, b = (q.set_index(KEY, verify_integrity=True) for q in (challenger, incumbent))
    shared = a.index.isin(b.index)
    added = counts(a[~shared])
    removed = counts(b[~b.index.isin(a.index)])
    return {
        "shared": counts(a[shared]),
        "added": added,
        "removed": removed,
        "extra_hits": added["hits"] - removed["hits"],
        "extra_early": added["early"] - removed["early"],
    }


def timing_counts(queue, start_hour):
    hour = queue.first_stockout_hour
    hits = int(hour.ge(start_hour).sum())
    early = int(hour.lt(start_hour).sum())
    return {"checks": len(queue), "hits": hits, "early": early}


def pressure_audit(challenger, incumbent, calibration):
    # Give each observed location-day one vote when defining the cut points.
    prior_days = calibration.drop_duplicates(LOCATION_DAY)[PRESSURE].dropna()
    if prior_days.empty:
        raise ValueError("The pressure audit requires prior location history")
    low, high = prior_days.quantile([1 / 3, 2 / 3])

    def cohort(queue):
        pressure = queue[PRESSURE]
        return np.select(
            [pressure.isna(), pressure.lt(low), pressure.lt(high)],
            ["missing", "lower", "middle"], default="higher",
        )

    groups = {}
    for name in ("lower", "middle", "higher", "missing"):
        a, b = [q[cohort(q) == name] for q in (challenger, incumbent)]
        if not len(a) and not len(b):
            continue
        same_exposure(a, b)
        groups[name] = {"challenger": counts(a), "incumbent": counts(b)}
    return {
        "calibration_location_days": len(prior_days),
        "cut_points": [float(low), float(high)],
        "cohorts": groups,
    }


def location_audit(challenger, incumbent):
    a, b = [q.groupby("store_id").y.agg(["sum", "count"]) for q in (challenger, incumbent)]
    delta = a["sum"] - b["sum"]
    gain = 100 * delta / a["count"]
    return {
        "more_hits": int(delta.gt(0).sum()),
        "same_hits": int(delta.eq(0).sum()),
        "fewer_hits": int(delta.lt(0).sum()),
        "gain_at_least_5_per_100": int(gain.ge(5).sum()),
        "loss_at_least_5_per_100": int(gain.le(-5).sum()),
    }


def with_queue_positions(queue):
    return queue.assign(queue_position=queue.groupby(LOCATION_DAY, sort=False).cumcount() + 1)


def labor_budget_frontier(queues, selected_policy, baseline_capacity, maximum_capacity):
    """Measure the yield of each additional review slot in the same ranked queues."""
    selected = queues[selected_policy]
    slots = range(1, maximum_capacity + 1)
    by_policy = {}
    for policy, queue in queues.items():
        same_exposure(selected, queue)
        by_policy[policy] = (queue.groupby("queue_position")
                             .agg(checks=("y", "size"), hits=("y", "sum"), early=("near", "sum"))
                             .reindex(slots, fill_value=0)
                             .astype(int))

    rows = []
    for cap in slots:
        policies = {}
        for name, by_slot in by_policy.items():
            total = by_slot.loc[:cap].sum()
            added = by_slot.loc[cap]
            policies[name] = {
                "checks": int(total.checks), "hits": int(total.hits), "early": int(total.early),
                "slot_checks": int(added.checks), "slot_hits": int(added.hits),
                "slot_early": int(added.early),
            }
        rows.append({"capacity": cap, "policies": policies})

    target = rows[baseline_capacity - 1]["policies"]["incumbent"]["hits"]
    match = next((row["capacity"] for row in rows
                  if row["policies"][selected_policy]["hits"] >= target), None)
    return {"baseline_capacity": baseline_capacity, "selected_policy": selected_policy,
            "incumbent_hits_at_baseline_capacity": target,
            "smallest_matching_capacity": match, "frontier": rows}


def build_decision_audit(queues, winner, rule, calibration, dates, capacity, sample):
    """Explain case swaps, lead-time sensitivity, and where the gain concentrates."""
    challenger = queues[winner]
    incumbent = queues["incumbent"]
    policies = dict.fromkeys((winner, "multiclass_near_aware", "incumbent", rule))
    same_exposure(challenger, incumbent)
    return {
        "sample": sample,
        "period": list(dates),
        "capacity": capacity,
        "selected_policy": winner,
        "historical_rule": rule,
        "selected_vs_incumbent_swaps": swap_audit(challenger, incumbent),
        "location_dispersion": location_audit(challenger, incumbent),
        "prior_location_pressure": pressure_audit(challenger, incumbent, calibration),
        "fixed_queue_timing": {
            str(hour): {name: timing_counts(queues[name], hour) for name in policies}
            for hour in START_HOURS
        },
    }
