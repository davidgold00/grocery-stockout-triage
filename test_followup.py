import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from backtest import queue
from decision_audit import labor_budget_frontier, swap_audit, timing_counts, with_queue_positions
from followup import compare_queues, fit_temperature, recommend
from review import assess, assess_evidence_first
from stockout_features import NEW_FEATURES, SQL


class FollowupChecks(unittest.TestCase):
    def test_point_in_time_and_stockout_boundaries(self):
        with tempfile.TemporaryDirectory() as directory, duckdb.connect() as db:
            path = Path(directory) / "panel.parquet"
            db.execute("""
                create table panel as
                select store_id, 9 as product_id, 2 as first_category_id,
                       date '2024-06-17' + cast(offset_days as integer) as dt,
                       list_transform(range(24), lambda h: case when h = 8 then 2.0
                           when h = 9 then 100.0 else 0.0 end) as hours_sale,
                       list_transform(range(24), lambda h: cast(
                           (offset_days < 7 and h = 11) or
                           (offset_days = 8 and store_id = 1 and h in (9, 11)) or
                           (offset_days = 8 and store_id = 2 and h = 20) or
                           (offset_days = 9 and h = 21) or
                           (offset_days = 10 and h in (8, 11)) as integer)
                       ) as hours_stock_status,
                       case when offset_days = 8 then 77.0 else 3.0 end as sale_amount,
                       0.8 as discount, 0 as activity_flag, 0 as precpt
                from range(11) as d(offset_days), range(1, 3) as s(store_id)
            """)
            db.table("panel").write_parquet(str(path))
            frame = db.execute(SQL, [[str(path)], 1, 1]).df().sort_values(["day", "store_id"])
            db.execute("""update panel set hours_stock_status = list_transform(range(24), lambda h: 0),
                       sale_amount = 90.0 where dt = date '2024-06-25'""")
            changed_path = Path(directory) / "changed.parquet"
            db.table("panel").write_parquet(str(changed_path))
            changed = db.execute(SQL, [[str(changed_path)], 1, 1]).df().sort_values(["day", "store_id"])
        today = frame[frame.day.eq("2024-06-25")]
        self.assertEqual(today.y.tolist(), [False, True])
        self.assertEqual(today.near.tolist(), [True, False])
        self.assertEqual(today.first_stockout_hour.tolist(), [9, 20])
        self.assertEqual(today.early_sales.tolist(), [2, 2])
        self.assertEqual(today.day_sales_avg.tolist(), [3, 3])
        self.assertEqual(today.product_window_14d.tolist(), [.875, .875])
        pd.testing.assert_frame_equal(
            today[NEW_FEATURES].reset_index(drop=True),
            changed[changed.day.eq("2024-06-25")][NEW_FEATURES].reset_index(drop=True),
        )
        self.assertFalse(frame[frame.day.eq("2024-06-26")].y.any())
        self.assertTrue(frame[frame.day.eq("2024-06-26")].first_stockout_hour.isna().all())
        self.assertFalse(frame.day.eq("2024-06-27").any())

    def test_comparison_checks_location_days(self):
        frame = pd.DataFrame({
            "store_id": [1, 1, 1, 1], "day": pd.to_datetime(["2024-06-26"] * 2 + ["2024-06-27"] * 2),
            "product_id": [1, 2, 1, 2], "y": [True, False, True, False],
            "near": [False, True, False, True],
        })
        a = queue(frame, [1, 0, 1, 0], capacity=1)
        b = queue(frame, [0, 1, 0, 1], capacity=1)
        comparison = compare_queues(a, b)
        self.assertEqual(comparison["extra_hits"], 2)
        self.assertEqual(comparison["conditional_store_bootstrap_utility_95"], [125, 125])
        with self.assertRaisesRegex(ValueError, "location-day"):
            compare_queues(a, frame.iloc[:2])

    def test_shadow_gate_requires_incremental_utility(self):
        clear = {"hits_per_100_gain": 8, "conditional_store_bootstrap_utility_95": [1, 2]}
        uncertain = {"hits_per_100_gain": 8, "conditional_store_bootstrap_utility_95": [-1, 2]}
        self.assertEqual(recommend(clear, clear), "shadow_pilot_challenger")
        self.assertEqual(recommend(clear, uncertain), "retain_incumbent_collect_more_data")

    def test_followup_agent_renders_verified_cited_values(self):
        case = {"case_id": "F001", "policy": "multiclass", "rank": 1, "p_action": .62,
                "p_near": .15, "early_sales": .2, "early_sales_avg": .1}
        replies = iter([
            {"tool": "queue"}, {"tool": "morning"},
            {"action": "check_shelf", "reason": "Unsupported cause",
             "citations": ["p_action", "early_sales"]},
            {"action": "check_shelf", "citations": ["p_action", "early_sales"]},
        ])
        result = assess(lambda _: json.dumps(next(replies)), case)
        self.assertEqual(result["status"], "needs_human_review")
        self.assertEqual(
            [item["value"] for item in result["proposal"]["cited_evidence"]], [.62, .2]
        )
        self.assertNotIn("reason", result["proposal"])

    def test_evidence_first_uses_one_call_and_displays_fixture_values(self):
        case = {"case_id": "F002", "policy": "multiclass", "rank": 1, "p_action": .65,
                "early_sales": .1, "first_stockout_hour": 14}
        captures = []

        def reply(messages, schema):
            captured = json.loads(messages[-1]["content"])
            self.assertEqual(schema["properties"]["risk_field"]["enum"], ["p_action"])
            self.assertEqual(schema["properties"]["context_field"]["enum"], ["early_sales"])
            captures.append(captured["evidence"])
            return '{"action":"check_shelf","risk_field":"p_action","context_field":"early_sales"}'

        result = assess_evidence_first(reply, case)
        self.assertEqual(result["status"], "needs_human_review")
        self.assertEqual(captures, [{"queue": {"rank": 1, "p_action": .65},
                                    "morning": {"early_sales": .1}}])
        self.assertEqual(
            assess_evidence_first(
                lambda *_: '{"action":"monitor","risk_field":"y","context_field":"rank"}', case,
            )
            ["status"], "abstained",
        )

    def test_swap_audit_uses_identity_and_timing_with_null_hours(self):
        frame = pd.DataFrame({
            "store_id": [1] * 4, "day": pd.to_datetime(["2024-06-26"] * 4),
            "product_id": [1, 2, 3, 4], "y": [True, False, True, False],
            "near": [False, True, False, False],
            "first_stockout_hour": pd.array([11, 10, 15, None], dtype="Int8"),
        })
        audit = swap_audit(frame.iloc[[0, 2, 3]], frame.iloc[[0, 1, 3]])
        self.assertEqual(audit["shared"], {"checks": 2, "hits": 1, "early": 0})
        self.assertEqual(audit["added"], {"checks": 1, "hits": 1, "early": 0})
        self.assertEqual((audit["extra_hits"], audit["extra_early"]), (1, -1))
        self.assertEqual(timing_counts(frame, 13), {"checks": 4, "hits": 1, "early": 2})

    def test_labor_frontier_counts_marginal_slots_and_uses_actual_checks(self):
        frame = pd.DataFrame({
            "store_id": [1, 1, 2], "day": pd.to_datetime(["2024-06-26"] * 3),
            "product_id": [1, 2, 3], "y": [True, False, True], "near": [False, True, False],
        })
        a = with_queue_positions(queue(frame, [1, 0, 1], capacity=2))
        b = with_queue_positions(queue(frame, [0, 1, 1], capacity=2))
        result = labor_budget_frontier({"ai": a, "incumbent": b}, "ai", 2, 3)
        first, second, third = [row["policies"]["ai"] for row in result["frontier"]]
        self.assertEqual((first["checks"], second["checks"], third["checks"]), (2, 3, 3))
        self.assertEqual((first["hits"], second["slot_hits"], second["slot_early"]), (2, 0, 1))
        self.assertEqual(third["slot_checks"], 0)
        self.assertEqual(result["incumbent_hits_at_baseline_capacity"], 2)
        self.assertEqual(result["smallest_matching_capacity"], 1)

    def test_temperature_moves_overconfident_predictions_toward_uniformity(self):
        raw = np.tile([4.0, 0.0, 0.0], (6, 1))
        self.assertGreater(fit_temperature(raw, np.array([0, 1, 2, 0, 1, 2])), 1.0)


if __name__ == "__main__":
    unittest.main()
