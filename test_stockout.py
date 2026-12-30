import json
import unittest
import pandas as pd
from backtest import queue, paired
from review import assess, FIELDS


class Checks(unittest.TestCase):
    def test_same_budget_and_deterministic_ties(self):
        rows = [{"store_id":sid, "day":"date", "product_id":sku,"y":sku==3}
                for sid in (1,2) for sku in (3,2,1)]
        f = pd.DataFrame(rows)
        a = queue(f, [0]*6, 2)
        b = queue(f, f.product_id, 2)
        self.assertEqual(a.product_id.tolist(), [1,2,1,2])
        self.assertEqual(paired(b,a), [50,50])

    def test_agent_requires_observed_fields(self):
        case = {"case_id":"T","early_sales":1,"early_sales_avg":1,"recent_window":.2,
                "prior_oos":0}
        replies = iter([
            {"tool":"morning"},{"tool":"history"},
            {"action":"monitor","reason":"Missing input","citations":["imaginary","early_sales"]},
            {"action":"check_shelf","reason":"Verify the shelf before action.",
             "citations":["recent_window","early_sales"]},
        ])
        out = assess(lambda _:json.dumps(next(replies)),case)
        self.assertEqual(out["status"],"needs_human_review")
        self.assertEqual(out["proposal"]["action"],"check_shelf")
        self.assertEqual(len(out["trace"]),2)

    def test_bad_output_abstains(self):
        case={"case_id":"x",**{field:1 for fields in FIELDS.values() for field in fields}}
        result=assess(lambda _:"[]",case)
        self.assertEqual(result["status"],"abstained")
        self.assertEqual(set(result["evidence"]),set(FIELDS))
        self.assertNotIn("proposal",result)

    def test_strict_response_and_distinct_citations(self):
        case={"case_id":"x",**{field:1 for fields in FIELDS.values() for field in fields}}
        valid={"action":"monitor","reason":"Review these observations.","citations":["early_sales","prior_oos"]}
        replies=iter([
            {"tool":"morning","action":"monitor"},
            {"tool":"morning"},{"tool":"history"},
            {**valid,"extra":"unsupported"},
            {**valid,"citations":["early_sales","prior_oos","early_sales"]},
            valid,
        ])
        result=assess(lambda _:json.dumps(next(replies)),case)
        self.assertEqual(result["status"],"needs_human_review")
        self.assertEqual(result["proposal"],valid)
        self.assertEqual(len(result["trace"]),2)
        self.assertIn("semantic relevance",result["note"])


if __name__=="__main__":
    unittest.main()
