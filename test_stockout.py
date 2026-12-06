import json
import unittest
import pandas as pd
from backtest import queue, paired
from review import assess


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
        self.assertEqual(assess(lambda _:"[]",{"case_id":"x"})["status"],"abstained")


if __name__=="__main__":
    unittest.main()
