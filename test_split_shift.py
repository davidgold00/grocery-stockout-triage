import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

from backtest import FEATURES
from split_shift import KEY, combine, shift_sql
from stockout_features import NEW_FEATURES


class SplitShiftTests(unittest.TestCase):
    def test_no_repeated_product_or_extra_checks(self):
        candidates = pd.DataFrame({"store_id": 1, "day": pd.Timestamp("2024-07-01"),
                                   "product_id": range(12), "y": False, "near": False})
        combined, noon = combine(candidates.iloc[:10], candidates.iloc[2:], 5)
        self.assertEqual(len(combined), 10)
        self.assertFalse(combined.duplicated(KEY).any())
        self.assertEqual(noon.product_id.tolist(), [5, 6, 7, 8, 9])

    def test_hourly_label_and_feature_cutoffs(self):
        with tempfile.TemporaryDirectory() as d, duckdb.connect() as db:
            db.execute("""
                create table raw as select 1 as store_id, sku as product_id, 1 as first_category_id,
                date '2024-04-01' + cast(i as int) as dt,
                list_transform(range(24), lambda x: 1.0::double) as hours_sale,
                list_transform(range(24), lambda x: 0) as hours_stock_status,
                24.0::double as sale_amount, 0.0::double as discount, 0 as activity_flag, 0.0::double as precpt
                from range(9) as days(i), range(1,5) as items(sku)
            """)
            source = str(Path(d) / "test.parquet")
            for shift in (9, 12):
                with self.subTest(shift=shift):
                    def read():
                        db.execute("copy raw to (?) (format parquet)", [source])
                        f = db.execute(shift_sql(shift), [[source], 1, 1]).df()
                        return f[f.day.eq("2024-04-09")].set_index("product_id")
                    before = read()
                    db.execute("""
                        update raw set
                          hours_stock_status = list_transform(range(24), lambda x:
                            case when x = ? + product_id - 1 then 1 else 0 end),
                          hours_sale = list_transform(range(24), lambda x:
                            case when x >= ? then 900.0 else 1.0 end),
                          sale_amount = 15000.0, discount = 0.95, activity_flag = 1, precpt = 120
                        where dt = date '2024-04-09'
                    """, [shift, shift])
                    after = read()
                    columns = sorted(set(FEATURES + NEW_FEATURES))
                    pd.testing.assert_frame_equal(before[columns], after[columns])
                    self.assertEqual(after.near.tolist(), [True, True, False, False])
                    self.assertEqual(after.y.tolist(), [False, False, True, True])
                    self.assertEqual(after.first_stockout_hour.tolist(), list(range(shift, shift+4)))
                    db.execute("""update raw set hours_stock_status=list_transform(range(24), lambda x: 0),
                               hours_sale=list_transform(range(24), lambda x: 1.0::double),
                               sale_amount=24.0, discount=0.0, activity_flag=0, precpt=0.0
                               where dt=date '2024-04-09'""")

    def test_noon_does_not_recount_recovery_after_morning_outage(self):
        self.assertIn("list_sum(hours_stock_status[9:12]) = 0 as eligible", shift_sql(12))
        self.assertIn("hours_stock_status[9] = 0 as eligible", shift_sql(9))


if __name__ == "__main__":
    unittest.main()
