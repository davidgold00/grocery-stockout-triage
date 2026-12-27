import unittest
import tempfile
from pathlib import Path
import duckdb
import pandas as pd
from pandas.testing import assert_frame_equal
from transfer_replay import load, BASE, RICH

def fixture(mutation=None):
    rows=[]
    for s in (1,4,7,8,9):
        for d in pd.date_range("2024-06-08","2024-06-13"):
            stocks=[0]*24; stocks[12]=1
            sales=[0.1]*24
            if mutation and (s,str(d.date())) in mutation:
                stocks[12]=0; stocks[10]=1; sales[12]=100.
            rows.append(dict(store_id=s,product_id=100,first_category_id=1,dt=d,
              hours_sale=sales,hours_stock_status=stocks,sale_amount=sum(sales)))
    return pd.DataFrame(rows)

def replay(f):
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/"fixture.parquet"
        with duckdb.connect() as db:
            db.register("rows",f)
            db.execute("copy rows to ? (format parquet)",[str(path)])
        return load(path).sort_values(["store_id","day"]).reset_index(drop=True)

class LeakageTests(unittest.TestCase):
    def test_future_donor_and_hidden_local_history_do_not_change_features(self):
        f=replay(fixture())
        altered=replay(fixture({(1,"2024-06-10"),(8,"2024-06-09"),(9,"2024-06-10")}))
        cols=RICH
        first=f.day.eq("2024-06-10")
        assert_frame_equal(f.loc[first,cols],altered.loc[first,cols])
        self.assertTrue(f.loc[first,"local_n"].eq(0).all())
        self.assertTrue(f.loc[f.day.eq("2024-06-13"),"local_n"].eq(3).all())
        # Donor mutation must actually be visible after the decision day.
        later=f.day.eq("2024-06-11")
        self.assertFalse(f.loc[later,"pooled_rate"].equals(altered.loc[later,"pooled_rate"]))
    def test_other_holdout_store_cannot_supply_donor_features(self):
        f=replay(fixture())
        altered=replay(fixture({(9,"2024-06-10")}))
        assert_frame_equal(f.loc[f.store_id.eq(8),RICH],altered.loc[altered.store_id.eq(8),RICH])
