"""Masked-location replay: fixed, disjoint donor/fit/validation/test stores."""
import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from backtest import EXPECTED_SHA, queue, metrics, paired

# Every seven-day block simulates a newly visible history, not an actual opening.
SQL = """
with base as (
 select store_id, product_id, first_category_id category, cast(dt as date) as "day",
        store_id % 10 grp, date_diff('day', date '2024-01-01',cast(dt as date)) // 7 block,
        list_sum(hours_sale[7:9]) morning,
        list_sum(hours_stock_status[7:9]) early_oos,
        hours_stock_status[9]=0 eligible,
        list_sum(hours_stock_status[10:11])>0 near,
        (list_sum(hours_stock_status[10:11])=0 and list_sum(hours_stock_status[12:21])>0) y,
        sale_amount, cast(list_sum(hours_stock_status[10:23])>0 as int) broad
 from read_parquet(?)
), donors as (
 select day, product_id, category, sum(y::int) filter(where eligible) hits, count(*) filter(where eligible) n,
        sum(near::int) filter(where eligible) soon, sum(morning) filter(where eligible) sales, sum(broad) filter(where eligible) broad_hits
 from base where grp<4 group by all
), category_daily as (
 select day,category,sum(hits) hits,sum(n) n from donors group by all
), catrates as (
 select day, category, sum(hits) over w cat_hits, sum(n) over w cat_n
 from category_daily window w as (partition by category order by day
 range between interval 14 day preceding and interval 1 day preceding)
), rates as (
 select day,product_id,category,sum(hits) over w sku_hits,sum(n) over w sku_n,
 sum(soon) over w sku_soon,sum(sales) over w sku_sales,sum(broad_hits) over w sku_broad,
 sum(hits) over recent recent_hits,sum(n) over recent recent_n
 from donors window w as (partition by product_id,category order by day
 range between interval 14 day preceding and interval 1 day preceding),
 recent as (partition by product_id,category order by day
 range between interval 3 day preceding and interval 1 day preceding)
), targets as (
 select *,sum(y::int) over localhist local_hits,count(*) over localhist local_n,
 avg(morning) over localhist local_sales,avg(sale_amount) over localhist local_day_sales,
 avg(broad) over localhist local_broad,avg(near::int) over localhist local_near
 from base where grp>=4
 window localhist as (partition by store_id, product_id, block order by day
 rows between unbounded preceding and 1 preceding)
)
select t.store_id,t.product_id,t.day,t.category,t.grp,t.block,
 dayofweek(t.day) dow, t.morning,t.early_oos,t.local_n,t.local_sales,t.local_day_sales,
 t.local_broad,t.local_near,t.local_hits,t.y,t.near,
 coalesce(c.cat_hits/nullif(c.cat_n,0),0.0) category_rate,
 (coalesce(r.sku_hits,0)+20*category_rate)/(coalesce(r.sku_n,0)+20) pooled_rate,
 (coalesce(t.local_hits,0)+7*pooled_rate)/(t.local_n+7) shrunk_local,
 coalesce(r.sku_n,0) donor_n,
 r.sku_soon/nullif(r.sku_n,0) donor_near,
 r.sku_sales/nullif(r.sku_n,0) donor_morning,
 r.sku_broad/nullif(r.sku_n,0) donor_broad,
 (coalesce(r.recent_hits,0)+20*pooled_rate)/(coalesce(r.recent_n,0)+20) donor_recent
from targets t left join rates r on t.product_id=r.product_id and t.category=r.category and t.day=r.day
left join catrates c on t.category=c.category and t.day=c.day
where t.eligible
 and ((t.grp between 4 and 6 and t.day<=date '2024-05-26')
 or (t.grp=7 and t.day between date '2024-05-27' and date '2024-06-09')
 or (t.grp>=8 and t.day between date '2024-06-10' and date '2024-06-25'))
"""

BASE = ["category","dow","morning","early_oos","local_n","category_rate","pooled_rate","shrunk_local"]
RICH = BASE + ["local_sales","local_day_sales","local_broad","local_near","donor_n",
               "donor_near","donor_morning","donor_broad","donor_recent"]

def load(path):
    with duckdb.connect(config={"threads":"2","memory_limit":"2GB"}) as db:
        return db.execute(SQL,[str(path)]).df()

def model(train, features):
    m = HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,max_leaf_nodes=15,
                                      min_samples_leaf=100,early_stopping=False,random_state=2026)
    return m.fit(train[features],train.y)

def split(frame):
    return [frame[frame.grp.between(4,6)],frame[frame.grp.eq(7)],frame[frame.grp.ge(8)]]

def compare(frame):
    frame=frame.sort_values(["store_id","product_id","day"]).reset_index(drop=True)
    assert not frame.duplicated(["store_id","product_id","day"]).any()
    assert frame.local_n.between(0,6).all()
    train,val,test=split(frame)
    assert not set(train.store_id)&set(val.store_id) and not set(val.store_id)&set(test.store_id)
    assert not set(train.store_id)&set(test.store_id)
    b=model(train,BASE); r=model(train,RICH)
    def policies(f):
        return {"shrunk_local":queue(f,f.shrunk_local),"pooled_rate":queue(f,f.pooled_rate),
                "short_history_ml":queue(f,b.predict_proba(f[BASE])[:,1]),
                "transfer_ml":queue(f,r.predict_proba(f[RICH])[:,1])}
    v=policies(val)
    win=max(("shrunk_local","pooled_rate","short_history_ml"),key=lambda k:v[k].y.sum())
    q=policies(test)
    for p in q.values():
        assert p.groupby(["store_id","day"]).size().equals(q[win].groupby(["store_id","day"]).size())
    outcomes={k:metrics(p,test) for k,p in q.items()}
    rich=outcomes["transfer_ml"]; base=outcomes[win]
    lift=rich["hits"]/base["hits"]-1
    subgroup={}
    for name,sel in [("zero_history",lambda f:f.local_n.eq(0)),("1_to_6_days",lambda f:f.local_n.between(1,6))]:
        subgroup[name]={k:{"checks":int(sel(p).sum()),"hits":int(p[sel(p)].y.sum()),
                           "near":int(p[sel(p)].near.sum())} for k,p in q.items()}
    return {"rows":{k:len(f) for k,f in zip(("train","validation","test"),(train,val,test))},
            "stores":{k:f.store_id.nunique() for k,f in zip(("train","validation","test"),(train,val,test))},
            "validation":{k:metrics(p,val) for k,p in v.items()},"baseline":win,
            "test":outcomes,"subgroups":subgroup,"relative_hit_lift":lift,
            "conditional_store_bootstrap_95_pp":paired(q["transfer_ml"],q[win]),
            "gate_passed":bool(lift>=.10 and rich["near"]<=base["near"])}

def run(path,out):
    with path.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=EXPECTED_SHA: raise ValueError("Unexpected publisher digest")
    result={"data_sha256":digest,**compare(load(path))}
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("results/transfer.json"))
    a=p.parse_args()
    run(a.data,a.out)
