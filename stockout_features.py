"""Point-in-time features for the publisher's chronological follow-up."""
import hashlib

import duckdb

from backtest import EXPECTED_SHA

EVAL_SHA = "1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e"
KEY = ["store_id", "day", "product_id"]
NEW_FEATURES = [
    "category", "dow", "early_sales", "morning_08_sales", "early_oos",
    "early_sales_avg", "day_sales_avg", "prior_discount", "prior_promo", "prior_rain",
    "recent_window", "recent_oos", "prior_oos", "n_history", "eligible_history",
    "eligible_window_14d", "eligible_window_7d", "eligible_near_14d",
    "product_window_14d", "store_window_14d", "same_weekday_window", "prior_eligible",
]
SQL = """
with source as (
    select store_id, product_id, first_category_id as category, cast(dt as date) as obs_date,
           list_sum(hours_sale[7:9]) as early_sales, hours_sale[9] as morning_08_sales,
           list_sum(hours_stock_status[7:9]) as early_oos,
           hours_stock_status[9] = 0 as eligible,
           list_sum(hours_stock_status[10:11]) > 0 as near,
           list_sum(hours_stock_status[10:23]) > 0 as broad_oos,
           list_sum(hours_stock_status[10:11]) = 0
             and list_sum(hours_stock_status[12:21]) > 0 as y,
           list_position(hours_stock_status[10:21], 1) + 8 as first_stockout_hour,
           sale_amount, discount, activity_flag, precpt
    from read_parquet(?, union_by_name = true)
    where (store_id % ?) < ?
), product_daily as (
    select product_id, obs_date, count(*) filter (where eligible) as exposed,
           count(*) filter (where eligible and y) as hits
    from source
    group by product_id, obs_date
), product_history as (
    select product_id, obs_date,
           sum(hits) over prior_14 / nullif(sum(exposed) over prior_14, 0)
             as product_window_14d
    from product_daily
    window prior_14 as (partition by product_id order by obs_date
        range between interval 14 day preceding and interval 1 day preceding)
), store_daily as (
    select store_id, obs_date, count(*) filter (where eligible) as exposed,
           count(*) filter (where eligible and y) as hits
    from source
    group by store_id, obs_date
), store_history as (
    select store_id, obs_date,
           sum(hits) over prior_14 / nullif(sum(exposed) over prior_14, 0)
             as store_window_14d
    from store_daily
    window prior_14 as (partition by store_id order by obs_date
        range between interval 14 day preceding and interval 1 day preceding)
), lagged as (
    select *,
           avg(early_sales) over w14 as early_sales_avg,
           avg(sale_amount) over w14 as day_sales_avg,
           avg(cast(broad_oos as int)) over w14 as recent_oos,
           avg(cast(y as int)) over w14 as recent_window,
           lag(cast(broad_oos as int)) over p as prior_oos,
           lag(discount) over p as prior_discount,
           lag(activity_flag) over p as prior_promo,
           lag(precpt) over p as prior_rain,
           lag(cast(eligible as int)) over p as prior_eligible,
           count(*) over w14 as n_history,
           count(*) filter (where eligible) over w14 as eligible_history,
           avg(cast(y as int)) filter (where eligible) over w14 as eligible_window_14d,
           avg(cast(y as int)) filter (where eligible) over w7 as eligible_window_7d,
           avg(cast(near as int)) filter (where eligible) over w14 as eligible_near_14d,
           avg(cast(y as int)) filter (where eligible) over weekday as same_weekday_window
    from source
    window p as (partition by store_id, product_id order by obs_date),
           w14 as (partition by store_id, product_id order by obs_date
               range between interval 14 day preceding and interval 1 day preceding),
           w7 as (partition by store_id, product_id order by obs_date
               range between interval 7 day preceding and interval 1 day preceding),
           weekday as (partition by store_id, product_id, dayofweek(obs_date) order by obs_date
               range between interval 28 day preceding and interval 1 day preceding)
)
select cast(l.store_id as smallint) as store_id, cast(l.product_id as smallint) as product_id,
       l.obs_date as "day", cast(category as smallint) as category,
       cast(dayofweek(l.obs_date) as tinyint) as dow,
       cast(early_sales as float) as early_sales, cast(morning_08_sales as float) as morning_08_sales,
       cast(early_oos as tinyint) as early_oos, cast(early_sales_avg as float) as early_sales_avg,
       cast(day_sales_avg as float) as day_sales_avg, recent_oos, recent_window,
       cast(prior_oos as tinyint) as prior_oos, cast(prior_discount as float) as prior_discount,
       cast(prior_promo as tinyint) as prior_promo, cast(prior_rain as float) as prior_rain,
       cast(prior_eligible as tinyint) as prior_eligible, cast(n_history as tinyint) as n_history,
       cast(eligible_history as tinyint) as eligible_history,
       cast(eligible_window_14d as float) as eligible_window_14d,
       cast(eligible_window_7d as float) as eligible_window_7d,
       cast(eligible_near_14d as float) as eligible_near_14d,
       cast(same_weekday_window as float) as same_weekday_window,
       cast(ph.product_window_14d as float) as product_window_14d,
       cast(sh.store_window_14d as float) as store_window_14d, y, near,
       cast(first_stockout_hour as tinyint) as first_stockout_hour
from lagged l
join product_history ph on l.product_id = ph.product_id and l.obs_date = ph.obs_date
join store_history sh on l.store_id = sh.store_id and l.obs_date = sh.obs_date
where eligible and n_history >= 7
order by l.store_id, l.product_id, l.obs_date
"""


def verify_digest(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {actual}")
    return actual


def load_followup(train_path, eval_path, sample=False):
    digests = {
        "train": verify_digest(train_path, EXPECTED_SHA),
        "eval": verify_digest(eval_path, EVAL_SHA),
    }
    with duckdb.connect(config={"threads": "4", "memory_limit": "2GB"}) as db:
        date_ranges = {}
        for name, path in (("train", train_path), ("eval", eval_path)):
            minimum, maximum, dates, bad_hourly_rows = db.execute(
                """
                select min(cast(dt as date)), max(cast(dt as date)), count(distinct dt),
                       count(*) filter (where coalesce(len(hours_sale), 0) <> 24
                           or coalesce(len(hours_stock_status), 0) <> 24
                           or list_count(hours_sale) <> 24
                           or list_count(hours_stock_status) <> 24)
                from read_parquet(?)
                """, [str(path)]
            ).fetchone()
            if bad_hourly_rows or (maximum - minimum).days + 1 != dates:
                raise ValueError(f"Hourly or calendar coverage check failed for {name}")
            date_ranges[name] = (minimum, maximum)
        train_end = date_ranges["train"][1]
        eval_start, eval_end = date_ranges["eval"]
        if train_end.isoformat() != "2024-06-25" or (eval_start - train_end).days != 1:
            raise ValueError("Publisher splits must be successive and end training on June 25")
        paths = [str(train_path), str(eval_path)]
        duplicate = db.execute(
            """select 1 from read_parquet(?) group by store_id, product_id, cast(dt as date)
               having count(*) > 1 limit 1""", [paths]
        ).fetchone()
        if duplicate:
            raise ValueError("Duplicate product/location/date rows")
        frame = db.execute(SQL, [paths, 10 if sample else 1, 3 if sample else 1]).df()
    if frame[["y", "near"]].isna().any().any() or (frame.y & frame.near).any():
        raise ValueError("The action-window and early-stockout labels must be distinct")
    hour = frame.first_stockout_hour
    if (hour.between(11, 20).fillna(False).ne(frame.y).any()
        or hour.between(9, 10).fillna(False).ne(frame.near).any()):
        raise ValueError("First stockout timing disagrees with the replay labels")
    return frame, digests, (eval_start, eval_end)
