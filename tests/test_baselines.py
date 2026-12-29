from datetime import date

import polars as pl

from recsys_hm.baselines import (
    fill_up,
    popular_items,
    recommend_buy_again,
    recommend_popular_by_age,
)


def make_history():
    return pl.DataFrame(
        {
            "t_dat": [date(2020, 9, 1), date(2020, 9, 10), date(2020, 9, 14),
                      date(2020, 9, 14), date(2020, 9, 15), date(2020, 9, 15)],
            "customer_idx": [1, 1, 2, 3, 3, 2],
            "article_id": [100, 101, 200, 200, 300, 200],
        },
        schema_overrides={"customer_idx": pl.UInt32, "article_id": pl.Int32},
    )


def test_popular_items_uses_only_recent_days():
    # Last 7 days (9-15 Sep): item 200 sold 3 times, 101 and 300 once; item 100 is too old
    assert popular_items(make_history(), k=3, days=7) == [200, 101, 300]


def test_fill_up_removes_repeats_and_stops_at_k():
    assert fill_up([5, 5, 6], [6, 7, 8, 9], k=4) == [5, 6, 7, 8]


def test_buy_again_puts_most_recent_purchase_first_then_fills():
    recs = recommend_buy_again(make_history(), [1, 99], k=3)
    assert recs[1][:2] == [101, 100]          # 101 (10 Sep) before 100 (1 Sep)
    assert recs[99] == [200, 101, 300]        # no history -> popular items


def test_popular_by_age_uses_the_customers_age_group():
    info = pl.DataFrame(
        {"customer_idx": [1, 2, 3], "age": [22.0, 22.0, 60.0]},
        schema_overrides={"customer_idx": pl.UInt32},
    )
    recs = recommend_popular_by_age(make_history(), info, [3], k=1)
    # Customer 3 is the only 55+ buyer: items 200 and 300 once each.
    # Tie -> the smaller article_id wins.
    assert recs[3] == [200]
    

def test_buy_again_can_top_up_with_custom_fillers():
    recs = recommend_buy_again(make_history(), [1, 99], k=3, fillers={99: [7, 8, 9]})
    assert recs[99] == [7, 8, 9]              # custom filler used
    assert recs[1] == [101, 100, 200]         # no custom filler -> overall popular