from datetime import date

import polars as pl

from recsys_hm.data import ground_truth, split_week


def make_tx():
    return pl.DataFrame({
        "t_dat": [date(2020, 9, d) for d in (1, 8, 9, 15, 15, 16)],
        "customer_idx": [1, 1, 2, 2, 2, 3],
        "article_id": [10, 11, 12, 13, 13, 14],
    })


def test_test_week_is_last_seven_days():
    history, test = split_week(make_tx())  # data ends on 16 Sep -> test week 10-16 Sep
    assert test["t_dat"].min() >= date(2020, 9, 10)
    assert test["t_dat"].max() == date(2020, 9, 16)
    assert history["t_dat"].max() < date(2020, 9, 10)


def test_no_row_is_lost_or_duplicated():
    tx = make_tx()
    history, test = split_week(tx)
    assert history.height + test.height == tx.height


def test_earlier_test_week_drops_the_future():
    history, test = split_week(make_tx(), test_end=date(2020, 9, 9))
    assert test["t_dat"].max() <= date(2020, 9, 9)
    assert history["t_dat"].max() < date(2020, 9, 3)


def test_ground_truth_lists_each_item_once():
    _, test = split_week(make_tx())
    actual = ground_truth(test)
    assert sorted(actual[2]) == [13]  # bought item 13 twice, listed once
    assert set(actual) == {2, 3}      # customer 1 bought nothing in the test week