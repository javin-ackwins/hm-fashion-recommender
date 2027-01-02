from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from recsys_hm.drift import ACT, WATCH, add_properties, biggest_changes, psi, weekly_drift


def test_psi_is_zero_for_the_same_mix_and_grows_with_the_change():
    before = np.array([50.0, 30.0, 20.0])
    assert psi(before, before * 7) == pytest.approx(0)            # more sales, same mix
    small, big = psi(before, np.array([48, 31, 21])), psi(before, np.array([10, 30, 60]))
    assert small < WATCH < ACT < big


def test_psi_survives_a_group_that_disappears():
    assert np.isfinite(psi(np.array([50.0, 50.0]), np.array([100.0, 0.0])))


def test_sudden_move_to_online_is_detected():
    last_day = date(2020, 9, 22)
    rows = [(last_day - timedelta(days=d), i, 1 + i % 2, 2 if d < 7 else 1 + i % 2)   # newest week: all online
            for d in range(70) for i in range(20)]
    tx = pl.DataFrame(rows, schema=["t_dat", "customer_idx", "article_id", "sales_channel_id"], orient="row"
                      ).with_columns(pl.lit(0.02).alias("price"))
    articles = pl.DataFrame({"article_id": [1, 2], "index_group_name": ["A", "B"],
                             "product_group_name": ["A", "B"], "perceived_colour_master_name": ["Red", "Blue"]})
    customers = pl.DataFrame({"customer_idx": range(20), "age": [20.0 + i for i in range(20)]})
    purchases = add_properties(tx, articles, customers)
    newest = dict(weekly_drift(purchases).filter(pl.col("weeks_ago") == 0).select("property", "psi").iter_rows())
    assert newest.pop("store or online") > ACT
    assert max(newest.values()) < WATCH
    value, before, now = biggest_changes(purchases, "sales_channel_id", n=1)[0]
    assert (before, now) in [(50, 100), (50, 0)]