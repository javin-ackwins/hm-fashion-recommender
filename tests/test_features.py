from datetime import date

import numpy as np
from recsys_hm.features import add_similarity

import polars as pl
import pytest

from recsys_hm.features import FEATURES, add_features, add_labels, item_features, sample_negatives

IDS = {"customer_idx": pl.UInt32, "article_id": pl.Int32}


def make_history():
    # The last day of history is 15 Sep. Customer 1 bought item 10 twice and item 20 once.
    return pl.DataFrame(
        {
            "t_dat": [date(2020, 8, 25), date(2020, 9, 5), date(2020, 9, 14), date(2020, 9, 15)],
            "customer_idx": [1, 1, 1, 2],
            "article_id": [10, 10, 20, 10],
            "price": [0.02, 0.02, 0.05, 0.02],
        },
        schema_overrides=IDS,
    )


def make_features():
    articles = pl.DataFrame(
        {"article_id": [10, 11, 20], "product_code": [1, 1, 2],
         "product_type_no": [5, 5, 6], "section_no": [7, 7, 7]},
        schema_overrides={"article_id": pl.Int32},
    )
    info = pl.DataFrame({"customer_idx": [1, 2, 3], "age": [30.0, 40.0, None]},
                        schema_overrides={"customer_idx": pl.UInt32})
    cands = pl.DataFrame(
        {"customer_idx": [1, 1, 3], "article_id": [10, 11, 10],
         "score_buy_again": [2.0, None, None], "score_popular": [2.0, 1.0, 2.0],
         "score_together": [None, None, None], "score_text": [None, 0.9, None]},
        schema_overrides={**IDS, "score_together": pl.Float32},
    )
    table = add_features(cands, make_history(), articles, info)
    return {(r["customer_idx"], r["article_id"]): r for r in table.iter_rows(named=True)}


def test_item_features_count_recent_sales():
    row = item_features(make_history()).filter(pl.col("article_id") == 10).row(0, named=True)
    assert row["item_sales_7d"] == 1       # only the sale on 15 Sep
    assert row["item_sales_28d"] == 3
    assert row["item_age_days"] == 21      # first sold 25 Aug, history ends 15 Sep


def test_pair_features_describe_customer_and_item_together():
    row = make_features()[1, 10]
    assert row["pair_times_bought"] == 2
    assert row["pair_days_since"] == 10    # last bought 5 Sep
    assert row["pair_type_share"] == pytest.approx(2 / 3)


def test_other_colour_of_a_bought_product_is_recognised():
    row = make_features()[1, 11]           # item 11 has the same product_code as item 10
    assert row["pair_times_bought"] == 0
    assert row["pair_same_product"] == 2


def test_new_customer_gets_zeros_and_no_row_is_lost():
    rows = make_features()
    assert len(rows) == 3
    assert rows[3, 10]["cust_items_total"] == 0
    assert set(FEATURES) <= set(rows[3, 10])


def test_labels_and_sampling():
    cands = pl.DataFrame({"customer_idx": [1] * 6 + [2] * 3, "article_id": [1, 2, 3, 4, 5, 6, 1, 2, 3]})
    test = pl.DataFrame({"customer_idx": [1, 1, 2], "article_id": [2, 2, 99]})
    labelled = add_labels(cands, test)
    assert labelled.height == 9 and labelled["label"].sum() == 1
    small = sample_negatives(labelled, per_customer=3)
    assert small["customer_idx"].unique().to_list() == [1]   # customer 2 has no hit -> dropped
    assert small["label"].sum() == 1 and small.height == 4   # 1 purchase + 3 non-purchases



def test_similarity_compares_candidates_with_the_customers_taste():
    # Customer 1 bought items 10 and 20, so their taste is halfway between the two.
    ids = np.array([10, 11, 20], dtype=np.int32)
    vectors = np.array([[1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], dtype=np.float32)
    table = pl.DataFrame({"customer_idx": [3, 1, 1, 1], "article_id": [10, 11, 20, 99]},
                         schema_overrides=IDS)
    result = add_similarity(table, make_history(), ids, vectors, "sim")["sim"].to_list()
    assert result[0] is None                         # customer 3 has no history
    assert result[1] == pytest.approx(-0.7071, abs=1e-3)
    assert result[2] == pytest.approx(0.7071, abs=1e-3)
    assert result[3] is None                         # item 99 has no vector