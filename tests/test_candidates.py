from datetime import date
import numpy as np
from recsys_hm.candidates import lookalike_candidates

import polars as pl

from recsys_hm.candidates import (
    bought_together_candidates,
    bought_together_pairs,
    buy_again_candidates,
    candidate_recall,
    merge_candidates,
    popular_by_age_candidates,
)


def make_history():
    return pl.DataFrame(
        {
            "t_dat": [date(2020, 8, 1), date(2020, 9, 10), date(2020, 9, 10),
                      date(2020, 9, 14), date(2020, 9, 15), date(2020, 9, 15)],
            "customer_idx": [1, 1, 1, 2, 3, 2],
            "article_id": [100, 101, 101, 200, 300, 200],
        },
        schema_overrides={"customer_idx": pl.UInt32, "article_id": pl.Int32},
    )


def test_buy_again_counts_recent_purchases_only():
    cands = buy_again_candidates(make_history(), [1], days=28).sort("article_id")
    assert cands["article_id"].to_list() == [101]          # item 100 is too old
    assert cands["score"].to_list() == [2.0]               # bought twice


def test_popular_by_age_gives_each_customer_their_groups_top_items():
    info = pl.DataFrame({"customer_idx": [2, 3, 9], "age": [22.0, 60.0, 23.0]},
                        schema_overrides={"customer_idx": pl.UInt32})
    cands = popular_by_age_candidates(make_history(), info, [9], n=1, days=7)
    assert cands["article_id"].to_list() == [200]          # customer 9 is under 25, like customer 2


def test_merge_keeps_one_row_per_pair_with_a_score_per_source():
    a = pl.DataFrame({"customer_idx": [1, 1], "article_id": [5, 6], "score": [1.0, 2.0]})
    b = pl.DataFrame({"customer_idx": [1], "article_id": [6], "score": [9.0]})
    merged = merge_candidates({"a": a, "b": b}).sort("article_id")
    assert merged.height == 2
    assert merged["score_b"].to_list() == [None, 9.0]


def test_candidate_recall():
    test = pl.DataFrame({"customer_idx": [1, 1, 2], "article_id": [5, 7, 8]})
    cands = pl.DataFrame({"customer_idx": [1, 1, 2, 2], "article_id": [5, 6, 9, 10]})
    result = candidate_recall(cands, test)
    assert result["recall"] == 1 / 3                       # only (1, 5) was found
    assert result["avg_candidates"] == 2.0                 # 4 candidates / 2 customers


def make_baskets():
    # Customers 1 and 2 both bought items 10 and 20 together on one day; customer 3 bought 10 and 30.
    return pl.DataFrame(
        {
            "t_dat": [date(2020, 9, 1)] * 6 + [date(2020, 9, 14)],
            "customer_idx": [1, 1, 2, 2, 3, 3, 4],
            "article_id": [10, 20, 10, 20, 10, 30, 10],
        },
        schema_overrides={"customer_idx": pl.UInt32, "article_id": pl.Int32},
    )


def test_bought_together_pairs_counts_shared_baskets():
    pairs = bought_together_pairs(make_baskets(), weeks=8)
    partners_of_10 = pairs.filter(pl.col("article_id") == 10)
    assert partners_of_10["article_id_other"].to_list() == [20, 30]   # 20 twice, 30 once
    assert partners_of_10["count"].to_list() == [2, 1]


def test_bought_together_candidates_suggests_partners_of_recent_items():
    history = make_baskets()
    pairs = bought_together_pairs(history, weeks=8)
    cands = bought_together_candidates(history, [4], pairs, days=28, n=1)
    assert cands["article_id"].to_list() == [20]   # customer 4 bought item 10 -> most bought with it: 20



def test_lookalike_suggests_the_most_similar_recently_sold_item():
    history = pl.DataFrame(
        {
            "t_dat": [date(2020, 9, 10), date(2020, 9, 11), date(2020, 9, 12), date(2020, 9, 13)],
            "customer_idx": [1, 2, 3, 4],
            "article_id": [10, 20, 30, 40],
        },
        schema_overrides={"customer_idx": pl.UInt32, "article_id": pl.Int32},
    )
    ids = np.array([10, 20, 30, 40, 50], dtype=np.int32)
    vectors = np.array(
        [[1.0, 0.0], [0.9, 0.436], [0.0, 1.0], [-1.0, 0.0], [0.99, 0.141]], dtype=np.float32
    )
    cands = lookalike_candidates(history, [1], ids, vectors, days=28, pool_weeks=4, k_per_item=2, n=1)
    # Item 50 is the closest to 10, but it was never sold, so it is not in the pool.
    assert cands["article_id"].to_list() == [20]



def test_generate_candidates_merges_all_four_sources():
    from recsys_hm.candidates import generate_candidates

    history = make_baskets()
    info = pl.DataFrame({"customer_idx": [1, 2, 3, 4], "age": [22.0, 30.0, 40.0, 50.0]},
                        schema_overrides={"customer_idx": pl.UInt32})
    ids = np.array([10, 20, 30], dtype=np.int32)
    vectors = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32)
    cands = generate_candidates(history, info, [4], ids, vectors, popular_n=2, together_n=2, text_n=2)
    assert {"score_buy_again", "score_popular", "score_together", "score_text"} <= set(cands.columns)
    assert cands.select("customer_idx", "article_id").is_unique().all()   # one row per pair