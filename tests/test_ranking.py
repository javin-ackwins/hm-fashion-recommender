from datetime import date

import numpy as np
import polars as pl

from recsys_hm.ranking import split_customers, top_k, train_ranker


def make_table(n_customers=300, n_items=10, seed=0):
    # "signal" decides what is bought; "noise" is random and should be ignored.
    rng = np.random.default_rng(seed)
    signal = rng.random((n_customers, n_items))
    return pl.DataFrame({
        "customer_idx": np.repeat(np.arange(n_customers), n_items),
        "article_id": np.tile(np.arange(n_items), n_customers),
        "signal": signal.ravel(),
        "noise": rng.random(n_customers * n_items),
        "label": (signal == signal.max(axis=1, keepdims=True)).ravel().astype(np.int8),
    }).with_columns(pl.lit(date(2020, 9, 15)).alias("week_end"))


def test_split_keeps_each_customer_on_one_side():
    table = make_table()
    train, valid = split_customers(table, valid_share=0.2)
    assert set(train["customer_idx"]).isdisjoint(valid["customer_idx"])
    assert train.height + valid.height == table.height
    assert valid["customer_idx"].n_unique() == 60


def test_model_picks_the_right_item_for_new_customers():
    train, valid = split_customers(make_table())
    features = ["signal", "noise"]
    model = train_ranker(train, valid, features=features,
                         params={"min_data_in_leaf": 5}, max_trees=30)
    unseen = make_table(seed=1)            # new customers, not used for training or stopping
    scores = model.predict(unseen.select(features).to_numpy())
    first = top_k(unseen.with_columns(pl.Series("prediction", scores)), k=1)
    bought = unseen.filter(pl.col("label") == 1)
    right = [first[c] == [a] for c, a in zip(bought["customer_idx"], bought["article_id"])]
    assert np.mean(right) > 0.7            # random guessing would get 0.1


def test_top_k_sorts_by_prediction():
    scored = pl.DataFrame({"customer_idx": [1, 1, 1, 2], "article_id": [10, 11, 12, 10],
                           "prediction": [0.1, 0.9, 0.5, 0.3]})
    assert top_k(scored, k=2) == {1: [11, 12], 2: [10]}