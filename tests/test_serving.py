from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from recsys_hm.features import FEATURES
from recsys_hm.ranking import recommend_ranked, train_ranker
from recsys_hm.serving import Recommender, build_serving_tables

SIMILARITY = ["sim_text", "sim_photo"]


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    """A tiny shop with random purchases, a model, and the saved serving tables."""
    folder, rng = tmp_path_factory.mktemp("serving"), np.random.default_rng(0)
    n, last_day = 3000, date(2020, 9, 22)
    tx = pl.DataFrame({
        "t_dat": [last_day - timedelta(days=int(d)) for d in rng.integers(0, 90, n)],
        "customer_idx": rng.integers(0, 80, n), "article_id": rng.integers(100, 400, n),
        "price": rng.random(n),
    }, schema_overrides={"customer_idx": pl.UInt32, "article_id": pl.Int32, "price": pl.Float32})
    articles = pl.DataFrame({
        "article_id": range(100, 400), "product_code": [a // 3 for a in range(100, 400)],
        "product_type_no": rng.integers(0, 5, 300), "section_no": rng.integers(0, 4, 300),
        "prod_name": [f"Item {a}" for a in range(100, 400)],
    }, schema_overrides={"article_id": pl.Int32})
    customers = pl.DataFrame({                           # customers 80-99 never bought anything
        "customer_idx": range(100), "age": [None if c % 10 == 0 else 18.0 + c % 50 for c in range(100)],
    }, schema_overrides={"customer_idx": pl.UInt32, "age": pl.Float32})
    vectors = rng.normal(size=(300, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    ids = np.arange(100, 400, dtype=np.int32)
    embeddings = {name: (ids, vectors) for name in SIMILARITY}

    fake = pl.DataFrame({name: rng.random(2000) for name in FEATURES + SIMILARITY}).with_columns(
        pl.Series("customer_idx", np.repeat(np.arange(100), 20)), pl.Series("article_id", np.tile(np.arange(20), 100)),
        pl.Series("label", rng.integers(0, 2, 2000)), pl.lit(last_day).alias("week_end"))
    model = train_ranker(fake, fake, features=FEATURES + SIMILARITY, params={"min_data_in_leaf": 5}, max_trees=10)
    model.save_model(str(folder / "ranker.txt"))
    build_serving_tables(tx, articles, customers, ids, vectors, folder)
    return tx, articles, customers, embeddings, Recommender(folder, folder / "ranker.txt", embeddings)


def test_one_customer_version_equals_batch_version(shop):
    tx, articles, customers, embeddings, rec = shop
    batch = recommend_ranked(rec.model, tx, articles, customers, range(100), *embeddings["sim_text"],
                             embeddings=embeddings)
    for c in range(100):
        assert [r["article_id"] for r in rec.recommend(c)] == batch[c]


def test_unknown_customer_gets_popular_items(shop):
    recommendations = shop[-1].recommend(999_999, age=30)
    assert len(recommendations) == 12
    assert {r["why"] for r in recommendations} == {"Popular this week in your age group"}


def test_reasons_are_true(shop):
    tx, *_, rec = shop
    bought = set(tx.filter(pl.col("customer_idx") == 5)["article_id"].to_list())
    reasons = {r["article_id"]: r["why"] for r in rec.recommend(5, k=60)}
    for article, why in reasons.items():
        assert (why == "You bought this before") == (article in bought)