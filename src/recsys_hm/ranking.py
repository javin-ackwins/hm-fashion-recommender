"""The ranking model: LightGBM learns to put the items a customer will buy first."""

from collections.abc import Iterable

import lightgbm as lgb
import numpy as np
import polars as pl

from recsys_hm.candidates import generate_candidates
from recsys_hm.features import FEATURES, add_features, add_similarity

PARAMS = {
    "objective": "lambdarank",        # learn the ORDER of items inside each customer's list
    "metric": "ndcg",
    "eval_at": [12],                  # only the top 12 matters to us
    "lambdarank_truncation_level": 15,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 0,
    "verbosity": -1,
}


def split_customers(
    table: pl.DataFrame, valid_share: float = 0.2, seed: int = 0
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split a training table by customer: nobody appears in both parts."""
    customers = table["customer_idx"].unique().sort().to_numpy()
    rng = np.random.default_rng(seed)
    picked = rng.choice(customers, int(len(customers) * valid_share), replace=False)
    is_valid = pl.col("customer_idx").is_in(pl.Series(picked).implode())
    return table.filter(~is_valid), table.filter(is_valid)


def _to_dataset(table: pl.DataFrame, features: list[str], reference=None) -> lgb.Dataset:
    """LightGBM needs the rows sorted by list, plus the length of every list.
    One list = one customer in one week."""
    table = table.sort("week_end", "customer_idx", "article_id")
    sizes = table.group_by("week_end", "customer_idx", maintain_order=True).len()["len"]
    return lgb.Dataset(
        table.select(features).to_numpy(), label=table["label"].to_numpy(),
        group=sizes.to_numpy(), feature_name=features, reference=reference,
    )


def train_ranker(
    train: pl.DataFrame,
    valid: pl.DataFrame,
    features: list[str] = FEATURES,
    params: dict | None = None,
    max_trees: int = 1000,
) -> lgb.Booster:
    """Add trees one by one, and stop when the validation customers stop improving."""
    train_set = _to_dataset(train, features)
    valid_set = _to_dataset(valid, features, reference=train_set)
    return lgb.train(
        {**PARAMS, **(params or {})}, train_set, num_boost_round=max_trees,
        valid_sets=[valid_set], valid_names=["valid"],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
    )


def top_k(scored: pl.DataFrame, k: int = 12) -> dict[int, list[int]]:
    """{customer: the k items with the highest prediction, best first}."""
    best = (
        scored.sort(["customer_idx", "prediction", "article_id"], descending=[False, True, False])
        .group_by("customer_idx", maintain_order=True)
        .agg(pl.col("article_id").head(k))
    )
    return dict(zip(best["customer_idx"].to_list(), best["article_id"].to_list()))

def recommend_with_models(
    models: dict[str, lgb.Booster],
    history: pl.DataFrame,
    articles: pl.DataFrame,
    customer_info: pl.DataFrame,
    customers: Iterable[int],
    text_ids: np.ndarray,
    text_vectors: np.ndarray,
    embeddings: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    k: int = 12,
    batch_size: int = 15_000,
) -> dict[str, dict[int, list[int]]]:
    """Score the same shortlists with several models: {model name: recommendations}.

    embeddings: {feature name: (article_ids, vectors)} for models that use similarity.
    Works through the customers in batches to save memory.
    """
    customers = sorted(customers)
    candidates = generate_candidates(history, customer_info, customers, text_ids, text_vectors)
    recommendations = {name: {} for name in models}
    for start in range(0, len(customers), batch_size):
        batch = pl.Series(customers[start:start + batch_size])
        part = candidates.filter(pl.col("customer_idx").is_in(batch.implode()))
        table = add_features(part, history, articles, customer_info)
        for column, (ids, vectors) in (embeddings or {}).items():
            table = add_similarity(table, history, ids, vectors, column)
        for name, model in models.items():
            scores = model.predict(table.select(model.feature_name()).to_numpy())
            scored = table.select("customer_idx", "article_id").with_columns(
                pl.Series("prediction", scores)
            )
            recommendations[name].update(top_k(scored, k))
    return recommendations


def recommend_ranked(model: lgb.Booster, *args, **kwargs) -> dict[int, list[int]]:
    """The same for a single model. Takes the same arguments as recommend_with_models."""
    return recommend_with_models({"model": model}, *args, **kwargs)["model"]