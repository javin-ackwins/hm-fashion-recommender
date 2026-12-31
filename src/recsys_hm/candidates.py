"""Candidate generation: for each customer, a shortlist of items worth ranking.

Every source returns a DataFrame with columns
    customer_idx | article_id | score
where a higher score means "more likely" within that source.
"""

from collections.abc import Iterable
from datetime import timedelta
import numpy as np

import polars as pl

from recsys_hm.baselines import age_group


def _recent(history: pl.DataFrame, days: int) -> pl.DataFrame:
    last_day = history["t_dat"].max()
    return history.filter(pl.col("t_dat") > last_day - timedelta(days=days))


def _customers_frame(customers: Iterable[int], dtype: pl.DataType) -> pl.DataFrame:
    return pl.DataFrame({"customer_idx": list(customers)}, schema={"customer_idx": dtype})


def buy_again_candidates(
    history: pl.DataFrame, customers: Iterable[int], days: int = 28
) -> pl.DataFrame:
    """Items each customer bought in the last `days` days. Score = times bought."""
    target = _customers_frame(customers, history.schema["customer_idx"])
    return (
        _recent(history, days)
        .join(target, on="customer_idx", how="semi")
        .group_by("customer_idx", "article_id")
        .agg(pl.len().cast(pl.Float32).alias("score"))
    )


def popular_by_age_candidates(
    history: pl.DataFrame,
    customer_info: pl.DataFrame,
    customers: Iterable[int],
    n: int = 100,
    days: int = 7,
) -> pl.DataFrame:
    """The n best-sellers of the last `days` days in each customer's age group.
    Score = number of sales in that age group."""
    groups = customer_info.select("customer_idx", age_group(pl.col("age")).alias("age_group"))
    top = (
        _recent(history, days)
        .join(groups, on="customer_idx", how="left")
        .group_by("age_group", "article_id").agg(pl.len().alias("sales"))
        .sort(["age_group", "sales", "article_id"], descending=[False, True, False])
        .group_by("age_group", maintain_order=True).head(n)
    )
    target = (
        _customers_frame(customers, history.schema["customer_idx"])
        .join(groups, on="customer_idx", how="left")
        .with_columns(pl.col("age_group").fill_null("unknown"))
    )
    return target.join(top, on="age_group").select(
        "customer_idx", "article_id", pl.col("sales").cast(pl.Float32).alias("score")
    )


def merge_candidates(sources: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Combine all sources into one table: one row per (customer, article), with one
    score column per source (null when that source did not suggest the item)."""
    merged = None
    for name, df in sources.items():
        part = df.select("customer_idx", "article_id", pl.col("score").alias(f"score_{name}"))
        merged = part if merged is None else merged.join(
            part, on=["customer_idx", "article_id"], how="full", coalesce=True
        )
    return merged


def candidate_recall(candidates: pl.DataFrame, test: pl.DataFrame) -> dict[str, float]:
    """How many of the test-week purchases made it into the candidate lists.

    recall:         share of (customer, item) purchases found among the candidates
    avg_candidates: average shortlist length per test-week customer
    """
    truth = test.select("customer_idx", "article_id").unique()
    pairs = candidates.select("customer_idx", "article_id").unique()
    hits = truth.join(pairs, on=["customer_idx", "article_id"], how="semi").height
    n_customers = truth["customer_idx"].n_unique()
    return {
        "recall": hits / truth.height,
        "avg_candidates": pairs.height / n_customers,
    }



def bought_together_pairs(
    history: pl.DataFrame, weeks: int = 8, top_k: int = 20, max_basket: int = 30
) -> pl.DataFrame:
    """For every item, the items most often bought with it in the same basket
    (same customer, same day) during the last `weeks` weeks.

    Returns article_id | article_id_other | count, keeping the top_k partners per item.
    Baskets with more than max_basket items are skipped: they would create a huge
    number of pairs and say little about what goes together.
    """
    recent = _recent(history, 7 * weeks).select("customer_idx", "t_dat", "article_id").unique()
    good_baskets = (
        recent.group_by("customer_idx", "t_dat").agg(pl.len().alias("n"))
        .filter(pl.col("n").is_between(2, max_basket))
    )
    baskets = recent.join(good_baskets, on=["customer_idx", "t_dat"], how="semi")
    return (
        baskets.join(baskets, on=["customer_idx", "t_dat"], suffix="_other")
        .filter(pl.col("article_id") != pl.col("article_id_other"))
        .group_by("article_id", "article_id_other").agg(pl.len().alias("count"))
        .sort(["article_id", "count", "article_id_other"], descending=[False, True, False])
        .group_by("article_id", maintain_order=True).head(top_k)
    )


def bought_together_candidates(
    history: pl.DataFrame,
    customers: Iterable[int],
    pairs: pl.DataFrame,
    days: int = 28,
    n: int = 50,
) -> pl.DataFrame:
    """Items often bought together with what each customer bought in the last `days`
    days. Score = summed co-purchase counts. Keeps the top n per customer."""
    target = _customers_frame(customers, history.schema["customer_idx"])
    own_items = (
        _recent(history, days)
        .join(target, on="customer_idx", how="semi")
        .select("customer_idx", "article_id").unique()
    )
    return (
        own_items.join(pairs, on="article_id")
        .select("customer_idx", pl.col("article_id_other").alias("article_id"), "count")
        .group_by("customer_idx", "article_id")
        .agg(pl.col("count").sum().cast(pl.Float32).alias("score"))
        .sort(["customer_idx", "score", "article_id"], descending=[False, True, False])
        .group_by("customer_idx", maintain_order=True).head(n)
    )



def lookalike_candidates(
    history: pl.DataFrame,
    customers: Iterable[int],
    article_ids: np.ndarray,
    vectors: np.ndarray,
    days: int = 28,
    pool_weeks: int = 4,
    k_per_item: int = 20,
    n: int = 50,
) -> pl.DataFrame:
    """Items most similar (by embedding) to what each customer bought in the last
    `days` days. Score = the highest similarity to any of their recent items.

    Only items sold in the last `pool_weeks` weeks can be suggested, so we don't
    recommend products that are no longer in the shop.
    article_ids / vectors: the embeddings (text or photo), one row per article.
    """
    import faiss  # imported here so the rest of the module works without it

    row_of = {a: i for i, a in enumerate(article_ids.tolist())}

    # The search pool: recently sold items that have an embedding
    pool = [a for a in _recent(history, 7 * pool_weeks)["article_id"].unique().to_list() if a in row_of]
    pool_rows = np.array([row_of[a] for a in pool])
    pool_ids = article_ids[pool_rows]
    index = faiss.IndexFlatIP(vectors.shape[1])           # exact search by dot product
    index.add(np.ascontiguousarray(vectors[pool_rows], dtype=np.float32))

    # What each customer bought recently
    target = _customers_frame(customers, history.schema["customer_idx"])
    own_items = (
        _recent(history, days)
        .join(target, on="customer_idx", how="semi")
        .select("customer_idx", "article_id").unique()
    )
    query_ids = np.array([a for a in own_items["article_id"].unique().to_list() if a in row_of])
    queries = np.ascontiguousarray(vectors[[row_of[a] for a in query_ids]], dtype=np.float32)

    # The k nearest pool items for every recently bought item (one search for all of them)
    scores, rows = index.search(queries, k_per_item + 1)
    neighbours = pl.DataFrame({
        "article_id": np.repeat(query_ids, k_per_item + 1),
        "article_id_other": pool_ids[rows.ravel()],
        "similarity": scores.ravel(),
    }, schema_overrides={"article_id": history.schema["article_id"],
                         "article_id_other": history.schema["article_id"]})
    neighbours = neighbours.filter(pl.col("article_id") != pl.col("article_id_other"))

    return (
        own_items.join(neighbours, on="article_id")
        .select("customer_idx", pl.col("article_id_other").alias("article_id"), "similarity")
        .group_by("customer_idx", "article_id")
        .agg(pl.col("similarity").max().cast(pl.Float32).alias("score"))
        .sort(["customer_idx", "score", "article_id"], descending=[False, True, False])
        .group_by("customer_idx", maintain_order=True).head(n)
    )



def generate_candidates(
    history: pl.DataFrame,
    customer_info: pl.DataFrame,
    customers: Iterable[int],
    text_ids: np.ndarray,
    text_vectors: np.ndarray,
    days: int = 28,
    popular_n: int = 150,
    together_n: int = 50,
    text_n: int = 20,
) -> pl.DataFrame:
    """The final candidate mix (mix B from notebook 04): buy again + popular by age
    + bought together + text look-alikes, merged into one row per (customer, article)
    with one score column per source."""
    customers = list(customers)
    pairs = bought_together_pairs(history)
    sources = {
        "buy_again": buy_again_candidates(history, customers, days=days),
        "popular": popular_by_age_candidates(history, customer_info, customers, n=popular_n),
        "together": bought_together_candidates(history, customers, pairs, days=days, n=together_n),
        "text": lookalike_candidates(history, customers, text_ids, text_vectors,
                                     days=days, n=text_n),
    }
    return merge_candidates(sources)