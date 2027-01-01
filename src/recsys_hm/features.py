"""Features and training data for the ranking model (step 5).

Everything here is computed from `history` only (the days before the target
week), so the model never sees information from the week it has to predict.
"""

from collections.abc import Iterable
from datetime import timedelta

import numpy as np
import polars as pl

from recsys_hm.candidates import generate_candidates
from recsys_hm.data import split_week

SOURCE_SCORES = ["score_buy_again", "score_popular", "score_together", "score_text"]
ITEM_FEATURES = ["item_sales_7d", "item_sales_28d", "item_trend", "item_age_days", "item_price"]
CUSTOMER_FEATURES = ["cust_age", "cust_items_28d", "cust_items_total",
                     "cust_days_since_last", "cust_price"]
PAIR_FEATURES = ["pair_times_bought", "pair_days_since", "pair_same_product",
                 "pair_type_share", "pair_section_share", "pair_price_ratio"]
FEATURES = SOURCE_SCORES + ITEM_FEATURES + CUSTOMER_FEATURES + PAIR_FEATURES


def _days_before(day: str, last_day) -> pl.Expr:
    return (pl.lit(last_day) - pl.col(day)).dt.total_days().cast(pl.Float32)


def item_features(history: pl.DataFrame) -> pl.DataFrame:
    """One row per article: how popular, how new and how expensive it is right now."""
    last_day = history["t_dat"].max()
    recent = history.filter(pl.col("t_dat") > last_day - timedelta(days=28))
    in_last_week = pl.col("t_dat") > last_day - timedelta(days=7)
    sales = recent.group_by("article_id").agg(
        in_last_week.sum().cast(pl.Float32).alias("item_sales_7d"),
        pl.len().cast(pl.Float32).alias("item_sales_28d"),
        pl.col("price").mean().cast(pl.Float32).alias("item_price"),
    ).with_columns(
        # 1 = steady, above 1 = selling faster than its 4-week average, below 1 = slowing down
        (4 * pl.col("item_sales_7d") / pl.col("item_sales_28d")).alias("item_trend")
    )
    first_sale = history.group_by("article_id").agg(pl.col("t_dat").min().alias("first_sale"))
    return sales.join(first_sale, on="article_id", how="left").select(
        "article_id", "item_sales_7d", "item_sales_28d", "item_trend",
        _days_before("first_sale", last_day).alias("item_age_days"), "item_price",
    )


def customer_features(own: pl.DataFrame, customer_info: pl.DataFrame, last_day) -> pl.DataFrame:
    """One row per customer. `own` = the history of the customers we need."""
    in_last_4_weeks = pl.col("t_dat") > last_day - timedelta(days=28)
    activity = own.group_by("customer_idx").agg(
        in_last_4_weeks.sum().cast(pl.Float32).alias("cust_items_28d"),
        pl.len().cast(pl.Float32).alias("cust_items_total"),
        pl.col("t_dat").max().alias("last_buy"),
        pl.col("price").mean().cast(pl.Float32).alias("cust_price"),
    ).with_columns(_days_before("last_buy", last_day).alias("cust_days_since_last")).drop("last_buy")
    ages = customer_info.select("customer_idx", pl.col("age").cast(pl.Float32).alias("cust_age"))
    return ages.join(activity, on="customer_idx", how="left")


def _share(own: pl.DataFrame, column: str, name: str) -> pl.DataFrame:
    """What share of each customer's purchases falls in each value of `column`."""
    counts = own.group_by("customer_idx", column).agg(pl.len().alias("n"))
    return counts.select(
        "customer_idx", column,
        (pl.col("n") / pl.col("n").sum().over("customer_idx")).cast(pl.Float32).alias(name),
    )


def add_features(
    candidates: pl.DataFrame,
    history: pl.DataFrame,
    articles: pl.DataFrame,
    customer_info: pl.DataFrame,
    items: pl.DataFrame | None = None,
    last_day=None,
) -> pl.DataFrame:
    """Add every feature column to a (customer_idx, article_id, score_...) table.

    items / last_day: pass these when `history` holds only the purchases of a few customers
    (that is how the API uses it). Otherwise they are worked out from the full history.
    """
    if last_day is None:
        last_day = history["t_dat"].max()
    if items is None:
        items = item_features(history)
    who = candidates.select("customer_idx").unique()
    info = articles.select("article_id", "product_code", "product_type_no", "section_no")
    own = history.join(who, on="customer_idx", how="semi").join(info, on="article_id", how="left")

    pair = own.group_by("customer_idx", "article_id").agg(
        pl.len().cast(pl.Float32).alias("pair_times_bought"),
        pl.col("t_dat").max().alias("last_buy"),
    ).with_columns(_days_before("last_buy", last_day).alias("pair_days_since")).drop("last_buy")
    same_product = own.group_by("customer_idx", "product_code").agg(
        pl.len().cast(pl.Float32).alias("pair_same_product")
    )
    never_means_zero = ["pair_times_bought", "pair_same_product", "pair_type_share",
                        "pair_section_share", "cust_items_28d", "cust_items_total"]
    return (
        candidates
        .join(info, on="article_id", how="left")
        .join(items, on="article_id", how="left")
        .join(customer_features(own, customer_info, last_day), on="customer_idx", how="left")
        .join(pair, on=["customer_idx", "article_id"], how="left")
        .join(same_product, on=["customer_idx", "product_code"], how="left")
        .join(_share(own, "product_type_no", "pair_type_share"),
              on=["customer_idx", "product_type_no"], how="left")
        .join(_share(own, "section_no", "pair_section_share"),
              on=["customer_idx", "section_no"], how="left")
        .with_columns(
            (pl.col("item_price") / pl.col("cust_price")).alias("pair_price_ratio"),
            pl.col(never_means_zero).fill_null(0),
        )
        .select("customer_idx", "article_id", *FEATURES)
    )


def add_labels(candidates: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
    """label = 1 if the customer really bought the candidate in the target week, else 0."""
    bought = test.select("customer_idx", "article_id").unique().with_columns(
        pl.lit(1, dtype=pl.Int8).alias("label")
    )
    return candidates.join(bought, on=["customer_idx", "article_id"], how="left").with_columns(
        pl.col("label").fill_null(0)
    )


def sample_negatives(labelled: pl.DataFrame, per_customer: int = 30, seed: int = 0) -> pl.DataFrame:
    """Shrink a training table: keep every purchase (label 1), and at most
    `per_customer` random non-purchases for each customer.

    Customers with no purchase on their shortlist are dropped: with nothing to rank
    first, they cannot teach a ranking model anything.
    """
    has_hit = labelled.filter(pl.col("label") == 1).select("customer_idx").unique()
    kept = labelled.join(has_hit, on="customer_idx", how="semi").sort("customer_idx", "article_id")
    rng = np.random.default_rng(seed)
    return (
        kept.with_columns(pl.Series("_r", rng.random(kept.height, dtype=np.float32)))
        .with_columns(pl.col("_r").rank("ordinal").over("customer_idx", "label").alias("_rank"))
        .filter((pl.col("label") == 1) | (pl.col("_rank") <= per_customer))
        .drop("_r", "_rank")
        .sort("customer_idx", "article_id")
    )


def build_training_week(
    tx: pl.DataFrame,
    week_end,
    articles: pl.DataFrame,
    customer_info: pl.DataFrame,
    text_ids: np.ndarray,
    text_vectors: np.ndarray,
    per_customer: int = 30,
) -> pl.DataFrame:
    """The full recipe for one training week: candidates -> labels -> sample -> features."""
    history, week = split_week(tx, test_end=week_end)
    buyers: Iterable[int] = week["customer_idx"].unique().to_list()
    candidates = generate_candidates(history, customer_info, buyers, text_ids, text_vectors)
    sampled = sample_negatives(add_labels(candidates, week), per_customer)
    features = add_features(sampled, history, articles, customer_info)
    return (
        features.join(sampled.select("customer_idx", "article_id", "label"),
                      on=["customer_idx", "article_id"])
        .with_columns(pl.lit(week_end).alias("week_end"))
        .sort("customer_idx", "article_id")
    )



def add_similarity(
    table: pl.DataFrame,
    history: pl.DataFrame,
    article_ids: np.ndarray,
    vectors: np.ndarray,
    name: str,
    last_items: int = 10,
    chunk: int = 200_000,
) -> pl.DataFrame:
    """Add one column: how similar is each candidate to the customer's taste?

    Taste = the average vector of the last `last_items` different items they bought.
    The value is a cosine similarity (1 = very similar, 0 = unrelated). It stays empty
    for customers with no history and for items without a vector.
    """
    id_type = history.schema["article_id"]
    row_of = pl.DataFrame({
        "article_id": pl.Series(article_ids).cast(id_type),
        "item_row": np.arange(len(article_ids), dtype=np.int32),
    })
    recent = (
        history.join(table.select("customer_idx").unique(), on="customer_idx", how="semi")
        .group_by("customer_idx", "article_id").agg(pl.col("t_dat").max())
        .join(row_of, on="article_id")
        .sort(["customer_idx", "t_dat", "article_id"], descending=[False, True, False])
        .group_by("customer_idx", maintain_order=True).head(last_items)
    )
    who = recent.select("customer_idx").unique(maintain_order=True).with_row_index("cust_row")
    owner = recent.join(who, on="customer_idx", how="left", maintain_order="left")["cust_row"].to_numpy()
    taste = np.zeros((who.height, vectors.shape[1]), dtype=np.float32)
    if who.height:
        starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
        taste = np.add.reduceat(vectors[recent["item_row"].to_numpy()], starts, axis=0)
        taste /= np.maximum(np.linalg.norm(taste, axis=1, keepdims=True), 1e-9)

    rows = (
        table.select("customer_idx", "article_id")
        .join(who, on="customer_idx", how="left", maintain_order="left")
        .join(row_of, on="article_id", how="left", maintain_order="left")
    )
    c = rows["cust_row"].cast(pl.Int64).fill_null(-1).to_numpy()
    i = rows["item_row"].cast(pl.Int64).fill_null(-1).to_numpy()
    known = np.flatnonzero((c >= 0) & (i >= 0))
    similarity = np.full(table.height, np.nan, dtype=np.float32)
    for start in range(0, len(known), chunk):
        k = known[start:start + chunk]
        similarity[k] = np.einsum("ij,ij->i", taste[c[k]], vectors[i[k]])
    return table.with_columns(pl.Series(name, similarity).fill_nan(None))