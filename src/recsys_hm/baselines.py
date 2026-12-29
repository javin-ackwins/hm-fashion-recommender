"""Simple baseline recommenders. Every later model must beat these.

Each recommend_* function returns {customer: [up to k article_ids, best first]}.
"""

from collections.abc import Iterable, Sequence
from datetime import timedelta

import polars as pl


def popular_items(history: pl.DataFrame, k: int = 12, days: int = 7) -> list[int]:
    """The k best-selling items in the last `days` days of history."""
    last_day = history["t_dat"].max()
    recent = history.filter(pl.col("t_dat") > last_day - timedelta(days=days))
    return (
        recent.group_by("article_id").agg(pl.len().alias("sales"))
        .sort(["sales", "article_id"], descending=[True, False])
        .head(k)["article_id"].to_list()
    )


def fill_up(items: Sequence[int], filler: Sequence[int], k: int = 12) -> list[int]:
    """Keep `items` (without repeats), then add items from `filler` until there are k."""
    out = list(dict.fromkeys(items))[:k]
    for item in filler:
        if len(out) >= k:
            break
        if item not in out:
            out.append(item)
    return out


def recommend_popular(
    history: pl.DataFrame, customers: Iterable[int], k: int = 12, days: int = 7
) -> dict[int, list[int]]:
    """Baseline 1: everyone gets the same best-sellers from the last `days` days."""
    top = popular_items(history, k, days)
    return {c: top for c in customers}


def recommend_buy_again(
    history: pl.DataFrame,
    customers: Iterable[int],
    k: int = 12,
    days: int = 7,
    history_days: int | None = None,
    fillers: dict[int, list[int]] | None = None,
) -> dict[int, list[int]]:
    """Baseline 2: each customer's own past items, most recently bought first,
    filled up with last week's best-sellers.

    history_days: only look at the customer's purchases from the last N days
    (None = their whole history).
    fillers: optional {customer: items} to top up with instead of the overall
    best-sellers (for example, recommend_popular_by_age's output).
    """
    customers = list(customers)
    top = popular_items(history, k, days)

    own_history = history
    if history_days is not None:
        last_day = history["t_dat"].max()
        own_history = history.filter(pl.col("t_dat") > last_day - timedelta(days=history_days))

    target = pl.DataFrame(
        {"customer_idx": customers}, schema={"customer_idx": history.schema["customer_idx"]}
    )
    past = (
        own_history.join(target, on="customer_idx", how="semi")
        .group_by("customer_idx", "article_id")
        .agg(pl.col("t_dat").max().alias("last_bought"), pl.len().alias("times"))
        .sort(["customer_idx", "last_bought", "times"], descending=[False, True, True])
        .group_by("customer_idx", maintain_order=True)
        .agg(pl.col("article_id").head(k))
    )
    own = dict(zip(past["customer_idx"].to_list(), past["article_id"].to_list()))
    fillers = fillers or {}
    return {c: fill_up(own.get(c, []), fillers.get(c, top), k) for c in customers}


def age_group(age: pl.Expr) -> pl.Expr:
    """Put each customer in an age group; unknown ages get their own group."""
    return (
        pl.when(age.is_null()).then(pl.lit("unknown"))
        .when(age < 25).then(pl.lit("<25"))
        .when(age < 35).then(pl.lit("25-34"))
        .when(age < 45).then(pl.lit("35-44"))
        .when(age < 55).then(pl.lit("45-54"))
        .otherwise(pl.lit("55+"))
    )


def recommend_popular_by_age(
    history: pl.DataFrame,
    customer_info: pl.DataFrame,
    customers: Iterable[int],
    k: int = 12,
    days: int = 7,
) -> dict[int, list[int]]:
    """Baseline 3: last week's best-sellers among customers of the same age group,
    filled up with overall best-sellers."""
    customers = list(customers)
    groups = customer_info.select("customer_idx", age_group(pl.col("age")).alias("age_group"))

    last_day = history["t_dat"].max()
    recent = (
        history.filter(pl.col("t_dat") > last_day - timedelta(days=days))
        .join(groups, on="customer_idx", how="left")
    )
    ranked = (
        recent.group_by("age_group", "article_id").agg(pl.len().alias("sales"))
        .sort(["age_group", "sales", "article_id"], descending=[False, True, False])
        .group_by("age_group", maintain_order=True)
        .agg(pl.col("article_id").head(k))
    )
    top_by_group = dict(zip(ranked["age_group"].to_list(), ranked["article_id"].to_list()))
    overall = popular_items(history, k, days)

    target_groups = groups.filter(pl.col("customer_idx").is_in(pl.Series(customers).implode()))
    group_of = dict(zip(target_groups["customer_idx"].to_list(), target_groups["age_group"].to_list()))
    return {
        c: fill_up(top_by_group.get(group_of.get(c, "unknown"), []), overall, k)
        for c in customers
    }