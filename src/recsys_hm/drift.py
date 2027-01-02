"""Drift: is this week's shopping different from the weeks before?

A model learns from the past. If customers suddenly behave differently, it gets worse
quietly, without any error message. So every week we compare the newest week with the
4 weeks before it, one property at a time.
"""

import numpy as np
import polars as pl

WATCH, ACT = 0.10, 0.25           # common rules of thumb for PSI
PROPERTIES = {
    "customer age": "age_group", "price": "price_group", "store or online": "sales_channel_id",
    "department": "index_group_name", "kind of product": "product_group_name",
    "colour": "perceived_colour_master_name",
}


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index: how different are two distributions, given as counts?

    0 = identical. Below 0.10 = normal, 0.10-0.25 = worth watching, above 0.25 = a big change.
    """
    e = np.maximum(expected / expected.sum(), 1e-4)        # avoid dividing by zero for empty groups
    a = np.maximum(actual / actual.sum(), 1e-4)
    return float(np.sum((a - e) * np.log(a / e)))


def add_properties(tx: pl.DataFrame, articles: pl.DataFrame, customers: pl.DataFrame) -> pl.DataFrame:
    """Every purchase with its week number (0 = newest) and the properties we watch."""
    last_day = tx["t_dat"].max()
    price_borders = [tx["price"].quantile(q / 10) for q in range(1, 10)]
    ages = customers.select("customer_idx", (pl.col("age") // 10 * 10).cast(pl.Int32).alias("age_group"))
    info = articles.select("article_id", "index_group_name", "product_group_name", "perceived_colour_master_name")
    return (
        tx.select(
            "customer_idx", "article_id", "sales_channel_id",
            ((pl.lit(last_day) - pl.col("t_dat")).dt.total_days() // 7).cast(pl.Int32).alias("weeks_ago"),
            pl.sum_horizontal([(pl.col("price") > b).cast(pl.Int8) for b in price_borders]).alias("price_group"))
        .join(ages, on="customer_idx", how="left").join(info, on="article_id", how="left")
    )


def weekly_drift(purchases: pl.DataFrame, reference_weeks: int = 4) -> pl.DataFrame:
    """PSI of every week against the weeks just before it, for every property.
    Returns weeks_ago | property | psi."""
    rows = []
    for name, column in PROPERTIES.items():
        counts = (purchases.group_by("weeks_ago", column).len()
                  .pivot(on=column, index="weeks_ago", values="len").fill_null(0).sort("weeks_ago"))
        weeks, table = counts["weeks_ago"].to_list(), counts.drop("weeks_ago").to_numpy().astype(float)
        for i in range(len(weeks) - reference_weeks - 1):      # the oldest week is incomplete: never used
            rows.append({"weeks_ago": weeks[i], "property": name,
                         "psi": psi(table[i + 1:i + 1 + reference_weeks].sum(axis=0), table[i])})
    return pl.DataFrame(rows)


def biggest_changes(purchases: pl.DataFrame, column: str, weeks_ago: int = 0, n: int = 3,
                    reference_weeks: int = 4) -> list[tuple[str, float, float]]:
    """What changed most? [(value, % of sales before, % in this week)]"""
    now = pl.col("weeks_ago") == weeks_ago
    before = pl.col("weeks_ago").is_between(weeks_ago + 1, weeks_ago + reference_weeks)
    shares = (purchases.filter(now | before).group_by(column)
              .agg(before.sum().alias("before"), now.sum().alias("now"))
              .with_columns(pl.col("before") / pl.col("before").sum() * 100, pl.col("now") / pl.col("now").sum() * 100)
              .sort((pl.col("now") - pl.col("before")).abs(), descending=True))
    return [(str(r[0]), r[1], r[2]) for r in shares.head(n).iter_rows()]