"""Loading the processed H&M data and splitting it into history and a test week."""

from datetime import date, timedelta
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def load_transactions(data_dir: Path = DATA_DIR) -> pl.DataFrame:
    return pl.read_parquet(data_dir / "transactions.parquet")


def load_articles(data_dir: Path = DATA_DIR) -> pl.DataFrame:
    return pl.read_parquet(data_dir / "articles.parquet")


def load_customers(data_dir: Path = DATA_DIR) -> pl.DataFrame:
    return pl.read_parquet(data_dir / "customers.parquet")


def split_week(
    tx: pl.DataFrame, test_end: date | None = None, days: int = 7
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split transactions into (history, test week).

    test_end: the last day of the test week. Default: the last day in the data.
    The test week is the `days` days ending on test_end (both ends included).
    History is everything strictly before the test week. Anything after
    test_end is dropped, so a model built on history never sees the future.
    """
    if test_end is None:
        test_end = tx["t_dat"].max()
    test_start = test_end - timedelta(days=days - 1)
    history = tx.filter(pl.col("t_dat") < test_start)
    test = tx.filter(pl.col("t_dat").is_between(test_start, test_end))
    return history, test


def ground_truth(test: pl.DataFrame) -> dict[int, list[int]]:
    """{customer: the distinct items they bought in the test week}."""
    grouped = test.group_by("customer_idx").agg(pl.col("article_id").unique())
    return dict(zip(grouped["customer_idx"].to_list(), grouped["article_id"].to_list()))