"""Convert the H&M Kaggle CSVs into compact Parquet files.

Usage (from the repo root):
    python scripts/convert_to_parquet.py --raw data/raw --out data/processed
"""

import argparse
import time
from pathlib import Path

import polars as pl


def convert(raw: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    # Customers: map the long hex id to a compact integer index.
    customers = pl.read_csv(raw / "customers.csv")
    customer_map = (
        customers.select("customer_id")
        .with_row_index("customer_idx")
        .with_columns(pl.col("customer_idx").cast(pl.UInt32))
    )
    customer_map.write_parquet(out / "customer_map.parquet")
    customers = customers.join(customer_map, on="customer_id").drop("customer_id")
    customers = customers.with_columns(pl.col("age").cast(pl.Float32))
    customers.write_parquet(out / "customers.parquet")
    print(f"customers:    {customers.height:>12,} rows")

    # Articles: keep article_id as an integer. Image file names are the
    # 10-digit zero-padded id, which we can rebuild later with zfill(10).
    articles = pl.read_csv(
        raw / "articles.csv", schema_overrides={"article_id": pl.Int32}
    )
    articles.write_parquet(out / "articles.parquet")
    print(f"articles:     {articles.height:>12,} rows")

    # Transactions: the big one. Read lazily, use small dtypes, swap ids.
    transactions = (
        pl.scan_csv(
            raw / "transactions_train.csv",
            schema_overrides={
                "t_dat": pl.Utf8,
                "customer_id": pl.Utf8,
                "article_id": pl.Int32,
                "price": pl.Float32,
                "sales_channel_id": pl.Int8,
            },
        )
        .with_columns(pl.col("t_dat").str.to_date("%Y-%m-%d"))
        .join(customer_map.lazy(), on="customer_id", how="left")
        .drop("customer_id")
        .select("t_dat", "customer_idx", "article_id", "price", "sales_channel_id")
        .collect()
    )

    missing = transactions["customer_idx"].null_count()
    if missing:
        print(f"WARNING: {missing:,} transactions have an unknown customer")

    transactions.write_parquet(out / "transactions.parquet")
    print(f"transactions: {transactions.height:>12,} rows")
    print(
        "date range:   "
        f"{transactions['t_dat'].min()} to {transactions['t_dat'].max()}"
    )
    print(f"in-memory size of transactions: {transactions.estimated_size('mb'):,.0f} MB")
    print(f"done in {time.time() - start:.0f}s -> {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    convert(args.raw, args.out)