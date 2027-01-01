"""Answer one customer at a time, fast.

In the notebooks we scanned all 31 million purchases to recommend for everybody at once.
A website needs an answer for ONE customer in milliseconds. So everything that is the same
for all customers is worked out once (build_serving_tables) and saved. For a request we only
look at that customer's own purchases.
"""

import json
from datetime import timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from recsys_hm.baselines import age_group
from recsys_hm.candidates import (
    bought_together_candidates, bought_together_pairs, buy_again_candidates,
    merge_candidates, popular_by_age_candidates,
)
from recsys_hm.data import PROJECT_ROOT
from recsys_hm.embeddings import load_embeddings
from recsys_hm.features import SOURCE_SCORES, add_features, add_similarity, item_features

SERVING_DIR = PROJECT_ROOT / "data" / "serving"
MODEL_FILE = PROJECT_ROOT / "models" / "ranker.txt"
ALL_DAYS = 10_000
RECENT_DAYS, POPULAR_N, TOGETHER_N, TEXT_N = 28, 150, 50, 20     # the same mix as generate_candidates


def text_neighbours(history: pl.DataFrame, ids: np.ndarray, vectors: np.ndarray, k: int = 20) -> pl.DataFrame:
    """For every item sold in the last 4 weeks: its k most similar items (also recently sold)."""
    import faiss

    recent = history.filter(pl.col("t_dat") > history["t_dat"].max() - timedelta(days=RECENT_DAYS))
    row_of = {a: i for i, a in enumerate(ids.tolist())}
    sold = np.array([a for a in recent["article_id"].unique().sort().to_list() if a in row_of], dtype=np.int32)
    sold_vectors = np.ascontiguousarray(vectors[[row_of[a] for a in sold.tolist()]], dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(sold_vectors)
    k = min(k + 1, len(sold))
    scores, rows = index.search(sold_vectors, k)
    return pl.DataFrame({
        "article_id": np.repeat(sold, k), "article_id_other": sold[rows.ravel()], "similarity": scores.ravel(),
    }).filter(pl.col("article_id") != pl.col("article_id_other"))


def save_purchases_by_customer(tx: pl.DataFrame, path: Path, parts: int = 20) -> None:
    """Save all purchases sorted by customer. Sorting 31 million rows at once needs a lot of
    memory, so we do it in parts: first customers 0-68,000, then the next ones, and so on."""
    import pyarrow.parquet as pq

    size = tx["customer_idx"].max() // parts + 1
    writer = None
    for start in range(0, size * parts, size):
        part = (
            tx.lazy().select("customer_idx", "t_dat", "article_id", "price")
            .filter((pl.col("customer_idx") >= start) & (pl.col("customer_idx") < start + size))
            .sort("customer_idx", "t_dat", "article_id").collect().to_arrow()
        )
        writer = writer or pq.ParquetWriter(path, part.schema)
        writer.write_table(part)
    writer.close()


def build_serving_tables(
    tx: pl.DataFrame, articles: pl.DataFrame, customer_info: pl.DataFrame,
    text_ids: np.ndarray, text_vectors: np.ndarray, out: Path = SERVING_DIR,
) -> None:
    """Work out everything that is shared between customers, and save it."""
    out.mkdir(parents=True, exist_ok=True)
    groups = customer_info.select("customer_idx", age_group(pl.col("age")).alias("age_group"))
    # One example customer per age group is enough to get that group's best-sellers
    examples = groups.unique(subset="age_group", keep="first", maintain_order=True)
    popular = popular_by_age_candidates(tx, customer_info, examples["customer_idx"], n=POPULAR_N)
    popular = popular.join(examples, on="customer_idx").drop("customer_idx")

    item_features(tx).write_parquet(out / "items.parquet")
    popular.write_parquet(out / "popular.parquet")
    bought_together_pairs(tx).write_parquet(out / "pairs.parquet")
    text_neighbours(tx, text_ids, text_vectors).write_parquet(out / "neighbours.parquet")
    articles.write_parquet(out / "articles.parquet")
    customer_info.select("customer_idx", "age").sort("customer_idx").write_parquet(out / "customers.parquet")
    save_purchases_by_customer(tx, out / "purchases.parquet")
    (out / "info.json").write_text(json.dumps({"last_day": str(tx["t_dat"].max())}))


class Recommender:
    """Loads the model and the saved tables once, then answers customer by customer."""

    def __init__(self, serving_dir: Path = SERVING_DIR, model_file: Path = MODEL_FILE,
                 embeddings: dict[str, tuple[np.ndarray, np.ndarray]] | None = None):
        def table(name: str) -> pl.DataFrame:
            return pl.read_parquet(serving_dir / f"{name}.parquet")

        self.model = lgb.Booster(model_file=str(model_file))
        self.items, self.pairs, self.neighbours = table("items"), table("pairs"), table("neighbours")
        self.articles = table("articles")
        self.popular = {group[0]: part.drop("age_group")
                        for group, part in table("popular").group_by("age_group")}
        self.embeddings = embeddings if embeddings is not None else {
            "sim_text": load_embeddings(serving_dir.parent / "processed" / "article_text_embeddings.npz"),
            "sim_photo": load_embeddings(serving_dir.parent / "processed" / "article_image_embeddings.npz"),
        }
        customers = table("customers")
        self.customer_ids, self.ages = customers["customer_idx"].to_numpy(), customers["age"]
        # Purchases are sorted by customer, so one customer's purchases are one slice
        self.purchases = table("purchases")
        self.owner = self.purchases["customer_idx"].to_numpy()
        self.last_day = pl.Series([json.loads((serving_dir / "info.json").read_text())["last_day"]]).str.to_date()[0]
        self.names = dict(self.articles.select("article_id", "prod_name").iter_rows())
        self.article_row = {a: i for i, a in enumerate(self.articles["article_id"].to_list())}
        self.item_row = {a: i for i, a in enumerate(self.items["article_id"].to_list())}
        self.vector_row = {name: {a: i for i, a in enumerate(ids.tolist())}
                           for name, (ids, _) in self.embeddings.items()}

    def own_purchases(self, customer: int) -> pl.DataFrame:
        # The key must have the same type as the array. With a plain int, numpy would first
        # convert all 31 million ids, on every request.
        start, end = np.searchsorted(self.owner, np.array([customer, customer + 1], dtype=self.owner.dtype))
        return self.purchases.slice(start, end - start)

    def age_of(self, customer: int) -> float | None:
        row = np.searchsorted(self.customer_ids, self.customer_ids.dtype.type(customer))
        known = row < len(self.customer_ids) and self.customer_ids[row] == customer
        return self.ages[int(row)] if known else None

    def _similar_to_recent(self, recent: pl.DataFrame) -> pl.DataFrame:
        return (
            recent.select("customer_idx", "article_id").unique().join(self.neighbours, on="article_id")
            .group_by("customer_idx", pl.col("article_id_other").alias("article_id"))
            .agg(pl.col("similarity").max().cast(pl.Float32).alias("score"))
            .sort(["score", "article_id"], descending=[True, False]).head(TEXT_N)
        )

    def score_candidates(self, customer: int, age: float | None = None) -> pl.DataFrame:
        """The customer's shortlist with all features and the model's prediction, best first."""
        age = self.age_of(customer) if age is None else age
        who = pl.DataFrame({"customer_idx": [customer], "age": [age]},
                           schema={"customer_idx": self.purchases.schema["customer_idx"], "age": pl.Float32})
        own = self.own_purchases(customer)
        recent = own.filter(pl.col("t_dat") > self.last_day - timedelta(days=RECENT_DAYS))

        group = who.select(age_group(pl.col("age"))).item()
        popular = self.popular.get(group, self.popular.get("unknown", next(iter(self.popular.values()))))
        sources = {"popular": who.select("customer_idx").join(popular, how="cross")}
        if recent.height:
            sources["buy_again"] = buy_again_candidates(recent, [customer], days=ALL_DAYS)
            sources["together"] = bought_together_candidates(recent, [customer], self.pairs, ALL_DAYS, TOGETHER_N)
            sources["text"] = self._similar_to_recent(recent)
        candidates = merge_candidates(sources)
        candidates = candidates.with_columns(
            pl.lit(None, dtype=pl.Float32).alias(c) for c in SOURCE_SCORES if c not in candidates.columns)

        # Hand over only the ~200 products we need, instead of searching through all 105,000
        needed = set(candidates["article_id"].to_list()) | set(own["article_id"].to_list())
        articles = self.articles[[self.article_row[a] for a in needed if a in self.article_row]]
        items = self.items[[self.item_row[a] for a in needed if a in self.item_row]]
        table = add_features(candidates, own, articles, who, items=items, last_day=self.last_day)
        for column, (ids, vectors) in self.embeddings.items():
            rows = [self.vector_row[column][a] for a in needed if a in self.vector_row[column]]
            table = add_similarity(table, own, ids[rows], vectors[rows], column)
        prediction = self.model.predict(table.select(self.model.feature_name()).to_numpy(), num_threads=1)
        return (table.with_columns(pl.Series("prediction", prediction))
                .sort(["prediction", "article_id"], descending=[True, False]))

    def recommend(self, customer: int, k: int = 12, age: float | None = None) -> list[dict]:
        """The best k items, each with a reason."""
        best = self.score_candidates(customer, age).head(k)
        recent = self.own_purchases(customer).filter(
            pl.col("t_dat") > self.last_day - timedelta(days=RECENT_DAYS))["article_id"].unique()
        return [{"article_id": r["article_id"], "score": round(r["prediction"], 4), "why": self._why(r, recent)}
                for r in best.iter_rows(named=True)]

    def _why(self, r: dict, recent: pl.Series) -> str:
        """One true fact that links the item to the customer, the most personal one first."""
        if r["pair_times_bought"] > 0:
            return "You bought this before"
        if r["pair_same_product"] > 0:
            return "You bought this in another colour"
        for score, links, strength, text in [
            ("score_together", self.pairs, "count", "Often bought together with your"),
            ("score_text", self.neighbours, "similarity", "Similar to your"),
        ]:
            if r[score] is not None:
                link = (links.filter((pl.col("article_id_other") == r["article_id"])
                                     & pl.col("article_id").is_in(recent.implode()))
                        .sort([strength, "article_id"], descending=[True, False]))
                return f"{text} {self.names[link['article_id'][0]]}"
        return "Popular this week in your age group" if r["cust_age"] is not None else "Popular this week"