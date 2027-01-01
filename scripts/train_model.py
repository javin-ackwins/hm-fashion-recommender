"""Train the final ranking model and prepare everything the API needs.

Usage (from the repo root):
    uv run python scripts/train_model.py
    uv run python scripts/train_model.py --tables-only     (keep the saved model)
"""

import argparse
import gc
import json
import time
from datetime import timedelta

import polars as pl

from recsys_hm.data import DATA_DIR, load_articles, load_customers, load_transactions, split_week
from recsys_hm.embeddings import load_embeddings
from recsys_hm.features import FEATURES, add_similarity, build_training_week
from recsys_hm.ranking import split_customers, train_ranker
from recsys_hm.serving import MODEL_FILE, build_serving_tables

FINAL_FEATURES = FEATURES + ["sim_text", "sim_photo"]


def save_tables() -> None:
    start = time.time()
    text_ids, text_vectors = load_embeddings(DATA_DIR / "article_text_embeddings.npz")
    build_serving_tables(load_transactions(), load_articles(), load_customers(), text_ids, text_vectors)
    print(f"Serving tables saved in {time.time() - start:.0f}s")


def train(n_weeks: int) -> None:
    start = time.time()
    tx, articles, customer_info = load_transactions(), load_articles(), load_customers()
    text_ids, text_vectors = load_embeddings(DATA_DIR / "article_text_embeddings.npz")
    embeddings = {"sim_text": (text_ids, text_vectors),
                  "sim_photo": load_embeddings(DATA_DIR / "article_image_embeddings.npz")}

    # The real model may learn from the newest week too: it has to predict the week after it
    week_ends = [tx["t_dat"].max() - timedelta(days=7 * k) for k in range(n_weeks)]
    weeks = []
    for week_end in week_ends:
        table = build_training_week(tx, week_end, articles, customer_info, text_ids, text_vectors)
        history, _ = split_week(tx, test_end=week_end)
        for column, (ids, vectors) in embeddings.items():
            table = add_similarity(table, history, ids, vectors, column)
        weeks.append(table)
        print(f"Training week ending {week_end}: {table.height:,} rows")
        del history
        gc.collect()

    model = train_ranker(*split_customers(pl.concat(weeks)), features=FINAL_FEATURES)
    del weeks
    gc.collect()
    MODEL_FILE.parent.mkdir(exist_ok=True)
    model.save_model(str(MODEL_FILE), num_iteration=model.best_iteration)
    MODEL_FILE.with_suffix(".json").write_text(json.dumps({
        "training_weeks_ending": [str(w) for w in week_ends], "trees": model.best_iteration,
        "valid_ndcg@12": round(model.best_score["valid"]["ndcg@12"], 5), "features": FINAL_FEATURES,
    }, indent=2))
    print(f"Model saved: {model.best_iteration} trees, {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weeks", type=int, default=5)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    save_tables()                 # first, while the memory is still empty
    if not args.tables_only:
        train(args.weeks)