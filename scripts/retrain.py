"""Train a new model, test it, and put it live only if it is good enough.

Usage (from the repo root):
    uv run python scripts/retrain.py
    uv run python scripts/retrain.py --today 2020-09-15      (pretend it is an earlier day)
    uv run python scripts/retrain.py --set num_leaves=31     (try other model settings)

Every run is recorded in MLflow:
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse
import os
import time
from datetime import date, timedelta

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")     # don't send usage statistics
import mlflow
import polars as pl

from recsys_hm.data import DATA_DIR, PROJECT_ROOT, load_articles, load_customers, load_transactions
from recsys_hm.embeddings import load_embeddings
from recsys_hm.pipeline import (
    FINAL_FEATURES, ShopData, build_week, exam, load_live_model, passes_gate, put_live,
    recorded_score, train_on,
)
from recsys_hm.ranking import PARAMS
from recsys_hm.serving import MODEL_FILE, build_serving_tables


def main(today: date | None, n_weeks: int, settings: dict) -> None:
    start = time.time()
    tx = load_transactions()
    today = today or tx["t_dat"].max()
    data = ShopData(tx.filter(pl.col("t_dat") <= today), load_articles(), load_customers(), {
        "sim_text": load_embeddings(DATA_DIR / "article_text_embeddings.npz"),
        "sim_photo": load_embeddings(DATA_DIR / "article_image_embeddings.npz")})
    del tx
    print(f"Today is {today}. The exam week is {today - timedelta(days=6)} to {today}.")

    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment("hm-ranker")
    with mlflow.start_run(run_name=f"{today}" + "".join(f" {k}={v}" for k, v in settings.items())):
        mlflow.log_params({**PARAMS, **settings, "training_weeks": n_weeks, "n_features": len(FINAL_FEATURES),
                           "today": str(today)})

        week_ends = [today - timedelta(days=7 * k) for k in range(n_weeks + 1)]      # week 0 = the exam week
        weeks = [build_week(data, w) for w in week_ends]
        print(f"{len(weeks)} weeks of training data ready ({time.time() - start:.0f}s)")

        candidates = {"new": train_on(weeks[1:], settings)}
        live, why_not = load_live_model(MODEL_FILE, today)
        live_score = recorded_score(MODEL_FILE, today)
        if live:
            candidates["live"] = live
        elif live_score is None:
            print(f"Not comparing with the live model: {why_not}")

        scores = exam(data, today, candidates)
        if live:
            live_score = scores["live"]["map_at_12"]
        elif live_score is not None:
            print(f"   live       MAP@12 {live_score:.5f}   (from its own exam in this same week)")
            mlflow.log_metric("live_map_at_12", live_score)
        for name, s in scores.items():
            print(f"   {name:<10} MAP@12 {s['map_at_12']:.5f}   Recall@12 {s['recall_at_12']:.4f}")
            mlflow.log_metrics({f"{name}_{metric}": value for metric, value in s.items()})

        passed, reason = passes_gate(scores["new"]["map_at_12"], scores["baseline"]["map_at_12"], live_score)
        mlflow.set_tags({"went_live": passed, "reason": reason})
        if not passed:
            print(f"\nREJECTED: {reason}. The live model stays.")
            return

        print(f"\nPASSED: {reason}. Training the real model, newest week included...")
        model = train_on(weeks[:n_weeks], settings)
        put_live(model, MODEL_FILE, {
            "training_weeks_ending": [str(w) for w in week_ends[:n_weeks]], "trees": model.best_iteration,
            "settings": settings, "exam_week_end": str(today), "exam": scores})
        mlflow.log_metric("trees", model.best_iteration)
        mlflow.log_artifact(str(MODEL_FILE))
        mlflow.log_artifact(str(MODEL_FILE.with_suffix(".json")))
        del weeks
        build_serving_tables(data.tx, data.articles, data.customer_info, *data.embeddings["sim_text"])
        mlflow.log_metric("minutes", (time.time() - start) / 60)
        print(f"The new model is live ({(time.time() - start) / 60:.1f} min). "
              "Restart the API to use it: docker compose restart api")


def setting(text: str) -> tuple[str, float | int]:
    name, value = text.split("=")
    return name, float(value) if "." in value else int(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--today", type=date.fromisoformat)
    parser.add_argument("--weeks", type=int, default=5)
    parser.add_argument("--set", type=setting, nargs="*", default=[], dest="settings")
    args = parser.parse_args()
    main(args.today, args.weeks, dict(args.settings))