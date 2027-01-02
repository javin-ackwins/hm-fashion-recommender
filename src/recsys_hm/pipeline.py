"""Retraining with a quality gate: a new model only goes live if it proves itself first.

"Today" is the last day in the data. The newest week is the exam:
    1. train a test model on the weeks BEFORE the newest week
    2. let it predict the newest week, next to the simple baseline and the model that is live now
    3. only if it passes: train the real model on everything, newest week included, and put it live
"""

import gc
import json
import shutil
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from recsys_hm.baselines import recommend_buy_again, recommend_popular_by_age
from recsys_hm.data import ground_truth, split_week
from recsys_hm.features import FEATURES, add_similarity, build_training_week
from recsys_hm.metrics import mean_average_precision_at_k, recall_at_k
from recsys_hm.ranking import recommend_with_models, split_customers, train_ranker

FINAL_FEATURES = FEATURES + ["sim_text", "sim_photo"]
MUST_BEAT_BASELINE_BY = 0.10      # at least 10% better than "buy again + popular"
MAY_LOSE_TO_LIVE = 0.02           # up to 2% below the live model still counts as "equally good"


@dataclass
class ShopData:
    tx: pl.DataFrame
    articles: pl.DataFrame
    customer_info: pl.DataFrame
    embeddings: dict[str, tuple[np.ndarray, np.ndarray]]      # sim_text and sim_photo


def passes_gate(new: float, baseline: float, live: float | None) -> tuple[bool, str]:
    """May the new model go live? Returns the decision and the reason."""
    if new < baseline * (1 + MUST_BEAT_BASELINE_BY):
        return False, f"only {new / baseline - 1:+.1%} vs the baseline, at least {MUST_BEAT_BASELINE_BY:+.0%} needed"
    if live is not None and new < live * (1 - MAY_LOSE_TO_LIVE):
        return False, f"{new / live - 1:+.1%} vs the live model"
    against_live = f", {new / live - 1:+.1%} vs the live model" if live is not None else ""
    return True, f"{new / baseline - 1:+.1%} vs the baseline{against_live}"


def build_week(data: ShopData, week_end: date) -> pl.DataFrame:
    """The training table of one week, with all features."""
    table = build_training_week(data.tx, week_end, data.articles, data.customer_info, *data.embeddings["sim_text"])
    history, _ = split_week(data.tx, test_end=week_end)
    for column, (ids, vectors) in data.embeddings.items():
        table = add_similarity(table, history, ids, vectors, column)
    gc.collect()
    return table


def train_on(tables: list[pl.DataFrame], params: dict | None = None) -> lgb.Booster:
    return train_ranker(*split_customers(pl.concat(tables)), features=FINAL_FEATURES, params=params)


def exam(data: ShopData, week_end: date, models: dict[str, lgb.Booster]) -> dict[str, dict[str, float]]:
    """Score the baseline and every model on one week: {name: {map_at_12, recall_at_12}}."""
    history, week = split_week(data.tx, test_end=week_end)
    actual = ground_truth(week)
    customers = list(actual)
    recs = recommend_with_models(models, history, data.articles, data.customer_info, customers,
                                 *data.embeddings["sim_text"], embeddings=data.embeddings)
    recs["baseline"] = recommend_buy_again(
        history, customers, history_days=28,
        fillers=recommend_popular_by_age(history, data.customer_info, customers))
    return {name: {"map_at_12": mean_average_precision_at_k(actual, r), "recall_at_12": recall_at_k(actual, r)}
            for name, r in recs.items()}


def load_live_model(model_file: Path, exam_week_end: date) -> tuple[lgb.Booster | None, str]:
    """The live model, but only if the exam is fair: it must not have trained on the exam week."""
    info_file = model_file.with_suffix(".json")
    if not (model_file.exists() and info_file.exists()):
        return None, "there is no live model yet"
    newest = max(date.fromisoformat(w) for w in json.loads(info_file.read_text())["training_weeks_ending"])
    if newest > exam_week_end - timedelta(days=7):
        return None, f"it already trained on data up to {newest}, so this exam would not be fair"
    return lgb.Booster(model_file=str(model_file)), ""


def recorded_score(model_file: Path, exam_week_end: date) -> float | None:
    """The live model's own exam result, if it took the exam in this same week.

    Needed when we try several models in one week: the live model has trained on the exam week
    by then, so it cannot take the exam again. But its result from before that is still fair.
    """
    info_file = model_file.with_suffix(".json")
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    return info["exam"]["new"]["map_at_12"] if info.get("exam_week_end") == str(exam_week_end) else None


def put_live(model: lgb.Booster, model_file: Path, info: dict) -> None:
    """Replace the live model. The old one is kept in models/archive, so we can go back."""
    model_file.parent.mkdir(exist_ok=True)
    info_file = model_file.with_suffix(".json")
    if model_file.exists() and info_file.exists():
        old = max(json.loads(info_file.read_text())["training_weeks_ending"])
        archive = model_file.parent / "archive"
        archive.mkdir(exist_ok=True)
        for file in (model_file, info_file):
            shutil.copy(file, archive / f"{file.stem}_{old}{file.suffix}")
    model.save_model(str(model_file), num_iteration=model.best_iteration)
    info_file.write_text(json.dumps({**info, "features": FINAL_FEATURES}, indent=2))