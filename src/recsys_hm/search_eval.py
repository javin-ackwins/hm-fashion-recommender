"""Measuring search quality with labelled queries.

configs/search_queries.json lists test queries. For each one we wrote down by hand
what a correct result must look like (type, colour, department, words...).
A product is relevant when it meets ALL the conditions of the query.
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import polars as pl

from recsys_hm.data import PROJECT_ROOT

QUERY_FILE = PROJECT_ROOT / "configs" / "search_queries.json"
DEPARTMENTS = {"women": ["Ladieswear", "Divided"], "men": ["Menswear"], "kids": ["Baby/Children"]}
TYPE, COLOUR, PATTERN = "product_type_name", "perceived_colour_master_name", "graphical_appearance_name"
GROUP, INDEX = "index_group_name", "index_name"


def load_queries(path: Path = QUERY_FILE) -> list[dict]:
    """Every second query goes to "tune" (for making choices), the rest to "test"
    (only for the final score)."""
    queries = json.loads(path.read_text())
    return [{**q, "split": "tune" if i % 2 == 0 else "test"} for i, q in enumerate(queries)]


def _contains_any(text: pl.Expr, words: Sequence[str]) -> pl.Expr:
    return pl.any_horizontal([text.str.contains(w, literal=True) for w in words])


def relevant_articles(articles: pl.DataFrame, q: dict) -> set[int]:
    """All articles that meet every condition of a query."""
    text = pl.concat_str([pl.col("prod_name").fill_null(""), pl.lit(". "),
                          pl.col("detail_desc").fill_null("")]).str.to_lowercase()
    conditions = [pl.lit(True)]
    for key, column in [("types", TYPE), ("colours", COLOUR), ("patterns", PATTERN),
                        ("groups", GROUP), ("index_names", INDEX)]:
        if q.get(key):
            conditions.append(pl.col(column).is_in(q[key]))
    for key, column in [("no_colours", COLOUR), ("no_patterns", PATTERN)]:
        if q.get(key):
            conditions.append(~pl.col(column).is_in(q[key]))
    if q.get("department"):
        conditions.append(pl.col(GROUP).is_in(DEPARTMENTS[q["department"]]))
    if q.get("no_department"):
        conditions.append(~pl.col(GROUP).is_in(DEPARTMENTS[q["no_department"]]))
    if q.get("any_words"):
        # also_colours / also_patterns: another way to satisfy the word condition
        words = _contains_any(text, q["any_words"])
        if q.get("also_colours"):
            words = words | pl.col(COLOUR).is_in(q["also_colours"])
        if q.get("also_patterns"):
            words = words | pl.col(PATTERN).is_in(q["also_patterns"])
        conditions.append(words)
    for word in q.get("and_words", []):
        conditions.append(text.str.contains(word, literal=True))
    if q.get("no_words"):
        conditions.append(~_contains_any(text, q["no_words"]))
    return set(articles.filter(pl.all_horizontal(conditions))["article_id"].to_list())


def unknown_values(articles: pl.DataFrame, queries: list[dict]) -> list[str]:
    """Typing mistakes: values in the query file that do not exist in the catalogue."""
    problems = []
    for key, column in [("types", TYPE), ("colours", COLOUR), ("no_colours", COLOUR),
                        ("also_colours", COLOUR), ("patterns", PATTERN), ("no_patterns", PATTERN),
                        ("also_patterns", PATTERN), ("groups", GROUP), ("index_names", INDEX)]:
        existing = set(articles[column].unique().to_list())
        for q in queries:
            problems += [f"{q['query']}: {column} has no '{v}'" for v in q.get(key, []) if v not in existing]
    return problems


def evaluate_search(
    search: Callable[[str], Sequence[int]],
    queries: list[dict],
    relevant: dict[str, set[int]],
    k: int = 10,
) -> pl.DataFrame:
    """One row per query.

    precision:  share of the first k results that are relevant
    first_good: 1 if the very first result is relevant, 1/2 if the second is the first
                relevant one, 1/3 for the third... 0 if none in the first k
    """
    rows = []
    for q in queries:
        good = [article in relevant[q["query"]] for article in list(search(q["query"]))[:k]]
        first = good.index(True) + 1 if True in good else None
        rows.append({"query": q["query"], "kind": q["kind"], "split": q["split"],
                     "precision": sum(good) / k, "first_good": 1 / first if first else 0.0})
    return pl.DataFrame(rows)