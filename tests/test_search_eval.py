import polars as pl
import pytest

from recsys_hm.search_eval import evaluate_search, load_queries, relevant_articles, unknown_values


def make_articles():
    return pl.DataFrame({
        "article_id": [1, 2, 3, 4],
        "prod_name": ["Skinny jeans", "Wide jeans", "Party dress", "Mini jeans"],
        "detail_desc": ["Blue denim.", "Wide denim.", None, "Denim for kids."],
        "product_type_name": ["Trousers", "Trousers", "Dress", "Trousers"],
        "perceived_colour_master_name": ["Blue", "Blue", "Black", "Blue"],
        "graphical_appearance_name": ["Denim", "Denim", "Solid", "Denim"],
        "index_group_name": ["Ladieswear", "Menswear", "Ladieswear", "Baby/Children"],
        "index_name": ["Ladieswear", "Menswear", "Ladieswear", "Children Sizes 92-140"],
    })


def test_all_conditions_must_hold():
    q = {"types": ["Trousers"], "colours": ["Blue"], "no_words": ["skinny"]}
    assert relevant_articles(make_articles(), q) == {2, 4}
    assert relevant_articles(make_articles(), {**q, "no_department": "kids"}) == {2}


def test_missing_description_is_not_an_error():
    assert relevant_articles(make_articles(), {"types": ["Dress"], "no_words": ["lace"]}) == {3}


def test_typing_mistakes_are_reported():
    problems = unknown_values(make_articles(), [{"query": "x", "types": ["Dres"]}])
    assert len(problems) == 1


def test_scores_reward_relevant_results_near_the_top():
    queries = [{"query": "jeans", "kind": "simple", "split": "tune"}]
    row = evaluate_search(lambda q: [3, 1, 2, 9], queries, {"jeans": {1, 2}}, k=4).row(0, named=True)
    assert row["precision"] == 0.5
    assert row["first_good"] == pytest.approx(0.5)     # first relevant result is in second place


def test_query_file_is_valid():
    queries = load_queries()
    assert len({q["query"] for q in queries}) == len(queries) == 60
    assert sum(q["split"] == "test" for q in queries) == 30