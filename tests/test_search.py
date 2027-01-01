import numpy as np
import polars as pl

from recsys_hm.search import ProductSearch, reciprocal_rank_fusion


def make_engine():
    names = ["Summer dress", "Summer dress", "Warm jacket", "Wool socks"]
    articles = pl.DataFrame({
        "article_id": [1, 2, 3, 4],
        "product_code": [10, 10, 20, 30],              # 1 and 2 are the same dress in two colours
        "prod_name": names,
        "perceived_colour_master_name": ["Black", "White", "Black", "Grey"],
        **{column: [""] * 4 for column in [
            "product_type_name", "product_group_name", "colour_group_name",
            "graphical_appearance_name", "index_group_name", "section_name",
            "garment_group_name", "detail_desc"]},
    })
    vectors = np.array([[1, 0, 0], [0.9, 0.436, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32)
    # A stand-in for the language model: it always points to the jacket
    return ProductSearch(articles, np.array([1, 2, 3, 4]), vectors,
                         encode=lambda query: np.array([0, 0.1, 1], dtype=np.float32))


def test_fusion_prefers_items_found_by_both_searches():
    assert reciprocal_rank_fusion([[1, 2, 3], [2, 4]])[0] == 2


def test_keyword_search_matches_words_and_ignores_plural():
    found = make_engine().keyword("black dresses")
    assert found[0] == 1                               # black AND dress
    assert 4 not in found                              # the grey socks share no word


def test_semantic_search_returns_the_closest_meaning():
    assert make_engine().semantic("something warm for winter", n=1) == [3]


def test_hybrid_combines_both():
    assert {1, 3} <= set(make_engine().hybrid("dress", n=4))


def test_query_without_known_words_still_works():
    engine = make_engine()
    assert engine.keyword("xyzzy") == []
    assert engine.hybrid("xyzzy")[0] == 3


def test_one_per_product_keeps_the_best_colour():
    assert make_engine().one_per_product([2, 1, 3]) == [2, 3]