import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import polars as pl
import pytest

from recsys_hm.query_parser import (
    QueryFilters, QueryParser, matching_articles, smart_search, split_wanted,
)
from recsys_hm.search import ProductSearch


def make_engine():
    products = [  # id, name, description, type, colour, pattern, department
        (1, "Skinny jeans", "Blue denim.", "Trousers", "Blue", "Denim", "Ladieswear"),
        (2, "Wide jeans", "Wide denim.", "Trousers", "Blue", "Denim", "Menswear"),
        (3, "Party dress", None, "Dress", "Black", "Solid", "Ladieswear"),
        (4, "Mini jeans", "Denim for kids.", "Trousers", "Blue", "Denim", "Baby/Children"),
        (5, "Soft bra", "Bra without underwire.", "Bra", "Black", "Solid", "Ladieswear"),
        (6, "Push bra", "Padded bra with underwire.", "Bra", "Black", "Stripe", "Ladieswear"),
    ]
    columns = ["article_id", "prod_name", "detail_desc", "product_type_name",
               "perceived_colour_master_name", "graphical_appearance_name", "index_group_name"]
    articles = pl.DataFrame(products, schema=columns, orient="row").with_columns(
        pl.col("article_id").alias("product_code"),
        *[pl.lit("").alias(c) for c in ["product_group_name", "colour_group_name",
                                        "section_name", "garment_group_name"]],
    )
    return ProductSearch(articles, np.arange(1, 7), np.eye(6, dtype=np.float32),
                         encode=lambda query: np.array([6, 5, 4, 3, 2, 1], dtype=np.float32))


def parse(query, **answer):
    """Translate this LLM answer, so the tests don't need Ollama."""
    parser = QueryParser(make_engine())
    parser._ask = lambda q: {"search_text": "", **answer}
    return parser, parser.parse(query)


def test_everyday_item_names_become_catalogue_types():
    _, f = parse("nice dresses", items=["dresses"])
    assert f.types == ["Dress"]


def test_unknown_item_names_are_looked_up_by_meaning():
    parser, _ = parse("x")
    parser.engine.semantic = lambda item, n: [1] * 40 + [3] * 10 + [5] * 2
    assert parser.find_types("slacks") == ["Trousers", "Dress"]      # the 2 bras are too few


@pytest.mark.parametrize("query, unwanted", [
    ("blue jeans but not skinny ones", ["skinny"]),
    ("trousers but not jeans for men", ["jeans"]),
    ("socks, nothing black or white", ["black", "white"]),
    ("top without sleeves, not for kids", ["sleeves", "kids"]),
    ("a lace dress", []),
])
def test_split_finds_the_unwanted_part(query, unwanted):
    assert split_wanted(query)[1] == unwanted


def test_split_cleans_up_the_wanted_part():
    assert split_wanted("dress that is not black")[0] == ["dress"]
    assert split_wanted("trousers but not jeans for men")[0] == ["trousers", "for", "men"]


def test_rules_turn_words_into_the_right_filter():
    _, f = parse("bra, but not black, no stripes, without underwire, not for kids", items=["bra"])
    assert f.colours == [] and f.not_colours == ["black"]
    assert f.not_patterns == ["Stripe"]
    assert len(f.not_words) == 1 and "underwire".startswith(f.not_words[0])
    assert f.not_department == "kids"


@pytest.mark.parametrize("query, department", [
    ("girls leggings", "kids"), ("women's blazer", "women"), ("shirt for my husband", "men"),
    ("trousers but not jeans for men", "men"), ("black dress", "any"),
])
def test_department_comes_from_the_words(query, department):
    assert parse(query)[1].department == department


def test_llm_does_not_see_the_unwanted_part():
    parser = QueryParser(make_engine())
    asked = []
    parser._ask = lambda q: asked.append(q) or {"items": ["trousers"]}
    parser.parse("blue jeans but not skinny")
    assert asked == ["blue jeans"]


def test_without_a_pattern_means_plain():
    assert parse("bra without a pattern")[1].patterns == ["Solid"]


def test_product_that_says_without_is_not_removed():
    found = matching_articles(make_engine().articles, QueryFilters("bra", types=["Bra"], not_words=["underwir"]))
    assert found == {5}


def test_department_filters():
    articles = make_engine().articles
    assert matching_articles(articles, QueryFilters("x", types=["Trousers"], department="men")) == {2}
    assert matching_articles(articles, QueryFilters("x", types=["Trousers"], not_department="kids")) == {1, 2}


def test_smart_search_respects_not():
    parser, _ = parse("jeans but not skinny", items=["trousers"])
    assert set(smart_search(parser.engine, parser, "jeans but not skinny")[:2]) == {2, 4}


def test_impossible_filters_still_give_results():
    parser, _ = parse("blue dress", items=["dress"])
    assert len(smart_search(parser.engine, parser, "blue dress")) > 0


def test_request_has_the_format_ollama_expects():
    seen = {}

    class FakeOllama(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            answer = json.dumps({"items": ["dress"], "search_text": "dress"})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"message": {"content": answer}}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("localhost", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    parser = QueryParser(make_engine(), url=f"http://localhost:{server.server_port}/api/chat")
    assert parser.parse("a dress").types == ["Dress"]
    server.shutdown()
    assert seen["messages"][1]["content"] == "a dress"
    assert seen["format"]["properties"]["patterns"]["items"]["enum"] == ["Denim", "Solid", "Stripe"]