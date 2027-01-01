import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from test_serving import shop  # noqa: F401  (the tiny shop from the serving tests)

from recsys_hm.api import Services, create_app
from recsys_hm.query_parser import QueryParser
from recsys_hm.search import ProductSearch


@pytest.fixture(scope="module")
def client(shop):  # noqa: F811
    recommender = shop[-1]
    recommender.articles = recommender.articles.with_columns(
        pl.lit("Dress").alias("product_type_name"), pl.lit("Black").alias("colour_group_name"),
        pl.lit("Black").alias("perceived_colour_master_name"), pl.lit("Ladieswear").alias("index_group_name"),
        pl.lit("Solid").alias("graphical_appearance_name"),
        *[pl.lit("").alias(c) for c in ["product_group_name", "section_name", "garment_group_name", "detail_desc"]])
    engine = ProductSearch(recommender.articles, *recommender.embeddings["sim_text"],
                           encode=lambda q: np.ones(8, dtype=np.float32))
    parser = QueryParser(engine)
    parser._ask = lambda q: {"items": ["dress"], "search_text": q}
    with TestClient(create_app(Services(recommender, engine, parser))) as test_client:
        yield test_client


def test_recommend_gives_products_with_reasons(client):
    answer = client.get("/recommend/5?k=5").json()
    assert answer["known_customer"] is True
    assert len(answer["products"]) == 5
    assert all(p["why"] and p["name"] for p in answer["products"])


def test_new_customer_still_gets_recommendations(client):
    answer = client.get("/recommend/999999?age=30").json()
    assert answer["known_customer"] is False and len(answer["products"]) == 12


def test_similar_skips_other_colours_of_the_same_product(client):
    answer = client.get("/similar/150?k=10").json()
    assert len(answer["products"]) == 10
    assert all(p["article_id"] // 3 != 150 // 3 for p in answer["products"])


def test_search_works_and_survives_a_missing_llm(client):
    assert client.get("/search", params={"q": "black dress"}).json()["mode"] == "smart"

    def broken(query):
        raise ConnectionRefusedError("Ollama is off")

    client.app.state.services.parser._ask = broken
    answer = client.get("/search", params={"q": "another dress"}).json()
    assert answer["mode"] == "basic" and len(answer["products"]) > 0


@pytest.mark.parametrize("url, status", [
    ("/health", 200), ("/similar/1", 404), ("/recommend/-1", 422), ("/recommend/abc", 422),
    ("/recommend/5?k=1000", 422), ("/search?q=a", 422),
])
def test_bad_requests_get_a_clear_answer(client, url, status):
    assert client.get(url).status_code == status

def test_search_does_not_wait_while_the_llm_is_loading(client):
    services = client.app.state.services
    services.llm_ready = False
    assert client.get("/search", params={"q": "blue dress"}).json()["mode"] == "basic"
    services.llm_ready = True