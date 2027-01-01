"""The web API.

    /recommend/{customer}   products for this customer, each with a reason
    /similar/{article}      products like this one
    /search?q=...           search in your own words

Start it (from the repo root):
    uv run uvicorn recsys_hm.api:app
"""

import os

# Each request is tiny. Splitting it over all CPU cores costs more time than it saves.
# This must be set before polars is imported.
os.environ.setdefault("POLARS_MAX_THREADS", "2")

import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Path, Query, Request
from pydantic import BaseModel

from recsys_hm.query_parser import OLLAMA_URL, QueryParser, smart_search
from recsys_hm.search import ProductSearch, load_query_encoder, reciprocal_rank_fusion
from recsys_hm.serving import Recommender

log = logging.getLogger("uvicorn.error")


class Product(BaseModel):
    article_id: int
    name: str
    type: str
    colour: str
    department: str
    why: str | None = None


class RecommendResponse(BaseModel):
    customer: int
    known_customer: bool
    products: list[Product]


class SimilarResponse(BaseModel):
    product: Product
    products: list[Product]


class SearchResponse(BaseModel):
    query: str
    mode: str                     # "smart" = rules + LLM, "basic" = the LLM was not available
    products: list[Product]


@dataclass
class Services:
    """Everything that is loaded once, when the API starts."""
    recommender: Recommender
    engine: ProductSearch
    parser: QueryParser

    def __post_init__(self):
        # The vectors of the products that are in the shop now, ready for /similar
        self.shop_vectors = {}
        for name, (_, vectors) in self.recommender.embeddings.items():
            rows = self.recommender.vector_row[name]
            shop = [a for a in self.engine.ids.tolist() if a in rows]
            self.shop_vectors[name] = (shop, vectors[[rows[a] for a in shop]])

    def product(self, article: int, why: str | None = None) -> Product:
        rec = self.recommender
        r = rec.articles.row(rec.article_row[article], named=True)
        return Product(article_id=article, name=r["prod_name"] or "", type=r["product_type_name"] or "",
                       colour=r["colour_group_name"] or "", department=r["index_group_name"] or "", why=why)

    def similar(self, article: int, k: int) -> list[int]:
        """Like this product by text AND by photo. Other colours of the same product are skipped."""
        rankings = []
        for name, (_, vectors) in self.recommender.embeddings.items():
            rows = self.recommender.vector_row[name]
            if article in rows:
                shop, shop_vectors = self.shop_vectors[name]
                scores = shop_vectors @ vectors[rows[article]]
                rankings.append([shop[i] for i in np.argsort(-scores, kind="stable")[:200]])
        products = self.recommender.articles["product_code"]
        own_product = products[self.recommender.article_row[article]]
        ranked = self.engine.one_per_product(reciprocal_rank_fusion(rankings))
        return [a for a in ranked if self.engine.product_of[a] != own_product][:k]


def load_services() -> Services:
    recommender = Recommender()
    in_shop = recommender.articles.join(recommender.items.select("article_id"), on="article_id", how="semi")
    engine = ProductSearch(in_shop, *recommender.embeddings["sim_text"], load_query_encoder())
    engine.hybrid("warm up")
    return Services(recommender, engine, QueryParser(engine, url=os.environ.get("OLLAMA_URL", OLLAMA_URL)))


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or load_services()
        yield

    app = FastAPI(title="H&M fashion recommender", lifespan=lifespan)
    HowMany = Annotated[int, Query(ge=1, le=50, description="How many products")]

    @app.middleware("http")
    async def add_time(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Time-Ms"] = f"{1000 * (time.perf_counter() - start):.0f}"
        return response

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/recommend/{customer}")
    def recommend(request: Request, customer: Annotated[int, Path(ge=0, lt=2**32 - 1)], k: HowMany = 12,
                  age: Annotated[int | None, Query(ge=10, le=110)] = None) -> RecommendResponse:
        s = request.app.state.services
        products = [s.product(r["article_id"], r["why"]) for r in s.recommender.recommend(customer, k, age)]
        return RecommendResponse(customer=customer, products=products,
                                 known_customer=s.recommender.own_purchases(customer).height > 0)

    @app.get("/similar/{article}")
    def similar(request: Request, article: int, k: HowMany = 12) -> SimilarResponse:
        s = request.app.state.services
        if article not in s.recommender.article_row:
            raise HTTPException(404, "This product does not exist")
        return SimilarResponse(product=s.product(article), products=[s.product(a) for a in s.similar(article, k)])

    @app.get("/search")
    def search(request: Request, q: Annotated[str, Query(min_length=2, max_length=200)],
               k: HowMany = 12) -> SearchResponse:
        s, mode = request.app.state.services, "smart"
        try:
            found = smart_search(s.engine, s.parser, q)
        except (OSError, ValueError, KeyError) as problem:       # Ollama is off, or gave a broken answer
            log.warning("LLM not available, using basic search: %r", problem)
            found, mode = s.engine.hybrid(q), "basic"
        products = [s.product(a) for a in s.engine.one_per_product(found)[:k]]
        return SearchResponse(query=q, mode=mode, products=products)

    return app


app = create_app()