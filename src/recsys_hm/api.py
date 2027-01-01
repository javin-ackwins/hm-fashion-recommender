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

import hashlib
import logging
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Path, Query, Request, Response
from pydantic import BaseModel

from recsys_hm.cache import Cache
from recsys_hm.query_parser import OLLAMA_URL, QueryParser, smart_search
from recsys_hm.search import ProductSearch, load_query_encoder, reciprocal_rank_fusion
from recsys_hm.serving import MODEL_FILE, SERVING_DIR, Recommender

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
    cache: Cache = field(default_factory=lambda: Cache(None))
    version: str = "test"         # part of every cache key, so a new model never gets old answers
    llm_ready: bool = True

    def __post_init__(self):
        # The vectors of the products that are in the shop now, ready for /similar
        self.shop_vectors = {}
        for name, (_, vectors) in self.recommender.embeddings.items():
            rows = self.recommender.vector_row[name]
            shop = [a for a in self.engine.ids.tolist() if a in rows]
            self.shop_vectors[name] = (shop, vectors[[rows[a] for a in shop]])

    def warm_up_llm(self, patience: float = 300, retry: float = 20) -> None:
        """Load the LLM in the background. Until it is ready, search uses the basic version,
        so no customer has to wait for it."""
        slow_parser = QueryParser(self.engine, self.parser.model, self.parser.url, patience, self.parser.keep_alive)
        while not self.llm_ready:
            try:
                slow_parser._ask("dress")
                self.llm_ready = True
                log.info("LLM is ready")
            except (OSError, ValueError, KeyError) as problem:
                log.warning("LLM is not ready yet: %r", problem)
                time.sleep(retry)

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
    parser = QueryParser(engine, url=os.environ.get("OLLAMA_URL", OLLAMA_URL), timeout=3, keep_alive=-1)
    version = hashlib.sha1(MODEL_FILE.read_bytes() + (SERVING_DIR / "info.json").read_bytes()).hexdigest()[:8]
    services = Services(recommender, engine, parser, Cache(os.environ.get("REDIS_URL")), version, llm_ready=False)
    threading.Thread(target=services.warm_up_llm, daemon=True).start()
    return services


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

    def answer(request: Request, response: Response, key: str, kind, make, **options):
        s = request.app.state.services
        result, response.headers["X-Cache"] = s.cache.get_or_make(f"hm:{s.version}:{key}", kind, make, **options)
        return result

    @app.get("/recommend/{customer}")
    def recommend(request: Request, response: Response, customer: Annotated[int, Path(ge=0, lt=2**32 - 1)],
                  k: HowMany = 12, age: Annotated[int | None, Query(ge=10, le=110)] = None) -> RecommendResponse:
        s = request.app.state.services

        def make():
            products = [s.product(r["article_id"], r["why"]) for r in s.recommender.recommend(customer, k, age)]
            return RecommendResponse(customer=customer, products=products,
                                     known_customer=s.recommender.own_purchases(customer).height > 0)

        return answer(request, response, f"recommend:{customer}:{k}:{age}", RecommendResponse, make)

    @app.get("/similar/{article}")
    def similar(request: Request, response: Response, article: int, k: HowMany = 12) -> SimilarResponse:
        s = request.app.state.services
        if article not in s.recommender.article_row:
            raise HTTPException(404, "This product does not exist")

        def make():
            return SimilarResponse(product=s.product(article), products=[s.product(a) for a in s.similar(article, k)])

        return answer(request, response, f"similar:{article}:{k}", SimilarResponse, make)

    @app.get("/search")
    def search(request: Request, response: Response, q: Annotated[str, Query(min_length=2, max_length=200)],
               k: HowMany = 12) -> SearchResponse:
        s, q = request.app.state.services, " ".join(q.lower().split())

        def make():
            mode = "smart"
            try:
                if not s.llm_ready:
                    raise OSError("still loading")
                found = smart_search(s.engine, s.parser, q)
            except (OSError, ValueError, KeyError) as problem:   # Ollama is off, or gave a broken answer
                log.warning("LLM not available, using basic search: %r", problem)
                found, mode = s.engine.hybrid(q), "basic"
            products = [s.product(a) for a in s.engine.one_per_product(found)[:k]]
            return SearchResponse(query=q, mode=mode, products=products)

        # A "basic" answer is not saved: as soon as the LLM is back, we want the better one
        return answer(request, response, f"search:{q}:{k}", SearchResponse, make,
                      keep=lambda result: result.mode == "smart")

    return app


app = create_app()