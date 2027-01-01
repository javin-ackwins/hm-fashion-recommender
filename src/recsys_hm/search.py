"""Product search: type what you want, get matching products.

Two searches run side by side:
    keyword   BM25 finds products whose text contains the words you typed
    semantic  embeddings find products whose text MEANS something similar
Their two rankings are then combined into one (hybrid).
"""

from collections.abc import Callable, Sequence

import bm25s
import numpy as np
import polars as pl
import Stemmer

from recsys_hm.embeddings import build_article_text

TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # must match the product embeddings


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    """Combine several rankings into one.

    Every item gets 1 / (k + position) points from each list it appears in, so items
    that rank well in BOTH lists come first. It only uses positions, because BM25
    scores and cosine similarities are on different scales and cannot be added up.
    """
    points: dict[int, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            points[item] = points.get(item, 0.0) + 1 / (k + position)
    return sorted(points, key=lambda item: (-points[item], item))


def load_query_encoder(model_name: str = TEXT_MODEL, device: str = "cpu") -> Callable[[str], np.ndarray]:
    """A function that turns a query into a vector. One short query is fast on the CPU,
    which leaves the GPU free for the LLM later."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    return lambda query: model.encode(query, normalize_embeddings=True)


class ProductSearch:
    """Search over the given articles.

    article_ids / vectors: the text embeddings of (at least) these articles.
    encode: turns a query into a vector, see load_query_encoder.
    """

    def __init__(
        self,
        articles: pl.DataFrame,
        article_ids: np.ndarray,
        vectors: np.ndarray,
        encode: Callable[[str], np.ndarray],
    ):
        row_of = {a: i for i, a in enumerate(article_ids.tolist())}
        self.articles = articles.filter(pl.col("article_id").is_in(pl.Series(article_ids).implode()))
        self.ids = self.articles["article_id"].to_numpy()
        self.vectors = vectors[[row_of[a] for a in self.ids.tolist()]]
        self.encode = encode
        self.product_of = dict(self.articles.select("article_id", "product_code").iter_rows())

        # Stemming makes "dresses" and "dress" count as the same word
        self.stemmer = Stemmer.Stemmer("english")
        texts = build_article_text(self.articles)["text"].to_list()
        self.bm25 = bm25s.BM25()
        self.bm25.index(self._tokenize(texts), show_progress=False)

    def _tokenize(self, texts: str | list[str]):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)

    def keyword(self, query: str, n: int = 100) -> list[int]:
        """Products that contain the query's words, best first."""
        n = min(n, len(self.ids))
        rows, scores = self.bm25.retrieve(self._tokenize(query), k=n, show_progress=False)
        return self.ids[rows[0][scores[0] > 0]].tolist()

    def semantic(self, query: str, n: int = 100) -> list[int]:
        """Products whose text is closest in meaning, best first."""
        scores = self.vectors @ self.encode(query)
        return self.ids[np.argsort(-scores, kind="stable")[:n]].tolist()

    def hybrid(self, query: str, n: int = 100) -> list[int]:
        """Both searches combined, best first."""
        return reciprocal_rank_fusion([self.keyword(query, n), self.semantic(query, n)])[:n]

    def one_per_product(self, ranking: Sequence[int]) -> list[int]:
        """Keep only the best-ranked colour of every product, so that one T-shirt
        in 10 colours does not fill the whole page."""
        seen, kept = set(), []
        for article in ranking:
            product = self.product_of[article]
            if product not in seen:
                seen.add(product)
                kept.append(article)
        return kept