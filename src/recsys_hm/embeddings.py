"""Product embeddings: turning each article into a vector of numbers.

Similar products get similar vectors, so we can find look-alikes and
recommend brand-new products that nobody has bought yet.
"""

from pathlib import Path

import numpy as np
import polars as pl


def build_article_text(articles: pl.DataFrame) -> pl.DataFrame:
    """One descriptive text per article, used as input for the text model.

    Example: "Strap top. Vest top, Garment Upper body. Colour: Black (Black), Solid.
    Category: Ladieswear, Womens Everyday Basics, Jersey Basic. Jersey top with ..."
    """
    def col(name: str) -> pl.Expr:
        return pl.col(name).cast(pl.Utf8).fill_null("")

    text = pl.concat_str([
        col("prod_name"), pl.lit(". "),
        col("product_type_name"), pl.lit(", "), col("product_group_name"), pl.lit(". "),
        pl.lit("Colour: "), col("perceived_colour_master_name"),
        pl.lit(" ("), col("colour_group_name"), pl.lit("), "),
        col("graphical_appearance_name"), pl.lit(". "),
        pl.lit("Category: "), col("index_group_name"), pl.lit(", "),
        col("section_name"), pl.lit(", "), col("garment_group_name"), pl.lit(". "),
        col("detail_desc"),
    ])
    return articles.select("article_id", text.str.strip_chars().alias("text"))


def save_embeddings(path: Path, article_ids: np.ndarray, vectors: np.ndarray) -> None:
    """Save ids and vectors together in one .npz file (vectors as float16 to halve the size)."""
    np.savez(path, article_id=article_ids, embedding=vectors.astype(np.float16))


def load_embeddings(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (article_ids, vectors). Vectors come back as float32, one row per article."""
    data = np.load(path)
    return data["article_id"], data["embedding"].astype(np.float32)


def most_similar(
    article_id: int, article_ids: np.ndarray, vectors: np.ndarray, n: int = 5
) -> list[tuple[int, float]]:
    """The n articles whose vectors are closest to this one's (cosine similarity).

    Vectors are normalised to length 1, so the dot product equals cosine
    similarity: 1.0 = pointing the same way (very similar), 0 = unrelated.
    """
    row = int(np.flatnonzero(article_ids == article_id)[0])
    scores = vectors @ vectors[row]
    scores[row] = -np.inf                      # don't return the article itself
    best = np.argpartition(-scores, n)[:n]
    best = best[np.argsort(-scores[best])]
    return [(int(article_ids[i]), float(scores[i])) for i in best]