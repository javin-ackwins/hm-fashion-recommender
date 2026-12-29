import numpy as np
import polars as pl

from recsys_hm.embeddings import build_article_text, load_embeddings, most_similar, save_embeddings


def make_articles():
    return pl.DataFrame({
        "article_id": [1, 2],
        "prod_name": ["Strap top", "Denim jacket"],
        "product_type_name": ["Vest top", "Jacket"],
        "product_group_name": ["Garment Upper body", "Garment Upper body"],
        "perceived_colour_master_name": ["Black", "Blue"],
        "colour_group_name": ["Black", "Light Blue"],
        "graphical_appearance_name": ["Solid", "Denim"],
        "index_group_name": ["Ladieswear", "Divided"],
        "section_name": ["Womens Everyday Basics", "Divided Collection"],
        "garment_group_name": ["Jersey Basic", "Outdoor"],
        "detail_desc": ["Jersey top with narrow shoulder straps.", None],
    })


def test_article_text_contains_the_key_facts():
    text = build_article_text(make_articles())["text"].to_list()
    assert text[0].startswith("Strap top. Vest top")
    assert "Colour: Black" in text[0] and "narrow shoulder straps" in text[0]


def test_missing_description_does_not_break_the_text():
    text = build_article_text(make_articles())["text"].to_list()
    assert text[1].startswith("Denim jacket") and text[1].endswith("Outdoor.")


def test_save_and_load_round_trip(tmp_path):
    ids = np.array([1, 2, 3])
    vectors = np.eye(3, dtype=np.float32)
    save_embeddings(tmp_path / "emb.npz", ids, vectors)
    loaded_ids, loaded_vectors = load_embeddings(tmp_path / "emb.npz")
    assert loaded_ids.tolist() == [1, 2, 3]
    assert np.allclose(loaded_vectors, vectors)


def test_most_similar_finds_the_closest_vector():
    ids = np.array([10, 20, 30])
    vectors = np.array([[1.0, 0.0], [0.9, 0.436], [0.0, 1.0]], dtype=np.float32)
    result = most_similar(10, ids, vectors, n=2)
    assert [article for article, _ in result] == [20, 30]