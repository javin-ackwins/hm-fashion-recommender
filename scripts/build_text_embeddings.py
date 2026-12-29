"""Turn every product's text description into an embedding (a vector of numbers).

Usage (from the repo root):
    uv run python scripts/build_text_embeddings.py
"""

import argparse
import time
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

from recsys_hm.data import DATA_DIR, load_articles
from recsys_hm.embeddings import build_article_text, save_embeddings


def main(model_name: str, batch_size: int, out: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    texts = build_article_text(load_articles())
    print(f"{texts.height:,} articles. Example text:\n  {texts['text'][0]}\n")

    model = SentenceTransformer(model_name, device=device)
    start = time.time()
    vectors = model.encode(
        texts["text"].to_list(),
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,     # length 1, so dot product = cosine similarity
        convert_to_numpy=True,
    )
    print(f"Encoded in {time.time() - start:.0f}s. Shape: {vectors.shape}")

    save_embeddings(out, texts["article_id"].to_numpy(), vectors)
    print(f"Saved to {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "article_text_embeddings.npz")
    args = parser.parse_args()
    main(args.model, args.batch_size, args.out)