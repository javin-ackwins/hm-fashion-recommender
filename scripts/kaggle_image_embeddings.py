# H&M product image embeddings with CLIP.
# Run on Kaggle: competition notebook, Accelerator = GPU, Internet = On.
# Best run with "Save Version" -> "Save & Run All (Commit)" so it keeps going in the background.

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
MODEL_NAME = "openai/clip-vit-base-patch32"
LIMIT = None          # set to e.g. 2000 for a quick speed test; None = all photos
BATCH_SIZE = 256
NUM_WORKERS = min(4, os.cpu_count() or 1)

# CLIP's own image preparation: resize, centre-crop to 224x224, normalise colours
PREPARE = T.Compose([
    T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])


def find_competition_dir() -> Path:
    """Find the folder that holds articles.csv (Kaggle's folder layout can vary)."""
    for first in INPUT.iterdir():
        for candidate in [first, *[d for d in first.iterdir() if d.is_dir()]]:
            if (candidate / "articles.csv").exists():
                return candidate
    raise FileNotFoundError("articles.csv not found. Is the competition data attached?")


class ProductImages(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i])
        img.draft("RGB", (448, 448))          # decode the JPEG at a smaller size: much faster
        return PREPARE(img.convert("RGB"))


# 1. Which products have a photo?
root = find_competition_dir()
articles = pd.read_csv(root / "articles.csv", dtype={"article_id": str}, usecols=["article_id"])
articles["path"] = [str(root / "images" / a[:3] / f"{a}.jpg") for a in articles["article_id"]]
articles["has_image"] = [os.path.exists(p) for p in articles["path"]]
with_image = articles[articles["has_image"]].reset_index(drop=True)
if LIMIT:
    with_image = with_image.head(LIMIT)
print(f"Data folder: {root}")
print(f"{len(articles):,} products, {articles['has_image'].sum():,} with a photo; "
      f"encoding {len(with_image):,}", flush=True)

# 2. Load CLIP on the GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
model = CLIPModel.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(device).eval()
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""),
      flush=True)

# 3. Encode every photo, in batches
loader = DataLoader(ProductImages(list(with_image["path"])), batch_size=BATCH_SIZE,
                    num_workers=NUM_WORKERS, pin_memory=(device == "cuda"))
chunks = []
start = time.time()
with torch.no_grad():
    for b, pixels in enumerate(loader, start=1):
        out = model.get_image_features(pixel_values=pixels.to(device, dtype))
        feats = out if torch.is_tensor(out) else out.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True)     # length 1, like the text vectors
        chunks.append(feats.float().cpu().numpy())
        if b % 20 == 0 or b == len(loader):
            done = min(b * BATCH_SIZE, len(with_image))
            speed = done / (time.time() - start)
            left = (len(with_image) - done) / speed / 60
            print(f"  {done:,}/{len(with_image):,} photos | {speed:.0f} photos/s | "
                  f"about {left:.0f} min left", flush=True)
del loader                                                   # shut the reader processes down
vectors = np.concatenate(chunks)
print(f"Encoded {len(vectors):,} photos in {(time.time() - start) / 60:.1f} min. "
      f"Shape: {vectors.shape}", flush=True)

# 4. Save in the same format as the text embeddings
out_path = OUTPUT / "article_image_embeddings.npz"
np.savez(out_path,
         article_id=with_image["article_id"].astype(np.int32).to_numpy(),
         embedding=vectors.astype(np.float16))
print(f"Saved to {out_path} ({out_path.stat().st_size / 1e6:.0f} MB). DONE.", flush=True)