"""Does the fast one-customer version give the same answers as the big batch version?

Usage (from the repo root):
    uv run python scripts/check_serving.py
"""

import time

import numpy as np

from recsys_hm.data import load_articles, load_customers, load_transactions
from recsys_hm.ranking import recommend_ranked
from recsys_hm.serving import Recommender

start = time.time()
rec = Recommender()
print(f"Recommender loaded in {time.time() - start:.1f}s")

rng = np.random.default_rng(0)
customers = rng.choice(rec.customer_ids, 300, replace=False).tolist()

rec.recommend(customers[0])                              # the first call is slower, so don't time it
seconds, fast = [], {}
for c in customers:
    start = time.time()
    fast[c] = [r["article_id"] for r in rec.recommend(c)]
    seconds.append(time.time() - start)
ms = 1000 * np.array(seconds)
print(f"Time per customer: median {np.median(ms):.0f} ms, p95 {np.percentile(ms, 95):.0f} ms")

print("Running the batch version...")
batch = recommend_ranked(rec.model, load_transactions(), load_articles(), load_customers(), customers,
                         *rec.embeddings["sim_text"], embeddings=rec.embeddings)
same = sum(fast[c] == batch[c] for c in customers)
print(f"Identical top 12: {same} of {len(customers)} customers\n")

active = [c for c in customers if rec.own_purchases(c).height >= 5][:2]
for c in active:
    print(f"Customer {c}")
    for r in rec.recommend(c, k=6):
        print(f"   {rec.names[r['article_id']][:28]:<30}{r['why']}")