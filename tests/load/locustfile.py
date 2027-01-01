"""Load test: many visitors use the shop at the same time.

    uv run locust -f tests/load/locustfile.py --headless -u 50 -r 10 -t 1m --host http://localhost:8000

-u = how many visitors, -r = how many new ones arrive per second, -t = how long
"""

import random

from locust import HttpUser, between, task

ITEMS = ["dress", "jeans", "jacket", "sweater", "t-shirt", "skirt", "coat", "boots", "shirt", "cardigan"]
COLOURS = ["black", "white", "blue", "red", "green", "pink", "grey", "beige"]
ENDINGS = ["", "for women", "for men", "for kids", "without buttons", "but not wool", "for winter", "for a party"]


class Visitor(HttpUser):
    wait_time = between(1, 3)                       # a person looks around between two clicks

    def on_start(self):
        self.seen = [108775015]

    @task(6)
    def home_page(self):
        answer = self.client.get(f"/recommend/{random.randrange(1_371_980)}", name="/recommend")
        if answer.ok:
            self.seen = [p["article_id"] for p in answer.json()["products"]]

    @task(3)
    def product_page(self):
        self.client.get(f"/similar/{random.choice(self.seen)}", name="/similar")

    @task(1)
    def search(self):
        query = f"{random.choice(COLOURS)} {random.choice(ITEMS)} {random.choice(ENDINGS)}"
        with self.client.get("/search", params={"q": query}, name="/search", catch_response=True) as answer:
            if answer.ok:                           # report smart and basic answers separately
                answer.request_meta["name"] = f"/search ({answer.json()['mode']})"