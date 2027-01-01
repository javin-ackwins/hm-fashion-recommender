"""Who slows down the recommendations: the LLM, or our own search code?

    uv run python scripts/find_blocker.py
"""

import random
import statistics
import subprocess
import threading
import time
import urllib.parse
import urllib.request

HOST = "http://localhost:8000"
ASK_LLM = """
import json, urllib.request
while True:
    body = json.dumps({"model": "qwen2.5:3b", "prompt": "List ten colours", "stream": False, "keep_alive": -1,
                       "options": {"num_ctx": 2048, "num_predict": 60}}).encode()
    urllib.request.urlopen("http://ollama:11434/api/generate", body).read()
"""


def get(path: str) -> None:
    urllib.request.urlopen(HOST + path, timeout=60).read()


def pure_python() -> float:
    """A fixed piece of work that uses neither the API nor Docker. Only the computer's own speed counts."""
    start = time.perf_counter()
    sum(i * i for i in range(300_000))
    return 1000 * (time.perf_counter() - start)


def recommend() -> float:
    start = time.perf_counter()
    get(f"/recommend/{random.randrange(1_371_980)}")
    return 1000 * (time.perf_counter() - start)


def measure(title: str) -> None:
    plain, recs = [pure_python() for _ in range(60)], [recommend() for _ in range(60)]
    print(f"{title:<46} plain Python {statistics.median(plain):5.0f} ms   |   "
          f"recommend: median {statistics.median(recs):5.0f} ms, p95 {sorted(recs)[56]:5.0f} ms", flush=True)


def search_forever(stop: threading.Event) -> None:
    while not stop.is_set():
        get("/search?q=" + urllib.parse.quote(f"red dress number {random.randrange(10**6)}"))


def while_searching(title: str) -> None:
    stop = threading.Event()
    threads = [threading.Thread(target=search_forever, args=(stop,)) for _ in range(2)]
    for t in threads:
        t.start()
    measure(title)
    stop.set()
    for t in threads:
        t.join()


def compose(*command: str) -> None:
    subprocess.run(["docker", "compose", *command], check=True, capture_output=True)


recommend()
measure("A. Nothing else running")

name = f"hm-llm-{random.randrange(10**6)}"
llm = subprocess.Popen(["docker", "compose", "run", "--rm", "--no-deps", "--name", name, "-T",
                        "--entrypoint", "python", "api", "-c", ASK_LLM],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(8)
measure("B. LLM busy, nobody uses our search")
subprocess.run(["docker", "kill", name], capture_output=True)
llm.wait()

compose("stop", "ollama")
while_searching("C. 2 people search, LLM switched off")
compose("start", "ollama")
print("(starting the LLM again...)")
time.sleep(5)
subprocess.run(["docker", "compose", "exec", "-T", "ollama", "ollama", "run", "qwen2.5:3b", "hi"], capture_output=True)
while_searching("D. 2 people search, LLM on")