"""Where does the time go when several people use the API at once?

    uv run python scripts/diagnose_load.py
"""

import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HOST = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
WORDS = ["dress", "jeans", "jacket", "sweater", "skirt", "coat", "shirt", "cardigan", "boots", "hoodie"]


def call(path: str) -> tuple[float, float, dict]:
    """(time we waited, time the API says it needed, answer), both in ms"""
    start = time.perf_counter()
    with urllib.request.urlopen(HOST + path, timeout=120) as response:
        answer, inside = json.load(response), float(response.headers["X-Time-Ms"])
    return 1000 * (time.perf_counter() - start), inside, answer


def recommend() -> tuple[float, float, dict]:
    return call(f"/recommend/{random.randrange(1_371_980)}")


def search() -> tuple[float, float, dict]:
    return call("/search?q=" + urllib.parse.quote(f"{random.choice(WORDS)} number {random.randrange(10**6)}"))


def containers() -> str:
    """CPU and memory of every container, right now (100% CPU = one full core)."""
    if not shutil.which("docker"):
        return ""
    result = subprocess.run(["docker", "stats", "--no-stream", "--format",
                             "{{.Name}}: CPU {{.CPUPerc}}, memory {{.MemUsage}}"], capture_output=True, text=True)
    return "\n".join("        " + line for line in result.stdout.splitlines())


def disk_reads() -> int:
    """How many times Linux had to fetch memory from the (slow) disk since it started."""
    with open("/proc/vmstat") as file:
        counters = dict(line.split() for line in file)
    return int(counters["pgmajfault"])


def measure(title: str, job, at_once: int, total: int, background=None) -> None:
    stop, snapshot, reads = threading.Event(), [], disk_reads()
    helpers = []
    if background:
        def keep_busy():
            while not stop.is_set():
                background()
        helpers = [threading.Thread(target=keep_busy, daemon=True) for _ in range(2)]
    watcher = threading.Thread(target=lambda: snapshot.append(containers()), daemon=True)
    for t in [*helpers, watcher]:
        t.start()
    with ThreadPoolExecutor(at_once) as pool:
        results = list(pool.map(lambda _: job(), range(total)))
    stop.set()
    watcher.join()
    waited, inside = (sorted(r[i] for r in results) for i in (0, 1))
    print(f"{title}\n     waited: median {statistics.median(waited):6.0f} ms, p95 {waited[int(.95 * total)]:6.0f} ms"
          f"   |   inside the API: median {statistics.median(inside):6.0f} ms"
          f"\n     memory fetched from disk: {disk_reads() - reads:,} times")
    print(snapshot[0])


print(f"CPU threads: {os.cpu_count()}")
print(subprocess.run(["free", "-h"], capture_output=True, text=True).stdout)
print("Programs using the most memory:")
top = subprocess.run(["ps", "-eo", "rss,args", "--sort=-rss"], capture_output=True, text=True).stdout
for line in top.splitlines()[1:8]:
    size, name = line.split(maxsplit=1)
    print(f"   {int(size) / 1e6:5.1f} GB  {name[:95]}")
print()
print("Waiting until the API and the LLM are ready...")
for _ in range(60):
    try:
        if search()[2]["mode"] == "smart":
            break
    except OSError:                # the API is still starting
        pass
    time.sleep(3)
recommend()
measure("1. Recommend, one at a time", recommend, 1, 60)
measure("2. Recommend, 10 at once", recommend, 10, 200)
measure("3. Recommend, one at a time, while 2 people search", recommend, 1, 60, background=search)
measure("4. Search, one at a time", search, 1, 10)
measure("5. Recommend again, one at a time", recommend, 1, 60)