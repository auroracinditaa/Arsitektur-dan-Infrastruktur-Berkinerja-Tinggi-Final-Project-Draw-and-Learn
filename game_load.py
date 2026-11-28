"""Virtual class for the demo: N simulated children playing the game at the same time.

Each child replays real Quick, Draw! test drawings stroke by stroke (300 px/s, 0.25 s
between strokes, 1 s between drawings, like classroom_bench.py) and asks the running game
server for a guess every 200 ms, reporting its round-trip time. Open the live HPC panel
(http://localhost:8000/stats) next to it and watch players, guesses/s and the response
time change as the class grows.

  python game_server.py                                  # terminal 1
  python game_load.py --children 30                      # terminal 2
  python game_load.py --children 5,15,30,60 --step 20    # grow the class every 20 s

This is a demo tool. The measurements for the report come from classroom_bench.py.
"""
import argparse
import http.client
import json
import threading
import time
from urllib.parse import urlparse

import numpy as np

from dal_common import SKETCH_DIR, load_sketch_split, reveal_times, strokes3_to_points


def load_drawings(per_word, seed):
    rng = np.random.default_rng(seed)
    files = sorted(SKETCH_DIR.glob("*.npz"))
    if not files:
        raise SystemExit(f"No stroke files in {SKETCH_DIR}. Run: python download_data.py --what sketch --categories game")
    pool = []
    for f in files:
        if f.stem in ("squiggle", "zigzag", "line"):
            continue
        test = load_sketch_split(f.stem, "test")
        for j in rng.choice(len(test), size=min(per_word, len(test)), replace=False):
            pool.append((f.stem, strokes3_to_points(test[j])))
    return pool


def child(cid, url, pool, stop, a, counters):
    rng = np.random.default_rng([a.seed, cid])
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=10)
    player, rtt = f"virtual-{cid}", None
    time.sleep(rng.uniform(0, a.interval))
    while not stop.is_set():
        word, pts = pool[rng.integers(len(pool))]
        times = reveal_times(pts, a.speed, a.pen_up_pause)
        t0 = time.perf_counter()
        while not stop.is_set():
            elapsed = time.perf_counter() - t0
            n = int(np.searchsorted(times, elapsed, side="right"))
            body = json.dumps({"points": pts[:max(n, 1)].tolist(), "target": word, "mode": "all",
                               "player": player, "rtt_ms": rtt})
            t = time.perf_counter()
            try:
                conn.request("POST", "/api/guess", body, {"Content-Type": "application/json"})
                conn.getresponse().read()
                rtt = round((time.perf_counter() - t) * 1000, 1)
                counters[cid] += 1
            except (OSError, http.client.HTTPException):
                conn.close()
                conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=10)
                rtt = None
            if n >= len(pts):
                break
            time.sleep(max(0.0, a.interval - (time.perf_counter() - t)))
        stop.wait(a.pause_between)
    conn.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--children", default="30", help="class size, or a list to grow the class: 5,15,30")
    p.add_argument("--step", type=float, default=20.0, help="seconds per class size when a list is given")
    p.add_argument("--duration", type=float, default=0, help="seconds to run (0 = until Ctrl+C, or end of the list)")
    p.add_argument("--interval", type=float, default=0.2)
    p.add_argument("--speed", type=float, default=300.0)
    p.add_argument("--pen-up-pause", type=float, default=0.25)
    p.add_argument("--pause-between", type=float, default=1.0)
    p.add_argument("--per-word", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    sizes = [int(c) for c in a.children.split(",")]
    pool = load_drawings(a.per_word, a.seed)
    print(f"{len(pool)} replay drawings from {SKETCH_DIR}. Live panel: {a.url}/stats")
    counters, stops, threads = [0] * max(sizes), [], []
    started = time.time()
    try:
        for k, n in enumerate(sizes):
            while len(threads) < n:                       # add children
                cid = len(threads)
                stops.append(threading.Event())
                th = threading.Thread(target=child, args=(cid, a.url, pool, stops[cid], a, counters), daemon=True)
                th.start()
                threads.append(th)
            while len(threads) > n:                       # remove children
                stops.pop().set()
                threads.pop()
            print(f"{time.strftime('%H:%M:%S')}  class size {n}")
            last = len(sizes) == 1 and not a.duration
            end = time.time() + (a.duration if len(sizes) == 1 and a.duration else a.step)
            while last or time.time() < end:
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    for s in stops:
        s.set()
    print(f"done: {sum(counters):,} guesses in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
