"""Draw & Learn game: children draw the word they are given, the AI guesses live.

Week 3 game layer (Aurora). One small web server:
  GET  /                 the game page (game/index.html)
  GET  /api/words        word list for a game (easy words by default)
  POST /api/guess        {"points": [[x, y, end_of_stroke], ...], "mode": "easy"|"all"} -> top-3 guesses
                         (easy: the AI only chooses among the 88 easy words + scribble classes)
  POST /api/judge        same + "target": the verdict for "Finish drawing" (see judge())
  POST /api/score        {"name": ..., "score": ...} -> saves to the class leaderboard
  GET  /api/leaderboard  top scores
  GET  /stats            live HPC panel: players, guesses/s, response time vs the 200 ms deadline
  GET  /api/stats        the numbers behind it

The recognition step is the same as the benchmark's (dal_common.preprocess + the
trained CNN), so what the children play with is what we measure.

  python game_server.py                       # http://localhost:8000
  python game_server.py --host 0.0.0.0        # let phones/laptops on the same Wi-Fi join
  python game_server.py --device cuda

Only the Python standard library + the project's torch/opencv/numpy are needed.
"""
import argparse
import csv
import json
import random
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from dal_common import MODELS, PREPROCESS_METHODS, RESULTS, ROOT, default_model, load_model, preprocess

GAME_DIR = ROOT / "game"

# Common, easy-to-draw words for primary-school children, with Indonesian hints.
EASY_WORDS = {
    "airplane": "pesawat", "apple": "apel", "banana": "pisang", "bear": "beruang", "bee": "lebah",
    "bicycle": "sepeda", "bird": "burung", "book": "buku", "bridge": "jembatan", "bus": "bus",
    "butterfly": "kupu-kupu", "cake": "kue", "candle": "lilin", "car": "mobil", "carrot": "wortel",
    "cat": "kucing", "chair": "kursi", "circle": "lingkaran", "clock": "jam", "cloud": "awan",
    "cow": "sapi", "crab": "kepiting", "crown": "mahkota", "cup": "cangkir", "dog": "anjing",
    "donut": "donat", "door": "pintu", "duck": "bebek", "ear": "telinga", "elephant": "gajah",
    "eye": "mata", "fish": "ikan", "flower": "bunga", "fork": "garpu", "frog": "katak",
    "giraffe": "jerapah", "grapes": "anggur", "guitar": "gitar", "hamburger": "hamburger",
    "hand": "tangan", "hat": "topi", "house": "rumah", "ice cream": "es krim", "key": "kunci",
    "ladder": "tangga", "leaf": "daun", "lion": "singa", "lollipop": "permen lolipop",
    "moon": "bulan", "mountain": "gunung", "mouse": "tikus", "mushroom": "jamur",
    "octopus": "gurita", "owl": "burung hantu", "pear": "pir", "pencil": "pensil",
    "penguin": "penguin", "pig": "babi", "pizza": "piza", "rabbit": "kelinci",
    "rainbow": "pelangi", "sailboat": "perahu layar", "scissors": "gunting", "sheep": "domba",
    "shoe": "sepatu", "smiley face": "wajah senyum", "snail": "siput", "snake": "ular",
    "snowman": "manusia salju", "sock": "kaus kaki", "spider": "laba-laba", "spoon": "sendok",
    "star": "bintang", "strawberry": "stroberi", "sun": "matahari", "table": "meja",
    "tent": "tenda", "tooth": "gigi", "train": "kereta", "tree": "pohon",
    "triangle": "segitiga", "truck": "truk", "t-shirt": "kaos", "umbrella": "payung",
    "watermelon": "semangka", "whale": "paus", "wheel": "roda", "zebra": "zebra",
}


# Quick, Draw! categories that are just scribbles. They are never given as a word to draw,
# but the AI may always answer them, so a random scribble is recognised as a scribble
# instead of being forced into one of the game's words. ("line" is not used: long drawings
# such as snakes and pencils were being taken for lines.)
DECOYS = ("squiggle", "zigzag")

# How a finished drawing is judged ("Finish drawing"). One place, used by the game page
# (through /api/judge) and by game_words.py, which measures every word with these rules.
#   correct : the AI's top guess, at least MIN_P sure              -> full points
#   close   : the AI's 2nd guess, at least MIN_P sure              -> CLOSE_POINTS of the points
#   almost  : the AI's 2nd/3rd guess, at least ALMOST_P sure       -> wrong, but encouraging
#   scribble: the top guess is a scribble class, SCRIBBLE_P sure   -> wrong
#   wrong   : anything else
MIN_P = 0.15
SCRIBBLE_P = 0.5
ALMOST_P = 0.08
CLOSE_POINTS = 0.6
WORD_LIST = GAME_DIR / "word_list.json"      # written by game_words.py: the easy words the model knows well


def judge(ranked, target, decoys):
    """ranked: [(word, p), ...] best first. Returns (verdict, rank of target or None, p of target)."""
    words = [w for w, _ in ranked]
    if not ranked:
        return "wrong", None, 0.0
    if ranked[0][0] in decoys and ranked[0][1] >= SCRIBBLE_P:
        return "scribble", (words.index(target) if target in words else None), 0.0
    if target not in words:
        return "wrong", None, 0.0
    rank = words.index(target)
    p = ranked[rank][1]
    if rank == 0 and p >= MIN_P:
        return "correct", rank, p
    if rank == 1 and p >= MIN_P:
        return "close", rank, p
    if rank < 3 and p >= ALMOST_P:
        return "almost", rank, p
    return "wrong", rank, p


class Stats:
    """Live numbers for the HPC panel (/stats): the last 60 s of guesses.

    server_ms = waiting for the model (other players' guesses) + render + CNN, measured here.
    rtt_ms    = the full round trip measured in each player's browser (sent with the next
                request), the same latency the classroom benchmark measures against 200 ms.
    """
    WINDOW = 10.0          # seconds used for the headline numbers
    HISTORY = 60           # seconds kept for the charts

    def __init__(self, info):
        self.lock = threading.Lock()
        self.events = deque()          # (t, server_ms, wait_ms, render_ms, cnn_ms)
        self.rtts = deque()            # (t, rtt_ms)
        self.players = {}              # player id -> last seen
        self.total = 0
        self.started = time.time()
        self.info = info

    def record(self, player, wait_ms, render_ms, cnn_ms, rtt_ms=None):
        now = time.time()
        with self.lock:
            self.events.append((now, wait_ms + render_ms + cnn_ms, wait_ms, render_ms, cnn_ms))
            if rtt_ms is not None and 0 < rtt_ms < 60000:
                self.rtts.append((now, float(rtt_ms)))
            if player:
                self.players[str(player)[:40]] = now
            self.total += 1
            self._trim(now)

    def _trim(self, now):
        for q in (self.events, self.rtts):
            while q and q[0][0] < now - self.HISTORY:
                q.popleft()
        for k in [k for k, t in self.players.items() if t < now - self.WINDOW]:
            del self.players[k]

    def snapshot(self):
        now = time.time()
        pct = lambda v, q: round(float(np.percentile(v, q)), 1) if len(v) else None
        with self.lock:
            self._trim(now)
            recent = [e for e in self.events if e[0] >= now - self.WINDOW]
            rtt = [r for t, r in self.rtts if t >= now - self.WINDOW]
            series = []
            for k in range(self.HISTORY, 0, -1):           # one point per second, oldest first
                lo, hi = now - k, now - k + 1
                sec = [r for t, r in self.rtts if lo <= t < hi]
                series.append({"t": round(hi - now), "gps": sum(1 for e in self.events if lo <= e[0] < hi),
                               "rtt_p95": pct(sec, 95)})
            mean = lambda i: round(float(np.mean([e[i] for e in recent])), 2) if recent else None
            return {
                "players": len(self.players), "total": self.total, "uptime_s": round(now - self.started),
                "gps": round(len(recent) / self.WINDOW, 1),
                "rtt_p50": pct(rtt, 50), "rtt_p95": pct(rtt, 95),
                "within_200": round(100 * float(np.mean([r <= 200 for r in rtt])), 1) if rtt else None,
                "server_p95": pct([e[1] for e in recent], 95),
                "wait_ms": mean(2), "render_ms": mean(3), "cnn_ms": mean(4),
                "series": series, "window_s": self.WINDOW, "info": self.info,
            }


class Recognizer:
    """The trained CNN behind a lock (the game needs one model, not the benchmark's workers)."""

    def __init__(self, model_path, device, method, normalize, log_path=None):
        import torch
        torch.set_num_threads(1)
        self.torch = torch
        self.model, self.categories = load_model(model_path, device)
        self.device, self.method, self.normalize = device, method, normalize
        self.lock = threading.Lock()          # the model: one guess at a time
        self.log_lock = threading.Lock()
        self.log_path = None
        for _ in range(5):                                                   # warm-up, not logged
            self.guess(np.array([[0, 0, 0], [10, 10, 1]], dtype=np.int32))
        self.log_path = log_path
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            if not Path(log_path).exists():
                with open(log_path, "w", newline="") as f:
                    csv.writer(f).writerow(["time", "target", "points", "top1", "render_ms", "cnn_ms"])

    def rank(self, points, allowed=None, timings=None):
        """All allowed words with probabilities, best first, plus timings (ms).
        timings: optional dict; gets wait_ms, the time spent waiting for the model."""
        t0 = time.perf_counter()
        x = preprocess(points, self.method, self.normalize)
        t1 = time.perf_counter()
        if x is None:
            return [], 0.0, 0.0
        self.lock.acquire()
        t_in = time.perf_counter()
        if timings is not None:
            timings["wait_ms"] = (t_in - t1) * 1000
        try:
            with self.torch.inference_mode():
                logits = self.model(self.torch.from_numpy(x).to(self.device)).float()[0]
                idx = allowed if allowed is not None else self.torch.arange(len(self.categories))
                probs, order = self.torch.softmax(logits[idx], dim=0).sort(descending=True)
                ranked = [(self.categories[int(idx[i])], float(p)) for p, i in zip(probs.tolist(), order.tolist())]
        finally:
            self.lock.release()
        t2 = time.perf_counter()
        return ranked, (t1 - t0) * 1000, (t2 - t_in) * 1000

    def guess(self, points, target=None, allowed=None, timings=None):
        """Top-3 guesses. allowed: optional index tensor; the AI then only guesses among those words."""
        ranked, render_ms, cnn_ms = self.rank(points, allowed, timings)
        if not ranked:
            return {"guesses": [], "render_ms": 0.0, "cnn_ms": 0.0}
        guesses = [{"word": w, "p": round(p, 3)} for w, p in ranked[:3]]
        out = {"guesses": guesses, "render_ms": round(render_ms, 2), "cnn_ms": round(cnn_ms, 2)}
        if self.log_path:
            with self.log_lock, open(self.log_path, "a", newline="") as f:
                csv.writer(f).writerow([round(time.time(), 3), target or "", len(points), guesses[0]["word"],
                                        out["render_ms"], out["cnn_ms"]])
        return out


class Leaderboard:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.scores = json.loads(self.path.read_text()) if self.path.exists() else []

    def add(self, name, score):
        name = "".join(ch for ch in str(name) if ch.isprintable()).strip()[:20] or "Player"
        score = max(0, min(int(score), 100000))
        with self.lock:
            self.scores.append({"name": name, "score": score, "time": int(time.time())})
            self.scores.sort(key=lambda s: -s["score"])
            del self.scores[200:]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.scores, indent=1))
            return next(i for i, s in enumerate(self.scores) if s["name"] == name and s["score"] == score) + 1

    def top(self, n=10):
        with self.lock:
            return self.scores[:n]


def make_handler(rec, board, words_easy, stats):
    import torch
    decoys = [w for w in DECOYS if w in rec.categories]
    easy_idx = torch.tensor([rec.categories.index(w) for w in list(words_easy) + decoys])
    targets_all = [w for w in rec.categories if w not in decoys]
    static = {"/": ("index.html", "text/html; charset=utf-8"), "/stats": ("stats.html", "text/html; charset=utf-8")}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):      # keep the console quiet
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > 2_000_000:
                raise ValueError("request too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in static:
                name, ctype = static[path]
                body = (GAME_DIR / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/words":
                mode = "all" if "mode=all" in self.path else "easy"
                pool = targets_all if mode == "all" else words_easy
                self._json({"mode": mode, "decoys": decoys,
                            "words": [{"word": w, "hint": EASY_WORDS.get(w, "")} for w in pool]})
            elif path == "/api/stats":
                self._json(stats.snapshot())
            elif path == "/api/leaderboard":
                self._json({"scores": board.top()})
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                data = self._body()
                if self.path == "/api/guess":
                    pts = np.asarray(data.get("points", []), dtype=np.float64).reshape(-1, 3)[:5000]
                    # Easy mode: the AI only guesses among the easy words, like a word-list game.
                    allowed = easy_idx if data.get("mode") == "easy" else None
                    tm = {}
                    out = rec.guess(np.round(pts).astype(np.int32), data.get("target"), allowed, tm)
                    stats.record(data.get("player"), tm.get("wait_ms", 0.0), out["render_ms"], out["cnn_ms"],
                                 data.get("rtt_ms"))
                    self._json(out)
                elif self.path == "/api/judge":
                    pts = np.asarray(data.get("points", []), dtype=np.float64).reshape(-1, 3)[:5000]
                    allowed = easy_idx if data.get("mode") == "easy" else None
                    tm = {}
                    ranked, render_ms, cnn_ms = rec.rank(np.round(pts).astype(np.int32), allowed, tm)
                    stats.record(data.get("player"), tm.get("wait_ms", 0.0), render_ms, cnn_ms, data.get("rtt_ms"))
                    verdict, rank, p = judge(ranked, data.get("target"), decoys)
                    self._json({"verdict": verdict, "rank": rank, "p": round(p, 3),
                                "render_ms": round(render_ms, 2), "cnn_ms": round(cnn_ms, 2),
                                "guesses": [{"word": w, "p": round(q, 3)} for w, q in ranked[:3]],
                                "close_points": CLOSE_POINTS})
                elif self.path == "/api/score":
                    self._json({"rank": board.add(data.get("name"), data.get("score", 0)), "scores": board.top()})
                else:
                    self.send_error(404)
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                self._json({"error": str(e)}, 400)

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=default_model())
    p.add_argument("--device", default="cpu")
    p.add_argument("--preprocess", choices=PREPROCESS_METHODS, default="matched")
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets other devices on the network join")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log", default=str(RESULTS / "game_guesses.csv"),
                   help="CSV of every live guess (timings for the report); '' to turn off")
    a = p.parse_args()

    rec = Recognizer(a.model, a.device, a.preprocess, not a.no_normalize, a.log or None)
    words_easy = [w for w in EASY_WORDS if w in rec.categories] or list(rec.categories)
    if WORD_LIST.exists():                        # keep only the words the model recognises well
        keep = set(json.loads(WORD_LIST.read_text())["words"])
        words_easy = [w for w in words_easy if w in keep] or words_easy
    board = Leaderboard(RESULTS / "leaderboard.json")
    stats = Stats({"device": a.device, "preprocess": a.preprocess, "model": Path(a.model).name,
                   "server": "1 model, one guess at a time (B0-style)"})
    server = ThreadingHTTPServer((a.host, a.port), make_handler(rec, board, words_easy, stats))
    print(f"Draw & Learn: {len(rec.categories)} words in the model, {len(words_easy)} easy words.", flush=True)
    host = 'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host
    print(f"Open http://{host}:{a.port}  (live HPC panel: http://{host}:{a.port}/stats)  Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
