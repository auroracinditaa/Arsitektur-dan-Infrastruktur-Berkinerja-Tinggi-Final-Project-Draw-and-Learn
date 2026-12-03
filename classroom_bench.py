"""Classroom simulator + recognition server + latency logging.

The simulator replays real Quick, Draw! test drawings stroke by stroke as N
children drawing at once. Each child asks for a guess every 200 ms with the
strokes drawn so far. Request times come from a fixed seed, so every
configuration receives exactly the same requests at the same moments.

The server renders the strokes to a 28x28 image and runs the CNN, one guess at a
time per worker process (--preprocess upstream uses the existing app's path).
Every guess is time-stamped:

  t_sent   simulator puts the request in the queue
  t_start  a server worker takes it and starts rendering
  t_render rendering + preprocessing done, CNN starts
  t_cnn    CNN done (torch.cuda.synchronize() first on GPU)
  t_recv   simulator receives the answer

  queue = t_start - t_sent, render = t_render - t_start,
  cnn = t_cnn - t_render, return = t_recv - t_cnn, latency = t_recv - t_sent

B0 baseline (Dwi runs this):
  python classroom_bench.py --config B0 --children 1,5,10,20,30,45,60 --repeats 3

The same flags cover A1 and A2:
  python classroom_bench.py --config A1 --workers 2 ...
  python classroom_bench.py --config A2 --device cuda ...

A3 batching (Devina): --workers render processes + one GPU process that batches
every guess arriving within --batch-window ms into one CNN call. Put the window
in the config label so the sweep stays apart in summary.csv:
  python classroom_bench.py --config A3-w5 --device cuda --workers 4 --batch-window 5 ...
A4 FP16 (Devina): A3 with the best window, plus --fp16:
  python classroom_bench.py --config A4 --device cuda --workers 4 --batch-window 5 --fp16 ...
A5 two GPUs (Aufaa, Kaggle 2x T4): one batching server per GPU, children split
by child % 2. Compare with 1 GPU on the SAME Kaggle machine, same total render
workers (Kaggle has 4 vCPUs):
  python classroom_bench.py --config A4-kaggle --device cuda --workers 4 --batch-window 5 --fp16 ...
  python classroom_bench.py --config A5 --device cuda --gpus 2 --workers 2 --batch-window 5 --fp16 ...
"""
import argparse
import csv
import json
import os
import platform
import queue as queue_mod
import subprocess
import threading
import time
from multiprocessing import get_context

import numpy as np

from dal_common import (DATA, MODELS, PREPROCESS_METHODS, RESULTS, default_model, load_categories, load_model,
                        load_sketch_split, preprocess, reveal_times, strokes3_to_points)

DEADLINE_MS = 200.0


# ---------------------------------------------------------------- simulator

def load_replay_pool(categories, per_class, seed):
    """A fixed set of test drawings (as canvas points) that the virtual children draw.
    Cached in the data folder, because opening 345 stroke files takes minutes."""
    import hashlib
    import pickle
    key = hashlib.md5(repr((categories, per_class, seed)).encode()).hexdigest()[:10]
    cache = DATA / f"replay_pool_{per_class}_{seed}_{key}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    rng = np.random.default_rng(seed)
    pool = []
    for ci, c in enumerate(categories):
        test = load_sketch_split(c, "test")
        for j in sorted(rng.choice(len(test), size=min(per_class, len(test)), replace=False)):
            pool.append((ci, strokes3_to_points(test[j])))
    with open(cache, "wb") as f:
        pickle.dump(pool, f)
    return pool


def build_schedule(pool, children, total_s, interval, speed, pen_up_pause, pause_between, seed):
    """List of requests (t_seconds, child, drawing_id, points_visible), sorted by time.
    Depends only on the class size and seed, never on the configuration."""
    rng = np.random.default_rng([seed, children])
    times_cache = {}
    reqs = []
    for child in range(children):
        order = rng.permutation(len(pool))
        timeline, t, k = [], rng.uniform(0, pause_between), 0
        while t < total_s:                       # drawings one after another
            did = int(order[k % len(order)])
            k += 1
            if did not in times_cache:
                times_cache[did] = reveal_times(pool[did][1], speed, pen_up_pause)
            rt = times_cache[did]
            timeline.append((t, t + rt[-1], did, rt))
            t += rt[-1] + pause_between
        j, tq = 0, rng.uniform(0, interval)      # this child's guess clock
        while tq < total_s:
            while j < len(timeline) and timeline[j][1] < tq:
                j += 1
            if j < len(timeline) and timeline[j][0] <= tq:   # child is drawing right now
                start, _, did, rt = timeline[j]
                reqs.append((tq, child, did, int(np.searchsorted(rt, tq - start, side="right"))))
            tq += interval
    reqs.sort()
    return reqs


# ---------------------------------------------------------------- server (B0 / A1 / A2)

def server_main(worker_id, req_q, res_q, ready_q, model_path, device, threads, normalize, method, fp16=False):
    """One server worker: takes one guess at a time and runs the recognition path."""
    import cv2
    import torch
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    model, _ = load_model(model_path, device)
    use_cuda = device.startswith("cuda")
    dtype = torch.float16 if fp16 else torch.float32
    if fp16:
        model = model.half()

    warm = np.array([[300, 200, 0], [340, 260, 0], [380, 210, 1]], dtype=np.int32)
    with torch.inference_mode():
        for _ in range(20):
            model(torch.from_numpy(preprocess(warm, method, normalize)).to(device=device, dtype=dtype))
    if use_cuda:
        torch.cuda.synchronize()
    ready_q.put(worker_id)

    while True:
        item = req_q.get()
        if item is None:
            break
        rid, points = item
        t_start = time.perf_counter()
        x = preprocess(points, method, normalize)
        t_render = time.perf_counter()
        if x is None:
            top3 = (-1, -1, -1)
        else:
            with torch.inference_mode():
                logits = model(torch.from_numpy(x).to(device=device, dtype=dtype))
                if use_cuda:
                    torch.cuda.synchronize()
                top3 = tuple(logits.topk(3, dim=1).indices[0].tolist())
        t_cnn = time.perf_counter()
        res_q.put((rid, worker_id, t_start, t_render, t_cnn, top3))


# ---------------------------------------------------------------- server (A3 batching / A4 FP16)
#
# Pipeline: --workers render processes (CPU) draw the strokes into 28x28 images,
# while one GPU process takes every image that arrives within --batch-window ms
# of the first one (up to --max-batch) and runs ONE batched CNN call.
# Timestamps stay comparable: render = t_render - t_start (in a render worker),
# cnn = t_cnn - t_render, which here includes waiting for the batch to fill.

def render_main(worker_id, req_q, img_q, ready_q, method, normalize):
    """A3/A4 render worker: strokes -> 28x28 image, handed to the GPU process."""
    import cv2
    cv2.setNumThreads(1)
    warm = np.array([[300, 200, 0], [340, 260, 0], [380, 210, 1]], dtype=np.int32)
    preprocess(warm, method, normalize)
    ready_q.put(("render", worker_id))
    while True:
        item = req_q.get()
        if item is None:
            break
        rid, points = item
        t_start = time.perf_counter()
        x = preprocess(points, method, normalize)
        t_render = time.perf_counter()
        img_q.put((rid, t_start, t_render, x))


def gpu_batch_main(server_id, img_q, res_q, ready_q, model_path, device, threads, window_ms, max_batch, fp16):
    """A3/A4/A5 GPU process: collects images for window_ms, runs one batched CNN call."""
    import torch
    torch.set_num_threads(threads)
    model, _ = load_model(model_path, device)
    use_cuda = device.startswith("cuda")
    dtype = torch.float16 if fp16 else torch.float32
    if fp16:
        model = model.half()

    with torch.inference_mode():
        for bs in (1, 8, 32, max_batch):
            model(torch.zeros((bs, 1, 28, 28), dtype=dtype, device=device))
    if use_cuda:
        torch.cuda.synchronize()
    ready_q.put(("gpu", server_id))

    window = window_ms / 1000.0
    while True:
        first = img_q.get()
        if first is None:
            break
        batch = [first]
        stop_now = False
        deadline = time.perf_counter() + window
        while len(batch) < max_batch:
            left = deadline - time.perf_counter()
            if left <= 0:
                break
            try:
                item = img_q.get(timeout=left)
            except queue_mod.Empty:
                break
            if item is None:
                stop_now = True
                break
            batch.append(item)

        real = [b for b in batch if b[3] is not None]
        tops = {}
        if real:
            x = torch.from_numpy(np.concatenate([b[3] for b in real])).to(device=device, dtype=dtype)
            with torch.inference_mode():
                logits = model(x)
                if use_cuda:
                    torch.cuda.synchronize()
                idx = logits.topk(3, dim=1).indices.tolist()
            tops = {b[0]: tuple(t) for b, t in zip(real, idx)}
        t_cnn = time.perf_counter()
        for rid, t_start, t_render, _x in batch:
            res_q.put((rid, server_id, t_start, t_render, t_cnn, tops.get(rid, (-1, -1, -1))))
        if stop_now:
            break


# ---------------------------------------------------------------- one run

class GpuSampler:
    """Average GPU utilisation from nvidia-smi while a run is in progress."""

    def __init__(self):
        self.proc = None

    def start(self):
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "200"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except FileNotFoundError:
            self.proc = None

    def stop(self):
        if not self.proc:
            return None
        self.proc.terminate()
        out = self.proc.communicate()[0]
        vals = [float(v) for line in out.splitlines() for v in line.split(",") if v.strip()]
        return round(float(np.mean(vals)), 1) if vals else None


def run_once(a, pool, schedule):
    ctx = get_context("spawn")
    res_q, ready_q = ctx.Queue(), ctx.Queue()
    batched = a.batch_window > 0
    servers = a.gpus if batched else 1    # A5: one batching server per GPU, children split by child % gpus
    req_qs = [ctx.Queue() for _ in range(servers)]
    img_qs = [ctx.Queue() for _ in range(servers)] if batched else []
    render_procs, gpu_procs = [], []
    if batched:                           # A3/A4/A5: render workers + one batching GPU process per server
        for s in range(servers):
            dev = f"{a.device}:{s}" if (servers > 1 and a.device == "cuda") else a.device
            render_procs += [ctx.Process(target=render_main, daemon=True,
                                         args=(s * a.workers + w, req_qs[s], img_qs[s], ready_q, a.preprocess,
                                               not a.no_normalize))
                             for w in range(a.workers)]
            gpu_procs.append(ctx.Process(target=gpu_batch_main, daemon=True,
                                         args=(s, img_qs[s], res_q, ready_q, a.model, dev, a.threads,
                                               a.batch_window, a.max_batch, a.fp16)))
    else:                                 # B0 / A1 / A2: each worker renders and runs the CNN
        render_procs = [ctx.Process(target=server_main, daemon=True,
                                    args=(w, req_qs[0], res_q, ready_q, a.model, a.device, a.threads,
                                          not a.no_normalize, a.preprocess, a.fp16))
                        for w in range(a.workers)]
    all_procs = render_procs + gpu_procs
    for p in all_procs:
        p.start()
    for _ in all_procs:
        ready_q.get(timeout=300)

    n = len(schedule)
    t_target = np.array([r[0] for r in schedule])
    t_sent, t_start, t_render, t_cnn, t_recv = (np.full(n, np.nan) for _ in range(5))
    worker = np.full(n, -1)
    top3 = np.full((n, 3), -1)
    received = [0]
    stop = threading.Event()

    def collect():
        while not stop.is_set():
            try:
                rid, w, ts, tr, tc, t3 = res_q.get(timeout=0.05)
            except queue_mod.Empty:
                continue
            t_recv[rid] = time.perf_counter()
            t_start[rid], t_render[rid], t_cnn[rid], worker[rid], top3[rid] = ts, tr, tc, w, t3
            received[0] += 1

    collector = threading.Thread(target=collect, daemon=True)
    collector.start()
    gpu = GpuSampler() if a.device.startswith("cuda") else None
    if gpu:
        gpu.start()

    t0 = time.perf_counter() + 0.5
    for rid, (t, child, did, nvis) in enumerate(schedule):
        delay = t0 + t - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        t_sent[rid] = time.perf_counter()
        req_qs[child % servers].put((rid, pool[did][1][:nvis]))

    drain_end = time.perf_counter() + a.drain_timeout
    while received[0] < n and time.perf_counter() < drain_end:
        time.sleep(0.05)
    stop.set()
    collector.join()
    gpu_util = gpu.stop() if gpu else None
    for q in req_qs:                      # an overloaded server leaves a backlog: drop it
        try:
            while True:
                q.get_nowait()
        except queue_mod.Empty:
            pass
    for s in range(servers):
        for _ in range(a.workers):
            req_qs[s].put(None)
    for p in render_procs:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()
    for q in img_qs:                      # render workers are done: stop the GPU processes
        q.put(None)
    for p in gpu_procs:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()
    for q in [res_q, ready_q] + req_qs + img_qs:   # don't block at exit on data nobody will read
        q.cancel_join_thread()
        q.close()

    rel = lambda x: (x - t0) * 1000.0   # ms since the start of the run
    return dict(t_target=t_target * 1000.0, t_sent=rel(t_sent), t_start=rel(t_start), t_render=rel(t_render),
                t_cnn=rel(t_cnn), t_recv=rel(t_recv), worker=worker, top3=top3, gpu_util=gpu_util)


def summarize(a, children, repeat, r, schedule, pool):
    warm_ms, dur_ms = a.warmup * 1000.0, a.duration * 1000.0
    win = r["t_target"] >= warm_ms
    done = ~np.isnan(r["t_recv"])
    lat = np.where(done, r["t_recv"] - r["t_sent"], np.inf)
    lw = lat[win]
    pct = lambda q: float(np.percentile(lw, q, method="higher")) if len(lw) else float("nan")
    answered_in_window = ((r["t_recv"] >= warm_ms) & (r["t_recv"] < warm_ms + dur_ms)).sum()
    ok = win & done
    mean = lambda x: float(np.mean(x[ok])) if ok.any() else float("nan")

    def p50_between(lo, hi):
        m = ok & (r["t_target"] >= lo) & (r["t_target"] < hi)
        return float(np.median(lat[m])) if m.any() else float("nan")

    labels = np.array([pool[s[2]][0] for s in schedule])
    unanswered = int((win & ~done).sum())
    edge = min(10000.0, dur_ms / 3)     # compare the first and last part of the measured window
    p95 = pct(95)
    return {
        "config": a.config, "children": children, "repeat": repeat,
        "device": a.device, "workers": a.workers, "threads": a.threads, "preprocess": a.preprocess,
        "requests": int(win.sum()), "unanswered": unanswered,
        "throughput_gps": round(answered_in_window / a.duration, 2),
        "offered_gps": round(win.sum() / a.duration, 2),
        "p50_ms": round(pct(50), 2), "p95_ms": round(p95, 2), "p99_ms": round(pct(99), 2),
        "queue_ms": round(mean(r["t_start"] - r["t_sent"]), 3),
        "render_ms": round(mean(r["t_render"] - r["t_start"]), 3),
        "cnn_ms": round(mean(r["t_cnn"] - r["t_render"]), 3),
        "return_ms": round(mean(r["t_recv"] - r["t_cnn"]), 3),
        "p50_trend_ms": round(p50_between(warm_ms + dur_ms - edge, warm_ms + dur_ms)
                              - p50_between(warm_ms, warm_ms + edge), 2),
        "send_lag_p95_ms": round(float(np.percentile((r["t_sent"] - r["t_target"])[win], 95)), 3),
        "gpu_util_pct": r["gpu_util"],
        "live_top1": round(float((r["top3"][ok, 0] == labels[ok]).mean()), 4) if ok.any() else None,
        "served": bool(p95 <= DEADLINE_MS and unanswered == 0),
    }


def save_requests(path, r, schedule, pool):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["request", "child", "drawing", "category", "points", "t_target_ms", "t_sent_ms",
                    "t_start_ms", "t_render_ms", "t_cnn_ms", "t_recv_ms", "worker", "top1", "top2", "top3"])
        for i, (_, child, did, nvis) in enumerate(schedule):
            w.writerow([i, child, did, pool[did][0], nvis] +
                       [round(float(r[k][i]), 3) for k in ("t_target", "t_sent", "t_start", "t_render", "t_cnn", "t_recv")] +
                       [int(r["worker"][i])] + [int(v) for v in r["top3"][i]])


def environment(a):
    import cv2
    import torch
    env = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
           "opencv": cv2.__version__, "numpy": np.__version__, "cpu_count": os.cpu_count(),
           "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "args": vars(a)}
    for cmd in (["lscpu"], ["nvidia-smi"]):
        try:
            env[cmd[0]] = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    return env


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="B0", help="label written to the results, e.g. B0, A1, A2")
    p.add_argument("--children", default="1,5,10,20,30,45,60", help="class sizes to simulate")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--duration", type=float, default=60.0, help="measured seconds per run")
    p.add_argument("--warmup", type=float, default=10.0, help="seconds before measuring starts")
    p.add_argument("--interval", type=float, default=0.2, help="seconds between a child's guess requests")
    p.add_argument("--speed", type=float, default=300.0, help="drawing speed, canvas px per second")
    p.add_argument("--pen-up-pause", type=float, default=0.25, help="seconds between strokes")
    p.add_argument("--pause-between", type=float, default=1.0, help="seconds between drawings")
    p.add_argument("--replay-per-class", type=int, default=4, help="test drawings per category in the replay pool")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default=default_model())
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=1, help="server worker processes (B0: 1)")
    p.add_argument("--threads", type=int, default=1, help="torch threads per worker (B0: 1)")
    p.add_argument("--preprocess", choices=PREPROCESS_METHODS, default="matched",
                   help="matched: draw like the training bitmaps (default); upstream: the existing app's path")
    p.add_argument("--no-normalize", action="store_true", help="feed 0-255 pixels like the upstream app")
    p.add_argument("--drain-timeout", type=float, default=10.0, help="seconds to wait for late answers")
    p.add_argument("--stop-when-failing", action="store_true",
                   help="skip larger classes once a class size fails in every repeat")
    p.add_argument("--no-request-log", action="store_true", help="don't write per-request CSVs")
    p.add_argument("--batch-window", type=float, default=0.0,
                   help="A3/A4: ms to collect guesses into one batched CNN call (0 = no batching); "
                        "--workers then sets the number of render processes")
    p.add_argument("--max-batch", type=int, default=256, help="A3/A4: largest batch per CNN call")
    p.add_argument("--fp16", action="store_true", help="A4: run the CNN in half precision (GPU)")
    p.add_argument("--gpus", type=int, default=1,
                   help="A5: number of batching servers, one per GPU (cuda:0, cuda:1, ...); children are split "
                        "by child %% gpus; --workers render processes per server")
    a = p.parse_args()
    if a.fp16 and not a.device.startswith("cuda"):
        p.error("--fp16 needs --device cuda")
    if a.gpus > 1:
        if a.batch_window <= 0 or a.device != "cuda":
            p.error("--gpus > 1 (A5) needs --device cuda and --batch-window > 0")
        import torch
        if torch.cuda.device_count() < a.gpus:
            p.error(f"--gpus {a.gpus} but only {torch.cuda.device_count()} GPU(s) visible")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "requests").mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (RESULTS / f"env_{a.config}_{stamp}.json").write_text(json.dumps(environment(a), indent=2))

    _, model_categories = load_model(a.model, "cpu")
    if model_categories != load_categories():
        print("warning: data/categories.txt differs from the model's categories; using the model's")
    print(f"Loading replay drawings ({a.replay_per_class} per category x {len(model_categories)}) ...")
    pool = load_replay_pool(model_categories, a.replay_per_class, a.seed)

    summary_path = RESULTS / "summary.csv"
    sizes = [int(c) for c in a.children.split(",")]
    print(f"{a.config}: device={a.device} workers={a.workers} threads={a.threads} preprocess={a.preprocess}; "
          f"{a.warmup:.0f}s warm-up + {a.duration:.0f}s measured per run\n")
    print(f"{'children':>8} {'rep':>3} {'offered/s':>9} {'answered/s':>10} {'p50 ms':>8} {'p95 ms':>9} "
          f"{'queue':>8} {'render':>7} {'cnn':>6} {'served':>6}")
    rows = []
    for children in sizes:
        schedule = build_schedule(pool, children, a.warmup + a.duration, a.interval, a.speed,
                                  a.pen_up_pause, a.pause_between, a.seed)
        size_rows = []
        for rep in range(1, a.repeats + 1):
            r = run_once(a, pool, schedule)
            s = summarize(a, children, rep, r, schedule, pool)
            s["timestamp"] = stamp
            size_rows.append(s)
            if not a.no_request_log:
                save_requests(RESULTS / "requests" / f"{a.config}_c{children}_r{rep}_{stamp}.csv", r, schedule, pool)
            if summary_path.exists():         # columns changed since this file was started: keep it aside
                with open(summary_path, newline="") as f:
                    header = next(csv.reader(f), [])
                if header != list(s):
                    summary_path.rename(summary_path.with_name(f"summary_old_{stamp}.csv"))
            new = not summary_path.exists()
            with open(summary_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(s))
                if new:
                    w.writeheader()
                w.writerow(s)
            print(f"{children:>8} {rep:>3} {s['offered_gps']:>9} {s['throughput_gps']:>10} {s['p50_ms']:>8} "
                  f"{s['p95_ms']:>9} {s['queue_ms']:>8} {s['render_ms']:>7} {s['cnn_ms']:>6} "
                  f"{'yes' if s['served'] else 'NO':>6}")
        rows += size_rows
        if a.stop_when_failing and not any(s["served"] for s in size_rows):
            print("Every repeat failed at this class size; skipping larger classes.")
            break

    served_sizes = [c for c in sizes if any(s["children"] == c for s in rows)
                    and all(s["served"] for s in rows if s["children"] == c)]
    best = max(served_sizes) if served_sizes else 0
    print(f"\n{a.config}: largest class served in every repeat (p95 < {DEADLINE_MS:.0f} ms, nothing unanswered): "
          f"{best} children")
    print(f"Results appended to {summary_path}")


if __name__ == "__main__":
    main()
