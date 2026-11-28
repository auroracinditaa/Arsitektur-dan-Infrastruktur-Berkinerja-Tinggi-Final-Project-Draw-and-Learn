"""Download the Quick, Draw! data Draw & Learn needs.

  bitmap : first N 28x28 drawings per category (what upstream train.py trains on).
           Uses HTTP range requests, so 10,000 drawings x 345 categories is ~2.7 GB
           instead of the ~37 GB full files.
  sketch : Sketch-RNN stroke files (.npz, ~4 GB for 345 categories), used for the
           classroom replay and the accuracy test.

Examples
  python download_data.py                                  # all 345 categories, both kinds
  python download_data.py --categories cat,apple,umbrella  # quick test with 3 categories
  python download_data.py --what sketch --categories game  # test drawings for game_words.py
"""
import argparse
import io
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from dal_common import (BITMAP_DIR, BITMAP_URL, CATEGORIES_FILE, CATEGORIES_URL, DATA,
                        SKETCH_DIR, SKETCH_URL, quote)


def _get(url, byte_range=None, timeout=120):
    req = urllib.request.Request(url)
    if byte_range:
        req.add_header("Range", "bytes={}-{}".format(*byte_range))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _retry(fn, tries=4):
    for attempt in range(tries):
        try:
            return fn()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def download_bitmap(category, n):
    out = BITMAP_DIR / f"{category}.npy"
    if out.exists() and np.load(out, mmap_mode="r").shape[0] >= n:
        return "cached"
    url = BITMAP_URL.format(quote(category))
    head = io.BytesIO(_retry(lambda: _get(url, (0, 1023))))
    version = np.lib.format.read_magic(head)
    if version == (1, 0):
        shape, _, _ = np.lib.format.read_array_header_1_0(head)
    else:
        shape, _, _ = np.lib.format.read_array_header_2_0(head)
    offset, rows, width = head.tell(), min(n, shape[0]), shape[1]
    body = _retry(lambda: _get(url, (offset, offset + rows * width - 1)))
    if len(body) != rows * width:
        raise IOError(f"{category}: expected {rows * width} bytes, got {len(body)}")
    np.save(out, np.frombuffer(body, dtype=np.uint8).reshape(rows, width))
    return f"{rows} drawings"


def download_sketch(category):
    out = SKETCH_DIR / f"{category}.npz"
    if out.exists():
        return "cached"
    data = _retry(lambda: _get(SKETCH_URL.format(quote(category))))
    tmp = out.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(out)
    return f"{len(data) / 1e6:.1f} MB"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--categories", default="all",
                   help="'all' (345), 'game' (the game's easy words + scribble classes), a comma list, or a .txt file")
    p.add_argument("--per-class", type=int, default=10000, help="bitmap drawings per category (upstream uses 10000)")
    p.add_argument("--what", default="bitmap,sketch", help="bitmap, sketch or both")
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    if a.categories == "all":
        cats = [c.strip() for c in _get(CATEGORIES_URL).decode().splitlines() if c.strip()]
    elif a.categories == "game":
        from game_server import DECOYS, EASY_WORDS
        cats = list(EASY_WORDS) + list(DECOYS)
    elif a.categories.endswith(".txt"):
        cats = [c.strip() for c in open(a.categories) if c.strip()]
    else:
        cats = [c.strip() for c in a.categories.split(",") if c.strip()]
    if a.categories == "game":            # extra files only; keep the 345-word category list as it is
        print(f"{len(cats)} game categories (categories.txt unchanged)")
    else:
        CATEGORIES_FILE.write_text("\n".join(cats) + "\n")
        print(f"{len(cats)} categories -> {CATEGORIES_FILE}")

    jobs = []
    if "bitmap" in a.what:
        BITMAP_DIR.mkdir(parents=True, exist_ok=True)
        jobs += [("bitmap", c, lambda c=c: download_bitmap(c, a.per_class)) for c in cats]
    if "sketch" in a.what:
        SKETCH_DIR.mkdir(parents=True, exist_ok=True)
        jobs += [("sketch", c, lambda c=c: download_sketch(c)) for c in cats]

    t0, failed = time.time(), []
    with ThreadPoolExecutor(a.threads) as pool:
        futures = {pool.submit(fn): (kind, c) for kind, c, fn in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            kind, c = futures[fut]
            try:
                msg = fut.result()
            except Exception as e:
                failed.append((kind, c))
                msg = f"FAILED: {e}"
            if i % 25 == 0 or i == len(jobs) or msg.startswith("FAILED"):
                print(f"[{i}/{len(jobs)}] {kind:6s} {c}: {msg}  ({time.time() - t0:.0f}s)")
    if failed:
        print(f"{len(failed)} downloads failed; run the same command again to retry them: {failed[:5]}")
    else:
        print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
