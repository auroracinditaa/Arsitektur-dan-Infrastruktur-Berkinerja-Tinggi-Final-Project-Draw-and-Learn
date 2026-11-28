"""Pick the game's easy words: keep only the words the model recognises well.

For every candidate word (game_server.EASY_WORDS) it replays real Quick, Draw! test
drawings through the game's own judging rule (game_server.judge, easy mode) and counts how
often a finished drawing is accepted ("correct" or "close"). Words below --min-accept are
dropped. It also checks that the kept list stays safe: random scribbles and drawings of a
*different* word must almost never be accepted.

Writes game/word_list.json, which game_server.py picks up on start. Run it again whenever
the model changes:

  python download_data.py --what sketch --categories game     # test drawings for the game words
  python game_words.py --model models/quickdraw_345.pt
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from dal_common import MODELS, SKETCH_DIR, default_model, load_sketch_split, strokes3_to_points
from game_server import DECOYS, EASY_WORDS, WORD_LIST, Recognizer, judge


def scribble(rng):
    pts = []
    for _ in range(rng.integers(1, 4)):
        x, y = rng.uniform(150, 450), rng.uniform(100, 350)
        for _ in range(rng.integers(8, 40)):
            x += rng.normal(0, 25)
            y += rng.normal(0, 25)
            pts.append([x, y, 0])
        pts[-1][2] = 1
    return np.round(np.array(pts)).astype(np.int32)


def measure(rec, words, decoys, drawings, rng, n_scribbles):
    """Acceptance per word, plus the false-accept rates for other words and scribbles."""
    import torch
    allowed = torch.tensor([rec.categories.index(w) for w in list(words) + decoys])
    ok = lambda v: v in ("correct", "close")
    per_word, wrong_hits, wrong_n = {}, 0, 0
    for w in words:
        hits = 0
        for pts in drawings[w]:
            ranked, _, _ = rec.rank(pts, allowed)
            hits += ok(judge(ranked, w, decoys)[0])
            other = rng.choice([x for x in words if x != w])
            wrong_hits += ok(judge(ranked, other, decoys)[0])
            wrong_n += 1
        per_word[w] = hits / max(len(drawings[w]), 1)
    scrib = 0
    for _ in range(n_scribbles):
        ranked, _, _ = rec.rank(scribble(rng), allowed)
        scrib += ok(judge(ranked, rng.choice(list(words)), decoys)[0])
    return per_word, wrong_hits / max(wrong_n, 1), scrib / max(n_scribbles, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=default_model())
    p.add_argument("--per-word", type=int, default=200, help="test drawings per word")
    p.add_argument("--min-accept", type=float, default=0.6, help="drop words accepted less often than this")
    p.add_argument("--scribbles", type=int, default=1000)
    p.add_argument("--out", default=str(WORD_LIST))
    a = p.parse_args()

    rng = np.random.default_rng(0)
    rec = Recognizer(a.model, "cpu", "matched", True)
    decoys = [w for w in DECOYS if w in rec.categories]
    candidates = [w for w in EASY_WORDS if w in rec.categories and (SKETCH_DIR / f"{w}.npz").exists()]
    missing = [w for w in EASY_WORDS if w not in candidates]
    if missing:
        print(f"skipping {len(missing)} words without test drawings: {', '.join(missing)}")
    t0 = time.time()
    drawings = {w: [strokes3_to_points(s) for s in load_sketch_split(w, "test")[:a.per_word]] for w in candidates}

    per_word, wrong, scrib = measure(rec, candidates, decoys, drawings, rng, a.scribbles)
    keep = [w for w in candidates if per_word[w] >= a.min_accept]
    print(f"\nAll {len(candidates)} candidates: right word accepted {100 * np.mean(list(per_word.values())):.1f}% "
          f"(mean), different word {100 * wrong:.2f}%, scribbles {100 * scrib:.1f}%")
    print(f"Dropped ({len(candidates) - len(keep)}), accepted less than {a.min_accept:.0%}:")
    for w in sorted(candidates, key=per_word.get):
        if w not in keep:
            print(f"  {w:14s} {100 * per_word[w]:5.1f}%")

    # Measure again with only the kept words: fewer choices changes the AI's probabilities.
    final, wrong_k, scrib_k = measure(rec, keep, decoys, {w: drawings[w] for w in keep}, rng, a.scribbles)
    mean_k = float(np.mean(list(final.values())))
    print(f"\nKept {len(keep)} words: right word accepted {100 * mean_k:.1f}% (mean), "
          f"different word {100 * wrong_k:.2f}%, scribbles {100 * scrib_k:.1f}%   ({time.time() - t0:.0f}s)")

    with open(a.out, "w") as f:
        json.dump({"words": keep, "model": Path(a.model).name, "per_word_drawings": a.per_word, "min_accept": a.min_accept,
                   "accepted": {w: round(final[w], 3) for w in keep},
                   "dropped": {w: round(per_word[w], 3) for w in candidates if w not in keep},
                   "summary": {"right_word": round(mean_k, 4), "different_word": round(wrong_k, 4),
                               "scribbles": round(scrib_k, 4)}}, f, indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
