"""Build the public, server-free version of the game into docs/ (served by GitHub Pages).

The trained CNN runs inside each player's browser (game/engine.js): this script exports
its weights and the game's word list and judging rules from the same code game_server.py
uses, so the online game recognises and judges drawings exactly like the server.

  python make_static.py            # writes docs/
  python -m http.server -d docs    # try it at http://localhost:8000

Online there is no server, so two things work per device: the leaderboard (best scores in
this browser) and the live HPC panel (stats.html), which shows the guesses made in this browser
and can put a whole virtual class on this device's CPU cores (game/classroom.js) to compare one
worker with all of them, like configs B0 and A1.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from dal_common import ROOT, SKETCH_DIR, default_model, load_model, load_sketch_split, strokes3_to_points
from game_server import (ALMOST_P, CLOSE_POINTS, DECOYS, EASY_WORDS, GAME_DIR, MIN_P, SCRIBBLE_P,
                         WORD_LIST)

# The layers of build_model(arch="relu"), in the order engine.js reads them from model.bin.
LAYERS = [("conv1", "conv1.0.weight"), ("conv2", "conv2.0.weight"),
          ("fc1.weight", "fc1.0.weight"), ("fc1.bias", "fc1.0.bias"),
          ("fc2.weight", "fc2.0.weight"), ("fc2.bias", "fc2.0.bias"),
          ("fc3.weight", "fc3.0.weight"), ("fc3.bias", "fc3.0.bias")]


def export_model(checkpoint, out):
    model, categories = load_model(checkpoint)
    state = model.state_dict()
    tensors, layout, offset = [], {}, 0
    for name, key in LAYERS:
        if key not in state:
            raise SystemExit(f"{checkpoint}: no {key}; make_static.py expects the ReLU model (arch='relu')")
        a = state[key].detach().cpu().numpy().astype("<f4")
        layout[name] = {"offset": offset, "shape": list(a.shape)}
        offset += a.size
        tensors.append(a.ravel())
    (out / "model.bin").write_bytes(np.concatenate(tensors).tobytes())
    meta = {"model": Path(checkpoint).name, "categories": categories, "layers": layout,
            "input": "28x28 grey drawing (render_bitmap in dal_common.py), values 0..1"}
    (out / "model.json").write_text(json.dumps(meta))
    return categories


def export_words(categories, out):
    easy = [w for w in EASY_WORDS if w in categories]
    if WORD_LIST.exists():                         # same filter as game_server.main()
        keep = set(json.loads(WORD_LIST.read_text())["words"])
        easy = [w for w in easy if w in keep] or easy
    decoys = [w for w in DECOYS if w in categories]
    words = {"easy": easy, "hints": EASY_WORDS, "decoys": decoys,
             "rules": {"MIN_P": MIN_P, "SCRIBBLE_P": SCRIBBLE_P, "ALMOST_P": ALMOST_P,
                       "CLOSE_POINTS": CLOSE_POINTS}}
    (out / "words.json").write_text(json.dumps(words))
    return easy


# Drawings the online classroom simulator replays (same source and canvas as game_load.py).
REPLAY_WORDS = ["airplane", "apple", "car", "cat", "fish", "house", "star", "sun", "tree", "umbrella"]
REPLAY_PER_WORD = 25
REPLAY_FILE = GAME_DIR / "replay_drawings.json"


def export_replay(out):
    """Rebuild game/replay_drawings.json from the stroke files if they are here, then copy it."""
    if all((SKETCH_DIR / f"{w}.npz").exists() for w in REPLAY_WORDS):
        drawings = [{"word": w, "points": strokes3_to_points(d).tolist()}
                    for w in REPLAY_WORDS for d in load_sketch_split(w, "test")[:REPLAY_PER_WORD]]
        REPLAY_FILE.write_text(json.dumps({
            "source": "Quick, Draw! dataset (Google, CC BY 4.0), Sketch-RNN test split: the first "
                      f"{REPLAY_PER_WORD} drawings of each word, as strokes3_to_points() in dal_common.py "
                      "places them on the 640x480 canvas",
            "drawings": drawings}, separators=(",", ":")))
    elif not REPLAY_FILE.exists():
        raise SystemExit(f"No {REPLAY_FILE.name} and no stroke files in {SKETCH_DIR}. "
                         "Run: python download_data.py --what sketch --categories game")
    shutil.copy(REPLAY_FILE, out / REPLAY_FILE.name)


def export_stats_page(out):
    """The live HPC panel, answered by engine.js on this device, plus the classroom simulator."""
    page = (GAME_DIR / "stats.html").read_text()
    main_script = "<script>\n(() => {"
    if main_script not in page:
        raise SystemExit("game/stats.html changed: cannot find where to load engine.js")
    page = page.replace(main_script, '<script src="engine.js"></script>\n<script src="classroom.js"></script>\n'
                        + main_script, 1)
    for old, new in [("<small>Draw &amp; Learn game server</small>", "<small>Draw &amp; Learn on this device</small>"),
                     ("seen in the last 10 s", "seen in the last 10 s (your games + the virtual class)"),
                     ("Where the server time goes (average per guess, last 10 s)",
                      "Where the time goes (average per guess, last 10 s)"),
                     ("ms, queue for the model", "ms, queue for a free worker"),
                     ('<div class="label">Server</div>', '<div class="label">This device</div>'),
                     ("Response time = full round trip measured in each player's browser, the same latency "
                      "the classroom benchmark measures against the 200 ms deadline.",
                      "Online there is no game server: each player's browser runs the AI, so this panel shows "
                      "the guesses made on this device, by you in the game (any tab) and by the virtual class above. "
                      "For the shared classroom server, run game_server.py and open /stats."),
                     ("'server not reachable'", "'the AI could not load'")]:
        if old not in page:
            raise SystemExit(f"game/stats.html changed: cannot find {old!r}")
        page = page.replace(old, new)
    (out / "stats.html").write_text(page)
    for name in ("classroom.js", "hpc_worker.js"):
        shutil.copy(GAME_DIR / name, out / name)


def export_page(out):
    page = (GAME_DIR / "index.html").read_text()
    main_script = "<script>\n(() => {"
    if main_script not in page:
        raise SystemExit("game/index.html changed: cannot find where to load engine.js")
    page = page.replace(main_script, '<script src="engine.js"></script>\n' + main_script, 1)
    # No server here: the AI runs on the player's device and the leaderboard stays in this browser.
    for old, new in [("<h3>Class leaderboard</h3>", "<h3>Best scores on this device</h3>"),
                     ("ms (server ${", "ms (AI on this device ${"),
                     ('<a href="stats"', '<a href="stats.html"'),
                     ("alert('Cannot reach the game server.')",
                      "alert('Could not load the AI model. Check your internet connection and reload the page.')")]:
        if old not in page:
            raise SystemExit(f"game/index.html changed: cannot find {old!r}")
        page = page.replace(old, new)
    (out / "index.html").write_text(page)
    shutil.copy(GAME_DIR / "engine.js", out / "engine.js")
    (out / ".nojekyll").write_text("")             # serve the files as they are


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=default_model())
    p.add_argument("--out", default=str(ROOT / "docs"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    categories = export_model(a.model, out)
    easy = export_words(categories, out)
    export_page(out)
    export_stats_page(out)
    export_replay(out)
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    print(f"{out}: {len(categories)} words in the model, {len(easy)} easy words, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
