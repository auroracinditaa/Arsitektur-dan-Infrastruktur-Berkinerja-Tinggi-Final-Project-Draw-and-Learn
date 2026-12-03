"""Build the public, server-free version of the game into docs/ (served by GitHub Pages).

The trained CNN runs inside each player's browser (game/engine.js): this script exports
its weights and the game's word list and judging rules from the same code game_server.py
uses, so the online game recognises and judges drawings exactly like the server.

  python make_static.py            # writes docs/
  python -m http.server -d docs    # try it at http://localhost:8000

What the online version leaves out: the live HPC panel (/stats) and the shared class
leaderboard need the server, so the leaderboard online is kept per device.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from dal_common import ROOT, default_model, load_model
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


def export_page(out):
    page = (GAME_DIR / "index.html").read_text()
    main_script = "<script>\n(() => {"
    if main_script not in page:
        raise SystemExit("game/index.html changed: cannot find where to load engine.js")
    page = page.replace(main_script, '<script src="engine.js"></script>\n' + main_script, 1)
    # No server here: the AI runs on the player's device and the leaderboard stays in this browser.
    for old, new in [("<h3>Class leaderboard</h3>", "<h3>Best scores on this device</h3>"),
                     ("ms (server ${", "ms (AI on this device ${"),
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
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    print(f"{out}: {len(categories)} words in the model, {len(easy)} easy words, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
