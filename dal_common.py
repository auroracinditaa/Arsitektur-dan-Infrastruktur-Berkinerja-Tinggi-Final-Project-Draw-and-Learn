"""Shared helpers for Draw & Learn: paths, categories, model loading and the
upstream (uvipen/QuickDraw) recognition path: render strokes -> crop -> 28x28 -> CNN.

Everyone's configs (B0-A5) import from here so they all use exactly the same
rendering and model.
"""
import importlib.util
import os
import sys
import types
import urllib.parse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DAL_DATA", ROOT / "data"))
BITMAP_DIR = DATA / "bitmap"        # 28x28 bitmaps, used for training
SKETCH_DIR = DATA / "sketchrnn"     # stroke files, used for the classroom replay + accuracy test
CATEGORIES_FILE = DATA / "categories.txt"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
UPSTREAM = Path(os.environ.get("DAL_UPSTREAM", ROOT / "third_party" / "QuickDraw"))

CATEGORIES_URL = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
BITMAP_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
SKETCH_URL = "https://storage.googleapis.com/quickdraw_dataset/sketchrnn/{}.npz"

# Canvas and pen used by upstream painting_app.py / camera_app.py
CANVAS_H, CANVAS_W = 480, 640
LINE_THICKNESS = 5
WHITE = (255, 255, 255)
# Longest side (px) of a replayed drawing on that canvas. Sketch-RNN strokes are
# stored without a fixed scale, so we pick one: roughly a child's drawing size.
DRAWING_SIZE = 256


def quote(category):
    return urllib.parse.quote(category)


def load_categories(path=None):
    path = Path(path) if path else CATEGORIES_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run download_data.py first.")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- model

def load_upstream_model_class(upstream=UPSTREAM):
    """Import the QuickDraw CNN class straight from the upstream repo, unchanged."""
    path = Path(upstream) / "src" / "model.py"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Clone the upstream repo first:\n"
            f"  git clone https://github.com/uvipen/QuickDraw {Path(upstream)}")
    # Register it as "src.model", the name upstream train.py imports it under, so a
    # whole model saved with torch.save(model) pickles here and loads in the upstream
    # camera_app.py / painting_app.py.
    existing = sys.modules.get("src.model")
    if existing is not None and hasattr(existing, "QuickDraw"):
        return existing.QuickDraw
    spec = importlib.util.spec_from_file_location("src.model", path)
    module = importlib.util.module_from_spec(spec)
    package = sys.modules.setdefault("src", types.ModuleType("src"))
    sys.modules["src.model"] = module
    spec.loader.exec_module(module)
    package.model = module
    return module.QuickDraw


ARCHS = ("relu", "upstream")


def build_model(num_classes, arch="relu"):
    """The upstream QuickDraw CNN.

    arch="upstream": exactly as upstream src/model.py. Its three fully connected
      layers have no activation between them, so together they act as one linear
      layer through a 128-wide bottleneck. Fine for upstream's 15-20 words, but on
      345 words accuracy stops at ~48% (validation) after epoch 2.
    arch="relu" (default): the same layers, sizes and weights layout, with a ReLU
      after fc1 and fc2. Same parameter count and practically the same compute,
      so benchmark timings are unaffected; the state_dict keys are identical.
    """
    import torch.nn as nn
    model = load_upstream_model_class()(num_classes=num_classes)
    if arch == "relu":
        model.fc1 = nn.Sequential(model.fc1[0], nn.ReLU(inplace=True), model.fc1[1])
        model.fc2 = nn.Sequential(model.fc2[0], nn.ReLU(inplace=True), model.fc2[1])
    elif arch != "upstream":
        raise ValueError(f"unknown arch {arch!r}")
    return model


def default_model():
    """The model everyone should use: models/quickdraw_345_final.pt (the frozen final model)
    if it exists, otherwise models/quickdraw_345.pt (the best one train_345.py has saved)."""
    final = MODELS / "quickdraw_345_final.pt"
    return str(final if final.exists() else MODELS / "quickdraw_345.pt")


def load_model(checkpoint, device="cpu"):
    """Load a checkpoint written by train_345.py. Returns (model in eval mode, categories)."""
    import torch
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    model = build_model(len(ckpt["categories"]), ckpt.get("arch", "upstream"))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["categories"]


# ---------------------------------------------------------------- strokes

def strokes3_to_points(strokes3, size=DRAWING_SIZE):
    """Sketch-RNN stroke-3 rows (dx, dy, pen_lifted) -> int32 array (n, 3) of
    absolute canvas points (x, y, end_of_stroke), scaled and centred on the canvas."""
    s = np.asarray(strokes3, dtype=np.float32)
    xy = np.cumsum(s[:, :2], axis=0)
    xy -= xy.min(axis=0)
    span = max(float(xy.max()), 1.0)
    xy *= (size - 1) / span
    w, h = xy.max(axis=0)
    xy += [(CANVAS_W - w) / 2.0, (CANVAS_H - h) / 2.0]
    pts = np.empty((len(s), 3), dtype=np.int32)
    pts[:, :2] = np.round(xy)
    pts[:, 2] = (s[:, 2] > 0)
    pts[-1, 2] = 1
    return pts


def reveal_times(points, speed, pen_up_pause):
    """Seconds after the drawing starts at which each point appears, for a child
    drawing at `speed` px/s who pauses `pen_up_pause` s between strokes."""
    seg = np.linalg.norm(np.diff(points[:, :2].astype(np.float64), axis=0), axis=1)
    dt = np.where(points[:-1, 2] == 1, pen_up_pause, seg / speed)
    return np.concatenate([[0.0], np.cumsum(dt)])


# ---------------------------------------------------------------- upstream recognition path

def render_canvas(points):
    """Draw strokes the way upstream painting_app.py does: white 5 px lines,
    segment by segment, on a black 480x640 BGR canvas."""
    import cv2
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    stroke_start = 0
    for i in range(len(points)):
        if i > stroke_start:
            p0, p1 = points[i - 1], points[i]
            cv2.line(canvas, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), WHITE, LINE_THICKNESS)
        if points[i, 2]:                      # stroke ends here
            if i == stroke_start:             # single-point stroke: a dot, like a click in painting_app
                p = (int(points[i, 0]), int(points[i, 1]))
                cv2.line(canvas, p, p, WHITE, LINE_THICKNESS)
            stroke_start = i + 1
    if stroke_start < len(points) and stroke_start == len(points) - 1:
        p = (int(points[-1, 0]), int(points[-1, 1]))    # unfinished stroke with one point so far
        cv2.line(canvas, p, p, WHITE, LINE_THICKNESS)
    return canvas


def preprocess_upstream(canvas, normalize=True):
    """Upstream painting_app.py: grayscale, crop to the ink's bounding box,
    resize to 28x28, float32 of shape (1, 1, 28, 28). Returns None for an empty canvas.

    normalize=True divides by 255 so the input matches upstream train.py
    (src/dataset.py does `image /= 255`). The upstream app skips this step;
    pass normalize=False to reproduce the app exactly.
    """
    import cv2
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(gray)
    if len(ys) == 0:
        return None
    crop = gray[ys.min():ys.max(), xs.min():xs.max()]   # same (exclusive) slicing as upstream
    if crop.size == 0:
        return None
    img = cv2.resize(crop, (28, 28)).astype(np.float32)
    if normalize:
        img /= 255.0
    return img[None, None]


# ---------------------------------------------------------------- matched recognition path (default)

# Pen width on a 256x256 canvas that reproduces the training bitmaps' line
# thickness after shrinking to 28x28 (measured: ink coverage ~0.33, mean ink ~150).
MATCHED_THICKNESS = 13


def render_bitmap(points, thickness=MATCHED_THICKNESS):
    """Draw strokes the way the Quick, Draw! training bitmaps were made: scale the
    drawing uniformly so its longest side fills a 256x256 canvas (short side
    centred), draw anti-aliased lines, shrink to 26x26 with area averaging and pad
    to 28x28. Returns uint8 (28, 28).

    Why: the upstream app's path (crop + stretch a 5 px line on a 640x480 canvas)
    gives 1-pixel lines and distorted shapes. That works for upstream's 20 words
    but fails for 345 (1.5% top-1 in our test, vs ~45% for this path after one epoch).
    """
    import cv2
    size = 256
    xy = points[:, :2].astype(np.float64)
    xy -= xy.min(axis=0)
    xy *= (size - 1) / max(float(xy.max()), 1.0)
    xy += ((size - 1) - xy.max(axis=0)) / 2.0
    pts = np.round(xy).astype(np.int32)
    img = np.zeros((size, size), dtype=np.uint8)
    start = 0
    for i in range(len(points)):
        if i > start:
            cv2.line(img, (int(pts[i - 1, 0]), int(pts[i - 1, 1])), (int(pts[i, 0]), int(pts[i, 1])),
                     255, thickness, cv2.LINE_AA)
        if points[i, 2]:
            if i == start:
                cv2.line(img, (int(pts[i, 0]), int(pts[i, 1])), (int(pts[i, 0]), int(pts[i, 1])),
                         255, thickness, cv2.LINE_AA)
            start = i + 1
    if start == len(points) - 1:                       # unfinished stroke with one point so far
        cv2.line(img, (int(pts[-1, 0]), int(pts[-1, 1])), (int(pts[-1, 0]), int(pts[-1, 1])),
                 255, thickness, cv2.LINE_AA)
    out = np.zeros((28, 28), dtype=np.uint8)
    out[1:27, 1:27] = cv2.resize(img, (26, 26), interpolation=cv2.INTER_AREA)
    return out


PREPROCESS_METHODS = ("matched", "upstream")


def preprocess(points, method="matched", normalize=True):
    """Strokes so far -> CNN input float32 (1, 1, 28, 28), or None if nothing is drawn.

    method="matched"  (default) render like the training bitmaps, see render_bitmap()
    method="upstream" the existing app unchanged: 640x480 canvas, crop, stretch
    """
    if points is None or len(points) == 0:
        return None
    if method == "upstream":
        return preprocess_upstream(render_canvas(points), normalize)
    if method != "matched":
        raise ValueError(f"unknown preprocess method {method!r}")
    img = render_bitmap(points).astype(np.float32)
    if normalize:
        img /= 255.0
    return img[None, None]


def load_sketch_split(category, split="test"):
    """Stroke-3 drawings of one category from its Sketch-RNN .npz (train/valid/test)."""
    with np.load(SKETCH_DIR / f"{category}.npz", allow_pickle=True, encoding="latin1") as f:
        return f[split]
