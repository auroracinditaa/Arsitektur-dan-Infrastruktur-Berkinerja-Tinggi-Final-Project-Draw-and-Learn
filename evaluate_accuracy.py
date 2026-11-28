"""Top-1 / top-3 accuracy on finished test drawings, through the SAME recognition
path the classroom server uses (render strokes -> 28x28 -> CNN).

Use it to check that a configuration keeps accuracy unchanged, e.g. FP16 (A4):
  python evaluate_accuracy.py --save-preds results/preds_fp32.npy
  python evaluate_accuracy.py --fp16 --save-preds results/preds_fp16.npy
  python evaluate_accuracy.py --compare results/preds_fp32.npy results/preds_fp16.npy

--per-class 200 gives a quick estimate; the full test set is 2,500 per class.
"""
import argparse
import csv
import time
from multiprocessing import get_context

import numpy as np

from dal_common import (MODELS, PREPROCESS_METHODS, RESULTS, default_model, load_categories, load_sketch_split,
                        preprocess, strokes3_to_points)


def _render_category(job):
    ci, category, per_class, normalize, method = job
    drawings = load_sketch_split(category, "test")[:per_class]
    imgs = np.zeros((len(drawings), 1, 28, 28), dtype=np.float32)
    for i, s3 in enumerate(drawings):
        x = preprocess(strokes3_to_points(s3), method, normalize)
        if x is not None:
            imgs[i] = x[0]
    return ci, imgs


def main():
    import torch
    from dal_common import load_model

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=default_model())
    p.add_argument("--per-class", type=int, default=2500)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fp16", action="store_true", help="run the CNN in half precision (GPU)")
    p.add_argument("--preprocess", choices=PREPROCESS_METHODS, default="matched",
                   help="matched: draw like the training bitmaps (default); upstream: the existing app's path")
    p.add_argument("--no-normalize", action="store_true",
                   help="feed 0-255 pixels like the upstream app instead of 0-1 like upstream training")
    p.add_argument("--workers", type=int, default=0, help="render processes (0 = all CPU cores)")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--save-preds", help="save top-3 predictions (.npy) to compare configurations")
    p.add_argument("--compare", nargs=2, metavar=("A.npy", "B.npy"),
                   help="only compare two saved prediction files and exit")
    a = p.parse_args()

    if a.compare:
        pa, pb = np.load(a.compare[0]), np.load(a.compare[1])
        same = (pa[:, 0] == pb[:, 0]).mean()
        print(f"Same top-1 word for {same:.4%} of {len(pa):,} drawings "
              f"({int((pa[:, 0] != pb[:, 0]).sum()):,} differ)")
        return

    model, categories = load_model(a.model, a.device)
    if categories != load_categories():
        print("warning: data/categories.txt differs from the model's categories; using the model's")
    if a.fp16:
        model.half()
    normalize = not a.no_normalize

    t0 = time.time()
    jobs = [(ci, c, a.per_class, normalize, a.preprocess) for ci, c in enumerate(categories)]
    workers = a.workers or None
    preds, labels = [], []
    with get_context("spawn").Pool(workers) as pool:
        for done, (ci, imgs) in enumerate(pool.imap_unordered(_render_category, jobs), 1):
            with torch.inference_mode():
                for i in range(0, len(imgs), a.batch_size):
                    x = torch.from_numpy(imgs[i:i + a.batch_size]).to(a.device)
                    if a.fp16:
                        x = x.half()
                    preds.append(model(x).topk(3, dim=1).indices.cpu().numpy())
            labels.append(np.full(len(imgs), ci))
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} categories ({time.time() - t0:.0f}s)")

    preds, labels = np.concatenate(preds), np.concatenate(labels)
    order = np.lexsort((np.arange(len(labels)), labels))   # stable order so files can be compared
    preds, labels = preds[order], labels[order]
    top1 = (preds[:, 0] == labels).mean()
    top3 = (preds == labels[:, None]).any(axis=1).mean()
    tag = ("fp16" if a.fp16 else "fp32") + ("" if normalize else "_no-normalize") + \
        ("" if a.preprocess == "matched" else f"_{a.preprocess}")
    print(f"\n{len(labels):,} test drawings, {tag}: top-1 {top1:.2%}, top-3 {top3:.2%}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    per_class = RESULTS / f"accuracy_per_class_{tag}.csv"
    with open(per_class, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "top1", "top3"])
        for ci, c in enumerate(categories):
            m = labels == ci
            w.writerow([c, (preds[m, 0] == ci).mean(), (preds[m] == ci).any(axis=1).mean()])
    print(f"Per-category accuracy -> {per_class}")
    if a.save_preds:
        np.save(a.save_preds, preds)
        print(f"Predictions -> {a.save_preds}")


if __name__ == "__main__":
    main()
