"""Train the upstream QuickDraw CNN once on all categories (345 words).

Kept the same as upstream train.py: the model (src/model.py, imported unchanged;
--arch relu, the default, adds a ReLU after fc1 and fc2, see dal_common.build_model),
cross-entropy loss, SGD lr 0.01 momentum 0.9, batch size 32, up to 20 epochs,
early stopping on validation loss (patience 3), first 10,000 drawings per class
split 8:2 into train/validation, seed 123.

Changed, and why (list these in the report):
  * Data loading: upstream src/dataset.py calls np.load() on a whole category
    file for EVERY image. With 345 categories that is far too slow, so we load
    all bitmaps into memory once and slice random batches from it.
  * Upstream computes sklearn accuracy and prints a line for every iteration;
    we print every --log-every iterations instead.
  * The checkpoint stores the weights + category list (state_dict) rather than a
    pickled whole model, so it loads on current PyTorch. --upstream-format also
    writes a whole-model file for the upstream camera/painting apps.

Training is NOT part of the benchmark; it only produces the model everyone uses.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dal_common import ARCHS, BITMAP_DIR, MODELS, build_model, load_categories


def load_bitmaps(categories, per_class, ratio):
    n_train = int(per_class * ratio)
    xs_tr, xs_va = [], []
    for i, c in enumerate(categories):
        arr = np.load(BITMAP_DIR / f"{c}.npy", mmap_mode="r")
        if arr.shape[0] < per_class:
            raise ValueError(f"{c}: only {arr.shape[0]} drawings, need {per_class}")
        xs_tr.append(np.asarray(arr[:n_train]))
        xs_va.append(np.asarray(arr[n_train:per_class]))
        if (i + 1) % 50 == 0:
            print(f"  loaded {i + 1}/{len(categories)} categories")
    n_va = per_class - n_train
    y_tr = np.repeat(np.arange(len(categories)), n_train)
    y_va = np.repeat(np.arange(len(categories)), n_va)
    return np.concatenate(xs_tr), y_tr, np.concatenate(xs_va), y_va


def batches_as_images(x_uint8):
    return x_uint8.float().div_(255.0).view(-1, 1, 28, 28)   # same as upstream: /255, (1, 28, 28)


@torch.no_grad()
def evaluate(model, x, y, batch_size=4096):
    model.eval()
    loss_sum, top1, top3 = 0.0, 0, 0
    for i in range(0, len(x), batch_size):
        logits = model(batches_as_images(x[i:i + batch_size]))
        yb = y[i:i + batch_size]
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        t3 = logits.topk(3, dim=1).indices
        top1 += (t3[:, 0] == yb).sum().item()
        top3 += (t3 == yb[:, None]).any(dim=1).sum().item()
    model.train()
    return loss_sum / len(x), top1 / len(x), top3 / len(x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=ARCHS, default="relu",
                   help="relu: upstream model + ReLU between the fc layers (default); upstream: unchanged")
    p.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    p.add_argument("--per-class", type=int, default=10000)
    p.add_argument("--ratio", type=float, default=0.8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--es-min-delta", type=float, default=0.0)
    p.add_argument("--es-patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=str(MODELS / "quickdraw_345.pt"))
    p.add_argument("--upstream-format", action="store_true",
                   help="also save a whole-model file usable by the upstream apps")
    p.add_argument("--log-every", type=int, default=5000)
    p.add_argument("--resume", action="store_true",
                   help="continue from models/train_state.pt (saved every epoch), or from --out if that is all there is")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(a.seed)
    categories = load_categories()
    print(f"Loading bitmaps for {len(categories)} categories ...")
    x_tr, y_tr, x_va, y_va = load_bitmaps(categories, a.per_class, a.ratio)
    print(f"{len(x_tr):,} training and {len(x_va):,} validation drawings")

    dev = torch.device(a.device)
    x_tr, y_tr = torch.from_numpy(x_tr).to(dev), torch.from_numpy(y_tr).to(dev)
    x_va, y_va = torch.from_numpy(x_va).to(dev), torch.from_numpy(y_va).to(dev)

    model = build_model(len(categories), a.arch).to(dev)
    print(f"Model: {a.arch}")
    if a.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9)

    MODELS.mkdir(parents=True, exist_ok=True)
    log_path = MODELS / "train_log.csv"
    state_path = MODELS / "train_state.pt"
    best_loss, best_epoch, start_epoch = float("inf"), 0, 0
    if a.resume:
        # A Colab session can end mid-training; pick up from the last finished epoch.
        src = state_path if state_path.exists() else Path(a.out)
        if not src.exists():
            raise FileNotFoundError(f"--resume: neither {state_path} nor {a.out} exists")
        ck = torch.load(src, map_location=dev, weights_only=True)
        if ck.get("arch", "upstream") != a.arch or ck["categories"] != categories:
            raise ValueError(f"--resume: {src} has a different arch or category list")
        model.load_state_dict(ck["state_dict"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        start_epoch = ck["epoch"]
        best_loss = ck.get("best_loss", ck["val_loss"])
        best_epoch = ck.get("best_epoch", start_epoch - 1)
        torch.manual_seed(a.seed + start_epoch)
        print(f"Resuming after epoch {start_epoch} from {src} (best val loss {best_loss:.4f})")
    if not (a.resume and log_path.exists()):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_top1", "val_top3", "epoch_seconds"])
    n_iter = (len(x_tr) + a.batch_size - 1) // a.batch_size
    model.train()
    for epoch in range(start_epoch, a.epochs):
        t0 = time.time()
        perm = torch.randperm(len(x_tr), device=dev)
        running = torch.zeros((), device=dev)
        for it in range(n_iter):
            idx = perm[it * a.batch_size:(it + 1) * a.batch_size]
            loss = F.cross_entropy(model(batches_as_images(x_tr[idx])), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.detach()
            if (it + 1) % a.log_every == 0:
                print(f"  epoch {epoch + 1} iter {it + 1}/{n_iter} "
                      f"loss {running.item() / (it + 1):.4f} ({time.time() - t0:.0f}s)")
        train_loss = running.item() / n_iter
        val_loss, top1, top3 = evaluate(model, x_va, y_va)
        secs = time.time() - t0
        print(f"Epoch {epoch + 1}/{a.epochs}: train loss {train_loss:.4f}, val loss {val_loss:.4f}, "
              f"top-1 {top1:.2%}, top-3 {top3:.2%} ({secs:.0f}s)")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, train_loss, val_loss, top1, top3, round(secs, 1)])

        if val_loss + a.es_min_delta < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save({"state_dict": model.state_dict(), "categories": categories, "arch": a.arch,
                        "epoch": epoch + 1, "val_loss": val_loss, "val_top1": top1, "val_top3": top3,
                        "args": vars(a)}, a.out)
            if a.upstream_format:
                torch.save(model, MODELS / "whole_model_quickdraw")
            print(f"  saved best model -> {a.out}")
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "categories": categories,
                    "arch": a.arch, "epoch": epoch + 1, "val_loss": val_loss,
                    "best_loss": best_loss, "best_epoch": best_epoch}, state_path)
        if epoch - best_epoch > a.es_patience > 0:
            print(f"Early stop at epoch {epoch + 1}; best val loss {best_loss:.4f} (epoch {best_epoch + 1})")
            break


if __name__ == "__main__":
    main()
