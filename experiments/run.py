"""Train and evaluate the PointNet classifier on ModelNet10.

Two feature sets are compared under one identical training recipe:
  --feat xyz  : raw coordinates only (3 channels)
  --feat geo  : coordinates + local geometric features (9 channels)

Everything else (architecture, optimiser, schedule, seed, augmentation) is held
fixed, so the only difference between the two runs is the input representation.
Results (per-epoch test accuracy and the final confusion matrix) are written to
results/<feat>.json.
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from geopoint.data import build_split, CLASSES          # noqa: E402
from geopoint.model import PointNet                      # noqa: E402


def augment(xyz, rng):
    """Random z-rotation and jitter, applied to coordinates only."""
    theta = rng.uniform(0, 2 * np.pi, size=(xyz.shape[0],))
    c, s = np.cos(theta), np.sin(theta)
    rot = np.zeros((xyz.shape[0], 3, 3), dtype=np.float32)
    rot[:, 0, 0] = c; rot[:, 0, 1] = -s; rot[:, 1, 0] = s; rot[:, 1, 1] = c
    rot[:, 2, 2] = 1.0
    out = np.einsum("bni,bij->bnj", xyz, rot)
    out = out + rng.normal(0, 0.01, size=out.shape).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--feat", choices=["xyz", "geo"], default="xyz")
    ap.add_argument("--points", type=int, default=1024)
    ap.add_argument("--knn", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit-per-class", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(args.threads)
    lim = args.limit_per_class or None

    print("loading data ...", flush=True)
    cache = os.path.join(ROOT, "data", "cache")
    Xtr, Gtr, ytr = build_split(args.data_dir, "train", args.points, args.knn, cache, lim)
    Xte, Gte, yte = build_split(args.data_dir, "test", args.points, args.knn, cache, lim)
    print("train %d  test %d" % (len(ytr), len(yte)), flush=True)

    if args.feat == "geo":
        Xtr_full = np.concatenate([Xtr, Gtr], axis=2)
        Xte_full = np.concatenate([Xte, Gte], axis=2)
        in_ch = 9
    else:
        Xtr_full, Xte_full = Xtr, Xte
        in_ch = 3

    Xte_t = torch.from_numpy(Xte_full)
    yte_t = torch.from_numpy(yte)

    model = PointNet(in_ch=in_ch, n_classes=len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(0)

    n = len(ytr)
    hist = []
    best = 0.0
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(n)
        t0 = time.time()
        total = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            xb_xyz = augment(Xtr[idx], rng)
            if args.feat == "geo":
                xb = np.concatenate([xb_xyz, Gtr[idx]], axis=2)
            else:
                xb = xb_xyz
            xb = torch.from_numpy(xb)
            yb = torch.from_numpy(ytr[idx])
            opt.zero_grad()
            out = model(xb)
            loss = lossf(out, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()

        # evaluate
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(yte_t), 64):
                out = model(Xte_t[i:i + 64])
                preds.append(out.argmax(1).numpy())
        preds = np.concatenate(preds)
        acc = float((preds == yte).mean())
        best = max(best, acc)
        hist.append({"epoch": ep + 1, "train_loss": total / n, "test_acc": acc})
        print("feat=%s ep %2d/%d  loss %.4f  test_acc %.4f  (%.1fs)"
              % (args.feat, ep + 1, args.epochs, total / n, acc, time.time() - t0),
              flush=True)

    # confusion matrix at the final epoch
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(yte, preds):
        cm[t, p] += 1

    out_path = args.out or os.path.join(ROOT, "results", "%s.json" % args.feat)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # save the trained weights and a few example clouds for the Streamlit demo
    torch.save(model.state_dict(), os.path.join(ROOT, "results", "model_%s.pt" % args.feat))
    ex_path = os.path.join(ROOT, "results", "examples.npz")
    if not os.path.exists(ex_path):
        sel = []
        for ci in range(len(CLASSES)):
            sel.extend(np.where(yte == ci)[0][:3].tolist())
        sel = np.array(sel)
        np.savez_compressed(ex_path, xyz=Xte[sel], geo=Gte[sel], y=yte[sel])
    json.dump({
        "feat": args.feat, "in_ch": in_ch, "points": args.points, "knn": args.knn,
        "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "best_acc": best, "final_acc": hist[-1]["test_acc"],
        "history": hist, "classes": CLASSES, "confusion": cm.tolist(),
    }, open(out_path, "w"), indent=2)
    print("wrote", out_path, "best_acc %.4f" % best, flush=True)


if __name__ == "__main__":
    main()
