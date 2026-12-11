"""Train an embedding CNN with a margin loss.

Data: a folder of aligned 112x112 crops, one sub-folder per identity
(CASIA-WebFace after scripts/align_dataset.py, or your own students /
employees if you have enough of them, a few hundred identities at least).

  python -m faceattend.training.train_recognition \
      --data data/casia_112 --arch ir50 --head arcface --epochs 20 \
      --val-root data/lfw_112 --val-pairs data/pairs.txt

Loss heads (see models/heads.py): arcface, cosface, softmax. Running the
same config with each head is the loss ablation in docs/experiments.md.

Every epoch writes a line to <out>/log.csv. If a validation pairs file is
given the checkpoint with the best 10-fold accuracy is kept as best.pt.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data import FaceFolder, read_pairs
from ..evaluation.metrics import kfold_accuracy
from ..models import build_backbone, build_head


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate_pairs(model, pairs, device, batch=128) -> float:
    import cv2
    model.eval()
    files = sorted({p.a for p in pairs} | {p.b for p in pairs})
    emb = {}
    for i in range(0, len(files), batch):
        chunk = files[i:i + batch]
        imgs = []
        for f in chunk:
            im = cv2.imread(f)
            im = cv2.resize(im, (112, 112)) if im.shape[:2] != (112, 112) else im
            imgs.append((im[:, :, ::-1].astype(np.float32) - 127.5) / 127.5)
        x = torch.from_numpy(np.stack(imgs).transpose(0, 3, 1, 2).copy()).to(device)
        e = model(x) + model(torch.flip(x, dims=[3]))
        for f, v in zip(chunk, F.normalize(e).cpu().numpy()):
            emb[f] = v
    s = np.array([emb[p.a] @ emb[p.b] for p in pairs])
    y = np.array([p.same for p in pairs])
    k = np.array([p.fold for p in pairs])
    model.train()
    return kfold_accuracy(s, y, k)["accuracy"]


def lr_at(step, total, warmup, base, schedule):
    if step < warmup:
        return base * (step + 1) / warmup
    if schedule == "cosine":
        t = (step - warmup) / max(1, total - warmup)
        return base * 0.5 * (1 + math.cos(math.pi * t))
    # step schedule at 50 / 75 / 90 % of training, divide by 10 each time
    frac = step / total
    return base * (0.1 ** sum(frac >= m for m in (0.5, 0.75, 0.9)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="ir50", choices=["ir18", "ir34", "ir50", "mobilefacenet"])
    ap.add_argument("--head", default="arcface", choices=["arcface", "cosface", "softmax"])
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--scale", type=float, default=64.0)
    ap.add_argument("--emb", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "step"])
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--min-images", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true", help="mixed precision (cuda only)")
    ap.add_argument("--val-root")
    ap.add_argument("--val-pairs")
    ap.add_argument("--out", default="runs/recognition")
    ap.add_argument("--resume")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early, for smoke tests")
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    os.makedirs(args.out, exist_ok=True)
    ds = FaceFolder(args.data, train=True, min_images=args.min_images)
    print(f"{len(ds)} images, {len(ds.classes)} identities")
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=len(ds) >= args.batch, pin_memory=args.device.startswith("cuda"),
                    persistent_workers=args.workers > 0)

    model = build_backbone(args.arch, args.emb, dropout=0.0 if args.arch == "mobilefacenet" else 0.1).to(args.device)
    head_kw = {"s": args.scale}
    if args.margin is not None and args.head != "softmax":
        head_kw["m"] = args.margin
    if args.head == "softmax":
        head_kw["s"] = min(args.scale, 30.0)
    head = build_head(args.head, args.emb, len(ds.classes), **head_kw).to(args.device)

    # no weight decay on BN and PReLU parameters
    decay, no_decay = [], []
    for _, p in list(model.named_parameters()) + list(head.named_parameters()):
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": args.wd},
                           {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, momentum=0.9, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.device.startswith("cuda"))

    start_epoch, best = 0, -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["backbone"])
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        start_epoch, best = ck["epoch"] + 1, ck.get("best", -1.0)

    pairs = read_pairs(args.val_pairs, args.val_root) if args.val_pairs else None
    total = args.epochs * len(dl)
    warmup = int(args.warmup_epochs * len(dl))
    log_path = os.path.join(args.out, "log.csv")
    new_log = not os.path.exists(log_path) or start_epoch == 0
    logf = open(log_path, "w" if new_log else "a", newline="")
    writer = csv.writer(logf)
    if new_log:
        writer.writerow(["epoch", "loss", "train_acc", "val_acc", "lr", "seconds"])

    step = start_epoch * len(dl)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for i, (x, y) in enumerate(dl):
            lr = lr_at(step, total, warmup, args.lr, args.schedule)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
            with torch.autocast("cuda", enabled=scaler.is_enabled()):
                logits = head(model(x), y)
                loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()

            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
            step += 1
            if i % 100 == 0:
                print(f"epoch {epoch} it {i}/{len(dl)} loss {loss.item():.3f} lr {lr:.4f}")
            if args.max_steps and step >= args.max_steps:
                break

        val = evaluate_pairs(model, pairs, args.device) if pairs else float("nan")
        secs = time.time() - t0
        writer.writerow([epoch, round(loss_sum / max(seen, 1), 4), round(correct / max(seen, 1), 4),
                         round(val, 4), round(lr, 6), round(secs, 1)])
        logf.flush()
        print(f"== epoch {epoch}: loss {loss_sum / max(seen, 1):.3f} val_acc {val:.4f} ({secs:.0f}s)")

        ck = {"backbone": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
              "epoch": epoch, "arch": args.arch, "embedding_size": args.emb, "best": best,
              "classes": len(ds.classes), "args": vars(args)}
        torch.save(ck, os.path.join(args.out, "last.pt"))
        if pairs is None or val > best:
            best = max(best, val) if pairs else best
            # the deployable checkpoint only needs the backbone
            torch.save({k: ck[k] for k in ("backbone", "arch", "embedding_size", "epoch")},
                       os.path.join(args.out, "best.pt"))
        if args.max_steps and step >= args.max_steps:
            break
    logf.close()


if __name__ == "__main__":
    main()
