"""Train the passive anti-spoofing model.

Data layout (crops already taken at 2.7x the face box, see
scripts/align_dataset.py --mode context, any size, resized to 80x80 here):

    root/train/live/*.jpg     root/train/spoof/*.jpg
    root/val/live/*.jpg       root/val/spoof/*.jpg

Public sources: CelebA-Spoof, OULU-NPU, Replay-Attack, SiW (all need a
licence agreement). A small in-house set (phone replays + prints of the
enrolled people, filmed with the actual entrance camera) helps a lot,
since spoof artefacts depend on the camera.

Reported metrics follow ISO/IEC 30107-3:
  APCER  attacks accepted as live
  BPCER  live faces rejected
  ACER   mean of the two
"""

from __future__ import annotations

import argparse
import glob
import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..models import AntiSpoofNet


class SpoofFolder(Dataset):
    def __init__(self, root: str, train: bool):
        self.items = []
        for label, name in ((1, "live"), (0, "spoof")):
            for f in glob.glob(os.path.join(root, name, "*")):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((f, label))
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, y = self.items[i]
        img = cv2.resize(cv2.imread(f), (80, 80))
        if self.train:
            if random.random() < 0.5:
                img = img[:, ::-1]
            if random.random() < 0.3:
                a, b = random.uniform(0.8, 1.2), random.uniform(-15, 15)
                img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
            # no blur augmentation here: blur hides exactly the moire / print texture we want to learn
        x = (img[:, :, ::-1].astype(np.float32) - 127.5) / 127.5
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), y


def pad_metrics(live_prob: np.ndarray, labels: np.ndarray, thr: float = 0.5) -> dict:
    live = labels == 1
    apcer = float((live_prob[~live] >= thr).mean()) if (~live).any() else float("nan")
    bpcer = float((live_prob[live] < thr).mean()) if live.any() else float("nan")
    return {"apcer": apcer, "bpcer": bpcer, "acer": (apcer + bpcer) / 2}


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    ps, ys = [], []
    for x, y in dl:
        ps.append(model.live_prob(x.to(device)).cpu().numpy())
        ys.append(y.numpy())
    model.train()
    return np.concatenate(ps), np.concatenate(ys)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-fft", action="store_true", help="ablation: rgb branch only")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/antispoof")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    tr = SpoofFolder(os.path.join(args.root, "train"), True)
    va = SpoofFolder(os.path.join(args.root, "val"), False)
    print(f"train {len(tr)}  val {len(va)}")
    dl = DataLoader(tr, args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    dv = DataLoader(va, args.batch, num_workers=args.workers)

    model = AntiSpoofNet(use_fft=not args.no_fft).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(dl))
    # class weights: spoof sets are usually much larger than live sets
    n_live = sum(y for _, y in tr.items)
    w = torch.tensor([n_live / max(1, len(tr) - n_live), 1.0], device=args.device)

    best = 1.0
    for epoch in range(args.epochs):
        for x, y in dl:
            x, y = x.to(args.device), y.to(args.device)
            loss = F.cross_entropy(model(x), y, weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        p, y = predict(model, dv, args.device)
        m = pad_metrics(p, y)
        print(f"epoch {epoch}: loss {loss.item():.3f}  "
              f"APCER {m['apcer']:.3f}  BPCER {m['bpcer']:.3f}  ACER {m['acer']:.3f}")
        if m["acer"] < best:
            best = m["acer"]
            torch.save({"model": model.state_dict(), "use_fft": not args.no_fft, "val": m},
                       os.path.join(args.out, "antispoof.pt"))
    print(f"best val ACER {best:.4f}")


if __name__ == "__main__":
    main()
