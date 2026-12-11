"""1:1 verification benchmark (LFW protocol or generated pairs).

  python -m faceattend.evaluation.verification \
      --root data/lfw --pairs data/pairs.txt --backend facenet

  # any identity folder, pairs generated on the fly
  python -m faceattend.evaluation.verification --root data/my_faces --make-pairs 3000

Writes results/verification_<tag>.json and a ROC plot.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from ..data import make_pairs, read_pairs, scan_folder
from .common import add_model_args, build_from_args, embed_paths, run_tag, save_json
from .metrics import roc, verification_report


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, (far, tar) in curves.items():
        ax.plot(np.clip(far, 1e-5, 1), tar, label=name)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_xlabel("False accept rate")
    ax.set_ylabel("True accept rate")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pairs", help="LFW-format pairs file")
    ap.add_argument("--ext", default=".jpg")
    ap.add_argument("--make-pairs", type=int, default=0, help="generate this many pairs instead of reading a file")
    ap.add_argument("--out", default="results")
    add_model_args(ap)
    args = ap.parse_args(argv)

    if args.pairs:
        pairs = read_pairs(args.pairs, args.root, args.ext)
    else:
        paths, labels, _ = scan_folder(args.root)
        pairs = make_pairs(paths, labels, args.make_pairs or 6000)
    print(f"{len(pairs)} pairs, {sum(p.same for p in pairs)} genuine")

    embedder, detector = build_from_args(args)
    tag = run_tag(args, embedder)
    files = [p.a for p in pairs] + [p.b for p in pairs]
    emb, _ = embed_paths(files, embedder, detector, args.cache, tag + ("-al" if args.aligned else ""))

    keep = [p for p in pairs if p.a in emb and p.b in emb]
    if len(keep) < len(pairs):
        print(f"skipping {len(pairs) - len(keep)} pairs with unreadable images")
    scores = np.array([float(emb[p.a] @ emb[p.b]) for p in keep])
    labels = np.array([p.same for p in keep])
    folds = np.array([p.fold for p in keep])

    rep = verification_report(scores, labels, folds)
    rep.update(tag=tag, n_pairs=len(keep), dataset=os.path.basename(os.path.normpath(args.root)),
               genuine_mean=float(scores[labels].mean()), impostor_mean=float(scores[~labels].mean()))
    print(f"[{tag}] acc {rep['accuracy'] * 100:.2f} +- {rep['std'] * 100:.2f}  auc {rep['auc']:.4f}  "
          f"eer {rep['eer'] * 100:.2f}%  tar@far=1e-3 {rep['tar@far=0.001'] * 100:.2f}%  thr {rep['threshold']:.3f}")

    save_json(rep, os.path.join(args.out, f"verification_{tag}.json"))
    far, tar, _ = roc(scores, labels)
    np.savez(os.path.join(args.out, f"roc_{tag}.npz"), far=far, tar=tar, scores=scores, labels=labels)
    plot_roc({tag: (far, tar)}, os.path.join(args.out, f"roc_{tag}.png"))


if __name__ == "__main__":
    main()
