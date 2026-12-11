"""Open-set 1:N identification, which is what an attendance system actually does.

Half of the identities (with enough images) are enrolled with
--templates images each. Remaining images of enrolled people are mated
probes; all images of the other half are non-mated probes (strangers
walking past the camera). We report rank-1 and DIR at fixed FPIR, and
compare two ways of scoring a person with several templates:

  max   max cosine over the person's templates (what Gallery uses)
  mean  cosine to the normalised mean template

  python -m faceattend.evaluation.identification --root data/lfw --templates 3
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np

from ..data import scan_folder
from .common import add_model_args, build_from_args, embed_paths, run_tag, save_json
from .metrics import dir_fpir_curve, open_set_identification


def split(paths, labels, templates: int, seed: int):
    rng = random.Random(seed)
    by_id: dict[int, list[str]] = {}
    for p, lab in zip(paths, labels):
        by_id.setdefault(lab, []).append(p)
    eligible = sorted(k for k, v in by_id.items() if len(v) > templates)
    rng.shuffle(eligible)
    enrolled = set(eligible[: len(eligible) // 2])
    gallery, probes = {}, []
    for k, files in by_id.items():
        files = files[:]
        rng.shuffle(files)
        if k in enrolled:
            gallery[k] = files[:templates]
            probes += [(f, k) for f in files[templates:]]
        else:
            probes += [(f, k) for f in files]
    return gallery, probes


def score_matrix(emb, gallery, probes, mode: str):
    gids = sorted(gallery)
    P = np.stack([emb[f] for f, _ in probes])
    if mode == "mean":
        G = []
        for g in gids:
            m = np.mean([emb[f] for f in gallery[g]], 0)
            G.append(m / np.linalg.norm(m))
        return P @ np.stack(G).T, gids
    S = np.full((len(P), len(gids)), -1.0, np.float32)
    for j, g in enumerate(gids):
        S[:, j] = (P @ np.stack([emb[f] for f in gallery[g]]).T).max(1)
    return S, gids


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--templates", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3, help="repeat with different random splits")
    ap.add_argument("--out", default="results")
    add_model_args(ap)
    args = ap.parse_args(argv)

    paths, labels, classes = scan_folder(args.root)
    embedder, detector = build_from_args(args)
    tag = run_tag(args, embedder)
    emb, _ = embed_paths(paths, embedder, detector, args.cache, tag + ("-al" if args.aligned else ""))

    results = {"tag": tag, "templates": args.templates, "dataset": os.path.basename(os.path.normpath(args.root))}
    curves = {}
    for mode in ("max", "mean"):
        runs = []
        for seed in range(args.seeds):
            gallery, probes = split(paths, labels, args.templates, seed)
            gallery = {k: [f for f in v if f in emb] for k, v in gallery.items()}
            gallery = {k: v for k, v in gallery.items() if v}
            probes = [(f, k) for f, k in probes if f in emb]
            S, gids = score_matrix(emb, gallery, probes, mode)
            pid = [k for _, k in probes]
            runs.append(open_set_identification(S, gids, pid))
            if seed == 0:
                curves[mode] = dir_fpir_curve(S, gids, pid)
        keys = [k for k in runs[0] if not k.startswith("threshold") and not k.startswith("n_")]
        agg = {k: float(np.mean([r[k] for r in runs])) for k in keys}
        agg.update({k + "_std": float(np.std([r[k] for r in runs])) for k in keys})
        agg.update(n_mated=runs[0]["n_mated"], n_nonmated=runs[0]["n_nonmated"],
                   gallery_size=len(gallery))
        results[mode] = agg
        dirs = "  ".join(f"{k} {v * 100:.2f}" for k, v in agg.items()
                         if k.startswith("dir@") and not k.endswith("_std"))
        print(f"[{tag} / {mode}] rank1 {agg['rank1'] * 100:.2f}  {dirs}")

    save_json(results, os.path.join(args.out, f"identification_{tag}_t{args.templates}.json"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    for mode, (fpir, dir_, _) in curves.items():
        ax.plot(np.clip(fpir, 1e-4, 1), dir_, label=f"{mode} over templates")
    ax.set_xscale("log")
    ax.set_xlabel("FPIR (strangers accepted)")
    ax.set_ylabel("DIR (enrolled people correctly identified)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"dir_fpir_{tag}_t{args.templates}.png"), dpi=150)


if __name__ == "__main__":
    main()
