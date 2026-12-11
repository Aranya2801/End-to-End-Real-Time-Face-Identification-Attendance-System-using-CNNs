"""Track-level pooling ablation on video clips.

Expects the YouTube Faces "frame_images_DB" layout, or anything like it:

    root/<identity>/<clip>/<frame>.jpg

For half of the identities the first clip is enrolled (its frames pooled
into one template). Every other clip is a probe: mated if the identity is
enrolled, non-mated otherwise. A probe track of N frames is built from N
frames sampled evenly across the clip, and pooled with each method:

  single   one random frame (what a per-frame system effectively does)
  best     the highest-quality frame
  mean     plain mean of embeddings
  quality  quality-weighted mean (the default in the live pipeline)

Run for N in --frames (default 1 3 5 10) to see how many frames a track
needs before it stops helping.

  python -m faceattend.evaluation.video_ablation --root data/ytf/frame_images_DB
"""

from __future__ import annotations

import argparse
import glob
import os
import random

import numpy as np

from ..tracker import pool_embeddings
from .common import add_model_args, build_from_args, embed_paths, run_tag, save_json
from .metrics import open_set_identification

MODES = ("single", "best", "mean", "quality")


def scan_clips(root: str, max_frames: int):
    clips = []
    for ident in sorted(os.listdir(root)):
        d = os.path.join(root, ident)
        if not os.path.isdir(d):
            continue
        for clip in sorted(os.listdir(d)):
            frames = sorted(glob.glob(os.path.join(d, clip, "*.jpg")))
            if len(frames) < 2:
                continue
            # subsample long clips so embedding the whole dataset stays tractable on CPU
            idx = np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).round().astype(int)
            clips.append((ident, clip, [frames[i] for i in sorted(set(idx))]))
    return clips


def pool(emb, qual, frames, mode, rng):
    E = np.stack([emb[f] for f in frames])
    Q = np.array([qual[f] for f in frames])
    if mode == "single":
        return E[rng.randrange(len(E))]
    return pool_embeddings(E, Q + 1e-3, mode)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--max-frames-per-clip", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    add_model_args(ap)
    args = ap.parse_args(argv)

    clips = scan_clips(args.root, args.max_frames_per_clip)
    idents = sorted({c[0] for c in clips})
    print(f"{len(clips)} clips, {len(idents)} identities")
    embedder, detector = build_from_args(args)
    tag = run_tag(args, embedder)
    emb, qual = embed_paths([f for c in clips for f in c[2]], embedder, detector, args.cache,
                            tag + ("-al" if args.aligned else ""))

    rng = random.Random(args.seed)
    shuffled = idents[:]
    rng.shuffle(shuffled)
    enrolled = set(shuffled[: len(shuffled) // 2])

    gallery, probes, seen = {}, [], set()
    for ident, _clip, frames in clips:
        frames = [f for f in frames if f in emb]
        if not frames:
            continue
        if ident in enrolled and ident not in seen:
            seen.add(ident)
            gallery[ident] = pool_embeddings(np.stack([emb[f] for f in frames]),
                                             np.array([qual[f] for f in frames]) + 1e-3, "quality")
        else:
            probes.append((ident, frames))
    gids = sorted(gallery)
    G = np.stack([gallery[g] for g in gids])

    results = {"tag": tag, "gallery": len(gids), "probes": len(probes)}
    for n in args.frames:
        for mode in MODES:
            if n == 1 and mode != "single":
                continue
            r = random.Random(args.seed)
            P = []
            for _, frames in probes:
                pick = [frames[i] for i in sorted(r.sample(range(len(frames)), min(n, len(frames))))]
                P.append(pool(emb, qual, pick, mode, r))
            S = np.stack(P) @ G.T
            res = open_set_identification(S, gids, [p[0] for p in probes])
            results[f"n{n}_{mode}"] = res
            print(f"N={n:<3} {mode:8} rank1 {res['rank1'] * 100:6.2f}  "
                  f"DIR@FPIR=1% {res.get('dir@fpir=0.01', float('nan')) * 100:6.2f}  "
                  f"DIR@FPIR=10% {res.get('dir@fpir=0.1', float('nan')) * 100:6.2f}")
    save_json(results, os.path.join(args.out, f"video_ablation_{tag}.json"))


if __name__ == "__main__":
    main()
