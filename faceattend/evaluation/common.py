from __future__ import annotations

import argparse
import hashlib
import json
import os

import cv2
import numpy as np

from ..alignment import align_face
from ..quality import face_quality


def add_model_args(ap: argparse.ArgumentParser):
    ap.add_argument("--backend", default="facenet", choices=["facenet", "arcface"])
    ap.add_argument("--checkpoint", default="weights/arcface_ir50.pt")
    ap.add_argument("--arch", default="ir50")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-flip", action="store_true", help="disable flip test-time augmentation")
    ap.add_argument("--aligned", action="store_true",
                    help="images are already aligned crops, skip detection")
    ap.add_argument("--cache", default="results/cache", help="embedding cache folder ('' to disable)")
    ap.add_argument("--tag", default=None, help="name used in output files")


def build_from_args(args):
    from ..embedder import load_arcface, load_facenet
    if args.backend == "facenet":
        emb = load_facenet(args.device, not args.no_flip)
    else:
        emb = load_arcface(args.checkpoint, args.arch, args.device, not args.no_flip)
    det = None
    if not args.aligned:
        from ..detection import MTCNNDetector
        det = MTCNNDetector(min_face=20, min_prob=0.8, device=args.device)
    return emb, det


def run_tag(args, embedder=None) -> str:
    if args.tag:
        return args.tag
    arch = getattr(embedder, "arch", args.arch)
    t = args.backend if args.backend == "facenet" else f"{args.backend}-{arch}"
    return t + ("" if not args.no_flip else "-noflip")


def load_face(path: str, size: int, detector) -> tuple[np.ndarray | None, float]:
    img = cv2.imread(path)
    if img is None:
        return None, 0.0
    if detector is None:
        crop = img if img.shape[:2] == (size, size) else cv2.resize(img, (size, size))
        return crop, face_quality(crop, np.array([0, 0, size, size], np.float32), None, 1.0)
    dets = detector(img)
    if not dets:
        # LFW style images are centred on the face: fall back to a centre crop
        h, w = img.shape[:2]
        s = min(h, w) * 0.5
        box = np.array([w / 2 - s / 2, h / 2 - s / 2, w / 2 + s / 2, h / 2 + s / 2], np.float32)
        crop = align_face(img, None, box, size)
        return crop, 0.0
    h, w = img.shape[:2]
    # pick the face nearest the image centre (LFW has other people in the background)
    d = min(dets, key=lambda d: np.hypot((d.box[0] + d.box[2]) / 2 - w / 2, (d.box[1] + d.box[3]) / 2 - h / 2))
    crop = align_face(img, d.landmarks, d.box, size)
    return crop, face_quality(crop, d.box, d.landmarks, d.score)


def embed_paths(paths: list[str], embedder, detector, cache_dir: str = "", tag: str = "",
                batch: int = 64, verbose: bool = True) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Embed a list of image files, with an optional on-disk cache keyed by
    (model tag, aligned/raw, file list)."""
    paths = sorted(set(paths))
    key = hashlib.sha1((tag + str(detector is None) + "\n".join(paths)).encode()).hexdigest()[:16]
    cache = os.path.join(cache_dir, f"{tag}_{key}.npz") if cache_dir else ""
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=False)
        names = json.loads(str(d["paths"]))
        return dict(zip(names, d["emb"])), dict(zip(names, d["qual"].tolist()))

    embs, quals = {}, {}
    buf, buf_p = [], []
    size = embedder.input_size

    def flush():
        if buf:
            e = embedder.embed(buf)
            for p, v in zip(buf_p, e):
                embs[p] = v
            buf.clear()
            buf_p.clear()

    missing = 0
    for i, p in enumerate(paths):
        crop, q = load_face(p, size, detector)
        if crop is None:
            missing += 1
            continue
        quals[p] = q
        buf.append(crop)
        buf_p.append(p)
        if len(buf) >= batch:
            flush()
        if verbose and (i + 1) % 500 == 0:
            print(f"  embedded {i + 1}/{len(paths)}")
    flush()
    if missing:
        print(f"  warning: {missing} images could not be read")
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        names = list(embs)
        np.savez(cache, paths=np.array(json.dumps(names)), emb=np.stack([embs[n] for n in names]),
                 qual=np.array([quals[n] for n in names]))
    return embs, quals


def save_json(obj: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
    print(f"saved {path}")
