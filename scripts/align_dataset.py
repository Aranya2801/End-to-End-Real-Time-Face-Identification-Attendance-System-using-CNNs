"""Detect and align every image in an identity folder tree.

  # 112x112 crops for training / evaluating ArcFace models
  python scripts/align_dataset.py data/lfw data/lfw_112 --size 112

  # 2.7x context crops for the anti-spoof model
  python scripts/align_dataset.py data/spoof_raw/train/live data/spoof/train/live --mode context --size 80

Keeps the folder structure and file names. Images with no detectable face
are listed in <out>/failed.txt instead of being silently dropped. If an
image has several faces, the one closest to the centre is used.
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from faceattend.alignment import align_face, crop_scaled  # noqa: E402
from faceattend.detection import MTCNNDetector  # noqa: E402

EXT = (".jpg", ".jpeg", ".png", ".bmp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--mode", choices=["align", "context"], default="align")
    ap.add_argument("--scale", type=float, default=2.7, help="context crop scale")
    ap.add_argument("--min-face", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    files = []
    for dirpath, _, names in os.walk(args.src):
        files += [os.path.join(dirpath, n) for n in names if n.lower().endswith(EXT)]
    files.sort()
    print(f"{len(files)} images")
    det = MTCNNDetector(min_face=args.min_face, min_prob=0.8, device=args.device)
    failed = []

    def out_path(f):
        rel = os.path.relpath(f, args.src)
        return os.path.join(args.dst, os.path.splitext(rel)[0] + ".jpg")

    def load(f):
        return f, cv2.imread(f)

    with ThreadPoolExecutor(4) as pool:   # overlap disk reads with detection
        for i, (f, img) in enumerate(pool.map(load, files)):
            dst = out_path(f)
            if args.skip_existing and os.path.exists(dst):
                continue
            if img is None:
                failed.append(f)
                continue
            dets = det(img)
            if not dets:
                failed.append(f)
                continue
            h, w = img.shape[:2]
            d = min(dets, key=lambda d: np.hypot((d.box[0] + d.box[2]) / 2 - w / 2, (d.box[1] + d.box[3]) / 2 - h / 2))
            if args.mode == "align":
                crop = align_face(img, d.landmarks, d.box, args.size)
            else:
                crop = crop_scaled(img, d.box, args.scale, args.size)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            cv2.imwrite(dst, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(files)}  failed so far: {len(failed)}")

    os.makedirs(args.dst, exist_ok=True)
    with open(os.path.join(args.dst, "failed.txt"), "w") as fh:
        fh.write("\n".join(failed))
    print(f"done, {len(failed)} images without a face (see failed.txt)")


if __name__ == "__main__":
    main()
