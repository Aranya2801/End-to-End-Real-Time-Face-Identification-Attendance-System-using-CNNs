"""Inference speed of each model at batch 1 (one face) and batch 4.

  python -m faceattend.evaluation.latency --device cpu --threads 4

Detection speed depends on the image content (MTCNN's later stages only
run on candidate windows), so for the detector pass a real photo with
--image; without one only the recognition models are timed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import cv2
import numpy as np
import torch

from ..models import MobileFaceNet, build_backbone


def time_fn(fn, warmup=3, runs=20):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 90))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--image", help="photo with a face, to time the detector")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", default="results/latency.json")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    models = {
        "mobilefacenet": MobileFaceNet(128),
        "ir18": build_backbone("ir18"),
        "ir50": build_backbone("ir50"),
    }
    try:
        from facenet_pytorch import InceptionResnetV1
        models["facenet (inception-resnet-v1)"] = InceptionResnetV1()
    except ImportError:
        pass

    res = {"device": args.device, "torch_threads": torch.get_num_threads(),
           "cpu": platform.processor() or platform.machine(), "models": {}}
    for name, m in models.items():
        m = m.to(args.device).eval()
        size = 160 if name.startswith("facenet") else 112
        params = sum(p.numel() for p in m.parameters()) / 1e6
        row = {"params_m": round(params, 2), "input": size}
        for b in (1, 4):
            x = torch.randn(b, 3, size, size, device=args.device)
            with torch.no_grad():
                med, p90 = time_fn(lambda m=m, x=x: m(x), runs=args.runs)
            row[f"b{b}_ms"] = round(med, 2)
            row[f"b{b}_p90_ms"] = round(p90, 2)
        res["models"][name] = row
        print(f"{name:32} {params:6.2f}M  b1 {row['b1_ms']:7.2f} ms  b4 {row['b4_ms']:7.2f} ms")

    if args.image:
        from ..detection import MTCNNDetector
        img = cv2.imread(args.image)
        img = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])))
        det = MTCNNDetector(min_face=40, device=args.device)
        med, p90 = time_fn(lambda: det(img), runs=args.runs)
        res["mtcnn_640_ms"] = round(med, 2)
        print(f"{'mtcnn @ 640px':32}          {med:7.2f} ms")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
