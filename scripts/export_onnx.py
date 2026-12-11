"""Export a trained backbone to ONNX and check it against PyTorch.

  python scripts/export_onnx.py runs/recognition/best.pt weights/arcface_ir50.onnx
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from faceattend.models import build_backbone  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu")
    model = build_backbone(ck["arch"], ck.get("embedding_size", 512))
    model.load_state_dict(ck["backbone"])
    model.eval()

    x = torch.randn(1, 3, 112, 112)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    kw = dict(input_names=["input"], output_names=["embedding"],
              dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=args.opset)
    try:
        # newer torch defaults to the dynamo exporter, which needs onnxscript; the old one is enough here
        torch.onnx.export(model, x, args.output, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, x, args.output, **kw)
    print(f"wrote {args.output}")

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed, skipping the numerical check")
        return
    sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    xb = torch.randn(4, 3, 112, 112)
    ref = model(xb).detach().numpy()
    out = sess.run(None, {"input": xb.numpy()})[0]
    cos = (ref * out).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(out, axis=1))
    print(f"max abs diff {np.abs(ref - out).max():.2e}, min cosine {cos.min():.6f}")


if __name__ == "__main__":
    main()
