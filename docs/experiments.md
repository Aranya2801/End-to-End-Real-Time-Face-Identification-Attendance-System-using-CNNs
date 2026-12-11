# Experiments

Each experiment has a script in `faceattend/evaluation/` that writes JSON
to `results/`. Every number in the tables below comes from one of those
files. Experiments that have not been run yet only show the command.

## Data

| Dataset | Used for | Where to get it |
|---|---|---|
| LFW (13,233 images, 5,749 people) + `pairs.txt` | verification, open-set identification | vis-www.cs.umass.edu/lfw |
| YouTube Faces (3,425 clips, 1,595 people) | track pooling ablation | cs.tau.ac.il/~wolf/ytfaces |
| CASIA-WebFace (494k images, 10,575 people) | training IResNet / MobileFaceNet | via the InsightFace dataset page |
| CelebA-Spoof or OULU-NPU | anti-spoof training | licence agreement required |

LFW and CASIA have to be aligned first with
`scripts/align_dataset.py` if the ArcFace backend is used. The FaceNet
backend aligns on the fly.

## E1. Speed

`python -m faceattend.evaluation.latency --image photo.jpg`

2 vCPU Intel Xeon @ 2.10GHz, PyTorch 2.15 CPU, 2 threads, median of 20
runs (`results/latency_cpu_2vcpu.json`):

| Model | Params | b=1 (ms) | b=4 (ms) |
|---|---|---|---|
| MobileFaceNet | 1.0 M | 11.8 | 31.9 |
| IResNet-18 | 24.0 M | 32.7 | 99.0 |
| IResNet-50 | 43.6 M | 72.1 | 211.9 |
| InceptionResnetV1 (FaceNet) | 23.5 M | 41.4 | 93.4 |
| MTCNN at 640 px | | 86.1 | |

Detection is the larger cost on a CPU. Full pipeline with FaceNet and flip
TTA, one face in view: about 150 ms per frame (6-7 fps).

## E2. Verification on LFW

```bash
python -m faceattend.evaluation.verification --root data/lfw --pairs data/pairs.txt --backend facenet
python -m faceattend.evaluation.verification --root data/lfw --pairs data/pairs.txt --backend facenet --no-flip
python -m faceattend.evaluation.verification --root data/lfw_112 --pairs data/pairs.txt --aligned \
    --backend arcface --checkpoint runs/ir50_arcface/best.pt
```

Reports 10-fold accuracy (threshold picked on 9 folds, tested on the
10th), ROC AUC, EER and TAR at FAR = 1e-1, 1e-2, 1e-3. LFW has only 3,000
impostor pairs, so TAR at FAR=1e-3 rests on 3 impostor scores and should
be read with that in mind.

Reference: facenet-pytorch reports 99.65% for the VGGFace2 InceptionResnetV1.

| Model | Flip TTA | Accuracy | AUC | EER | TAR@FAR=1e-3 |
|---|---|---|---|---|---|
| FaceNet (VGGFace2) | yes | not run yet | | | |
| FaceNet (VGGFace2) | no | not run yet | | | |

## E3. Margin loss ablation

Same backbone (IResNet-50), data (CASIA-WebFace), schedule (20 epochs,
cosine LR from 0.1, batch 256) and seed, only the head changes:

```bash
for head in softmax cosface arcface; do
  python -m faceattend.training.train_recognition --data data/casia_112 --arch ir50 --head $head \
      --epochs 20 --batch 256 --amp --val-root data/lfw_112 --val-pairs data/pairs.txt --out runs/ir50_$head
done
```

Needs a GPU. Not run yet.

## E4. Open-set identification

```bash
python -m faceattend.evaluation.identification --root data/lfw --templates 1
python -m faceattend.evaluation.identification --root data/lfw --templates 3
```

Identities with more than `templates` images are split in half. One half is
enrolled, the other half only appears as non-mated probes (strangers).
Averaged over 3 random splits. Reported: rank-1 on mated probes, and DIR
(correct identity and above threshold) at FPIR of 1%, 5% and 10%. The
comparison of interest is max-over-templates against mean template.

Not run yet.

## E5. Per-frame vs track-level identity

```bash
python -m faceattend.evaluation.video_ablation --root data/ytf/frame_images_DB --frames 1 3 5 10
```

Half of the YTF identities are enrolled from their first clip. The other
clips are probes. For a track of N frames, compare a single random frame
(what a per-frame system effectively decides on) against best-frame,
mean and quality-weighted pooling. The question is whether pooling raises
DIR at a fixed FPIR, and how many frames it takes before more frames stop
helping.

Not run yet.

## E6. Anti-spoofing

```bash
python -m faceattend.training.train_antispoof --root data/spoof_crops
python -m faceattend.training.train_antispoof --root data/spoof_crops --no-fft
```

APCER, BPCER and ACER on the validation split, with and without the FFT
branch. Not run yet.
