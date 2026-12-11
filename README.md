# Real-time face identification attendance system

Marks attendance from a camera feed. A CNN detects and aligns each face,
a second CNN turns it into a 512-d embedding, and the embedding is matched
against the enrolled people. Matches become check-in / check-out records
with late and early-leave rules, and a small dashboard shows the day.

The focus is the recognition side rather than the web app: open-set matching (most faces a door camera sees are not in
the gallery, so "who is the closest person" is the wrong question),
identity decisions per track instead of per frame, and an evaluation
setup that measures the system the way it is used (1:N with strangers,
on video) in addition to LFW pair accuracy.

```
camera ──► MTCNN ──► 5-point ──► CNN embedding ──► IoU tracker ──► pooled ──► open-set ──► attendance
           detect    align       (FaceNet or        (one track      embedding  match       rules + SQLite
                     112/160px    own ArcFace)       per face)       (quality-  (threshold
                                                                     weighted)  + margin)
```

## What is in here

| Part | File | Notes |
|---|---|---|
| Detection | `faceattend/detection.py` | MTCNN (default, gives landmarks), YuNet, Haar |
| Alignment | `faceattend/alignment.py` | Umeyama similarity transform to the ArcFace 5-point template |
| Embedding CNNs | `faceattend/models/backbones.py` | IResNet-18/34/50, MobileFaceNet |
| Margin losses | `faceattend/models/heads.py` | ArcFace, CosFace, normalised softmax |
| Pretrained model | `faceattend/embedder.py` | InceptionResnetV1 trained on VGGFace2 (facenet-pytorch) |
| Matching | `faceattend/gallery.py` | multi-template gallery, threshold + runner-up margin |
| Tracking | `faceattend/tracker.py` | IoU tracker, best / mean / quality-weighted pooling |
| Face quality | `faceattend/quality.py` | sharpness, size, pose, detector score |
| Anti-spoofing | `faceattend/models/antispoof.py`, `liveness.py` | RGB + FFT two-branch CNN, landmark motion check |
| Attendance rules | `faceattend/attendance.py` | shifts, grace period, cooldown, weekends, holidays |
| API + dashboard | `faceattend/api.py`, `static/index.html` | FastAPI, plain JS, CSV export |
| Training | `faceattend/training/` | recognition (margin loss) and anti-spoof training |
| Evaluation | `faceattend/evaluation/` | LFW protocol, open-set 1:N, video pooling ablation, latency |

The method and the reasoning behind each choice are in
[docs/method.md](docs/method.md). Experiment protocols and results are in
[docs/experiments.md](docs/experiments.md).

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/Aranya2801/End-to-End-Real-Time-Face-Identification-Attendance-System-using-CNNs.git
cd End-to-End-Real-Time-Face-Identification-Attendance-System-using-CNNs
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps facenet-pytorch
```

`facenet-pytorch` is installed with `--no-deps` because it pins an old
torch version. Only its MTCNN and InceptionResnetV1 code is used, and both
work with current torch. The MTCNN weights ship inside the package; the
FaceNet weights (107 MB) are downloaded on first use.

## Usage

Enroll people. The easiest way is one folder per person, named by their
ID, with 3 to 10 photos taken under different lighting:

```
data/people/
  21051234/  front.jpg  left.jpg  glasses.jpg ...
  21051301/  ...
```

```bash
python -m faceattend enroll-dir data/people --department CSE
```

Or one at a time:

```bash
python -m faceattend add-person "Riya Sen" --id 21051234 --department CSE
python -m faceattend enroll 21051234 photos/riya/
```

Run recognition on a webcam, a video file or an RTSP camera:

```bash
python -m faceattend run --source 0 --show
python -m faceattend run --source rtsp://user:pass@192.168.1.20/stream1 --every 2
python -m faceattend run --source 0 rtsp://... --name gate lab     # two cameras
```

Start the dashboard and API on http://localhost:8000 (add `--camera 0`
to run a camera in the same process):

```bash
python -m faceattend serve
python -m faceattend report --day 2026-12-11      # same data in the terminal
```

Settings live in `configs/default.yaml`. Any value can be overridden
from the environment, e.g. `FA_RECOGNITION__THRESHOLD=0.6`. Set
`FA_API__API_KEY` before the API is reachable from other machines.

With Docker: `cp .env.example .env && docker compose up --build`.

### API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | enrolled count |
| GET / POST | `/api/people` | list / create people |
| DELETE | `/api/people/{id}` | deactivate and delete face templates |
| POST | `/api/people/{id}/enroll` | multipart image upload |
| POST | `/api/identify` | identify faces in one image, `mark=true` also records attendance |
| GET | `/api/attendance?day=YYYY-MM-DD` | day report with summary |
| GET | `/api/attendance.csv` | same as CSV |
| GET | `/api/events`, `/api/unknown`, `/api/history` | sightings, unknown faces, daily counts |

Interactive docs at `/docs`.

## Training your own model

The default backend is the pretrained FaceNet model, which is good enough
to run the system. To train an IResNet with ArcFace loss instead (needs a
GPU for anything beyond a small dataset):

```bash
# 1. align the training set (CASIA-WebFace or similar) to 112x112
python scripts/align_dataset.py data/casia_raw data/casia_112
python scripts/align_dataset.py data/lfw data/lfw_112

# 2. train, validating on LFW pairs every epoch
python -m faceattend.training.train_recognition --data data/casia_112 \
    --arch ir50 --head arcface --epochs 20 --batch 256 --amp \
    --val-root data/lfw_112 --val-pairs data/pairs.txt --out runs/ir50_arcface

# 3. use it
cp runs/ir50_arcface/best.pt weights/arcface_ir50.pt
FA_RECOGNITION__BACKEND=arcface python -m faceattend run --source 0 --show
```

`scripts/export_onnx.py` exports a checkpoint to ONNX and checks the
output against PyTorch. The anti-spoofing model is trained with
`faceattend.training.train_antispoof` (see the docstring for the folder
layout).

## Evaluation

```bash
# 1:1 verification, LFW 10-fold protocol
python -m faceattend.evaluation.verification --root data/lfw --pairs data/pairs.txt

# open-set 1:N identification, closest to how an attendance camera is used
python -m faceattend.evaluation.identification --root data/lfw --templates 3

# per-frame vs track-level identity on video (YouTube Faces layout)
python -m faceattend.evaluation.video_ablation --root data/ytf/frame_images_DB

# speed of each model on this machine
python -m faceattend.evaluation.latency --image some_photo.jpg
```

Each script writes a JSON file (and a plot where it makes sense) to
`results/`. Measured so far, on a 2 vCPU Intel Xeon @ 2.10GHz with no GPU
(median of 20 runs, one face):

| Model | Params | Input | ms / face |
|---|---|---|---|
| MobileFaceNet | 1.0 M | 112 | 11.8 |
| IResNet-18 | 24.0 M | 112 | 32.7 |
| IResNet-50 | 43.6 M | 112 | 72.1 |
| InceptionResnetV1 (FaceNet) | 23.5 M | 160 | 41.4 |
| MTCNN detection, 640 px frame | | | 86.1 |

On that machine the full pipeline with FaceNet ran at about 150 ms per
frame with one face, so roughly 6-7 fps. That is enough for a door camera,
because a person stays in view for a second or two and the tracker needs
3 frames. Accuracy numbers go in [docs/experiments.md](docs/experiments.md)
once the LFW and YouTube Faces runs are done; for reference, facenet-pytorch
reports 99.65% LFW accuracy for the VGGFace2 model used here.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests cover alignment maths, the margin heads (including a small
training run that must separate synthetic classes), gallery matching,
the tracker, all metrics against cases with known answers, the attendance
rules, and the API end to end with a fake detector and embedder so they run
in a few seconds without model weights.

## Privacy

Face embeddings are biometric data under the DPDP Act 2023 in India, GDPR
in the EU and similar laws elsewhere. Get consent before enrolling anyone,
keep `data/` off shared drives and out of git (it is in `.gitignore`), and
delete a person's templates when they leave (`DELETE /api/people/{id}`
does this). More in [SECURITY.md](SECURITY.md).

## License

MIT for the code. Pretrained weights and datasets have their own licences,
see the note in [LICENSE](LICENSE).
