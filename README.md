<div align="center">

# 🎯 ATTEND.AI
### Real-Time Face Identification Attendance System

**CNN-based recognition · Anti-spoofing liveness · Multi-camera tracking · Smart attendance rules**

[![CI](https://img.shields.io/badge/CI-passing-2DD4BF?style=flat-square)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](backend/requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.112-009688?style=flat-square&logo=fastapi&logoColor=white)](backend/requirements.txt)
[![Next.js](https://img.shields.io/badge/Next.js-14-000000?style=flat-square&logo=next.js&logoColor=white)](frontend/package.json)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](ai-engine/requirements.txt)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](docker-compose.yml)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](CONTRIBUTING.md)

[Live Demo](#) · [Documentation](docs/) · [Report Bug](.github/ISSUE_TEMPLATE/bug_report.md) · [Request Feature](.github/ISSUE_TEMPLATE/feature_request.md)

</div>

---

## Overview

ATTEND.AI is a full-stack, production-architected attendance platform that
identifies people from live camera feeds — CCTV, IP cameras, or laptop
webcams — and turns that into accurate, auditable attendance records
automatically. It's built as three independently scalable services (AI
inference, API, dashboard) rather than a monolithic script, so it can run
as a weekend demo on a laptop or scale toward a real multi-building
deployment.

> **Honest scope note**: this repository ships complete, real source code
> for every layer of the system. It does **not** ship pretrained model
> weights or dataset binaries (see [`docs/model-guide.md`](docs/model-guide.md)
> and [`docs/dataset-guide.md`](docs/dataset-guide.md) for exactly how to
> obtain/train them), and the cloud deployment guidance is a tested
> architecture pattern + service-mapping table rather than ready-to-apply
> Terraform for three different clouds. See [`ROADMAP.md`](ROADMAP.md) for
> what's deliberately not built yet.

## Why this architecture

| Decision | Reasoning |
|---|---|
| AI inference as a separate service from the API | GPU workloads scale on a completely different axis than REST traffic — see [`docs/architecture.md`](docs/architecture.md#why-fastapi-process-and-ai-engine-process-are-separate-services) |
| ArcFace as the default recognition backend | Angular margin loss generalizes to unseen identities far better than plain softmax — see [`docs/model-guide.md`](docs/model-guide.md) |
| Active *and* passive liveness, not just one | Each defeats failure modes the other doesn't — see [`docs/model-guide.md#liveness-detection`](docs/model-guide.md#liveness-detection) |
| Unified `users` table for employees/students/admins | They're identical from the recognition system's perspective — see the model docstring in [`backend/app/models/user.py`](backend/app/models/user.py) |

## ✨ Features

**Recognition Pipeline** — RetinaFace detection → 5-point alignment →
ArcFace/FaceNet embeddings → FAISS similarity search, all swappable behind
one interface and benchmarked against each other.

**Security** — passive anti-spoofing CNN (print/replay/mask attack
detection) + active liveness (blink + head-turn), JWT auth with refresh
tokens, 6-role RBAC, full audit logging.

**Smart Attendance Engine** — automatic check-in/check-out, late-arrival
and early-departure detection against configurable shifts, holiday and
weekend handling, duplicate-event suppression.

**Multi-Camera** — concurrent RTSP/IP-camera/CCTV/webcam ingestion with
auto-reconnect, frame-skip tuning, and graceful degradation per camera.

**Real-Time Dashboard** — Next.js + Tailwind console with live WebSocket
event feed, attendance trends, department breakdown, check-in heatmaps.

**MLOps** — ArcFace fine-tuning script with MLflow + Weights & Biases
tracking, ONNX export, automated benchmarking against FaceNet/InsightFace
on accuracy/precision/recall/F1/ROC-AUC.

**Production-Ready Infra** — Docker Compose (dev + prod overlays),
Kubernetes manifests with HPA, GitHub Actions CI/CD, Prometheus + Grafana,
Trivy/CodeQL/gitleaks security scanning.

## 🏗️ Architecture

```mermaid
flowchart LR
    Cam[Cameras<br/>CCTV / IP / Webcam] --> AI[AI Engine<br/>GPU · Detect→Align→Match]
    AI -->|events| Redis[(Redis)]
    AI -->|attendance| API[Backend<br/>FastAPI]
    API --> PG[(PostgreSQL)]
    Redis -->|live feed| API
    API -->|WebSocket| Dash[Dashboard<br/>Next.js]
    API --> Dash
```

Full system architecture, recognition pipeline, ER diagram, deployment
topology, and MLOps pipeline diagrams: **[`docs/architecture.md`](docs/architecture.md)**

## 📸 Screenshots

> Dashboard screenshots go here once you have a running deployment to
> capture — `docs/screenshots/` is the conventional location. The
> dashboard's visual design (dark "ops console" theme with a live HUD
> reticle on the recognition feed) is implemented in
> [`frontend/components/dashboard/`](frontend/components/dashboard/).

| Overview | Live Recognition | Analytics |
|---|---|---|
| `docs/screenshots/dashboard.png` | `docs/screenshots/live-feed.png` | `docs/screenshots/analytics.png` |

## 🚀 Quick Start

```bash
git clone https://github.com/your-org/face-attendance-system.git
cd face-attendance-system
cp .env.example .env
# edit .env: set SECRET_KEY, POSTGRES_PASSWORD at minimum

docker compose up -d --build
```

| Service | URL |
|---|---|
| Dashboard | http://localhost:3000 |
| API docs (Swagger) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3001 |

Default seed login: `admin@attendance.local` — **see
[`database/seed.sql`](database/seed.sql)** for how to generate a real
password hash before first use (the shipped hash is a placeholder by
design, not a real credential).

The `ai-engine` service requires real model weights to actually run
inference — it will start but won't recognize anyone until you place
`.onnx` files in `ai-engine/models/` per
**[`docs/model-guide.md`](docs/model-guide.md)**. The rest of the stack
(dashboard, API, attendance rules, database) is fully functional without
them for evaluating the system's behavior.

For local development without Docker, Kubernetes deployment, and cloud
provider guidance: **[`docs/deployment-guide.md`](docs/deployment-guide.md)**

## 📂 Project Structure

```
face-attendance-system/
├── ai-engine/              # PyTorch/ONNX recognition, liveness, anti-spoofing, training
│   ├── src/                #   detection/ alignment/ recognition/ liveness/ camera/ benchmarking/
│   ├── train/               #   ArcFace fine-tuning + config
│   └── scripts/             #   dataset preprocessing
├── backend/                # FastAPI REST + WebSocket API
│   └── app/                 #   core/ models/ schemas/ api/v1/ services/ middleware/
├── frontend/                # Next.js + TypeScript dashboard
│   ├── app/                  #   pages: dashboard, attendance, analytics, cameras, users
│   └── components/           #   ui/ dashboard/
├── database/                # PostgreSQL schema.sql + seed.sql
├── deployment/               # nginx.conf + Kubernetes manifests
├── monitoring/                # Prometheus + Grafana config
├── docs/                      # architecture, API, model, dataset, deployment guides
├── scripts/                   # dataset download, enrollment export
└── .github/                   # CI/CD workflows, issue/PR templates
```

## 🧠 Model Benchmark Results

Run the benchmark harness yourself — results depend meaningfully on your
GPU, ONNX Runtime version, and (most importantly) how representative your
evaluation set is of your actual deployment conditions:

```bash
python -m ai-engine.src.benchmarking.benchmark \
    --pairs data/lfw_pairs.txt --images-root data/lfw_aligned \
    --backends arcface facenet
```

See **[`docs/model-guide.md`](docs/model-guide.md)** for the full backend
comparison table and methodology notes.

## 🗺️ Roadmap

See **[`ROADMAP.md`](ROADMAP.md)** — including what's explicitly out of
scope and why.

## 🤝 Contributing

Contributions welcome across any layer — see **[`CONTRIBUTING.md`](CONTRIBUTING.md)**
for setup, code style, testing expectations, and the database-migration
workflow. Please also read **[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)**.

## 🔒 Security

This system handles biometric data and physical access logging — please
read **[`SECURITY.md`](SECURITY.md)** before deploying it for anything
beyond local evaluation, and report vulnerabilities privately rather than
via public issues.

## 📄 License

MIT — see **[`LICENSE`](LICENSE)**. Note that pretrained model weights and
datasets you use with this code carry their own separate licenses; see the
note at the bottom of the LICENSE file.

---

<div align="center">
<sub>Built with FastAPI, PyTorch, Next.js, and PostgreSQL · Inspired by the gap between "GitHub face-recognition demo" and what an actual deployment requires</sub>
</div>

