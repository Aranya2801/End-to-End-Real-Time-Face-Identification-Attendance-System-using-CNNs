# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Nothing yet — this is where your next PR's entry goes.

## [1.0.0] — 2026-06-20

### Added
- Initial public release.
- **AI Engine**: RetinaFace-based detection, 5-point landmark alignment,
  ArcFace (default) and FaceNet recognition backends behind a shared
  interface, FAISS-backed similarity matching, MobileNetV3 passive
  anti-spoofing classifier, EAR-based blink + head-turn active liveness,
  multi-camera RTSP/webcam/CCTV stream manager, ArcFace fine-tuning script
  with MLflow/W&B tracking and ONNX export, model benchmarking harness.
- **Backend**: FastAPI REST + WebSocket API, JWT auth with refresh tokens,
  RBAC across 6 roles, smart attendance engine (late/early-departure
  detection, multi-shift support, holiday/weekend handling, duplicate
  suppression), Redis-backed rate limiting, audit logging, Alembic
  migrations.
- **Frontend**: Next.js 14 + TypeScript dashboard — overview, attendance
  log, analytics (trend chart + department breakdown + check-in heatmap),
  camera management, people management, real-time live-feed panel over
  WebSocket.
- **Database**: PostgreSQL schema covering users, departments, shifts,
  holidays, cameras, face embeddings, attendance records, audit logs.
- **MLOps/DevOps**: Docker Compose (dev + prod overlay), Kubernetes
  manifests, GitHub Actions CI (lint/test/build), Docker image publishing,
  security scanning (pip-audit, npm audit, gitleaks, Trivy, CodeQL),
  Prometheus + Grafana monitoring.
- **Docs**: architecture diagrams (Mermaid), API guide, model guide,
  dataset guide, deployment guide.

[Unreleased]: https://github.com/your-org/face-attendance-system/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/your-org/face-attendance-system/releases/tag/v1.0.0
