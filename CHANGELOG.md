# Changelog

## 0.3.0 - 2026-12-11

The earlier versions of this repository only had the README, Docker and
config files describing the planned system. This release adds the code.

- Recognition pipeline: MTCNN / YuNet detection, 5-point similarity
  alignment, FaceNet (pretrained) and IResNet / MobileFaceNet backbones
- ArcFace, CosFace and normalised softmax heads with a training script
- Multi-template gallery with open-set threshold and runner-up margin
- IoU tracker with quality-weighted embedding pooling per track
- Passive anti-spoofing CNN (RGB + FFT branches) and landmark motion check
- Attendance rules: per-person shifts, grace period, cooldown, weekends and
  holidays, late / early leave / absent in day reports
- FastAPI API, dashboard, CSV export, multi-camera runner with reconnect
- Evaluation: LFW 10-fold verification, open-set 1:N (DIR at FPIR), video
  pooling ablation, latency benchmark
- Tests for all of the above, GitHub Actions CI

Removed the Postgres / Redis / Next.js / Kubernetes setup from the old
plan. SQLite and one Python process are enough for this scale, and the
old compose files referenced services that did not exist.
