# Roadmap

Results first:

- [ ] Run E2 and E4 on LFW and E5 on YouTube Faces, fill in docs/experiments.md
- [ ] Margin loss ablation (E3) on CASIA-WebFace, needs GPU time
- [ ] Collect a small spoof set (phone replays and prints) with the actual
      entrance camera and train the anti-spoof model on it

Then:

- [ ] Learned face quality (MagFace feature norm) instead of the hand-made score
- [ ] ByteTrack instead of the IoU tracker for crowded scenes
- [ ] SCRFD detector for small and high-angle CCTV faces
- [ ] ONNX Runtime inference path for the embedding model
- [ ] Per-demographic-group error rates in the identification report
- [ ] Self-enrollment from a few frames of the actual camera, with admin approval
