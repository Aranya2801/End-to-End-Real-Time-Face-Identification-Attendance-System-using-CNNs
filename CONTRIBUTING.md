# Contributing

Issues and pull requests are welcome.

```bash
pip install -r requirements-dev.txt
pip install --no-deps facenet-pytorch
ruff check faceattend tests scripts
pytest -q
```

Please add a test with any change to the matching, tracking, metrics or
attendance logic. The tests use a fake detector and embedder (see
`tests/conftest.py`), so they do not need model weights or a GPU.

If a change affects accuracy, include the output of the relevant script in
`faceattend/evaluation/` before and after the change.

Never commit face images, `data/`, or trained weights.
