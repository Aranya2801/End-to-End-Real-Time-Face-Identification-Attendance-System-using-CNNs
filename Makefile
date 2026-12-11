PY ?= python

.PHONY: install test lint serve run demo latency clean

install:
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install --no-deps facenet-pytorch

test:
	$(PY) -m pytest -q

lint:
	ruff check faceattend tests scripts

serve:
	$(PY) -m faceattend serve

run:
	$(PY) -m faceattend run --source 0 --show

latency:
	$(PY) -m faceattend.evaluation.latency

# needs data/lfw and data/pairs.txt, see docs/experiments.md
lfw:
	$(PY) -m faceattend.evaluation.verification --root data/lfw --pairs data/pairs.txt --backend facenet

clean:
	find . -name __pycache__ -type d -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
