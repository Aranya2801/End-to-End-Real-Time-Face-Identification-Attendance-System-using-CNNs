"""Enrolled identities and open-set matching.

Each person can have several templates (one per enrollment photo). A probe
is scored against a person as the max cosine similarity over that person's
templates. Max works better than comparing against the mean template when
the enrollment photos differ a lot (glasses / no glasses, lighting), and
with only 3-10 photos per person the extra cost is nothing.

Open-set decision: the probe is accepted as the best-scoring person only if

    best >= threshold   and   best - second_best >= margin

The margin rule cuts down confusions between look-alikes (siblings, people
with very similar photos) at almost no cost to the true accept rate.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass

import numpy as np


@dataclass
class Match:
    person_id: str | None   # None means "unknown"
    score: float            # best similarity, even when rejected
    runner_up: float
    candidate: str | None   # best-scoring id, before the open-set decision


class Gallery:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self._emb = np.zeros((0, dim), np.float32)
        self._owner: list[str] = []
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(set(self._owner))

    @property
    def people(self) -> list[str]:
        return sorted(set(self._owner))

    def count(self, person_id: str) -> int:
        return sum(1 for o in self._owner if o == person_id)

    def add(self, person_id: str, embeddings: np.ndarray) -> None:
        embeddings = np.atleast_2d(np.asarray(embeddings, np.float32))
        if embeddings.shape[1] != self.dim:
            if len(self._owner) == 0:
                self.dim = embeddings.shape[1]
                self._emb = np.zeros((0, self.dim), np.float32)
            else:
                raise ValueError(f"embedding dim {embeddings.shape[1]} != gallery dim {self.dim}")
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True).clip(1e-8)
        with self._lock:
            self._emb = np.vstack([self._emb, embeddings])
            self._owner.extend([person_id] * len(embeddings))

    def remove(self, person_id: str) -> int:
        with self._lock:
            keep = [i for i, o in enumerate(self._owner) if o != person_id]
            removed = len(self._owner) - len(keep)
            self._emb = self._emb[keep]
            self._owner = [self._owner[i] for i in keep]
        return removed

    def scores(self, probes: np.ndarray) -> tuple[list[str], np.ndarray]:
        """Per-person scores for each probe: returns (ids, matrix of shape (n_probes, n_people))."""
        probes = np.atleast_2d(probes).astype(np.float32)
        with self._lock:
            emb, owner = self._emb, list(self._owner)
        ids = sorted(set(owner))
        if not ids:
            return ids, np.zeros((len(probes), 0), np.float32)
        sims = probes @ emb.T
        idx = {p: i for i, p in enumerate(ids)}
        cols = np.array([idx[o] for o in owner])
        out = np.full((len(probes), len(ids)), -1.0, np.float32)
        # max over templates per person
        for c in range(len(ids)):
            out[:, c] = sims[:, cols == c].max(axis=1)
        return ids, out

    def match(self, probe: np.ndarray, threshold: float, margin: float = 0.0) -> Match:
        ids, s = self.scores(probe)
        if not ids:
            return Match(None, -1.0, -1.0, None)
        row = s[0]
        order = np.argsort(-row)
        best = float(row[order[0]])
        second = float(row[order[1]]) if len(order) > 1 else -1.0
        cand = ids[order[0]]
        ok = best >= threshold and (best - second) >= margin
        return Match(cand if ok else None, best, second, cand)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with self._lock:
            tmp = path + ".tmp.npz"
            np.savez(tmp, emb=self._emb, owner=np.array(json.dumps(self._owner)))
            os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "Gallery":
        data = np.load(path)
        g = cls(int(data["emb"].shape[1]) if data["emb"].size else 512)
        g._emb = data["emb"].astype(np.float32)
        g._owner = json.loads(str(data["owner"]))
        return g

    @classmethod
    def load_or_new(cls, path: str) -> "Gallery":
        return cls.load(path) if os.path.exists(path) else cls()
