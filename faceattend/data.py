"""Datasets and the LFW-style pairs file format."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def scan_folder(root: str, min_images: int = 1) -> tuple[list[str], list[int], list[str]]:
    """root/<identity>/<image>. Returns paths, integer labels, class names.
    Identities with fewer than min_images images are dropped."""
    classes, paths, labels = [], [], []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))
        if len(files) < min_images:
            continue
        idx = len(classes)
        classes.append(name)
        paths += [os.path.join(d, f) for f in files]
        labels += [idx] * len(files)
    return paths, labels, classes


class FaceFolder(Dataset):
    """Aligned face crops. Training-time augmentation is kept mild on purpose:
    the crops are already aligned, heavy geometric augmentation undoes that."""

    def __init__(self, root: str, size: int = 112, train: bool = True, min_images: int = 1):
        self.paths, self.labels, self.classes = scan_folder(root, min_images)
        self.size = size
        self.train = train

    def __len__(self):
        return len(self.paths)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        if random.random() < 0.5:
            img = img[:, ::-1]
        if random.random() < 0.3:
            # brightness / contrast jitter
            a = random.uniform(0.75, 1.25)
            b = random.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        if random.random() < 0.15:
            # simulate low-res CCTV faces: downscale then upscale
            s = random.choice([0.35, 0.5, 0.7])
            small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            img = cv2.resize(small, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        if random.random() < 0.1:
            k = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)
        return np.ascontiguousarray(img)

    def __getitem__(self, i):
        img = cv2.imread(self.paths[i])
        if img is None:
            raise IOError(self.paths[i])
        if img.shape[:2] != (self.size, self.size):
            img = cv2.resize(img, (self.size, self.size))
        if self.train:
            img = self._augment(img)
        x = (img[:, :, ::-1].astype(np.float32) - 127.5) / 127.5
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), self.labels[i]


@dataclass
class Pair:
    a: str
    b: str
    same: bool
    fold: int


def lfw_path(root: str, name: str, idx: int, ext: str = ".jpg") -> str:
    return os.path.join(root, name, f"{name}_{idx:04d}{ext}")


def read_pairs(path: str, root: str, ext: str = ".jpg") -> list[Pair]:
    """Reads the LFW pairs.txt format.

    First line: "<folds> <pairs_per_fold>" (e.g. "10 300"). Then per fold,
    `pairs_per_fold` matched lines "name i j" followed by the same number of
    mismatched lines "name1 i name2 j". Files without a header are read as one
    fold and the fold column is assigned round-robin later.
    """
    with open(path) as fh:
        lines = [ln.split() for ln in fh if ln.strip()]
    per = None
    if len(lines[0]) == 2 and all(t.isdigit() for t in lines[0]):
        per = int(lines[0][1])
        lines = lines[1:]
    pairs = []
    for k, t in enumerate(lines):
        if len(t) == 3:
            p = Pair(lfw_path(root, t[0], int(t[1]), ext), lfw_path(root, t[0], int(t[2]), ext), True, 0)
        elif len(t) == 4:
            p = Pair(lfw_path(root, t[0], int(t[1]), ext), lfw_path(root, t[2], int(t[3]), ext), False, 0)
        else:
            raise ValueError(f"bad pairs line {k + 2}: {' '.join(t)}")
        p.fold = k // (2 * per) if per else k % 10
        pairs.append(p)
    return pairs


def make_pairs(paths: list[str], labels: list[int], n_pairs: int = 6000, folds: int = 10, seed: int = 0) -> list[Pair]:
    """Build a balanced genuine/impostor pair list from any identity folder,
    for datasets that do not come with an official protocol."""
    rng = random.Random(seed)
    by_id: dict[int, list[str]] = {}
    for p, lab in zip(paths, labels):
        by_id.setdefault(lab, []).append(p)
    multi = [k for k, v in by_id.items() if len(v) >= 2]
    ids = list(by_id)
    if not multi or len(ids) < 2:
        raise ValueError("need at least one identity with 2+ images and 2+ identities")
    pairs = []
    for k in range(n_pairs // 2):
        i = rng.choice(multi)
        a, b = rng.sample(by_id[i], 2)
        pairs.append(Pair(a, b, True, k % folds))
        i, j = rng.sample(ids, 2)
        pairs.append(Pair(rng.choice(by_id[i]), rng.choice(by_id[j]), False, k % folds))
    return pairs
