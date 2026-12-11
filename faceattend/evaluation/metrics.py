"""Verification and open-set identification metrics.

Conventions: higher score = more likely the same person. "genuine" means
mated pairs / probes whose identity is enrolled, "impostor" the opposite.
"""

from __future__ import annotations

import numpy as np


def roc(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns FAR, TAR and the thresholds, sorted by decreasing threshold."""
    scores = np.asarray(scores, np.float64)
    labels = np.asarray(labels, bool)
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    # keep the last index of each run of equal scores
    keep = np.r_[np.diff(s) != 0, True]
    tar = np.r_[0.0, tp[keep] / max(y.sum(), 1)]
    far = np.r_[0.0, fp[keep] / max((~y).sum(), 1)]
    thr = np.r_[np.inf, s[keep]]
    return far, tar, thr


def auc(far: np.ndarray, tar: np.ndarray) -> float:
    return float(np.trapezoid(tar, far)) if hasattr(np, "trapezoid") else float(np.trapz(tar, far))


def tar_at_far(scores, labels, target_far: float) -> tuple[float, float]:
    """Highest TAR with FAR <= target. Returns (tar, threshold)."""
    far, tar, thr = roc(scores, labels)
    ok = np.where(far <= target_far)[0]
    i = ok[-1]
    return float(tar[i]), float(thr[i])


def eer(scores, labels) -> tuple[float, float]:
    far, tar, thr = roc(scores, labels)
    frr = 1 - tar
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thr[i])


def best_threshold(scores, labels) -> tuple[float, float]:
    """Threshold that maximises accuracy on the given set, and that accuracy."""
    scores = np.asarray(scores)
    labels = np.asarray(labels, bool)
    cand = np.unique(scores)
    # midpoints between neighbouring scores generalise a little better than the scores themselves
    mids = np.r_[cand[0] - 1e-6, (cand[:-1] + cand[1:]) / 2, cand[-1] + 1e-6]
    accs = [((scores >= t) == labels).mean() for t in mids]
    k = int(np.argmax(accs))
    return float(mids[k]), float(accs[k])


def kfold_accuracy(scores, labels, folds) -> dict:
    """LFW protocol: pick the threshold on 9 folds, test on the 10th."""
    scores = np.asarray(scores)
    labels = np.asarray(labels, bool)
    folds = np.asarray(folds)
    accs, thrs = [], []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        t, _ = best_threshold(scores[tr], labels[tr])
        thrs.append(t)
        accs.append(float(((scores[te] >= t) == labels[te]).mean()))
    return {"accuracy": float(np.mean(accs)), "std": float(np.std(accs)),
            "threshold": float(np.mean(thrs)), "fold_acc": accs}


def verification_report(scores, labels, folds) -> dict:
    far, tar, _ = roc(scores, labels)
    rep = kfold_accuracy(scores, labels, folds)
    rep["auc"] = auc(far, tar)
    rep["eer"], rep["eer_threshold"] = eer(scores, labels)
    for f in (1e-1, 1e-2, 1e-3):
        rep[f"tar@far={f:g}"] = tar_at_far(scores, labels, f)[0]
    return rep


def open_set_identification(score_matrix: np.ndarray, gallery_ids: list, probe_ids: list,
                            fpir_targets=(0.01, 0.05, 0.1)) -> dict:
    """score_matrix[i, j] = similarity of probe i to gallery identity j.

    Mated probes have their identity in gallery_ids, non-mated probes do not.
    Following the NIST FRVT 1:N conventions:
      DIR(t)  = fraction of mated probes whose top-1 is correct AND score >= t
      FPIR(t) = fraction of non-mated probes whose top-1 score >= t
      FNIR    = 1 - DIR
    """
    S = np.asarray(score_matrix)
    gid = np.asarray(gallery_ids)
    pid = np.asarray(probe_ids)
    top = S.argmax(1)
    top_s = S.max(1)
    mated = np.isin(pid, gid)
    correct = gid[top] == pid

    out = {"n_mated": int(mated.sum()), "n_nonmated": int((~mated).sum()),
           "rank1": float(correct[mated].mean()) if mated.any() else float("nan")}
    # rank-5 for reference
    if S.shape[1] >= 5 and mated.any():
        top5 = np.argsort(-S, 1)[:, :5]
        out["rank5"] = float(np.mean([pid[i] in gid[top5[i]] for i in np.where(mated)[0]]))
    if (~mated).any() and mated.any():
        nm = np.sort(top_s[~mated])[::-1]
        for f in fpir_targets:
            k = int(np.floor(f * len(nm)))
            # threshold just above the k-th highest non-mated score
            t = nm[k] + 1e-9 if k < len(nm) else -np.inf
            dir_ = float(np.mean(correct[mated] & (top_s[mated] >= t)))
            out[f"dir@fpir={f:g}"] = dir_
            out[f"threshold@fpir={f:g}"] = float(t)
    return out


def dir_fpir_curve(score_matrix, gallery_ids, probe_ids, n: int = 200):
    S = np.asarray(score_matrix)
    gid, pid = np.asarray(gallery_ids), np.asarray(probe_ids)
    top_s, top = S.max(1), S.argmax(1)
    mated = np.isin(pid, gid)
    correct = gid[top] == pid
    ts = np.linspace(top_s.min(), top_s.max(), n)
    fpir = np.array([(top_s[~mated] >= t).mean() for t in ts])
    dir_ = np.array([(correct[mated] & (top_s[mated] >= t)).mean() for t in ts])
    return fpir, dir_, ts
