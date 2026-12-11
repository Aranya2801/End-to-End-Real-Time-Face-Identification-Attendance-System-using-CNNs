import numpy as np

from faceattend.evaluation.metrics import (
    auc,
    eer,
    kfold_accuracy,
    open_set_identification,
    roc,
    tar_at_far,
    verification_report,
)


def test_perfect_separation():
    s = np.r_[np.linspace(0.6, 0.9, 50), np.linspace(-0.2, 0.3, 50)]
    y = np.r_[np.ones(50, bool), np.zeros(50, bool)]
    folds = np.arange(100) % 10
    rep = verification_report(s, y, folds)
    assert rep["accuracy"] == 1.0 and rep["auc"] == 1.0 and rep["eer"] == 0.0
    assert 0.3 <= rep["threshold"] <= 0.6


def test_roc_endpoints_and_auc_random():
    rng = np.random.default_rng(0)
    s = rng.random(4000)
    y = rng.random(4000) > 0.5
    far, tar, _ = roc(s, y)
    assert far[0] == 0 and tar[0] == 0 and far[-1] == 1 and tar[-1] == 1
    assert abs(auc(far, tar) - 0.5) < 0.03


def test_eer_gaussians():
    rng = np.random.default_rng(1)
    gen = rng.normal(1.0, 1.0, 20000)
    imp = rng.normal(-1.0, 1.0, 20000)
    s = np.r_[gen, imp]
    y = np.r_[np.ones(20000, bool), np.zeros(20000, bool)]
    e, t = eer(s, y)
    # for two unit gaussians 2 apart the EER is Phi(-1) ~ 0.1587 at threshold 0
    assert abs(e - 0.1587) < 0.01 and abs(t) < 0.05
    tar, _ = tar_at_far(s, y, 0.1587)
    assert abs(tar - 0.8413) < 0.01


def test_kfold_threshold_comes_from_other_folds():
    s = np.array([0.9, 0.1] * 10)
    y = np.array([True, False] * 10)
    r = kfold_accuracy(s, y, np.repeat(np.arange(10), 2))
    assert r["accuracy"] == 1.0 and len(r["fold_acc"]) == 10


def test_open_set_identification():
    # 3 enrolled ids; probes: 3 mated (one wrong), 2 strangers
    S = np.array([
        [0.9, 0.1, 0.2],   # id0, correct
        [0.2, 0.8, 0.1],   # id1, correct
        [0.7, 0.1, 0.3],   # id2, wrongly matched to id0
        [0.4, 0.3, 0.2],   # stranger
        [0.1, 0.2, 0.6],   # stranger, high score
    ])
    r = open_set_identification(S, ["id0", "id1", "id2"], ["id0", "id1", "id2", "x", "y"], fpir_targets=(0.0, 0.5))
    assert np.isclose(r["rank1"], 2 / 3)
    # at FPIR 0 the threshold must sit above 0.6 -> only the 0.9 and 0.8 matches pass
    assert np.isclose(r["dir@fpir=0"], 2 / 3)
    assert r["n_mated"] == 3 and r["n_nonmated"] == 2
