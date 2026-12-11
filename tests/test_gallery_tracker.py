import numpy as np

from faceattend.gallery import Gallery
from faceattend.liveness import nonrigid_motion
from faceattend.tracker import IoUTracker, iou, pool_embeddings


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def test_open_set_threshold_and_margin(tmp_path):
    g = Gallery(3)
    g.add("a", [unit([1, 0, 0]), unit([1, 0.2, 0])])
    g.add("b", [unit([0, 1, 0])])
    m = g.match(unit([1, 0.1, 0]), threshold=0.9)
    assert m.person_id == "a"
    # stranger: far from everyone
    assert g.match(unit([0, 0, 1]), threshold=0.5).person_id is None
    # ambiguous between a and b: rejected by the margin rule, but still reports the candidate
    m = g.match(unit([1, 1, 0]), threshold=0.5, margin=0.2)
    assert m.person_id is None and m.candidate in ("a", "b")

    path = str(tmp_path / "g.npz")
    g.save(path)
    g2 = Gallery.load(path)
    assert g2.people == ["a", "b"] and g2.count("a") == 2
    assert g2.remove("a") == 2 and g2.people == ["b"]


def test_max_over_templates():
    g = Gallery(2)
    g.add("p", [unit([1, 0]), unit([0, 1])])
    ids, s = g.scores(unit([0, 1])[None])
    assert np.isclose(s[0, 0], 1.0)


def test_iou():
    a = np.array([0, 0, 10, 10.0])
    assert iou(a, a) == 1.0
    assert iou(a, np.array([20, 20, 30, 30.0])) == 0.0
    assert np.isclose(iou(a, np.array([5, 0, 15, 10.0])), 50 / 150)


def test_tracker_keeps_ids_and_drops_old_tracks():
    t = IoUTracker(0.3, max_missed=2)
    a = t.update([np.array([0, 0, 50, 50.0]), np.array([100, 100, 150, 150.0])])
    b = t.update([np.array([102, 101, 152, 151.0]), np.array([3, 2, 53, 52.0])])
    assert b == [a[1], a[0]]
    for _ in range(3):
        t.update([])
    assert t.tracks == {}


def test_quality_pooling_prefers_good_frames():
    good = unit([1, 0, 0])
    bad = unit([0, 1, 0])
    E = np.stack([good, good, bad])
    q_weighted = pool_embeddings(E, np.array([0.9, 0.9, 0.05]), "quality")
    plain = pool_embeddings(E, np.array([0.9, 0.9, 0.05]), "mean")
    assert q_weighted @ good > plain @ good
    assert np.allclose(pool_embeddings(E, np.array([0.1, 0.9, 0.2]), "best"), good)


def test_nonrigid_motion_ignores_rigid_movement():
    base = np.array([[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]], np.float32)
    rigid = []
    for k in range(6):
        ang = np.deg2rad(3 * k)
        r = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) * (1 + 0.05 * k)
        rigid.append(base @ r.T + 7 * k)
    assert nonrigid_motion(rigid) < 1e-3
    rng = np.random.default_rng(0)
    alive = [base + rng.normal(0, 1.0, base.shape) for _ in range(6)]
    assert nonrigid_motion(alive) > 0.01
