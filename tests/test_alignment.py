import numpy as np

from faceattend.alignment import ARCFACE_112, align_face, similarity_transform, template


def apply(m, pts):
    return pts @ m[:, :2].T + m[:, 2]


def test_similarity_recovers_known_transform():
    ang, s, t = np.deg2rad(17), 1.8, np.array([40.0, -12.0])
    r = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    src = ARCFACE_112 * 1.3 + 5
    dst = src @ r.T + t
    m = similarity_transform(src, dst)
    assert np.allclose(apply(m, src), dst, atol=1e-3)


def test_landmarks_land_on_template():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
    lm = ARCFACE_112 * 2.0 + 30          # a face twice as large, shifted
    crop = align_face(img, lm, size=112)
    assert crop.shape == (112, 112, 3)
    m = similarity_transform(lm, template(112))
    assert np.allclose(apply(m, lm), template(112), atol=1e-3)


def test_no_reflection_for_mirrored_points():
    # mirrored landmarks can't be matched exactly by a rotation, but the
    # transform must still be a proper rotation (det > 0)
    src = ARCFACE_112.copy()
    dst = src.copy()
    dst[:, 0] = 112 - dst[:, 0]
    m = similarity_transform(src, dst)
    assert np.linalg.det(m[:, :2]) > 0


def test_box_fallback():
    img = np.zeros((200, 200, 3), np.uint8)
    img[50:150, 50:150] = 255
    crop = align_face(img, None, np.array([50, 50, 150, 150], np.float32), 112)
    assert crop.shape == (112, 112, 3)
    assert crop[56, 56].mean() > 200
