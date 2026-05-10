"""FCM membership math: live cycle must compute μ from saved centroids without re-fitting."""
from __future__ import annotations

import numpy as np

from src.train.cluster import fcm_membership


def test_membership_sums_to_one():
    centroids = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, -1.0]])
    pts = np.array([[0.5, 0.5], [-0.5, -0.5], [0.0, 0.0]])
    mu = fcm_membership(pts, centroids, m=2.0)
    assert mu.shape == (3, 3)
    assert np.allclose(mu.sum(axis=1), 1.0)


def test_point_at_centroid_has_dominant_membership():
    centroids = np.array([[0.0, 0.0], [10.0, 10.0]])
    mu = fcm_membership(np.array([[0.01, 0.01]]), centroids, m=2.0)
    assert mu[0, 0] > mu[0, 1]
