"""Unit tests: diagonal GMM with EM (S-JEPA soft anchor)."""

import numpy as np
import pytest

from prever_bias.data.gmm import DiagonalGMM


def _two_blobs(n=200, d=4, sep=10.0, seed=0):
    rng = np.random.default_rng(seed)
    x = np.concatenate(
        [
            rng.normal(loc=-sep / 2, scale=0.5, size=(n // 2, d)),
            rng.normal(loc=sep / 2, scale=0.5, size=(n - n // 2, d)),
        ]
    )
    return x.astype(np.float64)


def test_posterior_rows_sum_to_one():
    gmm = DiagonalGMM(n_components=2, seed=0).fit(_two_blobs())
    post = gmm.soft_posteriors(_two_blobs())
    assert post.shape == (200, 2)
    assert np.allclose(post.sum(axis=1), 1.0, atol=1e-8)


def test_two_blobs_recovered():
    x = _two_blobs()
    gmm = DiagonalGMM(n_components=2, seed=0).fit(x)
    post = gmm.soft_posteriors(x)
    hard = post.argmax(axis=1)
    # first 100 samples are blob A, next 100 blob B; recovery should be near-perfect
    assert (hard[:100] == hard[0]).mean() > 0.95
    assert (hard[100:] == hard[100]).mean() > 0.95
    assert hard[0] != hard[100]


def test_utilization_entropy_high_for_separated_blobs():
    gmm = DiagonalGMM(n_components=2, seed=0).fit(_two_blobs())
    ent = gmm.cluster_utilization_entropy(_two_blobs())
    assert ent > 0.5 * np.log(2)  # both clusters used (max = log 2)


def test_unfitted_raises():
    gmm = DiagonalGMM(n_components=2)
    with pytest.raises(RuntimeError):
        gmm.soft_posteriors(np.zeros((4, 3)))


def test_fit_rejects_bad_shape():
    gmm = DiagonalGMM(n_components=2)
    with pytest.raises(ValueError):
        gmm.fit(np.zeros(10))