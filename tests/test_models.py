"""Numerical and behavioral checks for the NumPy probes."""

import numpy as np
import pytest

from byteintent.models import _loss_and_grad, knn_predict, logits, train


def test_knn_blocking_and_ties():
    bank = np.array([[0, 1], [0, -1], [1, 0], [5, 0]])
    labels = np.array([2, 1, 0, 3])
    queries = np.array([[0, 0], [0, -1], [6, 0]])
    for batch_size in (1, 2, 128):
        pred = knn_predict(bank, labels, queries, k=1, batch_size=batch_size)
        np.testing.assert_array_equal(pred, [2, 1, 3])
    # First two rows are selected among three equidistant candidates.
    assert knn_predict(bank, labels, queries[:1], k=2)[0] == 1
    with pytest.raises(ValueError):
        knn_predict(bank, labels, queries, k=5)


@pytest.mark.parametrize("hidden", [0, 4])
def test_manual_gradients(hidden):
    rng = np.random.default_rng(10)
    x = rng.normal(size=(5, 3))
    y = np.array([1, 0, 1, 0, 0])
    params = {"head": rng.normal(size=(hidden or 3, 2)), "bias": rng.normal(size=2)}
    if hidden:
        params["encoder"] = rng.normal(size=(3, hidden))
        params["offset"] = rng.normal(size=hidden)
    _, analytic = _loss_and_grad(params, x, y, 0.08)
    step = 1e-5
    for name, value in params.items():
        numerical = np.empty_like(value)
        for index in np.ndindex(value.shape):
            initial = value[index]
            value[index] = initial + step
            plus = _loss_and_grad(params, x, y, 0.08)[0]
            value[index] = initial - step
            minus = _loss_and_grad(params, x, y, 0.08)[0]
            value[index] = initial
            numerical[index] = (plus - minus) / (2 * step)
        np.testing.assert_allclose(analytic[name], numerical, atol=1e-7, rtol=1e-5)


def test_stable_cross_entropy():
    params = {"head": np.array([[1000.0, -1000.0]]), "bias": np.zeros(2)}
    loss, grads = _loss_and_grad(params, np.ones((1, 1)), np.array([1]), 0)
    assert loss == pytest.approx(2000)
    np.testing.assert_allclose(grads["head"], [[1, -1]])


@pytest.mark.parametrize("hidden", [0, 16])
def test_learning_and_repeatability(hidden):
    x = np.eye(3, dtype=np.float32).repeat(8, axis=0)
    y = np.arange(3).repeat(8)
    kwargs = dict(hidden=hidden, seed=42, batch_size=7, epochs=12)
    first = train(x, y, **kwargs)
    second = train(x, y, **kwargs)
    np.testing.assert_array_equal(logits(first, x).argmax(axis=1), y)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
