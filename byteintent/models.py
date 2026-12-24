"""NumPy probes for dense feature matrices with zero-based integer labels."""

import numpy as np


def _examples(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or not x.size or y.shape != (len(x),):
        raise ValueError("Expected a nonempty matrix and one label per row")
    if not np.issubdtype(y.dtype, np.integer) or y.min() < 0:
        raise ValueError("Labels must be nonnegative integers")
    return np.ascontiguousarray(x, dtype=np.result_type(x, np.float32)), y


def knn_predict(x_train, y_train, x, k=5, batch_size=128):
    """Exact Euclidean kNN. Ties favor earlier rows, then smaller class IDs."""
    bank, labels = _examples(x_train, y_train)
    x = np.asarray(x, dtype=bank.dtype)
    if x.ndim != 2 or x.shape[1] != bank.shape[1]:
        raise ValueError("Query features must match the training matrix")
    if not 1 <= k <= len(bank) or batch_size <= 0:
        raise ValueError("Require 1 <= k <= training size and positive batch_size")

    norm2 = np.einsum("ij,ij->i", bank, bank)
    result = np.empty(len(x), dtype=labels.dtype)
    for start in range(0, len(x), batch_size):
        block = x[start : start + batch_size]
        distances = block @ bank.T
        distances *= -2
        distances += norm2
        distances += np.einsum("ij,ij->i", block, block)[:, None]
        np.maximum(distances, 0, out=distances)
        # A stable sort also handles repeated feature vectors at the k-th boundary.
        neighbors = np.argsort(distances, axis=1, kind="stable")[:, :k]
        for offset, ids in enumerate(neighbors):
            result[start + offset] = np.bincount(labels[ids]).argmax()
    return result


def _forward(params, x):
    features = x
    if "encoder" in params:
        features = np.maximum(0, x @ params["encoder"] + params["offset"])
    return features @ params["head"] + params["bias"], features


def logits(params, x):
    """Return unnormalized class scores for a linear or a two-layer model."""
    return _forward(params, x)[0]


def _loss_and_grad(params, x, y, reg):
    scores, features = _forward(params, x)
    scores -= scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    denominator = probs.sum(axis=1, keepdims=True)
    idx = np.arange(len(y)), y
    loss = (np.log(denominator[:, 0]) - scores[idx]).mean()

    # dL/dscores for the mean cross-entropy. Reuse the probability buffer.
    delta = probs / denominator
    delta[idx] -= 1
    delta /= len(y)
    grads = {"head": features.T @ delta, "bias": delta.sum(axis=0)}
    if "encoder" in params:
        back = (delta @ params["head"].T) * (features > 0)
        grads["encoder"] = x.T @ back
        grads["offset"] = back.sum(axis=0)
    for key in ("head", "encoder"):
        if key in params:
            weights = params[key]
            loss += 0.5 * reg * np.sum(weights * weights)
            grads[key] += reg * weights
    return loss, grads


def train(
    x,
    y,
    *,
    hidden: int,
    seed: int,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 0.1,
    reg: float = 1e-4,
    alternate=None,
) -> dict[str, np.ndarray]:
    """Fit with momentum SGD and cosine learning-rate decay to 10% of lr.

    Set hidden=0 for multinomial logistic regression. A positive value sets
    the width of a single trainable ReLU layer. Only weights get L2 penalties.
    """
    x, y = _examples(x, y)
    if hidden < 0 or epochs < 1 or batch_size < 1 or lr <= 0 or reg < 0:
        raise ValueError("Invalid width, training schedule or regularization")
    rng = np.random.default_rng(seed)
    width, classes = x.shape[1], int(y.max()) + 1
    params = {}
    if hidden:
        params["encoder"] = rng.normal(0, np.sqrt(2 / width), (width, hidden)).astype(x.dtype)
        params["offset"] = np.zeros(hidden, dtype=x.dtype)
        params["head"] = rng.normal(0, np.sqrt(1 / hidden), (hidden, classes)).astype(x.dtype)
    else:
        params["head"] = np.zeros((width, classes), dtype=x.dtype)
    params["bias"] = np.zeros(classes, dtype=x.dtype)
    velocity = {key: np.zeros_like(value) for key, value in params.items()}

    if alternate is not None and alternate.shape != x.shape:
        raise ValueError("Alternate features must align with the training rows")
    # Separate RNG keeps initialization and minibatch order identical across arms.
    augment = np.random.default_rng(seed + 1000)
    for epoch in range(epochs):
        rate = lr * (0.55 + 0.45 * np.cos(np.pi * epoch / max(1, epochs - 1)))
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            rows = order[start : start + batch_size]
            batch = x[rows]
            if alternate is not None:
                mask = augment.random(len(rows)) < 0.5
                batch[mask] = alternate[rows[mask]]
            _, grads = _loss_and_grad(params, batch, y[rows], reg)
            for key in params:
                velocity[key] *= 0.9
                velocity[key] += grads[key]
                params[key] -= rate * velocity[key]
    return params
