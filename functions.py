"""Helper functions for labels, predictions, and loss computation."""

import numpy as np


def one_hot(y, num_classes=None):
    """One-hot encode integer class labels.

    Parameters
    ----------
    y : array-like
        Integer class labels (0-indexed), e.g. ``[0, 1, 2, 1]``.
    num_classes : int, optional
        Number of output columns. Defaults to ``max(y) + 1``.

    Returns
    -------
    ndarray of shape ``(num_classes, n)``
        One-hot matrix in the column-vector convention used by the rest
        of the library: column ``i`` holds the encoding of label ``y[i]``.
    """
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {y.shape}")
    if y.size == 0:
        raise ValueError("cannot one-hot encode an empty label array")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"labels must be integers, got dtype {y.dtype}")
    if y.min() < 0:
        raise ValueError(f"labels must be non-negative, got min {y.min()}")
    if num_classes is None:
        num_classes = int(y.max()) + 1
    num_classes = int(num_classes)
    if num_classes < int(y.max()) + 1:
        raise ValueError(
            f"num_classes={num_classes} too small for max label {y.max()}"
        )

    one_hot_y = np.zeros((num_classes, y.size), dtype=float)
    one_hot_y[y, np.arange(y.size)] = 1.0
    return one_hot_y


def get_predictions(a):
    """Argmax across the class axis (axis 0) -> predicted class per sample.

    Parameters
    ----------
    a : ndarray of shape ``(classes, samples)``
        Raw logits or probabilities.

    Returns
    -------
    ndarray of shape ``(samples,)`` with the winning class per column.
    """
    a = np.asarray(a)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"expected a (classes, samples) array, got shape {a.shape}")
    return np.argmax(a, axis=0)


def get_accuracy(predictions, labels):
    """Fraction of predictions matching the ground-truth labels.

    Parameters
    ----------
    predictions : array-like of shape ``(n,)``
        Predicted class indices (as returned by :func:`get_predictions`).
    labels : array-like of shape ``(n,)``
        Ground-truth class indices.
    """
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    if predictions.shape != labels.shape:
        raise ValueError(
            f"predictions {predictions.shape} and labels {labels.shape} must match"
        )
    if labels.size == 0:
        return 0.0
    return float(np.sum(predictions == labels) / labels.size)


def categorical_crossentropy(a, y):
    """Mean categorical cross-entropy between predictions and one-hot labels.

    ``a`` uses the ``(classes, samples)`` convention; ``y`` may be raw
    integer labels or a pre-computed one-hot matrix. The mean is taken
    over samples.

    Numerically stable: computes on ``log`` of the probabilities without
    ever feeding 0 into ``log``.
    """
    a = np.asarray(a, dtype=float)
    y = np.asarray(y)
    if y.ndim == 1:
        one_hot_y = one_hot(y, num_classes=a.shape[0])
    else:
        one_hot_y = np.asarray(y, dtype=float)
    if a.shape != one_hot_y.shape:
        raise ValueError(
            f"predictions {a.shape} and labels {one_hot_y.shape} must match"
        )
    eps = np.finfo(float).eps
    clipped = np.clip(a, eps, 1.0)
    return float(-np.sum(one_hot_y * np.log(clipped)) / one_hot_y.shape[1])