"""Activation functions and their derivatives.

All activations operate element-wise on numpy arrays and are
vectorized, so they work on scalars, 1-D arrays, or the (units, samples)
column-vector convention used throughout this library.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------


def relu(z):
    """Rectified Linear Unit: ``max(z, 0)``."""
    return np.maximum(z, 0)


def leaky_relu(z, alpha=0.01):
    """Leaky ReLU: ``z`` for ``z > 0``, else ``alpha * z``."""
    return np.where(z > 0, z, alpha * z)


def sigmoid(z):
    """Logistic sigmoid in ``(0, 1)``. Numerically stable via clipping."""
    z = np.clip(z, -709, 709)
    return 1.0 / (1.0 + np.exp(-z))


def tanh(z):
    """Hyperbolic tangent in ``(-1, 1)``."""
    return np.tanh(z)


def softmax(z):
    """Row-wise softmax across the class axis (axis 0).

    Input is expected in the ``(classes, samples)`` column-vector
    convention: every *column* of the output sums to 1 and can be read
    as a probability distribution over the classes for that sample.

    Max-subtraction keeps the computation numerically stable for large
    logits (avoids ``exp`` overflow).
    """
    z = np.asarray(z, dtype=float)
    if z.ndim == 1:
        z = z.reshape(-1, 1)
    shifted = z - np.max(z, axis=0, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=0, keepdims=True)


# ---------------------------------------------------------------------------
# Derivatives (for backpropagation)
# ---------------------------------------------------------------------------


def deriv_relu(z):
    """Derivative of ReLU: 1 where ``z > 0``, else 0."""
    return (z > 0).astype(float)


def deriv_leaky_relu(z, alpha=0.01):
    """Derivative of leaky ReLU."""
    return np.where(z > 0, 1.0, alpha).astype(float)


def deriv_sigmoid(z):
    """Derivative of the sigmoid at ``z`` (pre-activation)."""
    s = sigmoid(z)
    return s * (1.0 - s)


def deriv_tanh(z):
    """Derivative of tanh at ``z`` (pre-activation)."""
    return 1.0 - np.tanh(z) ** 2


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_UNSUPPORTED_MSG = 'Unknown activation {!r}; supported: {}'


def _supported():
    return ", ".join(sorted(_FUNCTIONS))


_FUNCTIONS = {
    "relu": relu,
    "leaky_relu": leaky_relu,
    "sigmoid": sigmoid,
    "tanh": tanh,
    "softmax": softmax,
    "linear": lambda z: z,
}


def get(name):
    """Return the activation function registered under ``name``."""
    if name not in _FUNCTIONS:
        raise ValueError(_UNSUPPORTED_MSG.format(name, _supported()))
    return _FUNCTIONS[name]


def derivative_of(name, alpha=0.01):
    """Return the derivative function registered under ``name``."""
    derivs = {
        "relu": deriv_relu,
        "leaky_relu": deriv_leaky_relu,
        "sigmoid": deriv_sigmoid,
        "tanh": deriv_tanh,
        "softmax": lambda z: np.ones_like(z),
        "linear": lambda z: np.ones_like(z),
    }
    if name not in derivs:
        raise ValueError(_UNSUPPORTED_MSG.format(name, _supported()))
    if name == "leaky_relu":
        return lambda z: deriv_leaky_relu(z, alpha)
    return derivs[name]