"""The layer types: :class:`Dense` and :class:`Dropout`.

Layers follow the column-vector convention used throughout the library:
an activation matrix has shape ``(units, samples)``, where every column
is one training sample and every row is one neuron.
"""

import numpy as np

import activations

__all__ = ["Dense", "Dropout"]


class Dense:
    """A fully connected layer with an element-wise activation.

    Parameters
    ----------
    dim : int
        Number of neurons in this layer.
    activation : str
        One of the names in :mod:`activations`, e.g. ``'relu'``,
        ``'sigmoid'``, ``'tanh'``, ``'leaky_relu'``, or ``'softmax'``.
        ``'linear'`` (no activation) is also supported.
    """

    def __init__(self, dim, activation):
        self.dim = int(dim)
        self.weights = None
        self.biases = None
        self.prev_layer_dim = None
        self.dW = None
        self.dB = None
        self.activation = activation
        self.dropFlag = False

    def __repr__(self):
        return f"<Dense dim={self.dim} activation={self.activation!r}>"

    # -- initialization ----------------------------------------------------

    def comp(self, prev_layer_dim):
        """Initialize weights and biases from the previous layer's size.

        ``prev_layer_dim`` must be provided (the input dimensionality).
        The first layer of a model gets its input dimension set
        automatically from the training data by
        :meth:`~models.Sequential.forward_prop`.
        """
        if prev_layer_dim is None:
            raise ValueError(
                "comp() requires prev_layer_dim (e.g. the number of input "
                "features); set it explicitly or let the Sequential model "
                "infer it from the training data"
            )
        self.prev_layer_dim = int(prev_layer_dim)
        self.weights = np.random.rand(self.dim, self.prev_layer_dim) - 0.5
        self.biases = np.random.rand(self.dim, 1) - 0.5

    def get_prev_layer_dim(self):
        return self.prev_layer_dim

    def set_prev_layer_dim(self, prev_layer_dim):
        self.prev_layer_dim = int(prev_layer_dim)

    def get_layer_dim(self):
        return int(self.dim)

    # -- weight access -----------------------------------------------------

    def get_weights(self):
        return self.weights

    def set_weights(self, weights, biases=None):
        """Overwrite this layer's weights and biases (e.g. from a save)."""
        weights = np.asarray(weights, dtype=float)
        if weights.ndim != 2 or weights.shape[0] != self.dim:
            raise ValueError(
                f"weights must have shape ({self.dim}, prev_dim), got {weights.shape}"
            )
        self.weights = weights
        self.prev_layer_dim = int(weights.shape[1])
        if biases is not None:
            biases = np.asarray(biases, dtype=float)
            if biases.shape != (self.dim, 1):
                raise ValueError(
                    f"biases must have shape ({self.dim}, 1), got {biases.shape}"
                )
            self.biases = biases

    def get_biases(self):
        return self.biases

    def set_dW(self, dW):
        self.dW = dW

    def set_dB(self, dB):
        self.dB = dB

    def set_dropFlag(self, flag):
        self.dropFlag = bool(flag)

    # -- forward / backward ------------------------------------------------

    def forward_pass(self, inArray):
        """Forward pass: ``z = W x + b`` then apply the activation."""
        inArray = np.asarray(inArray, dtype=float)
        z = self.weights.dot(inArray) + self.biases
        a = activations.get(self.activation)(z)
        return [z, a]

    def backward_pass(self, z, a, dZ0, w, m):
        """Backward pass for a layer whose activation is *not* softmax.

        Computes the upstream gradient ``dZ1`` for the previous layer and
        stores this layer's ``dW``/``dB``. ``a`` is the activation of the
        layer feeding into this one (or the raw input for layer 0).
        """
        if self.activation == "relu":
            dZ1 = w.T.dot(dZ0) * activations.deriv_relu(z)
        elif self.activation == "sigmoid":
            dZ1 = w.T.dot(dZ0) * activations.deriv_sigmoid(z)
        elif self.activation == "tanh":
            dZ1 = w.T.dot(dZ0) * activations.deriv_tanh(z)
        elif self.activation == "leaky_relu":
            dZ1 = w.T.dot(dZ0) * activations.deriv_leaky_relu(z)
        elif self.activation == "linear":
            dZ1 = w.T.dot(dZ0)
        else:
            # softmax layers are handled in Sequential.backward_prop, which
            # computes the combined softmax x cross-entropy gradient itself.
            raise ValueError(
                f"backward_pass does not support activation {self.activation!r}"
            )
        self.dW = (1 / m) * dZ1.dot(a.T)
        self.dB = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)
        return dZ1

    def update(self, alpha):
        """Apply one gradient-descent step: ``W -= alpha * dW``."""
        if self.dW is None or self.dB is None:
            raise RuntimeError(
                "no gradients stored; run backward_prop before update"
            )
        self.weights = self.weights - alpha * self.dW
        self.biases = self.biases - alpha * self.dB


class Dropout:
    """Inverted dropout: zero out a fraction of activations during training.

    Parameters
    ----------
    rate : float
        Fraction of activations to zero out, in ``[0, 1)``. ``0.0``
        disables dropout; ``1.0`` is rejected (it would destroy all
        signal and divide by zero in the inverted scaling).

    The surviving activations are scaled by ``1 / (1 - rate)`` (inverted
    dropout), so the expected sum of activations is preserved between
    training and inference. During inference the layer is simply skipped.
    """

    def __init__(self, rate):
        rate = float(rate)
        if not (0.0 <= rate < 1.0):
            raise ValueError(
                f"dropout rate must satisfy 0 <= rate < 1, got {rate}"
            )
        self.rate = rate
        self.mask = None

    def __repr__(self):
        return f"<Dropout rate={self.rate}>"

    def comp(self, shape):
        """Compatibility no-op: dropout layers carry no parameters."""

    def drop(self, a):
        """Return ``a`` with ``rate``-fraction of entries zeroed out.

        The input is never mutated; a scaled copy is returned. The mask
        is stored on the layer so tests and callers can inspect it.
        """
        a = np.asarray(a, dtype=float).copy()
        if self.rate == 0.0:
            self.mask = np.ones(a.shape, dtype=bool)
            return a
        self.mask = np.random.choice(
            [0, 1], size=a.shape, p=(self.rate, 1.0 - self.rate)
        ).astype(bool)
        a[~self.mask] = 0.0
        return a * (1.0 / (1.0 - self.rate))