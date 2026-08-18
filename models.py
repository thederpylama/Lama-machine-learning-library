"""The :class:`Sequential` model — Keras-like training/inference API."""

import numpy as np

import functions
from layers import Dense, Dropout

__version__ = "1.1.0"

__all__ = ["Sequential", "__version__"]


class Sequential:
    """A stack of layers trained end-to-end with gradient descent.

    Parameters
    ----------
    modelLayers : list of :class:`~layers.Dense` / :class:`~layers.Dropout`
        The layers, in forward order. All layers share one feature: the
        library uses column vectors, so a ``(features, samples)`` matrix
        is passed to :meth:`train` / :meth:`predict`.
    """

    def __init__(self, modelLayers):
        if not isinstance(modelLayers, (list, tuple)) or len(modelLayers) == 0:
            raise ValueError("Sequential requires a non-empty list of layers")
        self.modelLayers = list(modelLayers)
        self.dropLayers = []
        self._original_layers = list(modelLayers)
        self._check_topology()

    def _check_topology(self):
        """Validate the layer stack before anything runs."""
        for i, layer in enumerate(self.modelLayers):
            if not isinstance(layer, (Dense, Dropout)):
                raise TypeError(
                    f"layer {i} is {type(layer).__name__}, expected Dense or Dropout"
                )
            if isinstance(layer, Dropout) and i == 0:
                raise ValueError(
                    "Dropout cannot be the first layer of a Sequential model: "
                    "there is no activation to drop out."
                )

    # -- construction -------------------------------------------------------

    def compile(self):
        """Resolve dropout placement and initialize all layer weights.

        Dropout layers are separated from the dense stack because they
        carry no parameters; each dropout marks the dense layer *before*
        it as subject to dropout during the forward pass.
        """
        # Every dense layer followed by a dropout gets flagged; the first
        # layer cannot be a dropout (validated in __init__), so this is safe.
        for i, layer in enumerate(self.modelLayers):
            if isinstance(layer, Dropout):
                self.modelLayers[i - 1].set_dropFlag(True)
        self.dropLayers = [l for l in self.modelLayers if isinstance(l, Dropout)]
        self.modelLayers = [l for l in self.modelLayers if isinstance(l, Dense)]

        for i in range(len(self.modelLayers) - 1):
            self.modelLayers[i + 1].comp(self.modelLayers[i].get_layer_dim())
        return self

    # -- forward / backward ------------------------------------------------

    def forward_prop(self, train):
        """Run a forward pass; returns per-layer ``[z, a]`` lists."""
        train = np.asarray(train, dtype=float)
        if self.modelLayers[0].get_prev_layer_dim() is None:
            self.modelLayers[0].set_prev_layer_dim(train.shape[0])
            self.modelLayers[0].comp(train.shape[0])

        out = []
        dropCount = 0
        res = self.modelLayers[0].forward_pass(train)
        if self.modelLayers[0].dropFlag:
            res[-1] = self.dropLayers[dropCount].drop(res[-1])
            dropCount += 1
        out.append(res)

        for i in range(len(self.modelLayers) - 1):
            res = self.modelLayers[i + 1].forward_pass(res[1])
            if self.modelLayers[i + 1].dropFlag:
                res[-1] = self.dropLayers[dropCount].drop(res[-1])
                dropCount += 1
            out.append(res)
        return out

    def backward_prop(self, forwardOut, train, labels):
        """Backpropagate the softmax x cross-entropy error through the net.

        ``train`` is the original input matrix, ``labels`` the integer
        class indices. Stores ``dW``/``dB`` on every dense layer.
        """
        train = np.asarray(train, dtype=float)
        forwardOut = [train] + forwardOut
        oneHotY = functions.one_hot(labels, num_classes=self.modelLayers[-1].dim)
        m = labels.size

        # Output layer: dZ = softmax output - one-hot target.
        dZ = forwardOut[-1][-1] - oneHotY
        self.modelLayers[-1].set_dW((1 / m) * dZ.dot(forwardOut[-2][-1].T))
        self.modelLayers[-1].set_dB((1 / m) * np.sum(dZ, axis=1, keepdims=True))

        for i in range(len(self.modelLayers) - 1):
            if i == len(self.modelLayers) - 2:
                # The layer just above the input: its input activation is
                # the raw training data.
                res = self.modelLayers[-2 - i].backward_pass(
                    forwardOut[-2 - i][-2],
                    forwardOut[-3 - i],
                    dZ,
                    self.modelLayers[-1 - i].get_weights(),
                    m,
                )
            else:
                res = self.modelLayers[-2 - i].backward_pass(
                    forwardOut[-2 - i][-2],
                    forwardOut[-3 - i][-1],
                    dZ,
                    self.modelLayers[-1 - i].get_weights(),
                    m,
                )
            dZ = res

    def update_params(self, alpha):
        """Apply one gradient-descent step to every dense layer."""
        for layer in self.modelLayers:
            layer.update(alpha)

    # -- training -----------------------------------------------------------

    def train(self, train, labels, epochs, learningRate, verbose=True, seed=None):
        """Train for ``epochs`` epochs and return a training history.

        Returns a dict with per-epoch ``accuracy`` (and ``loss`` when the
        output layer uses softmax, i.e. for the built-in cross-entropy
        objective). Every 10th epoch is printed when ``verbose`` is set.
        """
        if seed is not None:
            np.random.seed(seed)
        train = np.asarray(train, dtype=float)
        labels = np.asarray(labels)
        history = {"accuracy": [], "loss": []}
        loss = float("nan")
        for i in range(epochs):
            forwardOut = self.forward_prop(train)
            self.backward_prop(forwardOut, train, labels)
            self.update_params(learningRate)

            probs = forwardOut[-1][-1]
            acc = functions.get_accuracy(functions.get_predictions(probs), labels)
            is_softmax = self.modelLayers[-1].activation == "softmax"
            if is_softmax:
                loss = functions.categorical_crossentropy(probs, labels)
                history["loss"].append(loss)
            history["accuracy"].append(acc)

            if verbose and i % 10 == 0:
                extra = f"  loss: {loss:.4f}" if is_softmax else ""
                print(f"Epoch {i}/{epochs}  Accuracy: {acc:.4f}{extra}")
        return history

    # -- inference ----------------------------------------------------------

    def predict(self, new, return_probabilities=False):
        """Run ``new`` data through the model.

        Returns predicted class indices (shape ``(n,)``). Set
        ``return_probabilities=True`` to get the raw per-class
        probabilities ``(classes, n)`` instead. Also prints the
        prediction for convenience (compatibility with earlier versions).
        """
        forwardOut = self.forward_prop(new)
        probs = forwardOut[-1][-1]
        prediction = functions.get_predictions(probs)
        print("Prediction: " + str(prediction))
        if return_probabilities:
            return probs
        return prediction

    def evaluate(self, test, testLabels):
        """Return accuracy on ``(test, testLabels)``, disabling dropout.

        Dropout flags are restored afterwards, so evaluation does not
        permanently disable regularization for subsequent training.
        """
        flags = [layer.dropFlag for layer in self.modelLayers]
        try:
            for layer in self.modelLayers:
                layer.set_dropFlag(False)
            forwardOut = self.forward_prop(test)
            acc = functions.get_accuracy(
                functions.get_predictions(forwardOut[-1][-1]), testLabels
            )
            print("Accuracy on test data: " + str(acc))
            return acc
        finally:
            for layer, flag in zip(self.modelLayers, flags):
                layer.set_dropFlag(flag)

    def eval(self, test, testLabels):
        """Compatibility alias for :meth:`evaluate`."""
        return self.evaluate(test, testLabels)

    # -- inspection ---------------------------------------------------------

    def summary(self):
        """Print the layer-by-layer architecture and parameter counts."""
        print("Model: Sequential")
        total_params = 0
        for idx, layer in enumerate(self.modelLayers):
            n = layer.get_layer_dim()
            prev = layer.get_prev_layer_dim()
            params = 0
            if prev is not None:
                params = n * prev + n  # weights + biases
            total_params += params
            print(
                f"  {idx}: Dense(dim={n}, activation={layer.activation!r})"
                f"  params={params}"
            )
        for layer in self.dropLayers:
            print(f"  dropout: Dropout(rate={layer.rate})")
        print(f"Total parameters: {total_params}")
        return total_params

    # -- persistence --------------------------------------------------------

    def get_config(self):
        """Serializable description of the architecture, in original order."""
        cfg = []
        for layer in self._original_layers:
            if isinstance(layer, Dense):
                cfg.append(
                    {"type": "Dense", "dim": layer.dim, "activation": layer.activation}
                )
            elif isinstance(layer, Dropout):
                cfg.append({"type": "Dropout", "rate": layer.rate})
        return {"layers": cfg}

    def save_weights(self, path):
        """Save all learned weights/biases to ``path`` as a ``.npz`` file."""
        np.savez(
            path,
            **{f"w{i}": layer.get_weights() for i, layer in enumerate(self.modelLayers)},
            **{f"b{i}": layer.get_biases() for i, layer in enumerate(self.modelLayers)},
        )

    def load_weights(self, path):
        """Load weights/biases previously saved with :meth:`save_weights`."""
        data = np.load(path)
        for i, layer in enumerate(self.modelLayers):
            layer.set_weights(data[f"w{i}"], data[f"b{i}"])