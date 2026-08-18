# Lama Machine Learning Library

A TensorFlow-Keras-like machine learning library that uses NumPy for matrix math.

Written in bare Python (except the matrix math, which is NumPy), with a
Keras-inspired API: build a `Sequential` model, stack `Dense` layers, compile,
and train. Designed to be small enough to read in one sitting — a great way to
see how a neural network actually works under the hood.

## Installation

```bash
pip install lama-ml
```

Requires Python 3.8+ and NumPy.

## Quick start

```python
import numpy as np
from models import Sequential
from layers import Dense

# AND gate: 2 inputs, 1 output class per sample
X = np.array([[0, 0, 1, 1],   # feature 1 per sample (columns = samples)
              [0, 1, 0, 1]])  # feature 2 per sample
y = np.array([0, 0, 0, 1])    # class label per sample

model = Sequential([
    Dense(4, 'relu'),      # hidden layer, 4 neurons
    Dense(2, 'softmax'),   # output layer, 2 classes -> probabilities
])
model.compile()
model.train(X, y, epochs=100, learningRate=0.5, verbose=True)

print(model.predict(np.array([[0, 0], [1, 1]])))  # -> [0 1]
print(model.evaluate(X, y))                       # -> 1.0
```

### Conventions

- **Data layout**: columns are samples, rows are features. An input batch has
  shape `(features, samples)` and the model output for a classification task
  has shape `(classes, samples)`.
- **Labels**: integer class indices, 0-based, e.g. `[0, 1, 2, 1]`.
- **Training**: whole-batch gradient descent with a fixed learning rate. The
  default objective is softmax cross-entropy (the final layer's probabilities
  vs. one-hot encoded labels).

## Layers

| Layer    | Description                                                        |
|----------|--------------------------------------------------------------------|
| `Dense`  | Fully connected layer. `Dense(dim, activation)`                     |
| `Dropout`| Randomly zeroes a fraction of activations during training to fight overfitting: `Dropout(rate)`. Inverted scaling (activations multiplied by `1/(1-rate)`) keeps inference consistent. Safely skipped during `evaluate()`/`predict()`. |

## Activations

`relu`, `leaky_relu`, `sigmoid`, `tanh`, `softmax` (output normalization),
and `linear` (no activation). Derivatives for backpropagation are provided
automatically.

| Activation   | Range      | Use case                         |
|--------------|------------|----------------------------------|
| `relu`       | `[0, ∞)`   | Default hidden-layer activation  |
| `leaky_relu` | `(-∞, ∞)`  | ReLU without dead neurons        |
| `sigmoid`    | `(0, 1)`   | Squashing to probabilities (single-output) |
| `tanh`       | `(-1, 1)`  | Centered squashing for hidden layers |
| `softmax`    | `(0, 1)`   | Multiclass output normalization  |
| `linear`     | `(-∞, ∞)`  | Regression output                |

## Model API

| Method            | Description                                                        |
|-------------------|--------------------------------------------------------------------|
| `compile()`       | Resolves dropout placement and initializes all layer weights       |
| `train(X, y, epochs, learningRate, verbose=True, seed=None)` | Trains and returns a `{"accuracy": [...], "loss": [...]}` history |
| `predict(X, return_probabilities=False)` | Returns predicted class indices (or raw probabilities) |
| `evaluate(X, y)` / `eval(X, y)` | Returns accuracy on test data; dropout is disabled and restored afterwards |
| `summary()`       | Prints the architecture with per-layer parameter counts            |
| `save_weights(path)` / `load_weights(path)` | Persists/restores all weights and biases as a `.npz` file |
| `get_config()`    | Returns a JSON-serializable description of the architecture        |

### Reproducibility

Model initialization draws from NumPy's global RNG. To get a fully
reproducible run, seed **before** constructing the model:

```python
import numpy as np
np.random.seed(42)
model = Sequential([...])
model.compile()
```

Pass `seed=` to `train()` to also fix dropout masks (and any RNG use) across
training runs.

## Example: training on a 3-class synthetic dataset

```python
import numpy as np
from models import Sequential
from layers import Dense

np.random.seed(0)
# 3 blobby clusters in 2D: 90 samples, 2 features (columns = samples)
X = np.hstack([
    np.random.randn(2, 30) + np.array([[0], [3]]),
    np.random.randn(2, 30) + np.array([[3], [-3]]),
    np.random.randn(2, 30) + np.array([[-3], [-3]]),
])
y = np.array([0] * 30 + [1] * 30 + [2] * 30)

model = Sequential([
    Dense(8, 'relu'),
    Dropout(0.2),
    Dense(3, 'softmax'),
])
model.compile()
model.train(X, y, epochs=200, learningRate=0.5, verbose=False)
print('test accuracy:', model.evaluate(X, y))
```

## Development

```bash
git clone https://github.com/thederpylama/Lama-machine-learning-library.git
cd Lama-machine-learning-library
pip install -e ".[dev]"
pytest
```

## License

MIT