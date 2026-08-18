"""Tests for layers.py — Dense and Dropout behavior."""

import numpy as np
import pytest

import activations
from layers import Dense, Dropout


class TestDenseInit:
    def test_comp_initializes_shapes(self):
        d = Dense(4, "relu")
        d.comp(5)
        assert d.weights.shape == (4, 5)
        assert d.biases.shape == (4, 1)
        assert d.prev_layer_dim == 5

    def test_comp_without_dim_raises(self):
        """Regression: previous code silently crashed with TypeError."""
        d = Dense(3, "relu")
        with pytest.raises(ValueError, match="prev_layer_dim"):
            d.comp(None)

    def test_weights_in_range(self):
        d = Dense(3, "relu")
        d.comp(2)
        assert np.all((d.weights >= -0.5) & (d.weights <= 0.5))

    def test_set_weights_validates_shape(self):
        d = Dense(3, "relu")
        d.comp(2)
        with pytest.raises(ValueError, match="weights"):
            d.set_weights(np.zeros((99, 99)))

    def test_set_weights_validates_biases_shape(self):
        d = Dense(3, "relu")
        d.comp(2)
        with pytest.raises(ValueError, match="biases"):
            d.set_weights(np.zeros((3, 2)), np.zeros((2, 2)))


class TestDenseForward:
    def test_shapes_batch(self):
        d = Dense(3, "relu")
        d.comp(2)
        z, a = d.forward_pass(np.random.rand(2, 7))
        assert z.shape == (3, 7)
        assert a.shape == (3, 7)

    def test_linear_is_identity(self):
        d = Dense(1, "linear")
        d.comp(1)
        d.weights[:] = 1.0
        d.biases[:] = 0.0
        _, a = d.forward_pass(np.array([[1.0, -2.0, 3.0]]))
        np.testing.assert_allclose(a, [[1.0, -2.0, 3.0]])

    def test_softmax_activation(self):
        d = Dense(2, "softmax")
        d.comp(1)
        _, a = d.forward_pass(np.random.rand(1, 5))
        np.testing.assert_allclose(a.sum(axis=0), [1.0] * 5, atol=1e-12)


class TestDenseBackward:
    def test_gradient_shapes(self):
        """Regression: dB must be per-neuron (dim, 1), not a scalar."""
        d = Dense(4, "relu")          # this layer: dim=4, prev_dim=3
        d.comp(3)
        prev_a = np.random.rand(3, 6)  # activation of previous layer
        z = np.random.rand(4, 6)       # pre-activation of this layer
        w_next = np.random.rand(2, 4)  # weights of the NEXT layer
        dZ0 = np.random.rand(2, 6)     # gradient from the next layer
        out = d.backward_pass(z, prev_a, dZ0, w_next, m=6)
        assert out.shape == (4, 6)     # dZ for the previous layer
        assert d.dW.shape == (4, 3)
        assert d.dB.shape == (4, 1)

    def test_relu_gate(self):
        """dZ below a dead ReLU neuron must be gated to zero via its z."""
        d = Dense(2, "relu")
        d.comp(1)
        # neuron 0 dead (z negative), neuron 1 alive
        z = np.array([[-1.0, -1.0], [1.0, 1.0]])
        a = np.ones((1, 2))
        w_next = np.eye(2)             # simplest next-layer weights
        dZ0 = np.ones((2, 2))
        out = d.backward_pass(z, a, dZ0, w_next, m=2)
        # derivative of relu gates row 0 to zero
        np.testing.assert_allclose(out, [[0.0, 0.0], [1.0, 1.0]])

    def test_update_applies_learning_rate(self):
        d = Dense(2, "relu")
        d.comp(3)
        w0 = d.weights.copy()
        b0 = d.biases.copy()
        d.set_dW(np.ones((2, 3)))
        d.set_dB(np.ones((2, 1)))
        d.update(0.1)
        np.testing.assert_allclose(d.weights, w0 - 0.1)
        np.testing.assert_allclose(d.biases, b0 - 0.1)

    def test_update_without_gradients_raises(self):
        d = Dense(2, "relu")
        d.comp(3)
        with pytest.raises(RuntimeError, match="gradients"):
            d.update(0.1)

    def test_unsupported_activation_raises(self):
        d = Dense(2, "softmax")
        d.comp(3)
        with pytest.raises(ValueError, match="softmax"):
            d.backward_pass(
                np.zeros((2, 2)), np.zeros((3, 2)), np.zeros((2, 2)),
                np.zeros((2, 3)), 2,
            )


class TestDropout:
    def test_rate_validation(self):
        Dropout(0.5)  # ok
        Dropout(0.0)  # ok
        with pytest.raises(ValueError, match="rate"):
            Dropout(-0.1)
        with pytest.raises(ValueError, match="rate"):
            Dropout(1.0)
        with pytest.raises(ValueError, match="rate"):
            Dropout(1.5)

    def test_rate_zero_is_identity(self):
        d = Dropout(0.0)
        a = np.arange(6.0).reshape(2, 3)
        out = d.drop(a)
        np.testing.assert_array_equal(out, a)

    def test_mask_drop_fraction(self):
        np.random.seed(0)
        d = Dropout(0.5)
        a = np.ones((50, 50))
        out = d.drop(a)
        kept = np.sum(out > 0) / out.size
        assert 0.3 < kept < 0.7

    def test_does_not_mutate_input(self):
        np.random.seed(1)
        d = Dropout(0.5)
        a = np.ones((10, 10))
        before = a.copy()
        d.drop(a)
        np.testing.assert_array_equal(a, before)

    def test_inverted_scaling(self):
        """Surviving activations scale by 1/(1-rate)."""
        np.random.seed(2)
        d = Dropout(0.5)
        a = np.ones((20, 20))
        out = d.drop(a)
        survivors = out > 0
        np.testing.assert_allclose(out[survivors], 2.0)

    def test_mask_stored_on_layer(self):
        d = Dropout(0.3)
        d.drop(np.ones((4, 4)))
        assert d.mask is not None
        assert d.mask.shape == (4, 4)