"""Tests for activations.py — forward values, derivatives, registry."""

import numpy as np
import pytest

import activations


class TestRelu:
    def test_positive_pass_through(self):
        z = np.array([[-1.0, 0.0, 2.0], [3.0, -4.0, 5.0]])
        np.testing.assert_array_equal(activations.relu(z), np.maximum(z, 0))

    def test_deriv_positive_only(self):
        z = np.array([[-1.0, 0.0, 2.0]])
        np.testing.assert_array_equal(
            activations.deriv_relu(z), [[0.0, 0.0, 1.0]]
        )


class TestLeakyRelu:
    def test_values(self):
        z = np.array([-2.0, 0.0, 3.0])
        np.testing.assert_allclose(
            activations.leaky_relu(z), [-0.02, 0.0, 3.0], atol=1e-12
        )

    def test_custom_alpha(self):
        z = np.array([-2.0, 3.0])
        np.testing.assert_allclose(
            activations.leaky_relu(z, alpha=0.5), [-1.0, 3.0]
        )

    def test_deriv_matches_piecewise(self):
        z = np.array([-1.0, 2.0])
        np.testing.assert_allclose(activations.deriv_leaky_relu(z), [0.01, 1.0])


class TestSigmoid:
    def test_bounds(self):
        out = activations.sigmoid(np.array([-1000.0, 0.0, 1000.0]))
        assert out[0] > 0.0 and out[0] < 1e-300
        assert out[1] == pytest.approx(0.5)
        assert out[2] == pytest.approx(1.0)

    def test_deriv_max(self):
        assert activations.deriv_sigmoid(0.0) == pytest.approx(0.25)


class TestTanh:
    def test_bounds(self):
        out = activations.tanh(np.array([-10.0, 0.0, 10.0]))
        assert out[0] == pytest.approx(-1.0)
        assert out[1] == pytest.approx(0.0)
        assert out[2] == pytest.approx(1.0)

    def test_deriv(self):
        z = np.array([0.5])
        assert activations.deriv_tanh(z)[0] == pytest.approx(1 - np.tanh(0.5) ** 2)


class TestSoftmax:
    def test_columns_sum_to_one_batch(self):
        """Regression: each *column* (sample) must form a distribution."""
        z = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        out = activations.softmax(z)
        np.testing.assert_allclose(out.sum(axis=0), [1.0, 1.0], atol=1e-12)

    def test_no_overflow_large_logits(self):
        """Regression: max-subtraction keeps exp() finite for huge logits."""
        z = np.array([[1000.0, 2.0], [1001.0, 4.0], [1002.0, 6.0]])
        out = activations.softmax(z)
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out.sum(axis=0), [1.0, 1.0], atol=1e-12)
        # third row wins both columns
        assert np.argmax(out, axis=0).tolist() == [2, 2]

    def test_1d_input(self):
        out = activations.softmax(np.array([1.0, 2.0, 3.0]))
        assert out.shape == (3, 1)
        assert out.sum() == pytest.approx(1.0)
        e = np.exp([1.0, 2.0, 3.0])
        np.testing.assert_allclose(out.ravel(), e / e.sum(), atol=1e-12)

    def test_shift_invariance(self):
        """Adding a constant to all logits must not change the output."""
        z = np.array([[1.0, 2.0], [3.0, 4.0]])
        shifted = z + 42.0
        np.testing.assert_allclose(
            activations.softmax(z), activations.softmax(shifted), atol=1e-12
        )


class TestRegistry:
    def test_get_known(self):
        assert activations.get("relu") is activations.relu
        assert activations.get("sigmoid") is activations.sigmoid
        assert callable(activations.get("linear"))

    def test_get_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown activation"):
            activations.get("nope")

    def test_derivative_of_known(self):
        for name in ["relu", "sigmoid", "tanh", "linear", "softmax"]:
            assert callable(activations.derivative_of(name))
        assert callable(activations.derivative_of("leaky_relu"))

    def test_derivative_of_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown activation"):
            activations.derivative_of("nope")