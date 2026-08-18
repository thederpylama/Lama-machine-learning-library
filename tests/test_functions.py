"""Tests for functions.py — one-hot encoding, predictions, accuracy, loss."""

import numpy as np
import pytest

import functions


class TestOneHot:
    def test_basic(self):
        out = functions.one_hot(np.array([0, 1, 2, 1]))
        assert out.shape == (3, 4)
        np.testing.assert_array_equal(
            out,
            [[1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0]],
        )

    def test_accepts_list(self):
        """Regression: plain Python lists must work (previously crashed)."""
        out = functions.one_hot([2, 0, 1])
        assert out.shape == (3, 3)
        assert out[2, 0] == 1.0

    def test_num_classes_pads(self):
        out = functions.one_hot(np.array([1, 0]), num_classes=4)
        assert out.shape == (4, 2)

    def test_num_classes_too_small_raises(self):
        with pytest.raises(ValueError, match="too small"):
            functions.one_hot(np.array([0, 3]), num_classes=3)

    def test_negative_labels_raise(self):
        with pytest.raises(ValueError, match="non-negative"):
            functions.one_hot(np.array([0, -1]))

    def test_float_labels_raise(self):
        with pytest.raises(ValueError, match="integers"):
            functions.one_hot(np.array([0.0, 1.5]))

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            functions.one_hot(np.array([]))

    def test_2d_raises(self):
        with pytest.raises(ValueError, match="1-D"):
            functions.one_hot(np.zeros((2, 2), dtype=int))


class TestPredictions:
    def test_argmax_axis0(self):
        a = np.array([[0.9, 0.1], [0.1, 0.9]])
        np.testing.assert_array_equal(functions.get_predictions(a), [0, 1])

    def test_1d_input(self):
        np.testing.assert_array_equal(functions.get_predictions([0.1, 0.7, 0.2]), [1])

    def test_3d_raises(self):
        with pytest.raises(ValueError, match="shape"):
            functions.get_predictions(np.zeros((2, 2, 2)))


class TestAccuracy:
    def test_perfect(self):
        assert functions.get_accuracy([0, 1, 2], [0, 1, 2]) == 1.0

    def test_partial(self):
        assert functions.get_accuracy([0, 1, 2], [0, 1, 1]) == 2 / 3

    def test_mismatched_shapes_raise(self):
        with pytest.raises(ValueError, match="must match"):
            functions.get_accuracy([0, 1], [0, 1, 2])

    def test_empty_returns_zero(self):
        assert functions.get_accuracy([], []) == 0.0


class TestCrossEntropy:
    def test_perfect_predictions_low_loss(self):
        probs = np.array([[1.0, 0.0], [0.0, 1.0]])
        loss = functions.categorical_crossentropy(probs, [0, 1])
        assert loss == pytest.approx(0.0, abs=0.05)

    def test_wrong_predictions_high_loss(self):
        probs = np.array([[0.9, 0.1], [0.1, 0.9]])
        # true labels opposite to max probs
        loss = functions.categorical_crossentropy(probs, [1, 0])
        assert loss == pytest.approx(-np.log(0.1), abs=0.05)

    def test_accepts_onehot_labels(self):
        probs = np.array([[0.7, 0.3], [0.3, 0.7]])
        labels_onehot = np.array([[0.0, 1.0], [1.0, 0.0]])
        l1 = functions.categorical_crossentropy(probs, [1, 0])
        l2 = functions.categorical_crossentropy(probs, labels_onehot)
        assert l1 == pytest.approx(l2)

    def test_no_nan_on_zero_probs(self):
        """Regression: log(0) must be clamped, not NaN."""
        probs = np.array([[0.0, 1.0], [1.0, 0.0]])
        loss = functions.categorical_crossentropy(probs, [0, 0])
        assert np.isfinite(loss)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="must match"):
            functions.categorical_crossentropy(
                np.zeros((3, 4)), np.zeros((2, 4))
            )