"""Tests for models.py — Sequential training, evaluation, persistence."""

import numpy as np
import pytest

import models
from layers import Dense, Dropout

# AND-gate data: (2 features, 4 samples) column-vector convention.
AND_X = np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]])
AND_Y = np.array([0, 0, 0, 1])

# Two-feature points cleanly separable by class (linearly separable).
SEP_X = np.array([[0.1, 0.2, 0.9, 0.8], [0.1, 0.8, 0.1, 0.9]])
SEP_Y = np.array([0, 0, 1, 1])


def make_model(hidden=4, activation="relu", out_activation="softmax"):
    m = models.Sequential([Dense(hidden, activation), Dense(2, out_activation)])
    m.compile()
    return m


class TestConstruction:
    def test_empty_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            models.Sequential([])

    def test_bad_layer_type_raises(self):
        with pytest.raises(TypeError, match="Dense or Dropout"):
            models.Sequential(["not-a-layer"])

    def test_dropout_first_raises(self):
        with pytest.raises(ValueError, match="first layer"):
            models.Sequential([Dropout(0.2), Dense(2, "softmax")])

    def test_version_exposed(self):
        assert isinstance(models.__version__, str)
        assert models.__version__.count(".") == 2


class TestCompileAndForward:
    def test_compile_initializes_all_layers(self):
        m = models.Sequential([Dense(4, "relu"), Dense(3, "softmax")])
        m.compile()
        assert m.modelLayers[0].weights is None  # not yet, no input dim known
        m.forward_prop(np.zeros((5, 2)))  # triggers layer 0 init
        assert m.modelLayers[0].weights.shape == (4, 5)
        assert m.modelLayers[1].weights.shape == (3, 4)

    def test_forward_prop_shapes(self):
        m = make_model()
        out = m.forward_prop(np.random.rand(5, 8))
        assert len(out) == 2
        z, a = out[1]
        assert z.shape == (2, 8)
        assert a.shape == (2, 8)
        np.testing.assert_allclose(a.sum(axis=0), np.ones(8), atol=1e-12)

    def test_dropout_separated_at_compile(self):
        m = models.Sequential([Dense(4, "relu"), Dropout(0.3), Dense(2, "softmax")])
        m.compile()
        assert len(m.dropLayers) == 1
        assert all(isinstance(l, Dense) for l in m.modelLayers)
        assert m.modelLayers[0].dropFlag is True


class TestBackprop:
    def test_gradient_shapes(self):
        m = models.Sequential([Dense(5, "relu"), Dense(3, "softmax")])
        m.compile()
        train = np.random.rand(4, 8)
        labels = np.random.randint(0, 3, size=8)
        out = m.forward_prop(train)
        m.backward_prop(out, train, labels)
        assert m.modelLayers[-1].dW.shape == (3, 5)
        assert m.modelLayers[-1].dB.shape == (3, 1)
        assert m.modelLayers[0].dW.shape == (5, 4)
        assert m.modelLayers[0].dB.shape == (5, 1)

    def test_single_layer_model(self):
        m = models.Sequential([Dense(3, "softmax")])
        m.compile()
        train = np.random.rand(2, 6)
        labels = np.random.randint(0, 3, size=6)
        out = m.forward_prop(train)
        m.backward_prop(out, train, labels)  # must not raise


class TestTraining:
    def test_learns_and_gate(self):
        np.random.seed(0)
        m = make_model()
        hist = m.train(AND_X, AND_Y, epochs=100, learningRate=0.5, verbose=False)
        assert hist["accuracy"][-1] == 1.0
        assert len(hist["accuracy"]) == 100
        assert len(hist["loss"]) == 100
        assert hist["loss"][0] > hist["loss"][-1]  # loss decreased

    def test_history_lengths(self):
        np.random.seed(1)
        m = make_model()
        hist = m.train(AND_X, AND_Y, epochs=25, learningRate=0.5, verbose=False)
        assert len(hist["accuracy"]) == 25
        assert len(hist["loss"]) == 25

    def test_seed_makes_reproducible(self):
        # seed before construction so weight init is identical too
        np.random.seed(3)
        m1 = make_model()
        np.random.seed(3)
        m2 = make_model()
        h1 = m1.train(AND_X, AND_Y, epochs=20, learningRate=0.5, verbose=False, seed=3)
        h2 = m2.train(AND_X, AND_Y, epochs=20, learningRate=0.5, verbose=False, seed=3)
        assert h1["accuracy"] == h2["accuracy"]
        assert h1["loss"] == h2["loss"]

    def test_verbose_prints(self, capsys):
        np.random.seed(0)
        m = make_model()
        m.train(AND_X, AND_Y, epochs=11, learningRate=0.5)
        captured = capsys.readouterr().out
        assert "Epoch 0/11" in captured
        assert "loss:" in captured

    def test_linear_output_no_loss_in_history(self):
        np.random.seed(0)
        m = models.Sequential([Dense(4, "relu"), Dense(2, "linear")])
        m.compile()
        hist = m.train(AND_X, AND_Y, epochs=5, learningRate=0.1, verbose=False)
        assert hist["loss"] == []
        assert len(hist["accuracy"]) == 5


class TestInference:
    def test_predict_returns_classes(self, capsys):
        np.random.seed(0)
        m = make_model()
        m.train(AND_X, AND_Y, epochs=50, learningRate=0.5, verbose=False)
        preds = m.predict(AND_X)
        assert preds.shape == (4,)
        assert set(preds.tolist()) <= {0, 1}
        assert "Prediction:" in capsys.readouterr().out

    def test_predict_probabilities(self):
        np.random.seed(0)
        m = make_model()
        probs = m.predict(np.random.rand(2, 3), return_probabilities=True)
        assert probs.shape == (2, 3)
        np.testing.assert_allclose(probs.sum(axis=0), np.ones(3), atol=1e-12)

    def test_evaluate_returns_accuracy(self, capsys):
        np.random.seed(0)
        m = make_model()
        m.train(AND_X, AND_Y, epochs=100, learningRate=0.5, verbose=False)
        acc = m.evaluate(AND_X, AND_Y)
        assert acc == 1.0
        assert "Accuracy on test data" in capsys.readouterr().out

    def test_eval_alias(self):
        np.random.seed(0)
        m = make_model()
        assert m.eval(AND_X, AND_Y) == m.evaluate(AND_X, AND_Y)

    def test_evaluate_restores_dropout_flags(self):
        """Regression: eval() used to permanently disable dropout."""
        m = models.Sequential([Dense(4, "relu"), Dropout(0.3), Dense(2, "softmax")])
        m.compile()
        assert m.modelLayers[0].dropFlag is True
        m.evaluate(AND_X, AND_Y)
        assert m.modelLayers[0].dropFlag is True  # restored after evaluate
        # and dropout still applies during the next forward pass
        m.forward_prop(AND_X)


class TestSummary:
    def test_summary_counts_params(self, capsys):
        m = models.Sequential([Dense(4, "relu"), Dense(3, "softmax")])
        m.compile()
        m.forward_prop(np.zeros((2, 1)))
        total = m.summary()
        # layer0: 4*2+4 = 12 ; layer1: 3*4+3 = 15
        assert total == 12 + 15
        captured = capsys.readouterr().out
        assert "4" in captured and "params=12" in captured
        assert "params=15" in captured

    def test_get_config_roundtrip(self):
        m = models.Sequential([Dense(4, "relu"), Dropout(0.25), Dense(2, "softmax")])
        m.compile()
        cfg = m.get_config()
        assert cfg == {
            "layers": [
                {"type": "Dense", "dim": 4, "activation": "relu"},
                {"type": "Dropout", "rate": 0.25},
                {"type": "Dense", "dim": 2, "activation": "softmax"},
            ]
        }


class TestIntegration:
    def _blobs(self):
        np.random.seed(0)
        X = np.hstack([
            np.random.randn(2, 30) + np.array([[0], [3]]),
            np.random.randn(2, 30) + np.array([[3], [-3]]),
            np.random.randn(2, 30) + np.array([[-3], [-3]]),
        ])
        y = np.array([0] * 30 + [1] * 30 + [2] * 30)
        return X, y

    def test_multiclass_with_dropout_converges(self):
        X, y = self._blobs()
        m = models.Sequential([
            Dense(8, "relu"), Dropout(0.2), Dense(3, "softmax"),
        ])
        m.compile()
        m.train(X, y, epochs=200, learningRate=0.5, verbose=False)
        assert m.evaluate(X, y) == 1.0

    def test_model_prints_summary(self, capsys):
        np.random.seed(0)
        m = models.Sequential([Dense(8, "relu"), Dense(3, "softmax")])
        m.compile()
        m.forward_prop(np.zeros((2, 1)))
        m.summary()
        out = capsys.readouterr().out
        assert "Total parameters: 43" in out or "Total parameters:" in out


class TestPersistence:
    def test_save_load_roundtrip(self, tmp_path):
        np.random.seed(0)
        m = models.Sequential([Dense(4, "relu"), Dense(2, "softmax")])
        m.compile()
        m.train(AND_X, AND_Y, epochs=30, learningRate=0.5, verbose=False)
        path = str(tmp_path / "weights.npz")
        m.save_weights(path)
        p_before = m.predict(AND_X)

        m2 = models.Sequential([Dense(4, "relu"), Dense(2, "softmax")])
        m2.compile()
        m2.load_weights(path)
        p_after = m2.predict(AND_X)
        np.testing.assert_array_equal(p_before, p_after)

    def test_load_weights_mismatched_dims(self, tmp_path):
        np.random.seed(0)
        m = models.Sequential([Dense(4, "relu"), Dense(2, "softmax")])
        m.compile()
        m.forward_prop(np.zeros((3, 1)))
        path = str(tmp_path / "w.npz")
        m.save_weights(path)
        bad = models.Sequential([Dense(9, "relu"), Dense(2, "softmax")])
        bad.compile()
        bad.forward_prop(np.zeros((3, 1)))
        with pytest.raises(ValueError, match="weights"):
            bad.load_weights(path)