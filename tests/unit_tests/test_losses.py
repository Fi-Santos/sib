import unittest
import numpy as np
from si.neural_networks.losses import BinaryCrossEntropy, CategoricalCrossEntropy, MeanSquaredError


def numerical_derivative(loss, y_true, y_pred, eps=1e-6):
    grad = np.zeros_like(y_pred)
    for idx in np.ndindex(y_pred.shape):
        original = y_pred[idx]
        y_pred[idx] = original + eps
        plus = loss.loss(y_true, y_pred)
        y_pred[idx] = original - eps
        minus = loss.loss(y_true, y_pred)
        y_pred[idx] = original
        grad[idx] = (plus - minus) / (2 * eps)
    return grad


class TestMeanSquaredError(unittest.TestCase):

    def test_loss(self):
        y_true = np.array([[1.0], [2.0], [3.0]])
        y_pred = np.array([[1.0], [3.0], [5.0]])
        self.assertAlmostEqual(MeanSquaredError().loss(y_true, y_pred), (0 + 1 + 4) / 3)

    def test_perfect_prediction(self):
        y = np.random.randn(5, 2)
        self.assertEqual(MeanSquaredError().loss(y, y.copy()), 0)

    def test_derivative(self):
        np.random.seed(42)
        y_true, y_pred = np.random.randn(5, 2), np.random.randn(5, 2)
        loss = MeanSquaredError()
        np.testing.assert_allclose(loss.derivative(y_true, y_pred), numerical_derivative(loss, y_true, y_pred), atol=1e-6)


class TestBinaryCrossEntropy(unittest.TestCase):

    def test_loss(self):
        y_true = np.array([[1.0], [0.0]])
        y_pred = np.array([[0.8], [0.3]])
        expected = -(np.log(0.8) + np.log(0.7))
        self.assertAlmostEqual(BinaryCrossEntropy().loss(y_true, y_pred), expected)

    def test_derivative(self):
        np.random.seed(42)
        y_true = np.random.randint(0, 2, (6, 1)).astype(float)
        y_pred = np.random.uniform(0.1, 0.9, (6, 1))
        loss = BinaryCrossEntropy()
        np.testing.assert_allclose(loss.derivative(y_true, y_pred), numerical_derivative(loss, y_true, y_pred), atol=1e-5)

    def test_clipping_avoids_infinity(self):
        y_true = np.array([[1.0], [0.0]])
        y_pred = np.array([[0.0], [1.0]]) 
        loss = BinaryCrossEntropy()
        self.assertTrue(np.isfinite(loss.loss(y_true, y_pred)))
        self.assertTrue(np.all(np.isfinite(loss.derivative(y_true, y_pred))))


class TestCategoricalCrossEntropy(unittest.TestCase):

    def test_loss(self):
        y_true = np.array([[0, 1, 0], [1, 0, 0]], dtype=float)
        y_pred = np.array([[0.1, 0.7, 0.2], [0.5, 0.25, 0.25]])
        expected = -(np.log(0.7) + np.log(0.5))
        self.assertAlmostEqual(CategoricalCrossEntropy().loss(y_true, y_pred), expected)

    def test_derivative(self):
        np.random.seed(42)
        y_true = np.eye(4)[np.random.randint(0, 4, 5)]
        y_pred = np.random.dirichlet(np.ones(4), 5)
        loss = CategoricalCrossEntropy()
        np.testing.assert_allclose(loss.derivative(y_true, y_pred), numerical_derivative(loss, y_true, y_pred), atol=1e-5)

    def test_clipping_avoids_infinity(self):
        y_true = np.array([[1.0, 0.0]])
        y_pred = np.array([[0.0, 1.0]])
        loss = CategoricalCrossEntropy()
        self.assertTrue(np.isfinite(loss.loss(y_true, y_pred)))
        self.assertTrue(np.all(np.isfinite(loss.derivative(y_true, y_pred))))


if __name__ == '__main__':
    unittest.main()
