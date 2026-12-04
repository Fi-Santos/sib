import unittest
import numpy as np
from si.neural_networks.layers import DenseLayer, Dropout


class RecordingOptimizer:
    """Fake optimizer: does not change the parameters, only stores the last gradient."""

    def __init__(self):
        self.last_gradient = None

    def update(self, w, grad_loss_w):
        self.last_gradient = grad_loss_w.copy()
        return w


def numerical_gradient(f, x, eps=1e-6):
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        original = x[idx]
        x[idx] = original + eps
        plus = f()
        x[idx] = original - eps
        minus = f()
        x[idx] = original
        grad[idx] = (plus - minus) / (2 * eps)
    return grad


class TestDenseLayer(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.layer = DenseLayer(3, input_shape=(4,)).initialize(RecordingOptimizer())

    def test_initialize(self):
        self.assertEqual(self.layer.weights.shape, (4, 3))
        self.assertEqual(self.layer.bias.shape, (1, 3))
        self.assertTrue(np.all(self.layer.bias == 0))
        self.assertTrue(np.all(np.abs(self.layer.weights) <= 0.5))
        self.assertIsNot(self.layer.w_opt, self.layer.b_opt)

    def test_initialize_returns_self(self):
        layer = DenseLayer(2, input_shape=(3,))
        self.assertIs(layer.initialize(RecordingOptimizer()), layer)

    def test_parameters(self):
        self.assertEqual(self.layer.parameters(), 4 * 3 + 3)

    def test_input_and_output_shape(self):
        self.assertEqual(self.layer.input_shape(), (4,))
        self.assertEqual(self.layer.output_shape(), (3,))

    def test_layer_name(self):
        self.assertEqual(self.layer.layer_name(), 'DenseLayer')

    def test_forward(self):
        self.layer.bias = np.random.randn(1, 3)
        X = np.random.randn(5, 4)
        output = self.layer.forward_propagation(X, training=True)
        self.assertEqual(output.shape, (5, 3))
        np.testing.assert_allclose(output, X @ self.layer.weights + self.layer.bias)

    def test_backward_gradients(self):
        X = np.random.randn(5, 4)
        R = np.random.randn(5, 3)  
        loss = lambda: np.sum(self.layer.forward_propagation(X) * R)

        self.layer.forward_propagation(X)
        input_error = self.layer.backward_propagation(R)

        np.testing.assert_allclose(input_error, numerical_gradient(loss, X), atol=1e-6)
        np.testing.assert_allclose(self.layer.w_opt.last_gradient, numerical_gradient(loss, self.layer.weights), atol=1e-6)
        np.testing.assert_allclose(self.layer.b_opt.last_gradient, numerical_gradient(loss, self.layer.bias), atol=1e-6)

    def test_backward_updates_weights(self):
        class StepOptimizer:
            def update(self, w, grad_loss_w):
                return w - 0.1 * grad_loss_w

        layer = DenseLayer(2, input_shape=(3,)).initialize(StepOptimizer())
        old_weights = layer.weights.copy()
        X = np.random.randn(4, 3)
        layer.forward_propagation(X)
        layer.backward_propagation(np.ones((4, 2)))
        np.testing.assert_allclose(layer.weights, old_weights - 0.1 * X.T @ np.ones((4, 2)))
        np.testing.assert_allclose(layer.bias, -0.1 * np.full((1, 2), 4.0))


class TestDropout(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

    def test_invalid_probability(self):
        for probability in [-0.1, 1, 1.5]:
            with self.assertRaises(ValueError):
                Dropout(probability)

    def test_inference_returns_input_unchanged(self):
        X = np.random.randn(10, 5)
        np.testing.assert_array_equal(Dropout(0.5).forward_propagation(X, training=False), X)

    def test_training_mask_and_scaling(self):
        layer = Dropout(0.25)
        X = np.random.rand(200, 50) + 1  
        output = layer.forward_propagation(X, training=True)
        dropped = output == 0
        np.testing.assert_array_equal(dropped, layer.mask == 0)
        np.testing.assert_allclose(output[~dropped], X[~dropped] / 0.75)
        self.assertAlmostEqual(dropped.mean(), 0.25, delta=0.02)

    def test_expected_value_is_preserved(self):
        layer = Dropout(0.5)
        X = np.ones((500, 200))
        self.assertAlmostEqual(layer.forward_propagation(X, training=True).mean(), 1.0, delta=0.02)

    def test_backward_uses_same_mask(self):
        layer = Dropout(0.5)
        X = np.random.randn(20, 10)
        layer.forward_propagation(X, training=True)
        error = np.random.randn(20, 10)
        np.testing.assert_allclose(layer.backward_propagation(error), error * layer.mask * 2)

    def test_parameters_and_output_shape(self):
        layer = Dropout(0.3)
        layer.set_input_shape((7,))
        self.assertEqual(layer.parameters(), 0)
        self.assertEqual(layer.output_shape(), (7,))


if __name__ == '__main__':
    unittest.main()
