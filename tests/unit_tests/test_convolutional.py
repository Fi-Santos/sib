import unittest
import numpy as np
from si.neural_networks.convolutional import Conv2D, Flatten, MaxPooling2D


class RecordingOptimizer:
    """
    Fake optimizer for the tests: it does not change the parameters (learning rate 0),
    it only stores the last gradient it received, so we can compare it with a numerical gradient.
    """

    def __init__(self):
        self.last_gradient = None

    def update(self, w, grad_loss_w):
        self.last_gradient = grad_loss_w.copy()
        return w


def numerical_gradient(f, x, eps=1e-6):
    """Central differences: (f(x + eps) - f(x - eps)) / (2 * eps) for every element of x (changed in place)."""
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


class TestConv2D(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

    def make_layer(self, n_filters=3, kernel_size=3, stride=1, padding='valid', input_shape=(7, 6, 2)):
        layer = Conv2D(n_filters, kernel_size, stride, padding, input_shape=input_shape)
        layer.initialize(RecordingOptimizer())
        return layer

    def test_initialize(self):
        layer = self.make_layer(n_filters=8, kernel_size=3, input_shape=(28, 28, 1))
        self.assertEqual(layer.weights.shape, (3, 3, 1, 8))
        self.assertEqual(layer.biases.shape, (1, 8))
        self.assertTrue(np.all(layer.biases == 0))
        self.assertIsNot(layer.w_opt, layer.b_opt)

    def test_parameters(self):
        layer = self.make_layer(n_filters=8, kernel_size=3, input_shape=(28, 28, 1))
        self.assertEqual(layer.parameters(), 3 * 3 * 1 * 8 + 8)  

    def test_output_shape(self):
        self.assertEqual(self.make_layer(8, 3, 1, 'valid', (28, 28, 1)).output_shape(), (26, 26, 8))
        self.assertEqual(self.make_layer(8, 3, 1, 'same', (28, 28, 1)).output_shape(), (28, 28, 8))
        self.assertEqual(self.make_layer(8, 3, 2, 'same', (28, 28, 1)).output_shape(), (14, 14, 8))
        self.assertEqual(self.make_layer(4, 5, 2, 1, (10, 10, 3)).output_shape(), (4, 4, 4))

    def test_forward_shape_matches_output_shape(self):
        for padding, stride in [('valid', 1), ('same', 1), ('same', 2), (1, 2)]:
            layer = self.make_layer(stride=stride, padding=padding)
            X = np.random.randn(4, 7, 6, 2)
            output = layer.forward_propagation(X, training=True)
            self.assertEqual(output.shape, (4,) + layer.output_shape())

    def test_forward_vertical_edge_example(self):
        image = np.array([[10, 10, 10, 0, 0, 0]] * 6, dtype=float).reshape(1, 6, 6, 1)
        kernel = np.array([[1, 0, -1]] * 3, dtype=float)
        layer = self.make_layer(n_filters=1, kernel_size=3, input_shape=(6, 6, 1))
        layer.weights = kernel.reshape(3, 3, 1, 1)
        output = layer.forward_propagation(image, training=False)[0, :, :, 0]
        expected = np.array([[0, 30, 30, 0]] * 4, dtype=float)
        np.testing.assert_allclose(output, expected)

    def test_forward_slide_example(self):
        image = np.array([[3, 0, 1, 2, 7, 4],
                          [1, 5, 8, 9, 3, 1],
                          [2, 7, 2, 5, 1, 3],
                          [0, 1, 3, 1, 7, 8],
                          [4, 2, 1, 6, 2, 8],
                          [2, 4, 5, 2, 3, 9]], dtype=float).reshape(1, 6, 6, 1)
        layer = self.make_layer(n_filters=1, kernel_size=3, input_shape=(6, 6, 1))
        layer.weights = np.array([[1, 0, -1]] * 3, dtype=float).reshape(3, 3, 1, 1)
        output = layer.forward_propagation(image, training=False)[0, :, :, 0]
        self.assertAlmostEqual(output[0, 0], -5)
        self.assertAlmostEqual(output[0, 1], -4)

    def test_forward_against_loops(self):
        layer = self.make_layer(n_filters=2, kernel_size=3, stride=2, padding='same', input_shape=(5, 5, 3))
        layer.biases = np.random.randn(1, 2)
        X = np.random.randn(2, 5, 5, 3)
        output = layer.forward_propagation(X, training=False)

        Xp = np.pad(X, ((0, 0), (1, 1), (1, 1), (0, 0)))
        expected = np.zeros(output.shape)
        for n in range(2):
            for i in range(output.shape[1]):
                for j in range(output.shape[2]):
                    for f in range(2):
                        window = Xp[n, 2 * i:2 * i + 3, 2 * j:2 * j + 3, :]
                        expected[n, i, j, f] = np.sum(window * layer.weights[:, :, :, f]) + layer.biases[0, f]
        np.testing.assert_allclose(output, expected, atol=1e-10)

    def test_backward_input_gradient(self):
        for padding, stride in [('valid', 1), ('same', 1), ('same', 2), (1, 2)]:
            layer = self.make_layer(stride=stride, padding=padding)
            X = np.random.randn(2, 7, 6, 2)
            R = np.random.randn(2, *layer.output_shape())  

            layer.forward_propagation(X, training=True)
            input_error = layer.backward_propagation(R)
            self.assertEqual(input_error.shape, X.shape)

            numerical = numerical_gradient(lambda: np.sum(layer.forward_propagation(X, True) * R), X)
            np.testing.assert_allclose(input_error, numerical, atol=1e-6)

    def test_backward_weights_and_biases_gradient(self):
        layer = self.make_layer(n_filters=2, kernel_size=3, stride=2, padding='same', input_shape=(5, 5, 2))
        X = np.random.randn(2, 5, 5, 2)
        R = np.random.randn(2, *layer.output_shape())

        layer.forward_propagation(X, training=True)
        layer.backward_propagation(R)

        loss = lambda: np.sum(layer.forward_propagation(X, True) * R)
        np.testing.assert_allclose(layer.w_opt.last_gradient, numerical_gradient(loss, layer.weights), atol=1e-6)
        np.testing.assert_allclose(layer.b_opt.last_gradient, numerical_gradient(loss, layer.biases), atol=1e-6)


class TestFlatten(unittest.TestCase):

    def test_parameters_and_output_shape(self):
        layer = Flatten(input_shape=(13, 13, 8))
        self.assertEqual(layer.parameters(), 0)
        self.assertEqual(layer.output_shape(), (1352,))

    def test_forward_and_backward(self):
        layer = Flatten(input_shape=(3, 4, 2))
        X = np.random.randn(5, 3, 4, 2)
        output = layer.forward_propagation(X, training=True)
        self.assertEqual(output.shape, (5, 24))
        np.testing.assert_array_equal(output[1], X[1].ravel())

        error = np.random.randn(5, 24)
        input_error = layer.backward_propagation(error)
        self.assertEqual(input_error.shape, X.shape)
        np.testing.assert_array_equal(input_error.reshape(5, -1), error)


class TestMaxPooling2D(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.slide_input = np.array([[1, 3, 2, 1],
                                     [2, 9, 1, 1],
                                     [1, 3, 2, 3],
                                     [5, 6, 1, 2]], dtype=float).reshape(1, 4, 4, 1)

    def test_parameters(self):
        self.assertEqual(MaxPooling2D(2, input_shape=(26, 26, 8)).parameters(), 0)

    def test_default_stride(self):
        self.assertEqual(MaxPooling2D(3).stride, 3)

    def test_output_shape(self):
        self.assertEqual(MaxPooling2D(2, input_shape=(26, 26, 8)).output_shape(), (13, 13, 8))
        self.assertEqual(MaxPooling2D(3, 2, input_shape=(7, 7, 3)).output_shape(), (3, 3, 3))
        self.assertEqual(MaxPooling2D(2, 1, input_shape=(7, 7, 3)).output_shape(), (6, 6, 3))

    def test_forward_slide_example(self):
        layer = MaxPooling2D(2, input_shape=(4, 4, 1))
        output = layer.forward_propagation(self.slide_input, training=True)
        np.testing.assert_array_equal(output[0, :, :, 0], [[9, 2], [6, 3]])

    def test_forward_channels_are_independent(self):
        layer = MaxPooling2D(2, input_shape=(4, 4, 2))
        X = np.concatenate([self.slide_input, -self.slide_input], axis=-1)
        output = layer.forward_propagation(X, training=True)
        np.testing.assert_array_equal(output[0, :, :, 0], [[9, 2], [6, 3]])
        np.testing.assert_array_equal(output[0, :, :, 1], [[-1, -1], [-1, -1]])

    def test_backward_slide_example(self):
        layer = MaxPooling2D(2, input_shape=(4, 4, 1))
        layer.forward_propagation(self.slide_input, training=True)
        input_error = layer.backward_propagation(np.array([[10, 20], [30, 40]], dtype=float).reshape(1, 2, 2, 1))
        expected = np.array([[0, 0, 20, 0],
                             [0, 10, 0, 0],
                             [0, 0, 0, 40],
                             [0, 30, 0, 0]], dtype=float)
        np.testing.assert_array_equal(input_error[0, :, :, 0], expected)

    def test_backward_numerical_gradient(self):
        for pool_size, stride in [(2, None), (3, 2), (2, 1)]:
            layer = MaxPooling2D(pool_size, stride, input_shape=(7, 7, 3))
            X = np.random.randn(2, 7, 7, 3) 
            R = np.random.randn(2, *layer.output_shape())

            layer.forward_propagation(X, training=True)
            input_error = layer.backward_propagation(R)
            self.assertEqual(input_error.shape, X.shape)

            numerical = numerical_gradient(lambda: np.sum(layer.forward_propagation(X, True) * R), X)
            np.testing.assert_allclose(input_error, numerical, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
