import unittest
import numpy as np
from si.neural_networks.optimizers import SGD, Adam


class TestSGD(unittest.TestCase):
    def test_defaults(self):
        optimizer = SGD()
        self.assertEqual(optimizer.learning_rate, 0.01)
        self.assertEqual(optimizer.momentum, 0.9)
        self.assertIsNone(optimizer.retained_gradient)

    def test_without_momentum_is_plain_gradient_descent(self):
        optimizer = SGD(learning_rate=0.1, momentum=0.0)
        w = np.array([1.0, 2.0])
        g = np.array([0.5, -1.0])
        np.testing.assert_allclose(optimizer.update(w, g), w - 0.1 * g)

    def test_momentum_two_steps(self):
        optimizer = SGD(learning_rate=0.1, momentum=0.9)
        w = np.array([1.0])
        g1, g2 = np.array([1.0]), np.array([2.0])

        w = optimizer.update(w, g1)
        np.testing.assert_allclose(optimizer.retained_gradient, [0.1])
        np.testing.assert_allclose(w, [1.0 - 0.1 * 0.1])

        w = optimizer.update(w, g2)
        np.testing.assert_allclose(optimizer.retained_gradient, [0.29])
        np.testing.assert_allclose(w, [0.99 - 0.1 * 0.29])

    def test_keeps_shape(self):
        w = np.random.randn(3, 3, 1, 8)
        self.assertEqual(SGD().update(w, np.random.randn(*w.shape)).shape, w.shape)

    def test_minimizes_quadratic(self):
        optimizer = SGD(learning_rate=0.1, momentum=0.9)
        w = np.array([3.0, -2.0])
        for _ in range(500):
            w = optimizer.update(w, 2 * w)
        np.testing.assert_allclose(w, [0, 0], atol=1e-3)


class TestAdam(unittest.TestCase):
    def test_defaults(self):
        optimizer = Adam()
        self.assertEqual(optimizer.learning_rate, 0.001)
        self.assertEqual((optimizer.beta_1, optimizer.beta_2, optimizer.epsilon), (0.9, 0.999, 1e-8))
        self.assertEqual(optimizer.t, 0)

    def test_first_step_moves_learning_rate_in_gradient_sign(self):
        optimizer = Adam(learning_rate=0.01)
        w = np.array([1.0, 1.0, 1.0])
        g = np.array([5.0, -0.2, 100.0])
        np.testing.assert_allclose(optimizer.update(w, g), w - 0.01 * np.sign(g), atol=1e-6)
        self.assertEqual(optimizer.t, 1)

    def test_moments_after_two_steps(self):
        optimizer = Adam(learning_rate=0.01)
        w = np.array([0.0])
        optimizer.update(w, np.array([1.0]))
        optimizer.update(w, np.array([3.0]))
        np.testing.assert_allclose(optimizer.m, [0.9 * 0.1 + 0.1 * 3])
        np.testing.assert_allclose(optimizer.v, [0.999 * 0.001 + 0.001 * 9])
        self.assertEqual(optimizer.t, 2)

    def test_minimizes_quadratic(self):
        optimizer = Adam(learning_rate=0.1)
        w = np.array([3.0, -2.0])
        for _ in range(1000):
            w = optimizer.update(w, 2 * w)
        np.testing.assert_allclose(w, [0, 0], atol=1e-2)


if __name__ == '__main__':
    unittest.main()
