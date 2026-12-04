import unittest
from types import SimpleNamespace
import numpy as np
from si.neural_networks.activation import ReLUActivation, SigmoidActivation, SoftmaxActivation
from si.neural_networks.convolutional import Conv2D, Flatten, MaxPooling2D
from si.neural_networks.layers import DenseLayer
from si.neural_networks.losses import BinaryCrossEntropy, CategoricalCrossEntropy, MeanSquaredError
from si.neural_networks.neural_network import NeuralNetwork
from si.neural_networks.optimizers import SGD, Adam


def accuracy(y_true, y_pred):
    """Accuracy for one-hot targets (several columns) or binary targets (one column)."""
    if y_true.shape[1] == 1:
        return np.mean((y_pred > 0.5) == (y_true == 1))
    return np.mean(np.argmax(y_true, axis=1) == np.argmax(y_pred, axis=1))


def make_dataset(X, y):
    return SimpleNamespace(X=X, y=y)


class TestNeuralNetwork(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.X = np.random.randn(200, 4)
        self.y = (self.X.sum(axis=1) > 0).astype(float)
        self.dataset = make_dataset(self.X, self.y)

    def build_binary_network(self, **kwargs):
        params = dict(epochs=30, batch_size=16, learning_rate=0.1, loss=BinaryCrossEntropy, metric=accuracy)
        params.update(kwargs)
        net = NeuralNetwork(**params)
        net.add(DenseLayer(8, input_shape=(4,)))
        net.add(ReLUActivation())
        net.add(DenseLayer(1))
        net.add(SigmoidActivation())
        return net

    def test_init(self):
        net = NeuralNetwork(epochs=5, batch_size=32, optimizer=SGD, learning_rate=0.003, momentum=0.5, loss=CategoricalCrossEntropy, metric=accuracy)
        self.assertEqual((net.epochs, net.batch_size), (5, 32))
        self.assertIsInstance(net.optimizer, SGD)
        self.assertEqual(net.optimizer.learning_rate, 0.003)
        self.assertEqual(net.optimizer.momentum, 0.5)  
        self.assertIsInstance(net.loss, CategoricalCrossEntropy)
        self.assertEqual(net.layers, [])

    def test_defaults(self):
        net = NeuralNetwork()
        self.assertEqual((net.epochs, net.batch_size), (100, 128))
        self.assertIsInstance(net.loss, MeanSquaredError)
        self.assertIsNone(net.metric)

    def test_add_sets_input_shapes_and_initializes(self):
        net = self.build_binary_network()
        self.assertEqual(len(net.layers), 4)
        self.assertEqual(net.layers[1].input_shape(), (8,))
        self.assertEqual(net.layers[2].input_shape(), (8,))
        self.assertEqual(net.layers[2].weights.shape, (8, 1))
        self.assertIsNot(net.layers[0].w_opt, net.optimizer)
        self.assertIsNot(net.layers[0].w_opt, net.layers[2].w_opt)

    def test_add_returns_network(self):
        net = NeuralNetwork()
        self.assertIs(net.add(DenseLayer(2, input_shape=(3,))), net)

    def test_mini_batches(self):
        net = NeuralNetwork(batch_size=64)
        y = self.y.reshape(-1, 1)
        batches = list(net._mini_batches(self.X, y))
        self.assertEqual([len(b[0]) for b in batches], [64, 64, 64, 8])
        X_all = np.concatenate([b[0] for b in batches])
        y_all = np.concatenate([b[1] for b in batches])
        self.assertEqual(sorted(map(tuple, X_all)), sorted(map(tuple, self.X)))
        np.testing.assert_array_equal((X_all.sum(axis=1) > 0).astype(float), y_all[:, 0])

    def test_fit_history(self):
        net = self.build_binary_network(epochs=5)
        net.fit(self.dataset)
        self.assertEqual(list(net.history.keys()), [1, 2, 3, 4, 5])
        for epoch in net.history.values():
            self.assertIn('loss', epoch)
            self.assertIn('metric', epoch)

    def test_fit_without_metric(self):
        net = self.build_binary_network(epochs=2, metric=None)
        net.fit(self.dataset)
        self.assertIsNone(net.history[2]['metric'])

    def test_fit_returns_network(self):
        net = self.build_binary_network(epochs=1)
        self.assertIs(net.fit(self.dataset), net)

    def test_loss_decreases_and_learns(self):
        net = self.build_binary_network()
        net.fit(self.dataset)
        self.assertLess(net.history[30]['loss'], net.history[1]['loss'])
        self.assertGreater(net.score(self.dataset), 0.9)

    def test_learns_with_adam(self):
        net = self.build_binary_network(optimizer=Adam, learning_rate=0.01)
        net.fit(self.dataset)
        self.assertGreater(net.score(self.dataset), 0.9)

    def test_predict_shape(self):
        net = self.build_binary_network(epochs=1).fit(self.dataset)
        self.assertEqual(net.predict(self.dataset).shape, (200, 1))

    def test_multiclass_with_softmax(self):
        centers = np.array([[4, 0], [-4, 0], [0, 4]])
        labels = np.random.randint(0, 3, 300)
        X = centers[labels] + np.random.randn(300, 2) * 0.5
        y = np.eye(3)[labels]
        dataset = make_dataset(X, y)

        net = NeuralNetwork(epochs=20, batch_size=16, learning_rate=0.05, loss=CategoricalCrossEntropy, metric=accuracy)
        net.add(DenseLayer(8, input_shape=(2,)))
        net.add(ReLUActivation())
        net.add(DenseLayer(3))
        net.add(SoftmaxActivation())
        net.fit(dataset)

        predictions = net.predict(dataset)
        np.testing.assert_allclose(predictions.sum(axis=1), np.ones(300))
        self.assertGreater(net.score(dataset), 0.95)

    def test_cnn(self):
        n = 120
        labels = np.random.randint(0, 2, n)
        X = np.random.rand(n, 8, 8, 1) * 0.1
        for i, label in enumerate(labels):
            position = np.random.randint(1, 7)
            if label == 0:
                X[i, :, position, 0] = 1
            else:
                X[i, position, :, 0] = 1
        y = np.eye(2)[labels]
        dataset = make_dataset(X, y)

        net = NeuralNetwork(epochs=15, batch_size=16, learning_rate=0.05, loss=CategoricalCrossEntropy, metric=accuracy)
        net.add(Conv2D(4, 3, input_shape=(8, 8, 1)))
        net.add(ReLUActivation())
        net.add(MaxPooling2D(2))
        net.add(Flatten())
        net.add(DenseLayer(2))
        net.add(SoftmaxActivation())

        self.assertEqual(net.layers[2].output_shape(), (3, 3, 4))
        self.assertEqual(net.layers[3].output_shape(), (36,))
        self.assertEqual(net.predict(dataset).shape, (n, 2))

        net.fit(dataset)
        self.assertGreater(net.score(dataset), 0.9)


if __name__ == '__main__':
    unittest.main()
