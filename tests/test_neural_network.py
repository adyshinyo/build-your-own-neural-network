import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))

from neural_network import NeuralNetwork, matmul, matvec, outer, transpose
from demo_spiral import make_spiral

XOR = [([0, 0], [0]), ([0, 1], [1]), ([1, 0], [1]), ([1, 1], [0])]


class TestMatrixOps(unittest.TestCase):
    def test_matmul(self):
        self.assertEqual(matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]),
                         [[19, 22], [43, 50]])

    def test_matvec_transpose_outer(self):
        self.assertEqual(matvec([[1, 2], [3, 4]], [5, 6]), [17, 39])
        self.assertEqual(transpose([[1, 2], [3, 4]]), [[1, 3], [2, 4]])
        self.assertEqual(outer([1, 2], [3, 4, 5]),
                         [[3, 4, 5], [6, 8, 10]])


class TestLearning(unittest.TestCase):
    def test_xor_converges(self):
        net = NeuralNetwork([2, 4, 1], activation="tanh", seed=42)
        net.train(XOR, epochs=2000, lr=0.5)
        self.assertLess(net.loss(XOR), 0.01)
        for x, y in XOR:
            self.assertAlmostEqual(net.predict(x)[0], y[0], delta=0.1)

    def test_gradient_check(self):
        """Gradien analitik backprop vs gradien numerik (beda hingga)."""
        net = NeuralNetwork([2, 3, 1], activation="tanh", seed=1)
        x, y = [0.7, -0.4], [1]
        grad_w, grad_b = net.gradients(x, y)
        eps = 1e-5
        for l in range(len(net.weights)):
            for r in range(len(net.weights[l])):
                for c in range(len(net.weights[l][r])):
                    orig = net.weights[l][r][c]
                    net.weights[l][r][c] = orig + eps
                    plus = net.loss([(x, y)])
                    net.weights[l][r][c] = orig - eps
                    minus = net.loss([(x, y)])
                    net.weights[l][r][c] = orig
                    numeric = (plus - minus) / (2 * eps)
                    self.assertAlmostEqual(grad_w[l][r][c], numeric,
                                           delta=1e-4)
            for r in range(len(net.biases[l])):
                orig = net.biases[l][r]
                net.biases[l][r] = orig + eps
                plus = net.loss([(x, y)])
                net.biases[l][r] = orig - eps
                minus = net.loss([(x, y)])
                net.biases[l][r] = orig
                numeric = (plus - minus) / (2 * eps)
                self.assertAlmostEqual(grad_b[l][r], numeric, delta=1e-4)

    def test_spiral_accuracy(self):
        data = make_spiral()
        net = NeuralNetwork([2, 12, 1], activation="tanh", seed=42)
        net.train(data, epochs=500, lr=0.5)
        self.assertGreater(net.accuracy(data), 0.90)


class TestPersistence(unittest.TestCase):
    def test_save_load_roundtrip(self):
        net = NeuralNetwork([2, 4, 1], activation="sigmoid", seed=3)
        net.train(XOR, epochs=200, lr=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "weights.json")
            net.save(path)
            loaded = NeuralNetwork.load(path)
        self.assertEqual(loaded.sizes, net.sizes)
        self.assertEqual(loaded.activation, net.activation)
        for x, _ in XOR:
            self.assertEqual(loaded.predict(x), net.predict(x))

    def test_seeded_reproducibility(self):
        a = NeuralNetwork([2, 4, 1], seed=42)
        b = NeuralNetwork([2, 4, 1], seed=42)
        self.assertEqual(a.weights, b.weights)


if __name__ == "__main__":
    unittest.main()
