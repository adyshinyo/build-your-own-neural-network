#!/usr/bin/env python3
"""Neural network dari nol — Python 3 standard library saja.

Tidak ada numpy, tidak ada library ML. Matriks adalah list of lists,
operasi matriks ditulis tangan, backpropagation diturunkan sendiri.

Arsitektur: MLP (multi-layer perceptron) feedforward dengan
aktivasi sigmoid/tanh/ReLU di hidden layer, sigmoid di output,
loss MSE, training SGD. RNG di-seed supaya hasil bisa direproduksi.
"""

import json
import math
import random


# ---------------------------------------------------------------- matriks
def matmul(a, b):
    """(m x n) @ (n x p) -> (m x p)."""
    cols = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in cols] for row in a]


def transpose(a):
    return [list(col) for col in zip(*a)]


def matvec(a, v):
    """(m x n) @ (n,) -> (m,)."""
    return [sum(x * y for x, y in zip(row, v)) for row in a]


def vec_add(a, b):
    return [x + y for x, y in zip(a, b)]


def outer(a, b):
    """(m,) x (n,) -> (m x n)."""
    return [[x * y for y in b] for x in a]


# ------------------------------------------------------------- aktivasi
def _sigmoid(z):
    if z < -60:
        return 0.0
    if z > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


ACTIVATIONS = {
    "sigmoid": (_sigmoid, lambda a: a * (1.0 - a)),
    "tanh": (math.tanh, lambda a: 1.0 - a * a),
    "relu": (lambda z: z if z > 0 else 0.0, lambda a: 1.0 if a > 0 else 0.0),
}
# turunan dinyatakan sebagai fungsi dari aktivasi a = f(z), bukan dari z


class NeuralNetwork:
    """MLP: sizes mis. [2, 8, 1] = 2 input, 8 hidden, 1 output."""

    def __init__(self, sizes, activation="tanh", seed=42):
        if activation not in ACTIVATIONS:
            raise ValueError(f"aktivasi tidak dikenal: {activation}")
        self.sizes = list(sizes)
        self.activation = activation
        self.rng = random.Random(seed)
        self.weights = []   # weights[l]: (sizes[l+1] x sizes[l])
        self.biases = []    # biases[l]: (sizes[l+1],)
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            limit = math.sqrt(6.0 / (n_in + n_out))  # inisialisasi Xavier
            self.weights.append(
                [[self.rng.uniform(-limit, limit) for _ in range(n_in)]
                 for _ in range(n_out)])
            self.biases.append([0.0] * n_out)

    # ---------------------------------------------------------- forward
    def _forward(self, x):
        """Kembalikan (activations, zs): aktivasi tiap layer termasuk input."""
        act, _ = ACTIVATIONS[self.activation]
        out_act, _ = ACTIVATIONS["sigmoid"]
        activations = [list(x)]
        zs = []
        a = list(x)
        last = len(self.weights) - 1
        for l, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = vec_add(matvec(w, a), b)
            zs.append(z)
            f = out_act if l == last else act
            a = [f(v) for v in z]
            activations.append(a)
        return activations, zs

    def predict(self, x):
        return self._forward(x)[0][-1]

    # ------------------------------------------------------------- loss
    def loss(self, data):
        """MSE rata-rata atas dataset [(x, y), ...]."""
        total = 0.0
        for x, y in data:
            out = self.predict(x)
            total += sum((o - t) ** 2 for o, t in zip(out, y)) / len(y)
        return total / len(data)

    def accuracy(self, data, threshold=0.5):
        correct = 0
        for x, y in data:
            out = self.predict(x)
            if all((o >= threshold) == (t >= threshold)
                   for o, t in zip(out, y)):
                correct += 1
        return correct / len(data)

    # -------------------------------------------------------- backprop
    def gradients(self, x, y):
        """Gradien loss satu contoh terhadap semua bobot dan bias."""
        _, d_act = ACTIVATIONS[self.activation]
        _, d_out = ACTIVATIONS["sigmoid"]
        activations, _ = self._forward(x)
        n_layers = len(self.weights)
        grad_w = [None] * n_layers
        grad_b = [None] * n_layers

        # delta layer output: dL/dz = 2(a-y)/n * sigmoid'(z)
        a_out = activations[-1]
        delta = [2.0 * (a - t) / len(y) * d_out(a)
                 for a, t in zip(a_out, y)]
        for l in range(n_layers - 1, -1, -1):
            grad_w[l] = outer(delta, activations[l])
            grad_b[l] = list(delta)
            if l > 0:
                back = matvec(transpose(self.weights[l]), delta)
                delta = [v * d_act(a)
                         for v, a in zip(back, activations[l])]
        return grad_w, grad_b

    def train(self, data, epochs=1000, lr=0.5, log_every=0):
        """SGD: satu contoh sekali update, urutan diacak per epoch."""
        history = []
        for epoch in range(epochs):
            order = list(range(len(data)))
            self.rng.shuffle(order)
            for i in order:
                x, y = data[i]
                grad_w, grad_b = self.gradients(x, y)
                for l in range(len(self.weights)):
                    for r in range(len(self.weights[l])):
                        row = self.weights[l][r]
                        grow = grad_w[l][r]
                        for c in range(len(row)):
                            row[c] -= lr * grow[c]
                        self.biases[l][r] -= lr * grad_b[l][r]
            if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
                current = self.loss(data)
                history.append((epoch, current))
                print(f"epoch {epoch:5d}  loss {current:.6f}")
        return history

    # -------------------------------------------------------- simpan/muat
    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({
                "sizes": self.sizes,
                "activation": self.activation,
                "weights": self.weights,
                "biases": self.biases,
            }, fh)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            state = json.load(fh)
        net = cls(state["sizes"], activation=state["activation"], seed=0)
        net.weights = state["weights"]
        net.biases = state["biases"]
        return net
