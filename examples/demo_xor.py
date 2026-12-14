#!/usr/bin/env python3
"""Demo 1: XOR — masalah klasik yang tidak bisa diselesaikan satu garis lurus.

Perceptron satu layer gagal di XOR; hidden layer membuatnya bisa.
Jalankan: python3 examples/demo_xor.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from neural_network import NeuralNetwork

XOR = [([0, 0], [0]), ([0, 1], [1]), ([1, 0], [1]), ([1, 1], [0])]


def main():
    net = NeuralNetwork([2, 4, 1], activation="tanh", seed=42)
    print("Melatih jaringan 2-4-1 untuk XOR...")
    net.train(XOR, epochs=2000, lr=0.5, log_every=400)
    print()
    for x, y in XOR:
        out = net.predict(x)[0]
        print(f"XOR({x[0]}, {x[1]}) = {out:.3f}  (target {y[0]})")
    print(f"\nLoss akhir: {net.loss(XOR):.6f}")
    print(f"Akurasi: {net.accuracy(XOR):.0%}")


if __name__ == "__main__":
    main()
