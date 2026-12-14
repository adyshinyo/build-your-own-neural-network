#!/usr/bin/env python3
"""Demo 2: klasifikasi spiral dua kelas + peta batas keputusan ASCII.

Data dibuat di kode: dua lengan spiral yang saling melilit.
Jalankan: python3 examples/demo_spiral.py
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from neural_network import NeuralNetwork


def make_spiral(per_class=100, seed=7):
    rng = random.Random(seed)
    data = []
    for cls in (0, 1):
        for i in range(per_class):
            r = i / (per_class - 1)
            t = cls * math.pi + r * 3.5 + rng.gauss(0, 0.08)
            data.append(([r * math.sin(t), r * math.cos(t)], [cls]))
    return data


def decision_map(net, data, width=61, height=25):
    """Gambar wilayah keputusan: '.' kelas 0, '#' kelas 1, o/x titik data."""
    grid = []
    for row in range(height):
        y = 1.1 - 2.2 * row / (height - 1)
        line = []
        for col in range(width):
            x = -1.1 + 2.2 * col / (width - 1)
            line.append("#" if net.predict([x, y])[0] >= 0.5 else ".")
        grid.append(line)
    for (x, y), (cls,) in data:
        col = round((x + 1.1) / 2.2 * (width - 1))
        row = round((1.1 - y) / 2.2 * (height - 1))
        if 0 <= row < height and 0 <= col < width:
            grid[row][col] = "x" if cls == 1 else "o"
    return "\n".join("".join(line) for line in grid)


def main():
    data = make_spiral()
    net = NeuralNetwork([2, 12, 1], activation="tanh", seed=42)
    print("Melatih jaringan 2-12-1 untuk spiral 200 titik...")
    net.train(data, epochs=800, lr=0.5, log_every=200)
    print()
    print(decision_map(net, data))
    print()
    print(f"Loss akhir: {net.loss(data):.4f}")
    print(f"Akurasi: {net.accuracy(data):.1%}")


if __name__ == "__main__":
    main()
