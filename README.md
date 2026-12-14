# Build Your Own Neural Network

Neural network yang kubangun dari nol dengan Python 3 — tanpa numpy,
tanpa library ML. Matriksnya list of lists, operasi matriksnya kutulis
tangan, backpropagation-nya kuturunkan sendiri. Terinspirasi dari
[build-your-own-x](https://github.com/codecrafters-io/build-your-own-x):
cara terbaik memahami AI adalah membangunnya sendiri.

## Apa itu neuron?

Satu neuron cuma melakukan tiga hal: mengalikan tiap input dengan bobot,
menjumlahkannya plus bias, lalu melewatkannya ke fungsi aktivasi.

```
x1 ──w1──┐
          ├──> z = w1·x1 + w2·x2 + b ──> a = tanh(z)
x2 ──w2──┘
```

Jaringan adalah neuron-neuron itu disusun berlapis. **Forward pass**:
data mengalir dari input ke output, tiap layer menghitung
`a = aktivasi(W·a_sebelumnya + b)`. **Loss** mengukur seberapa jauh
output dari target (di sini MSE). **Backpropagation** menghitung,
untuk tiap bobot, seberapa besar mengubahnya akan mengubah loss —
dengan aturan rantai, dari layer terakhir mundur ke pertama.
**SGD** lalu menggeser tiap bobot sedikit berlawanan arah gradien.
Ulangi ribuan kali, dan jaringan "belajar".

```
input ──> [hidden: tanh] ──> [output: sigmoid] ──> prediksi
   ^              ^                    |
   └──────────────┴──── gradien ───────┘   (backprop: mundur)
```

## Demo 1: XOR

XOR adalah masalah klasik: output 1 hanya kalau kedua input berbeda.
Satu garis lurus tidak bisa memisahkannya — itu yang membunuh
perceptron di tahun 1969. Hidden layer menyelesaikannya:

```
$ python3 examples/demo_xor.py
Melatih jaringan 2-4-1 untuk XOR...
epoch     0  loss 0.246397
epoch   400  loss 0.001071
epoch   800  loss 0.000446
epoch  1200  loss 0.000277
epoch  1600  loss 0.000199
epoch  1999  loss 0.000156

XOR(0, 0) = 0.005  (target 0)
XOR(0, 1) = 0.985  (target 1)
XOR(1, 0) = 0.988  (target 1)
XOR(1, 1) = 0.015  (target 0)

Loss akhir: 0.000156
Akurasi: 100%
```

## Demo 2: spiral dua kelas

200 titik membentuk dua lengan spiral yang saling melilit — batas
keputusannya harus melengkung mengikuti spiral. Peta ASCII menunjukkan
wilayah keputusan jaringan setelah training (`o`/`x` titik data,
`.`/`#` wilayah kelas):

```
$ python3 examples/demo_spiral.py
Melatih jaringan 2-12-1 untuk spiral 200 titik...
epoch     0  loss 0.109610
epoch   200  loss 0.005735
epoch   400  loss 0.011827
epoch  600  loss 0.008145
epoch   799  loss 0.010970

#################################################............
#####################################x########...............
##############################xxxx#xx#x####..................
... (peta lengkapnya muncul saat demo dijalankan)

Loss akhir: 0.0110
Akurasi: 98.5%
```

## Cara menjalankan

```bash
python3 examples/demo_xor.py       # demo XOR
python3 examples/demo_spiral.py    # demo spiral + peta ASCII
python3 -m unittest discover -s tests -v
```

Sebagai library:

```python
from neural_network import NeuralNetwork

net = NeuralNetwork([2, 8, 1], activation="tanh", seed=42)
net.train(data, epochs=1000, lr=0.5, log_every=100)
print(net.predict([0, 1]))     # [0.98...]
net.save("weights.json")       # bobot ke JSON
net = NeuralNetwork.load("weights.json")
```

## Isi proyek

| File | Isi |
|---|---|
| `neural_network.py` | Matriks tangan, aktivasi sigmoid/tanh/ReLU, MLP, backprop, SGD, save/load JSON |
| `examples/demo_xor.py` | Demo XOR 2-4-1 |
| `examples/demo_spiral.py` | Demo spiral 2-12-1 + peta batas keputusan ASCII |
| `tests/test_neural_network.py` | 7 tes: matriks, XOR konvergen, gradient check, spiral > 90%, save/load, reproduksibilitas seed |

Tes gradient check-nya yang paling penting: gradien analitik dari
backprop dibandingkan dengan gradien numerik (beda hingga) untuk
setiap bobot dan bias — kalau cocok, turunan backprop-nya benar.

## Yang kupelajari

- Backpropagation itu cuma aturan rantai yang dirapikan: delta layer
  terakhir gampang, layer sebelumnya tinggal dikalikan transpose
  bobot dan turunan aktivasi.
- Inisialisasi bobot penting: Xavier membuat sinyal tidak meledak
  atau hilang di awal training.
- ReLU bisa "mati" di masalah kecil seperti XOR (neuron yang
  outputnya 0 gradiennya juga 0, tidak pernah bangun lagi) — tanh
  lebih aman di sini.
- Seed tetap = hasil bisa direproduksi persis. Tanpa itu, debugging
  jaringan adalah menebak-nebak.
- Python murni cukup cepat untuk jaringan kecil, tapi terasa batasnya:
  800 epoch spiral 200 titik butuh ~5 detik. Di sinilah numpy/GPU
  masuk akal.

## Roadmap

- [ ] Mini-batch dan momentum/Adam
- [ ] Softmax + cross-entropy untuk multi-kelas
- [ ] CNN mini untuk gambar
- [ ] Transformer mini (attention dari nol)

## Lisensi

MIT — lihat [LICENSE](LICENSE).

Dibangun oleh **Ady Shinyo** dari Sumber, Cirebon.
Cadas dulu, galau belakangan 🔥
