# Pertemuan 7 — Klasifikasi Spesies Bunga Iris menggunakan Jaringan Syaraf Tiruan (JST)

| | |
|---|---|
| **Nama** | Fauzan Malik Arkan |
| **NIM** | H1D024036 |

## Deskripsi

Program ini mengimplementasikan **Jaringan Syaraf Tiruan (JST)** menggunakan **TensorFlow/Keras** untuk mengklasifikasikan spesies bunga Iris berdasarkan 4 fitur morfologi. Dataset yang digunakan adalah **Iris Dataset** yang terdiri dari 150 sampel dengan 3 kelas spesies:

- **Iris-setosa**
- **Iris-versicolor**
- **Iris-virginica**

## Fitur Program

1. **Memuat dataset** Iris dari file lokal `iris.data`
2. **Preprocessing data** — konversi label string ke numerik menggunakan `LabelEncoder`
3. **Membagi dataset** menjadi data latih (80%) dan data uji (20%)
4. **Membangun model** Neural Network Sequential dengan arsitektur multi-layer
5. **Melatih model** selama 50 epoch
6. **Evaluasi model** pada data uji
7. **Visualisasi** grafik training history dan confusion matrix
8. **Prediksi interaktif** — pengguna dapat memasukkan data baru untuk diprediksi

## Arsitektur Model

| Layer   | Tipe  | Neuron | Aktivasi | Parameter |
|---------|-------|--------|----------|-----------|
| Input   | Input | 4      | —        | —         |
| Hidden 1| Dense | 1000   | ReLU     | 5,000     |
| Hidden 2| Dense | 500    | ReLU     | 500,500   |
| Hidden 3| Dense | 300    | ReLU     | 150,300   |
| Output  | Dense | 3      | Softmax  | 903       |

**Total Parameter:** 656,703 (2.51 MB)

## Hasil Evaluasi

| Metrik   | Nilai  |
|----------|--------|
| Loss     | 0.0919 |
| Accuracy | 96.67% |

## Output Visualisasi

### Grafik Loss dan Accuracy Selama Pelatihan

![Grafik Training History](output/training_history.png)

Grafik di atas menunjukkan perubahan nilai **loss** dan **accuracy** pada data latih dan data validasi selama 50 epoch pelatihan. Terlihat bahwa model berhasil konvergen dengan accuracy yang tinggi.

### Confusion Matrix

![Confusion Matrix](output/confusion_matrix.png)

Confusion matrix menunjukkan perbandingan antara label prediksi dan label sebenarnya pada data uji. Sebagian besar prediksi tepat berada di diagonal utama, menandakan performa model yang baik.

## Contoh Prediksi

```
Input: sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2
Prediksi: Iris-setosa
```

## Cara Menjalankan

### Prasyarat

Pastikan library berikut sudah terinstal:

```bash
pip install numpy pandas matplotlib seaborn tensorflow scikit-learn
```

### Menjalankan Program

```bash
python main.py
```

Program akan:
1. Melatih model neural network pada dataset Iris
2. Menampilkan grafik training history
3. Menampilkan confusion matrix
4. Meminta input data baru untuk prediksi spesies

## Struktur File

```
Pertemuan 7/
├── main.py              # Program utama
├── iris.data            # Dataset Iris
├── output/
│   ├── training_history.png   # Grafik loss & accuracy
│   ├── confusion_matrix.png   # Confusion matrix
│   ├── model_summary.txt      # Ringkasan arsitektur model
│   └── evaluation.txt         # Hasil evaluasi
└── README.md            # Dokumentasi
```

## Teknologi

- **Python 3.12**
- **TensorFlow / Keras** — Framework deep learning
- **Scikit-learn** — Preprocessing & evaluasi
- **Matplotlib & Seaborn** — Visualisasi
- **Pandas & NumPy** — Manipulasi data
