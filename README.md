# 🎭 Multimodal Emotion Classification & Analytics (Video, Audio & Text Fusion)

Dokumentasi dataset, alur ekstraksi modalitas, serta pengolahan dan evaluasi model Machine Learning / Deep Learning untuk klasifikasi emosi berbasis fusi Audio-Teks.

---

## 📌 Deskripsi Projek & Dataset
Projek ini berfokus pada klasifikasi emosi terintegrasi dari data multimodal (video/audio dan teks transkripsi). Ekstraksi teks menggunakan model **OpenAI Whisper (medium)** dan ekstraksi fitur akustik audio menggunakan **Librosa**. Pemrosesan data dilakukan dengan teknik *Data Augmentation*, penanganan *slang/stopwords*, serta pembentukan vektor fitur sebelum dilakukan klasifikasi dengan teknik *Intermediate Fusion*.

* **File / Pipeline Utama:** `model_fusion_complete.py`, `video-audio-teks.ipynb`
* **Target Emosi (8 Kelas):** `Anger`, `Fear`, `Joy`, `Neutral`, `Proud`, `Sadness`, `Surprise`, `Trust`
* **Jumlah Sampel Data:** 1.222 sampel data gabungan (ditingkatkan menjadi 1.694 sampel pasca-augmentasi)
* **Pembagian Data:** 70% Train (1.185 sampel), 15% Validation (254 sampel), 15% Test (255 sampel)

---

## 📊 Struktur & Kamus Data

### 1. Fitur Akustik Audio (`audiopreprocessing.csv`)

| Nama Kolom / Variabel | Kategori | Deskripsi |
| :--- | :--- | :--- |
| `rms` | Amplitudo Audio | Root Mean Square energy (mengukur intensitas suara). |
| `pitch_mean` / `pitch_std` | Frekuensi / Nadis | Rata-rata dan standar deviasi nada/pitch nada bicara. |
| `zcr` | Tingkat Frekuensi | Zero Crossing Rate (kecepatan perubahan sinyal audio). |
| `log_rms` / `log_pitch` / `log_zcr` | Transformasi Log | Transformasi logaritma fitur akustik untuk menstabilkan varians. |
| `pitch_cv` | Variabilitas Pitch | Koefisien variasi pitch (`pitch_std / pitch_mean`). |
| `energy_intensity` | Intensitas Energi | Perkalian `rms` dan `pitch_mean` untuk mengukur dinamika vokal. |
| `speech_dynamics` | Dinamika Bicara | Produk agregat antara `zcr` dan `rms`. |
| `rms_normalized` / `pitch_normalized` | Normalisasi | Fitur energi dan pitch yang telah dinormalisasi ke skala [0, 1]. |

### 2. Fitur Teks & NLP (`datatrain.csv` & Transkrip)

| Nama Kolom / Variabel | Kategori | Deskripsi |
| :--- | :--- | :--- |
| `text` | Teks Mentah | Transkrip percakapan/tuturan bahasa Indonesia dari OpenAI Whisper. |
| `text_ngram` | Tokenisasi | Pembentukan token kata tunggal dan *bigram* (`word_1_word_2`). |
| `Word2Vec Embedding` | Representasi Vektor | Embedding 300-dimensi berbasis Word2Vec Bahasa Indonesia (`wiki.id.vec`). |
| `TF-IDF Matrix` | Pembobotan Teks | Ekstraksi matriks TF-IDF hingga 3.000 fitur teks teratas. |
| `emotion` / `label` | Target / Kelas | Kategori emosi terenkode ke dalam 8 kelas utama. |

---

## 🔍 Ringkasan & Evaluasi Performa Model

| Model | Train Accuracy | Test Accuracy | F1-Score (Weighted) | Overfitting Gap | Waktu Latih (s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Classifier** 🏆 | **98.65%** | **86.67%** | **0.8642** | **11.98%** | **13.8s** |
| **LSTM** | 93.16% | 80.00% | 0.7919 | 13.16% | 81.5s |
| **LSTM + Transformer** | 89.45% | 77.65% | 0.7710 | 11.80% | 189.3s |
| **BiLSTM** | 92.41% | 75.69% | 0.7567 | 16.72% | 106.9s |
| **BiLSTM + Transformer** | 90.30% | 74.90% | 0.7466 | 15.39% | 390.3s |

---

## 📈 Laporan Evaluasi Per-Kelas (Model Terbaik: XGBoost)

| Kelas Emosi | Precision | Recall | F1-Score | Jumlah Sampel Uji (Support) |
| :--- | :---: | :---: | :---: | :---: |
| **Sadness** | 1.00 | 1.00 | **1.00** | 23 |
| **Fear** | 0.96 | 1.00 | **0.98** | 22 |
| **Neutral** | 0.96 | 1.00 | **0.98** | 22 |
| **Joy** | 0.92 | 0.96 | **0.94** | 24 |
| **Anger** | 0.85 | 1.00 | **0.92** | 22 |
| **Surprise** | 0.90 | 0.78 | **0.84** | 23 |
| **Proud** | 0.74 | 0.85 | **0.79** | 60 |
| **Trust** | 0.87 | 0.68 | **0.76** | 59 |
| **Rata-Rata Agregat** | **0.87** | **0.87** | **0.86** | **255** |

---

## 💡 Highlight Temuan Data & Pemodelan
1. **Keunggulan Model XGBoost:** Algoritma XGBoost berbasis fitur gabungan TF-IDF & fitur audio akustik terbukti mencapai akurasi tertinggi (**86.67%**) dan F1-Score (**0.8642**) dengan efisiensi waktu komputasi yang sangat cepat (13.8 detik).
2. **Efektivitas Multimodal Fusion:** Pembentukan fitur gabungan (*Intermediate Fusion*) berhasil meningkatkan sensitivitas prediktif pada kelas emosi yang memiliki kemiripan tonal vokal melalui dukungan petunjuk kontekstual teks.
3. **Deteksi Emosi Spesifik:** Emosi `Sadness`, `Fear`, `Neutral`, dan `Joy` berhasil diklasifikasikan dengan tingkat kecermatan sangat tinggi (F1-score $\ge 0.94$), sementara kelas `Trust` dan `Proud` membutuhkan perhatian ekstra akibat kompleksitas variasi kosa kata dan dinamika intonasi.
