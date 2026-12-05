<div align="center">

# Automasi Ekstraksi & Rekonsiliasi Order Armada Logistik dengan Dual IndoBERT

**Sistem NLP End-to-End untuk Mengubah Chat WhatsApp Order Truk & Pesan Susulan Tidak Terstruktur Menjadi Data Pengiriman Siap Ekspor Excel**

<sub>Two-Stage Supervised Deep Learning (`IndoBERT NER` + `IndoBERT Cross-Encoder`) · Split-Before-Augmentation · Hybrid Rule Guard · Streamlit UI</sub>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-FP16%20Training-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Transformers-IndoBERT-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![NER](https://img.shields.io/badge/Stage%201-NER%20(20%20BIO%20Tags)-0F172A?style=flat-square)
![SPC](https://img.shields.io/badge/Stage%202-SPC%20(Cross--Encoder)-00BFA5?style=flat-square)

</div>

### Ringkasan Proyek

Proyek ini membangun sistem **NLP end-to-end** berbasis **Supervised Deep Learning** (*fine-tuned Transformer*, bukan *LLM wrapper* dan bukan *pure regex*) untuk mengotomasi **Named Entity Recognition (NER)** dan **Sequence Pair Classification (SPC)** pada pesan order armada truk WhatsApp yang tidak terstruktur, penuh *typo*, dan terpisah antara pesan permintaan unit awal dengan daftar sopir susulan.

Seluruh siklus *Machine Learning engineering* diterapkan dari hulu ke hilir — mencakup **Split-Before-Augmentation** anti-*leakage*, *weak-supervision BIO tagging*, *hard-negative pair mining*, *fine-tuning* **Dual IndoBERT (`FP16`)**, seleksi *checkpoint*, analisis *out-of-distribution*, hingga *hybrid rule guard* untuk inferensi di **Streamlit + ekspor `.xlsx`**:

| Pilar Sistem | Implementasi Inti | Peran dalam Pipeline |
| :--- | :--- | :--- |
| **1. Ekstraksi Entitas (NER)** | `indolem/indobert-base-uncased` (**20 tag BIO**) | Mengekstraksi 10 atribut (`RO_DATE`, `LOAD_DATE`, `TIME`, `UNIT_QTY`, `UNIT_TYPE`, `ORIGIN`, `DESTINATION`, `DRIVER`, `PLATE`, `PHONE`) dan mengekspansi kuota unit menjadi baris tabel terstruktur. |
| **2. Rekonsiliasi Susulan (SPC)** | `indobenchmark/indobert-base-p2` (**Cross-Encoder**) | Mengklasifikasikan pasangan `(Order Induk, Pesan Susulan)` menjadi `MATCH` / `NO_MATCH` untuk menggabungkan driver susulan ke order yang tepat. |
| **3. Anti-Leakage Data Engineering** | **Split-Before-Augmentation** (`80:20`, `seed=42`) | Memisahkan `train` (`800` NER / `11,875` SPC) dan `validation` (`200` NER / `2,955` SPC) sejak blok mentah sehingga **0% overlap** antar-partisi. |
| **4. Hybrid Rule Guard & Output** | Rekonstruksi WordPiece `##`, Gate `0.85/0.50/0.20`, Streamlit | Menangani subword terpotong, mencegah duplikat driver/konflik tanggal muat, lalu menyajikan pratinjau database & unduhan `.xlsx`. |

> [!NOTE]
> **Hasil Validasi & Kejujuran Evaluasi *(Proof of Concept)***
>
> Pada validasi terisolasi, **NER** mencapai **`F1 99.88%`** (`val loss 0.0012`) dan **SPC** mencapai **`F1 99.95%`** (`TP=1,000 · TN=1,954 · FP=1 · FN=0`, `val loss 0.0032`). Seluruh angka dan grafik di repo ini direproduksi langsung dari JSON split dan `trainer_state.json`; performa tersebut mencerminkan konvergensi pada distribusi sintetis (*bounded variance*), sedangkan uji batas *out-of-distribution* pada teks liar dibahas terbuka di [Bagian 3](#3-pengujian-error-analysis--prototipe-sistem).

---

### Navigasi Cepat
*(Seluruh pembahasan ML disusun berurutan ke dalam **4 dropdown (`▶`)** sesuai alur pengembangan — klik tiap judul di bawah untuk membuka detailnya.)*

- [Gambaran Utama Sistem (`Input → Proses → Output`)](#gambaran-utama-sistem-input--proses--output)
- **[1. Dataset Pipeline](#1-dataset-pipeline)** — *Raw Corpus · Split-Before-Augmentation · Augmentasi & Labeling · Distribusi Aktual*
- **[2. Arsitektur, Training Loss & Best Checkpoint](#2-arsitektur-training-loss--best-checkpoint)** — *Dual IndoBERT · Kurva Loss · Seleksi Checkpoint Terbaik*
- **[3. Pengujian, Error Analysis & Prototipe Sistem](#3-pengujian-error-analysis--prototipe-sistem)** — *Confusion Matrix · Uji Stres OOD · Preview UI*
- **[4. Reproducibility & Struktur Kode ML](#4-reproducibility--struktur-kode-ml)** — *Struktur Direktori · Perintah Reproduksi*

---

### Gambaran Utama Sistem (`Input → Proses → Output`)

Pesan WhatsApp operasional masuk secara bertahap: pesan awal membawa informasi pesanan dan sebagian unit, sedangkan pesan susulan menyuplai sisa driver/nopol. Karena prosesnya bersifat kondisional-sekuensial, sistem memisahkan tugas ekstraksi (**Stage 1 NER**) dan rekonsiliasi (**Stage 2 SPC**) dengan gerbang validasi deterministik di antaranya.

<div align="center">
  <img src="gambar/flowchart_end_to_end.png" alt="End-to-End Dual IndoBERT Pipeline" width="900" />
</div>

---

## 1. Dataset Pipeline

<details>
<summary><b>Klik untuk membuka Dokumentasi Dataset</b> — <i>Raw Corpus, Split-Before-Augmentation (80:20), Regex/Hard-Negative Augmentation, &amp; Distribusi Aktual</i></summary>

<br />

Seluruh persiapan dataset mengikuti prinsip **Split-Before-Augmentation** agar varian augmentasi dari blok yang sama tidak pernah bocor ke set validasi.

<div align="center">
  <img src="gambar/flowchart_dataset_training.png" alt="Data Engineering & Dual-Model Training Flow" width="880" />
</div>

#### 1.1 Sumber Data (`Raw Corpus`)
- **Dataset Dasar:** [`dataset jan-mar/DATASET_MENTAH.TXT`](dataset%20jan-mar/DATASET_MENTAH.TXT) berisi **200 blok pesan WhatsApp sintetis** (`100` blok Induk + `100` blok Susulan) yang dibangkitkan oleh [`generate_dataset_jan_mar.py`](generate_dataset_jan_mar.py) (`seed=2026`, `200` driver, `7` lokasi, `10` rute, `3` tipe truk, serta variasi *typo* header & kalimat *noise*).
- **Tantangan Data:** Keterbatasan jumlah sampel mentah dan ketimpangan antar-entitas (atribut berulang seperti `DRIVER`/`PLATE`/`PHONE` muncul jauh lebih sering daripada `RO_DATE` atau `LOAD_DATE`).

#### 1.2 Split-Before-Augmentation (Anti-Leakage)
- [`split_and_prepare.py`](dataset_train/split_and_prepare.py) membagi 200 blok mentah dengan rasio **80:20 (`seed=42`)** sebelum proses augmentasi berjalan: **`160` blok Train** dan **`40` blok Validation** (tanpa test set terpisah pada tahap validasi ini).
- Verifikasi otomatis mencatat **0% overlap** `original_text` pada partisi NER maupun `source_id` / `text_a` / `text_b` pada partisi SPC.

#### 1.3 Augmentasi & Labeling
| Jalur Pipeline | Metode Augmentasi & Labeling | Skala Akhir (Train / Val) |
| :--- | :--- | :--- |
| **Stage 1: NER** ([`split_and_prepare.py`](dataset_train/split_and_prepare.py)) | *Probabilistic Regex Substitution* (mengacak tanggal, jam, nopol, telepon, qty) → *Weak Supervision* via regex ([`auto_label_ner.py`](dataset_train/auto_label_ner.py)) → WordPiece **20 tag BIO** ([`convert_to_bio.py`](dataset_train/convert_to_bio.py)). | **`800`** / **`200`** teks |
| **Stage 2: SPC** ([`prepare_revision_matcher_dataset.py`](src/data_processing/prepare_revision_matcher_dataset.py)) | Intra-partisi *Pair Mining* dari record NER: `1` `positive_original` + `4` `positive_synthetic` + maks `5` `negative_hard` *(pickup, rute, & truk sama namun beda order)* + maks `5` `negative_random`. | **`11,875`** / **`2,955`** pasangan |

#### 1.4 Distribusi Dataset Aktual
Grafik di bawah dibaca langsung dari file JSON hasil split (`ner_train.json`, `ner_val.json`, `spc_train_proper.json`, `spc_val_proper.json`):

<div align="center">
  <img src="gambar/dataset_distributions.png" alt="Audit Empiris Distribusi Dataset Proper Split" width="900" />
</div>

</details>

---

## 2. Arsitektur, Training Loss & Best Checkpoint

<details>
<summary><b>Klik untuk membuka Arsitektur &amp; Pelatihan Model</b> — <i>Dual IndoBERT Specs, Kurva Train/Val Loss Aktual, &amp; Seleksi Checkpoint Terbaik</i></summary>

<br />

#### 2.1 Arsitektur Dual IndoBERT & Hyperparameter
<div align="center">
  <img src="gambar/dual_indobert_architecture.png" alt="Dual IndoBERT Architecture — NER & SPC" width="680" />
</div>

<br />

| Komponen | Stage 1: NER ([`train_bert.py`](src/training/train_bert.py)) | Stage 2: SPC ([`train_revision_matcher.py`](src/training/train_revision_matcher.py)) |
| :--- | :--- | :--- |
| **Backbone & Head** | `indolem/indobert-base-uncased` + `BertForTokenClassification` (**20 tag BIO**) | `indobenchmark/indobert-base-p2` + `BertForSequenceClassification` (**2 kelas**) |
| **Mekanisme Output** | Proyeksi linear per *token hidden state* (`768 -> 20`) + `argmax` | Proyeksi linear pada representasi `[CLS]` (`768 -> 2`) + `softmax` |
| **Input & Max Len** | Teks chat tunggal (`max_length = 128`, pad label `-100`) | `[CLS] text_a [SEP] text_b [SEP]` (`max_length = 256`) |
| **Optimasi & Hardware** | `AdamW` (`lr=2e-5`, `wd=0.01`), `batch=8`, `5` epoch (`500` steps), `FP16` | `AdamW` (`lr=2e-5`, `wd=0.01`), `batch=8`, `4` epoch (`5,940` steps), `FP16` |
| **Post-Processing** | Gabung subword `##` + BIO span merging ([`pipeline.py`](src/inference/pipeline.py)) | Gate probabilitas `0.85 / 0.50 / 0.20` + rule konflik ([`revision_matcher.py`](src/inference/revision_matcher.py)) |

> **Modularitas Opsional:** Prototipe *Event Classifier* (`NEW_ORDER` / `UPDATE` / `NON_ORDER`, [`train_event_classifier.py`](src/training/train_event_classifier.py)) tersedia di [`batch_processor.py`](src/inference/batch_processor.py) dan otomatis dilewati bila artefak model tidak dimuat.

#### 2.2 Kurva Training Loss vs Validation Loss & Skor per Epoch
Seluruh kurva di bawah direproduksi langsung dari file `trainer_state.json` di `models/`:
- **Efek Dataset & Isolasi:** Pada `SPC Legacy 15k`, *validation loss* mulai naik setelah Epoch 2 (`0.291 → 0.401`) yang menandakan *overfitting*; sedangkan pada skema *proper split* terisolasi, *loss* validasi turun stabil hingga **`0.00116`** (NER) dan **`0.00324`** (SPC).

<div align="center">
  <img src="gambar/training_loss_and_checkpoints.png" alt="Training vs Validation Loss and Checkpoint Scores" width="900" />
</div>

#### 2.3 Pemilihan Checkpoint Terbaik (`load_best_model_at_end=True`)
| Eksperimen Model | Best Checkpoint | Val Loss | Precision | Recall | F1-Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NER Baseline (`200` data)** | Step `100` (`Ep 5.0`) | `0.0445` | `96.19%` | `99.49%` | `97.81%` *(seqeval)* | `99.27%` |
| **NER Proper Split (`800/200`)** | **Step `500` (`Ep 5.0`)** | **`0.0012`** | **`99.96%`** | **`99.79%`** | **`99.88%`** *(seqeval)* | **`99.97%`** |
| **SPC Legacy (`15k`)** | Step `6,000` (`Ep 4.0`) | `0.3261` | `90.34%` | `92.87%` | `91.58%` *(match)* | `91.47%` |
| **SPC Proper Split (`11.8k/2.9k`)** | **Step `4,455` (`Ep 3.0`)** | **`0.0032`** | **`99.90%`** | **`100.00%`** | **`99.95%`** *(match)* | **`99.97%`** |

</details>

---

## 3. Pengujian, Error Analysis & Prototipe Sistem

<details>
<summary><b>Klik untuk membuka Hasil Pengujian &amp; Error Analysis</b> — <i>Confusion Matrix Validasi, Uji Stres Out-of-Distribution, &amp; Preview UI</i></summary>

<br />

#### 3.1 Evaluasi Kuantitatif Validasi (Confusion Matrix)
Matriks konfusi dihasilkan oleh [`evaluate_and_plot.py`](evaluate_and_plot.py) pada partisi validasi terisolasi (`200` dokumen NER; `2,955` pasangan SPC dengan `TP=1,000`, `TN=1,954`, `FP=1`, `FN=0`, `F1 Macro = 99.96%`):

- **NER Token-Level (`indobert_NER_proper_split`):** Konsentrasi tinggi di diagonal utama (hanya 6 token minoritas meleset pada `B-LOAD_DATE`).

<div align="center">
  <img src="confusion_matrix_ner.png" alt="Confusion Matrix NER Proper Split" width="880" />
</div>

<br />

- **SPC Pair-Level (`indobert_spc_proper_split`):** `1,000` TP · `1,954` TN · `1` FP · `0` FN pada `2,955` pasangan validasi.

<div align="center">
  <img src="confusion_matrix_spc.png" alt="Confusion Matrix SPC Proper Split" width="720" />
</div>

#### 3.2 Uji Stres Out-of-Distribution & Error Analysis
Pengujian lanjutan pada skenario informal di luar distribusi ([`test_ner_august.py`](test_ner_august.py), [`test_spc_positive.py`](test_spc_positive.py)) dan analisis kegagalan naskah menunjukkan tiga batasan penting:

<div align="center">
  <img src="chart_confidence_drop.png" alt="Degradasi Confidence Score NER pada Teks Informal Ekstrem" width="660" />
</div>

1. **Bounded Variance Data Sintetis:** Korpus dasar berasal dari generator terstruktur (`200` driver, `7` lokasi, `10` rute) dan pelabelan regex deterministik. Skor ~`99.9%` membuktikan konvergensi pada distribusi tersebut, namun belum membuktikan generalisasi penuh di data lapangan nyata berskala besar.
2. **Boundary & Subword Fragmentation (NER):** Tokenisasi WordPiece rentan memotong angka nomor HP (`08...`), memecah satuan tanpa spasi (`24cbm` → `##c`), dan menurunkan *confidence* pada singkatan armada jarang (`WB` vs `TWB`).
3. **Format Shift & Context Overload (SPC):** Pada `spc_train_proper.json`, `text_b` berformat ringkasan 9-field (`RO_DATE: ...`), sedangkan UI inferensi ([`stage2_pair_visual_test.py`](stage2_pair_visual_test.py)) memasangkan dua chat mentah (`order_state_text` vs `incoming_text`). Selain itu, pesan susulan yang mengulang penuh template order awal cenderung memicu *False Negative*.

#### 3.3 Prototipe Fungsional (Streamlit & Export Excel)
Alur prototipe di [`stage2_pair_visual_test.py`](stage2_pair_visual_test.py) memisahkan peran kedua model secara eksplisit pada data uji nyata:

1. **Ekstraksi Data Mentah → Tabel Terstruktur (*Tugas Model 1: IndoBERT NER*):** Pengguna mem-*paste* pesan WhatsApp mentah apa adanya (lengkap dengan *typo* seperti `Loksi`/`Drivr` dan kalimat *noise*). **Model 1** mengekstraksi 10 atribut entitas dan mengekspansi kuota (`5 UNIT`, `7 UNIT`) menjadi baris tabel terstruktur (`TERISI` vs `KOSONG`).
<div align="center">
  <img src="gambar/demo_stage1_ner_extraction.png" alt="Demo Tugas Model 1 — Ekstraksi Data Mentah ke Tabel Terstruktur" width="920" />
</div>

<br />

2. **Rekonsiliasi Pesan Susulan → Merge Order Induk (*Tugas Model 2: IndoBERT SPC*):** Ketika pesan susulan masuk, **Model 2** memasangkannya dengan order induk berstatus `KOSONG` (`MATCH`, `p_match = 99.94%`), lalu *rule guard* menyaring unit duplikat (`Rifai`) dan mengisi 4 slot kosong (`Deni`, `Arif`, `Parto`, `Heri`) hingga lengkap `5/5`.
<div align="center">
  <img src="gambar/demo_stage2_spc_reconciliation.png" alt="Demo Tugas Model 2 — Rekonsiliasi Pesan Susulan ke Order Induk" width="920" />
</div>

<br />

3. **Tampilan Antarmuka Web & Output Excel:** Seluruh hasil ekstraksi dan rekonsiliasi disajikan dalam pratinjau tabel interaktif Streamlit dan siap diunduh ke format `.xlsx`.
<div align="center">
  <img src="gambar/ui_streamlit_preview.png" alt="Streamlit UI & Excel Output Preview" width="880" />
</div>

</details>

---

## 4. Reproducibility & Struktur Kode ML

<details>
<summary><b>Klik untuk membuka Struktur Kode &amp; Cara Reproduksi</b> — <i>Direktori Inti ML &amp; Perintah Pipeline</i></summary>

<br />

```text
├── dataset_train/
│   ├── split_and_prepare.py               # Raw 80:20 split sebelum augmentasi + NER regex aug
│   ├── auto_label_ner.py                  # Weak-supervision regex auto-labeler
│   └── convert_to_bio.py                  # WordPiece offset alignment ke 20 tag BIO
├── src/
│   ├── config.py                          # Path & hyperparameter terpusat (env-overridable)
│   ├── data_processing/                   # Hard-negative SPC builder, cleaner, augmenter
│   ├── training/                          # train_bert.py (NER) & train_revision_matcher.py (SPC)
│   └── inference/                         # pipeline.py, revision_matcher.py, batch_processor.py
├── scripts/
│   ├── train_ner_proper_split.ps1         # Training IndoBERT NER proper split
│   ├── train_spc_proper_split.ps1         # Training IndoBERT SPC
│   └── generate_portfolio_assets.py       # Reproduksi flowchart & grafik empiris dari log aktual
├── evaluate_and_plot.py                   # Evaluasi checkpoint & plot confusion matrix
├── stage2_pair_visual_test.py             # Antarmuka Streamlit + hybrid rule gate + DB
└── requirements.txt                       # PyTorch, Transformers, Datasets, Seqeval, Scikit-learn
```

**Reproduksi Ringkas *(Python 3.10+, teruji di NVIDIA RTX 4050 6GB VRAM, `FP16`)*:**
```powershell
# 1. Setup environment
python -m venv venv
.\venv\Scripts\pip.exe install -r requirements.txt

# 2. Split-before-augmentation (NER & SPC proper split)
.\venv\Scripts\python.exe dataset_train\split_and_prepare.py
$env:REVISION_MATCH_SOURCE_DATA_PATH = "dataset_train\split\NER\ner_train.json"
$env:REVISION_MATCH_TRAIN_DATA_PATH  = "dataset_train\split\SPC\spc_train_proper.json"
.\venv\Scripts\python.exe -m src.data_processing.prepare_revision_matcher_dataset

# 3. Training & evaluasi proper split
.\scripts\train_ner_proper_split.ps1
$env:REVISION_MATCH_TRAIN_DATA_PATH = "dataset_train\split\SPC\spc_train_proper.json"
$env:REVISION_MATCH_VAL_DATA_PATH   = "dataset_train\split\SPC\spc_val_proper.json"
$env:REVISION_MATCH_OUTPUT_DIR_PATH = "models\indobert_spc_proper_split"
.\venv\Scripts\python.exe -m src.training.train_revision_matcher
.\venv\Scripts\python.exe evaluate_and_plot.py

# 4. Regenerasi flowchart & grafik empiris + jalankan demo UI
.\venv\Scripts\python.exe scripts\generate_portfolio_assets.py
.\run_session_test.ps1
```

</details>
