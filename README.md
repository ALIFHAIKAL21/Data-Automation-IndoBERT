<div align="center">

# Automasi Ekstraksi & Rekonsiliasi Order Armada Logistik dengan Dual IndoBERT

Sistem NLP dua tahap untuk mengekstrak chat WhatsApp pemesanan truk dan menggabungkan pesan sopir susulan menjadi data pengiriman siap ekspor Excel.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-FP16%20Training-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Transformers-IndoBERT-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![NER](https://img.shields.io/badge/Stage%201-NER%20(20%20BIO%20Tags)-0F172A?style=flat-square)
![SPC](https://img.shields.io/badge/Stage%202-SPC%20(Cross--Encoder)-00BFA5?style=flat-square)

</div>

### Ringkasan Proyek

Proyek ini menerapkan *supervised fine-tuning* **Dual IndoBERT** untuk **Named Entity Recognition (NER)** dan **Sequence Pair Classification (SPC)** pada pesan order armada truk di WhatsApp yang tidak terstruktur, penuh *typo*, serta terpisah antara pesan permintaan unit awal dan daftar sopir susulan.

Pipeline mencakup persiapan data bebas kebocoran (*split* sebelum augmentasi, pelabelan BIO berbasis regex, dan *hard negative pair mining*), pelatihan `FP16`, seleksi *checkpoint*, evaluasi *out-of-distribution* (OOD), hingga *rule guard* sebelum ekspor `.xlsx` melalui Streamlit.

| Tahap | Model / Metode | Fungsi Utama |
| :--- | :--- | :--- |
| **1. Ekstraksi Entitas (NER)** | `indolem/indobert-base-uncased` (20 tag BIO) | Mengekstrak 10 atribut (`RO_DATE`, `LOAD_DATE`, `TIME`, `UNIT_QTY`, `UNIT_TYPE`, `ORIGIN`, `DESTINATION`, `DRIVER`, `PLATE`, `PHONE`) dan memecah kuota unit menjadi baris tabel. |
| **2. Rekonsiliasi Susulan (SPC)** | `indobenchmark/indobert-base-p2` (Cross-Encoder) | Membandingkan pasangan `(Order Induk, Pesan Susulan)` menjadi `MATCH` atau `NO_MATCH` untuk menggabungkan data sopir ke order yang sesuai. |
| **3. Pembagian Dataset** | Split sebelum augmentasi (`80:20`, `seed=42`) | Memisahkan `train` (`800` NER / `11,875` SPC) dan `validation` (`200` NER / `2,955` SPC) dari blok mentah dengan **0% overlap**. |
| **4. Post-Processing & UI** | Gabung subword `##`, Gate `0.85/0.50/0.20`, Streamlit | Memperbaiki token terpotong, mencegah duplikat sopir atau konflik tanggal muat, lalu menyajikan pratinjau tabel dan ekspor `.xlsx`. |

> [!NOTE]
> **Status Proof of Concept (PoC):** Pada validasi terisolasi, NER mencapai `F1 99.88%` (`val loss 0.0012`) dan SPC mencapai `F1 99.95%` (`TP=1,000`, `TN=1,954`, `FP=1`, `FN=0`, `val loss 0.0032`). Angka tersebut berasal dari JSON split dan `trainer_state.json` pada distribusi sintetis; uji kegagalan pada teks liar (OOD) dibahas di [Bagian 3](#3-pengujian-error-analysis--prototipe-sistem).

---

### Daftar Isi
*Pembahasan disusun dalam 4 bagian dropdown sesuai alur pengembangan model.*

- [Alur Sistem](#alur-sistem)
- [1. Dataset Pipeline](#1-dataset-pipeline) (Raw corpus, split 80:20, augmentasi, distribusi aktual)
- [2. Arsitektur, Training Loss & Best Checkpoint](#2-arsitektur-training-loss--best-checkpoint) (Dual IndoBERT, kurva loss, seleksi checkpoint)
- [3. Pengujian, Error Analysis & Prototipe Sistem](#3-pengujian-error-analysis--prototipe-sistem) (Confusion matrix, uji OOD, UI Streamlit)
- [4. Reproducibility & Struktur Kode ML](#4-reproducibility--struktur-kode-ml) (Struktur folder dan perintah pipeline)

---

### Alur Sistem

Pesan WhatsApp masuk secara bertahap: pesan awal membawa rute, jadwal, dan kuota unit, sedangkan pesan susulan menyuplai data sopir dan nopol. Sistem memisahkan ekstraksi entitas (**Stage 1 NER**) dan pencocokan order (**Stage 2 SPC**) dengan gerbang validasi di antaranya.

<div align="center">
  <img src="gambar/flowchart_end_to_end.png" alt="End-to-End Dual IndoBERT Pipeline" width="900" />
</div>

---

## 1. Dataset Pipeline

<details>
<summary><b>Detail Dataset</b> (Raw corpus, split 80:20, augmentasi, &amp; distribusi aktual)</summary>

<br />

Dataset dibagi di tingkat blok mentah **sebelum augmentasi** agar variasi dari pesan yang sama tidak bocor antara `train` dan `validation`.

<div align="center">
  <img src="gambar/flowchart_dataset_training.png" alt="Alur Dataset dan Training Dual IndoBERT" width="880" />
</div>

#### 1.1 Sumber Data (`Raw Corpus`)
- **Dataset Dasar:** [`dataset jan-mar/DATASET_MENTAH.TXT`](dataset%20jan-mar/DATASET_MENTAH.TXT) berisi **200 blok pesan WhatsApp sintetis** (`100` blok Induk + `100` blok Susulan) buatan [`generate_dataset_jan_mar.py`](generate_dataset_jan_mar.py) (`seed=2026`, `200` driver, `7` lokasi, `10` rute, `3` tipe truk, lengkap dengan variasi *typo* dan teks pengganggu).
- **Karakteristik Data:** Sampel awal terbatas dan frekuensi entitas tidak merata (`DRIVER`, `PLATE`, dan `PHONE` muncul berulang kali per pesan, sedangkan `RO_DATE` dan `LOAD_DATE` hanya muncul sekali per pesan).

#### 1.2 Split Sebelum Augmentasi
- [`split_and_prepare.py`](dataset_train/split_and_prepare.py) membagi 200 blok mentah dengan rasio **80:20 (`seed=42`)** menjadi **`160` blok Train** dan **`40` blok Validation** (tanpa partisi *test* terpisah).
- Pemeriksaan otomatis mencatat **0% overlap** pada `original_text` NER serta `source_id`, `text_a`, dan `text_b` pada pasangan SPC.

#### 1.3 Augmentasi & Labeling
| Jalur Pipeline | Metode Augmentasi & Labeling | Jumlah Akhir (Train / Val) |
| :--- | :--- | :--- |
| **Stage 1: NER** ([`split_and_prepare.py`](dataset_train/split_and_prepare.py)) | Substitusi regex probabilistik (mengacak tanggal, jam, nopol, telepon, qty), pelabelan otomatis berbasis regex ([`auto_label_ner.py`](dataset_train/auto_label_ner.py)), lalu konversi WordPiece **20 tag BIO** ([`convert_to_bio.py`](dataset_train/convert_to_bio.py)). | **`800`** / **`200`** teks |
| **Stage 2: SPC** ([`prepare_revision_matcher_dataset.py`](src/data_processing/prepare_revision_matcher_dataset.py)) | Pembentukan pasangan dari dalam tiap partisi: `1` `positive_original`, `4` `positive_synthetic`, maks `5` `negative_hard` *(pickup, rute, dan truk sama tetapi beda order)*, dan maks `5` `negative_random`. | **`11,875`** / **`2,955`** pasangan |

#### 1.4 Distribusi Dataset Aktual
Grafik di bawah dibaca langsung dari file JSON hasil split (`ner_train.json`, `ner_val.json`, `spc_train_proper.json`, `spc_val_proper.json`):

<div align="center">
  <img src="gambar/dataset_distributions.png" alt="Distribusi Dataset Proper Split" width="900" />
</div>

</details>

---

## 2. Arsitektur, Training Loss & Best Checkpoint

<details>
<summary><b>Detail Arsitektur &amp; Pelatihan</b> (Dual IndoBERT, kurva loss, &amp; seleksi checkpoint)</summary>

<br />

#### 2.1 Arsitektur Dual IndoBERT & Hyperparameter
<div align="center">
  <img src="gambar/dual_indobert_architecture.png" alt="Arsitektur Dual IndoBERT NER dan SPC" width="680" />
</div>

<br />

| Komponen | Stage 1: NER ([`train_bert.py`](src/training/train_bert.py)) | Stage 2: SPC ([`train_revision_matcher.py`](src/training/train_revision_matcher.py)) |
| :--- | :--- | :--- |
| **Model & Head** | `indolem/indobert-base-uncased` + `BertForTokenClassification` (20 tag BIO) | `indobenchmark/indobert-base-p2` + `BertForSequenceClassification` (2 kelas) |
| **Mekanisme Output** | Proyeksi linear per *token hidden state* (`768 -> 20`) + `argmax` | Proyeksi linear pada representasi `[CLS]` (`768 -> 2`) + `softmax` |
| **Input & Max Len** | Teks chat tunggal (`max_length = 128`, pad label `-100`) | `[CLS] text_a [SEP] text_b [SEP]` (`max_length = 256`) |
| **Optimasi & Hardware** | `AdamW` (`lr=2e-5`, `wd=0.01`), `batch=8`, `5` epoch (`500` steps), `FP16` | `AdamW` (`lr=2e-5`, `wd=0.01`), `batch=8`, `4` epoch (`5,940` steps), `FP16` |
| **Post-Processing** | Gabung subword `##` + penggabungan span BIO ([`pipeline.py`](src/inference/pipeline.py)) | Gate probabilitas `0.85 / 0.50 / 0.20` + rule konflik ([`revision_matcher.py`](src/inference/revision_matcher.py)) |

> **Komponen Opsional:** Prototipe *Event Classifier* (`NEW_ORDER` / `UPDATE` / `NON_ORDER`, [`train_event_classifier.py`](src/training/train_event_classifier.py)) tersedia di [`batch_processor.py`](src/inference/batch_processor.py) dan otomatis dilewati bila model tidak dimuat.

#### 2.2 Kurva Training Loss vs Validation Loss & Skor per Epoch
Kurva berikut diplot langsung dari log `trainer_state.json` pada direktori `models/`:
- Pada eksperimen lama `SPC Legacy 15k`, *validation loss* naik setelah Epoch 2 (`0.291 → 0.401`) akibat *overfitting*. Setelah menerapkan split terisolasi, *validation loss* turun konsisten hingga **`0.00116`** (NER) dan **`0.00324`** (SPC).

<div align="center">
  <img src="gambar/training_loss_and_checkpoints.png" alt="Training vs Validation Loss dan Skor Checkpoint" width="900" />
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
<summary><b>Detail Pengujian &amp; Prototipe</b> (Confusion matrix, uji OOD, &amp; preview Streamlit)</summary>

<br />

#### 3.1 Evaluasi Kuantitatif Validasi (Confusion Matrix)
Matriks konfusi dihasilkan oleh [`evaluate_and_plot.py`](evaluate_and_plot.py) pada set validasi terisolasi (`200` dokumen NER; `2,955` pasangan SPC dengan `TP=1,000`, `TN=1,954`, `FP=1`, `FN=0`, `F1 Macro = 99.96%`):

- **NER Token-Level (`indobert_NER_proper_split`):** Sebagian besar token tepat pada diagonal utama (hanya `6` token meleset pada `B-LOAD_DATE`).

<div align="center">
  <img src="confusion_matrix_ner.png" alt="Confusion Matrix NER Proper Split" width="880" />
</div>

<br />

- **SPC Pair-Level (`indobert_spc_proper_split`):** `1,000` TP, `1,954` TN, `1` FP, dan `0` FN dari `2,955` pasangan validasi.

<div align="center">
  <img src="confusion_matrix_spc.png" alt="Confusion Matrix SPC Proper Split" width="720" />
</div>

#### 3.2 Uji Stres Out-of-Distribution & Error Analysis
Pengujian pada skenario informal di luar distribusi ([`test_ner_august.py`](test_ner_august.py), [`test_spc_positive.py`](test_spc_positive.py)) dan analisis kegagalan mencatat tiga keterbatasan utama:

<div align="center">
  <img src="chart_confidence_drop.png" alt="Degradasi Confidence Score NER pada Teks Informal" width="660" />
</div>

1. **Variasi Terbatas Data Sintetis:** Korpus dasar dibangkitkan dari generator terstruktur (`200` driver, `7` lokasi, `10` rute) dan pelabelan regex deterministik, sehingga skor ~`99.9%` belum menjamin generalisasi pada data lapangan nyata berskala besar.
2. **Pemotongan Subword WordPiece (NER):** Tokenizer sering memecah deret angka HP (`08...`), menggabungkan satuan tanpa spasi (`24cbm` → `##c`), dan menurunkan *confidence* pada singkatan armada yang jarang (`WB` vs `TWB`).
3. **Perbedaan Format Input (SPC):** Pada `spc_train_proper.json`, `text_b` berbentuk ringkasan 9-field (`RO_DATE: ...`), sedangkan saat inferensi ([`stage2_pair_visual_test.py`](stage2_pair_visual_test.py)) model menerima pasangan dua teks chat mentah (`order_state_text` vs `incoming_text`). Pesan susulan yang mengulang penuh format order awal juga berisiko memicu *False Negative*.

#### 3.3 Prototipe Fungsional (Streamlit & Export Excel)
Prototipe di [`stage2_pair_visual_test.py`](stage2_pair_visual_test.py) menjalankan kedua model secara terpisah pada data uji nyata:

1. **Model 1 (IndoBERT NER): Ekstraksi Data Mentah ke Tabel Terstruktur.** Chat WhatsApp mentah (termasuk *typo* seperti `Loksi`/`Drivr` dan kalimat pengganggu) diekstrak menjadi 10 atribut order lalu diekspansi sesuai kuota (`5 UNIT`, `7 UNIT`) menjadi baris `TERISI` dan `KOSONG`.

<div align="center">
  <img src="gambar/demo_stage1_ner_extraction.png" alt="Demo Model 1: Ekstraksi Data Mentah ke Tabel Terstruktur" width="920" />
</div>

<br />

2. **Model 2 (IndoBERT SPC): Rekonsiliasi Pesan Susulan ke Order Induk.** Pesan susulan dipasangkan ke order berstatus `KOSONG` (`MATCH`, `p_match = 99.94%`), lalu *rule guard* menyaring unit duplikat (`Rifai`) dan mengisi 4 slot tersisa (`Deni`, `Arif`, `Parto`, `Heri`) hingga lengkap `5/5`.

<div align="center">
  <img src="gambar/demo_stage2_spc_reconciliation.png" alt="Demo Model 2: Rekonsiliasi Pesan Susulan ke Order Induk" width="920" />
</div>

<br />

3. **Antarmuka Web & Output Excel:** Hasil ekstraksi dan rekonsiliasi ditampilkan sebagai tabel interaktif di Streamlit dan dapat diunduh ke format `.xlsx`.

<div align="center">
  <img src="gambar/ui_streamlit_preview.png" alt="Preview Antarmuka Streamlit dan Output Excel" width="880" />
</div>

</details>

---

## 4. Reproducibility & Struktur Kode ML

<details>
<summary><b>Struktur Kode &amp; Cara Reproduksi</b> (Direktori inti &amp; perintah pipeline)</summary>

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
