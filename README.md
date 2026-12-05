<div align="center">

# LOGISTICS IDP — DUAL INDOBERT PIPELINE

**End-to-End Indonesian NLP System for Informal WhatsApp Logistics Order Extraction & Follow-Up Reconciliation**

<sub>Two-Stage Fine-Tuned Transformer Pipeline (`IndoBERT-Base-Uncased` NER + `IndoBERT-Base-p2` Sequence Pair Classification) with Split-Before-Augmentation & Deterministic Business Rules</sub>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-FP16%20Training-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Transformers-IndoBERT-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![NER](https://img.shields.io/badge/Stage%201-NER%20(20%20BIO%20Tags)-0F172A?style=flat-square)
![SPC](https://img.shields.io/badge/Stage%202-SPC%20(Cross--Encoder)-00BFA5?style=flat-square)

</div>

Proyek ini membangun pipeline **Intelligent Document Processing (IDP)** berbasis **Supervised Deep Learning** (*bukan LLM wrapper dan bukan pure regex*) untuk mengotomatisasi rekapitulasi pesanan armada logistik dari pesan WhatsApp informal yang penuh *typo*, format tidak konsisten, dan pembaruan bertahap (*follow-up messages*).

Sistem menggabungkan **dua model IndoBERT terpisah (*Two-Stage Decoupled Architecture*)** serta **gerbang validasi aturan bisnis**:

1. **Stage 1 — `indolem/indobert-base-uncased` (NER / Token Classification):** Mengekstraksi 10 atribut inti pesanan logistik (`RO_DATE`, `LOAD_DATE`, `TIME`, `UNIT_QTY`, `UNIT_TYPE`, `ORIGIN`, `DESTINATION`, `DRIVER`, `PLATE`, `PHONE`) dalam skema **20 tag BIO**.
2. **Stage 2 — `indobenchmark/indobert-base-p2` (SPC / Cross-Encoder):** Mengklasifikasikan pasangan pesan `(Order State, Incoming Chat)` menjadi `MATCH` atau `NO_MATCH` untuk merekonsiliasi pesan susulan ke order induk yang tepat.
3. **Anti-Leakage Data Pipeline:** Memisahkan partisi `train` dan `validation` **sebelum augmentasi** (`split-before-augmentation`, `80:20`, `seed=42`) di tingkat blok mentah untuk menghilangkan *cross-split data leakage*.
4. **Hybrid Post-Processing & Rule Gate:** Rekonstruksi subword WordPiece (`##`), *multi-unit chunking*, *confidence thresholding*, serta pengecekan konflik tanggal/atribut sebelum data disimpan ke database atau diekspor ke Excel.

> [!NOTE]
> **Status Proyek: Proof of Concept (PoC) — Riset & Implementasi End-to-End**
>
> Evaluasi kuantitatif (`F1 > 99.8%`) dicapai pada data validasi sintetis terisolasi dengan variansi terbatas (*bounded variance*). Pada bagian [Error Analysis](#3-evaluasi-model--error-analysis), keterbatasan generalisasi *out-of-distribution* pada teks operasional liar didokumentasikan secara transparan beserta langkah perbaikan menuju produksi.

---

## 1. Arsitektur ML: Two-Stage Decoupled IndoBERT

<div align="center">
  <img src="gambar/dual_indobert_architecture.png" alt="Dual IndoBERT Architecture — Token Classification (NER) & Sequence Pair Classification (SPC)" width="720" />
  <br />
  <sub><b>Perbedaan Mekanisme Encoder:</b> Jalur NER memproyeksikan seluruh <i>token hidden states</i> ke lapisan klasifikasi BIO per token, sedangkan jalur SPC mengambil representasi token <code>[CLS]</code> lintas-kalimat untuk klasifikasi biner <code>MATCH / NO_MATCH</code>.</sub>
</div>

<br />

**Mengapa *Two-Stage Decoupled* dibanding *Multi-Task Learning (MTL)*?** Alur rekapitulasi bersifat kondisional-sekuensial (pencocokan hanya dijalankan ketika ada kandidat order terbuka), masing-masing tugas membutuhkan panjang konteks berbeda (`128` vs `256` token) dan strategi *pairing* yang berbeda, serta pemisahan model memudahkan injeksi *rule-based guard* di antara kedua tahap tanpa mengorbankan modularitas.

| Komponen ML | Stage 1: NER Extractor ([`train_bert.py`](src/training/train_bert.py)) | Stage 2: Revision Target Matcher ([`train_revision_matcher.py`](src/training/train_revision_matcher.py)) |
| :--- | :--- | :--- |
| **Pretrained Backbone** | `indolem/indobert-base-uncased` (`12` layer, `768` hidden, `12` heads, `vocab 31,923`) | `indobenchmark/indobert-base-p2` (`12` layer, `768` hidden, `12` heads, `vocab 50,000`) |
| **Task & Head** | `BertForTokenClassification` (**20 tag BIO**) | `BertForSequenceClassification` (**2 kelas**: `NO_MATCH`, `MATCH`) |
| **Input & Max Seq Len** | Teks chat tunggal (`max_length = 128`, pad label `-100`) | Pasangan `[CLS] text_a [SEP] text_b [SEP]` (`max_length = 256`) |
| **Loss & Optimizer** | Token-level Cross-Entropy · `AdamW` (`lr = 2e-5`, `weight_decay = 0.01`) | Sequence Cross-Entropy · `AdamW` (`lr = 2e-5`, `weight_decay = 0.01`) |
| **Training Config** | `5` epoch (`500` steps), `batch_size = 8`, `FP16` · Best via `seqeval F1` | `4` epoch (`5,940` steps), `batch_size = 8`, `FP16` · Best via `F1_match` |
| **Inference & Post-Proc** | Rekonstruksi subword `##` + BIO span merging ([`pipeline.py`](src/inference/pipeline.py)) | `softmax` scoring + `0.85 / 0.50 / 0.20` gate + conflict rules ([`revision_matcher.py`](src/inference/revision_matcher.py)) |

> **Catatan Modularitas:** Repositori juga menyediakan prototipe *Event Classifier* (`NEW_ORDER` / `UPDATE` / `NON_ORDER` di [`train_event_classifier.py`](src/training/train_event_classifier.py)) yang terintegrasi secara opsional di [`batch_processor.py`](src/inference/batch_processor.py) (otomatis dilewati jika checkpoint tidak tersedia).

---

## 2. Data Engineering & Anti-Leakage Pipeline

Untuk menghindari *data leakage* akibat augmentasi sebelum pemisahan dataset, seluruh proses persiapan data mengikuti alur **Split-Before-Augmentation**:

```text
DATASET_MENTAH.TXT (200 blok sintetis)
  └─▶ Raw Split 80:20 (seed=42) ──▶ Train (160 blok) & Val (40 blok)  [0% Overlap]
        ├─▶ NER Pipeline: Probabilistic Regex Augmentation (800 / 200)
        │     └─▶ Auto-Label Regex (auto_label_ner.py) ─▶ BIO Alignment (convert_to_bio.py)
        └─▶ SPC Pipeline: Hard-Negative Pair Mining (prepare_revision_matcher_dataset.py)
              └─▶ Train: 11,875 pasang (4,000 MATCH / 7,875 NO_MATCH)
              └─▶ Val:    2,955 pasang (1,000 MATCH / 1,955 NO_MATCH)
```

| Tahap Data Engineering | Implementasi Aktual pada Kode |
| :--- | :--- |
| **Base Corpus** | `200` blok pesan WhatsApp sintetis ([`generate_dataset_jan_mar.py`](generate_dataset_jan_mar.py) → [`dataset jan-mar/DATASET_MENTAH.TXT`](dataset%20jan-mar/DATASET_MENTAH.TXT)) dengan variasi typo header, format tanggal, plat nomor, kontak, dan kalimat noise operasional. |
| **Strict Isolation Split** | [`split_and_prepare.py`](dataset_train/split_and_prepare.py) memisahkan blok mentah `80:20` (`seed=42`) sebelum augmentasi. Verifikasi lintas partisi mencatat **0 overlap** `original_text` (NER) dan **0 overlap** `source_id` / `text_a` / `text_b` (SPC). |
| **Augmentasi & Weak Supervision (NER)** | *Probabilistic Regex Substitution* mengacak tanggal, jam, plat, telepon, dan kuantitas menjadi `800` train / `200` val; dilabeli otomatis via regex ([`auto_label_ner.py`](dataset_train/auto_label_ner.py)) lalu diselaraskan ke token WordPiece BIO ([`convert_to_bio.py`](dataset_train/convert_to_bio.py)). |
| **Hard-Negative Mining (SPC)** | [`prepare_revision_matcher_dataset.py`](src/data_processing/prepare_revision_matcher_dataset.py) membentuk `1` `positive_original` + `4` `positive_synthetic` + hingga `5` `negative_hard` *(pickup, rute, dan tipe truk identik namun order berbeda)* + hingga `5` `negative_random` per record NER. |
| **Preprocessing & Inference Cleaning** | [`batch_processor.py`](src/inference/batch_processor.py) melakukan *multi-unit chunking*, penyaringan chat non-order (`is_junk`), serta normalisasi awalan nomor telepon (`+62` → `0`, hapus `-`). |

---

## 3. Evaluasi Model & Error Analysis

### Hasil Validasi (Zero-Leakage Split)

Angka di bawah diambil langsung dari log pelatihan HuggingFace `Trainer` (`trainer_state.json`) dan matriks konfusi dari [`evaluate_and_plot.py`](evaluate_and_plot.py):

| Model & Eksperimen | Step / Epoch | Val Loss | Precision | Recall | F1-Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NER Baseline (200 data tanpa augmentasi)** | `100` (`Ep 5`) | `0.0445` | `96.19%` | `99.49%` | `97.81%` | `99.27%` |
| **NER Proper Split (`800` train / `200` val)** | `500` (`Ep 5`) | **`0.0012`** | **`99.96%`** | **`99.79%`** | **`99.88%`** *(seqeval)* | **`99.97%`** |
| **SPC Legacy (`indobert-base-p2_15k`)** | `7,500` (`Ep 5`) | `0.4010` | `89.72%` | `93.13%` | `91.40%` *(match)* | `91.23%` |
| **SPC Proper Split (`11,875` train / `2,955` val)** | `4,455` (`Ep 3`) | **`0.0032`** | **`99.90%`** | **`100.00%`** | **`99.95%`** *(match)* | **`99.97%`** |

> **Catatan Confusion Matrix Validasi:** Pada `2,955` pasangan validasi SPC proper split ([`confusion_matrix_spc.png`](confusion_matrix_spc.png)), model mencatat **`TP = 1,000`**, **`TN = 1,954`**, **`FP = 1`**, **`FN = 0`** (`F1 Macro = 99.96%`).

<details>
<summary><b>Klik untuk melihat Visualisasi Evaluasi & Degradasi Confidence OOD</b> — <i>Confusion Matrix NER, Confusion Matrix SPC, &amp; Grafik Error Analysis</i></summary>

<br />

<table>
  <tr>
    <td align="center" width="50%">
      <img src="confusion_matrix_ner.png" alt="Confusion Matrix NER Proper Split" width="430" />
      <br />
      <sub><b>Confusion Matrix NER (<code>indobert_NER_proper_split</code>):</b> Evaluasi token-level pada 200 sampel validasi terisolasi.</sub>
    </td>
    <td align="center" width="50%">
      <img src="confusion_matrix_spc.png" alt="Confusion Matrix SPC Proper Split" width="430" />
      <br />
      <sub><b>Confusion Matrix SPC (<code>indobert_spc_proper_split</code>):</b> 1,000 TP · 1,954 TN · 1 FP · 0 FN pada 2,955 pasangan validasi.</sub>
    </td>
  </tr>
</table>

<div align="center">
  <img src="chart_confidence_drop.png" alt="Degradasi Confidence Score NER pada Teks Informal Ekstrem" width="660" />
  <br />
  <sub><b>Uji Stres Teks Informal Ekstrem:</b> Penurunan <i>confidence</i> ketika model dihadapkan pada anomali spasi, fragmentasi angka telepon, dan singkatan armada di luar distribusi latih (ilustrasi dari analisis kegagalan lapangan pada naskah).</sub>
</div>

</details>

### Error Analysis & Batasan Teknis (*Engineering Transparency*)

Pengujian kualitatif pada skenario *out-of-distribution* ([`test_ner_august.py`](test_ner_august.py), [`test_spc_positive.py`](test_spc_positive.py)) dan audit kode mengungkap tiga batasan utama yang menjadi fokus iterasi berikutnya:

1. **Bounded Variance pada Validasi Sintetis:** Meski bebas *cross-split leakage*, korpus proper split berasal dari generator sintetis dengan pool entitas terbatas (`200` driver, `7` lokasi, `10` rute) dan pelabelan regex deterministik. Skor ~`99.9%` membuktikan konvergensi pada distribusi tersebut, bukan bukti ketahanan penuh pada data produksi acak.
2. **Fragmentasi Subword & Singkatan OOV (NER):** Tokenisasi WordPiece rentan memecah format tanpa spasi (`24cbm` → `##c`), memotong nomor telepon menjadi prefix `08`, atau menurunkan skor pada singkatan armada yang kurang terwakili (`WB` vs `TWB`).
3. **Format Shift & Context Overload (SPC):** Pada `spc_train_proper.json`, `text_b` berformat ringkasan 9-field (`RO_DATE: ...`), sedangkan inferensi UI di [`stage2_pair_visual_test.py`](stage2_pair_visual_test.py) membandingkan dua chat mentah (`order_state_text` vs `incoming_text`). Pesan susulan yang mengulang seluruh format pesan awal juga cenderung memicu *False Negative*.

---

## 4. Reproducibility & Project Structure

### Struktur Direktori Inti ML

```text
├── dataset_train/
│   ├── split_and_prepare.py         # Raw 80:20 split sebelum augmentasi + NER regex aug
│   ├── auto_label_ner.py            # Weak-supervision regex auto-labeler
│   └── convert_to_bio.py            # WordPiece offset alignment ke format BIO
├── src/
│   ├── config.py                    # Path & hyperparameter terpusat (env-overridable)
│   ├── data_processing/             # Hard-negative SPC builder, cleaner, augmenter
│   ├── training/                    # train_bert.py (NER) & train_revision_matcher.py (SPC)
│   └── inference/                   # pipeline.py, revision_matcher.py, batch_processor.py
├── scripts/                         # Orkestrasi PowerShell (run_proper_split_pipeline.ps1, dll.)
├── evaluate_and_plot.py             # Evaluasi checkpoint proper split & plot confusion matrix
├── stage2_pair_visual_test.py       # Antarmuka uji fungsional Streamlit + hybrid rules + DB
└── requirements.txt                 # PyTorch, Transformers, Datasets, Seqeval, Scikit-learn
```

### Quickstart (Reproduksi Pipeline ML)

1. **Siapkan environment & dependensi** *(teruji pada Python 3.10+ · NVIDIA RTX 4050 6GB VRAM, `FP16`)*:
   ```powershell
   python -m venv venv
   .\venv\Scripts\pip.exe install -r requirements.txt
   ```
2. **Bangun dataset proper split (NER & SPC) tanpa leakage:**
   ```powershell
   python dataset_train\split_and_prepare.py
   $env:REVISION_MATCH_SOURCE_DATA_PATH = "dataset_train\split\NER\ner_train.json"
   $env:REVISION_MATCH_TRAIN_DATA_PATH  = "dataset_train\split\SPC\spc_train_proper.json"
   python -m src.data_processing.prepare_revision_matcher_dataset
   ```
   *(Ulangi langkah kedua dengan `ner_val.json` → `spc_val_proper.json` untuk partisi validasi.)*
3. **Training & evaluasi kedua model IndoBERT:**
   ```powershell
   .\scripts\train_ner_proper_split.ps1
   $env:REVISION_MATCH_TRAIN_DATA_PATH = "dataset_train\split\SPC\spc_train_proper.json"
   $env:REVISION_MATCH_VAL_DATA_PATH   = "dataset_train\split\SPC\spc_val_proper.json"
   $env:REVISION_MATCH_OUTPUT_DIR_PATH = "models\indobert_spc_proper_split"
   python -m src.training.train_revision_matcher
   python evaluate_and_plot.py
   ```
4. **Jalankan demo UI interaktif (Streamlit):**
   ```powershell
   .\run_session_test.ps1
   ```
   *(Catatan: pada [`stage2_pair_visual_test.py`](stage2_pair_visual_test.py), arahkan path model UI ke `models/indobert_NER_proper_split/final_model` dan `models/indobert_spc_proper_split/final_model` untuk menguji checkpoint proper-split terbaru.)*
