r"""
Script evaluasi model IndoBERT NER.
Menghasilkan:
  1. Bar chart skor validasi (Accuracy, Precision, Recall, F1-score)
  2. Confusion matrix per entity (tanpa tag O, digabung B-/I-)

Cara pakai:
  ..\venv\Scripts\python evaluate_ner_model.py ^
      --model models\indobert_NER_200\final_model ^
      --data  dataset_train\NER\200\processed\data_siap_training_CLEAN.json ^
      --output models\indobert_NER_200
"""

import json
import argparse
import os
import sys
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np

# Tambah root agar bisa import src.config
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================================
# LABEL MAP ENTITY  (B-/I- -> nama singkat untuk confusion matrix)
# Samakan dengan gambar referensi user
# ============================================================================
ENTITY_DISPLAY = {
    "DESTINATION": "Tujuan",
    "DRIVER":      "Driver",
    "TIME":        "Tgl/Jam Muat",
    "LOAD_DATE":   "Tgl/Jam Muat",   # gabung dengan TIME
    "ORIGIN":      "Pickup",
    "PHONE":       "No HP",
    "PLATE":       "No. Plat",
    "RO_DATE":     "Tgl RO",
    "UNIT_QTY":    "Jumlah Unit",
    "UNIT_TYPE":   "Tipe Truk",
}

# Urutan label di confusion matrix (sesuai gambar referensi)
CM_ORDER = [
    "Tujuan", "Driver", "Tgl/Jam Muat", "Pickup",
    "No HP", "No. Plat", "Tgl RO", "Jumlah Unit", "Tipe Truk",
]


def bio_to_entity(tag: str):
    """Konversi BIO tag ke nama entity. Return None untuk 'O'."""
    if tag == "O" or tag == "-100":
        return None
    # B-DESTINATION -> DESTINATION, I-PHONE -> PHONE
    prefix = tag[:2]
    if prefix in ("B-", "I-"):
        raw = tag[2:]
        return ENTITY_DISPLAY.get(raw, raw)
    return None


def load_and_predict(model_path, data_path):
    """Load model, tokenizer, dan data. Lakukan prediksi pada seluruh data."""
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    id2label = model.config.id2label

    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    all_true_entities = []   # list[str]  entity name atau "O"
    all_pred_entities = []   # list[str]  entity name atau "O"

    for item in dataset:
        tokens = item["tokens"]
        true_tags = item["ner_tags"]
        text = item.get("original_text", "")

        # Tokenize original text untuk mendapatkan input_ids
        inputs = tokenizer(
            text, truncation=True, is_split_into_words=False,
            padding="max_length", max_length=128, return_tensors="pt"
        )

        # Override input_ids dengan token yang sudah kita pre-process
        token_ids = tokenizer.convert_tokens_to_ids(tokens)
        if len(token_ids) < 128:
            token_ids += [tokenizer.pad_token_id] * (128 - len(token_ids))
        else:
            token_ids = token_ids[:128]
        inputs["input_ids"] = torch.tensor([token_ids])
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits
        preds = torch.argmax(logits, dim=2)[0].cpu().tolist()

        # Hanya ambil token yang bukan padding
        n = min(len(true_tags), 128)
        for i in range(n):
            true_tag = true_tags[i]
            pred_tag = id2label.get(preds[i], "O")

            true_ent = bio_to_entity(true_tag)
            pred_ent = bio_to_entity(pred_tag)

            # Untuk confusion matrix, kita hanya melihat token yang setidaknya
            # salah satu (true atau pred) bukan O
            if true_ent is not None or pred_ent is not None:
                all_true_entities.append(true_ent if true_ent else "O")
                all_pred_entities.append(pred_ent if pred_ent else "O")

    return all_true_entities, all_pred_entities


def compute_entity_confusion_matrix(y_true, y_pred, labels):
    """Hitung confusion matrix berdasarkan entity labels."""
    label2idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in label2idx and p in label2idx:
            cm[label2idx[t]][label2idx[p]] += 1
        elif t in label2idx:
            pass  # pred is O or unknown - not in entity labels
    return cm


def plot_confusion_matrix(cm, labels, output_path):
    """Plot confusion matrix mirip referensi user."""
    import matplotlib.pyplot as plt
    import matplotlib

    matplotlib.use("Agg")

    fig, ax = plt.subplots(figsize=(10, 8))

    # Warna: putih untuk 0, biru makin tua makin besar
    cmap = plt.cm.Blues

    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Jumlah token entitas", rotation=270, labelpad=20, fontsize=10)

    n = len(labels)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_ylabel("Label Sebenarnya", fontsize=11)
    ax.set_xlabel("")

    # Threshold untuk warna teks
    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            if val > 0:
                color = "white" if val > thresh else "black"
                ax.text(j, i, f"{val:,}".replace(",", "."),
                        ha="center", va="center", color=color, fontsize=9, fontweight="bold")

    ax.set_title("Confusion Matrix - NER Model (Dataset 200)", fontsize=13, pad=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Confusion matrix tersimpan: {output_path}")


def plot_score_bar(accuracy, precision, recall, f1, val_loss, best_epoch, output_path):
    """Plot bar chart skor validasi mirip referensi user."""
    import matplotlib.pyplot as plt
    import matplotlib

    matplotlib.use("Agg")

    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    values = [accuracy * 100, precision * 100, recall * 100, f1 * 100]
    colors = ["#1a3a5c", "#c96228", "#4a9e4a", "#6a5acd"]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(metrics, values, color=colors, width=0.55, edgecolor="none")

    # Anotasi di atas bar
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                f"{val:.2f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax.set_ylabel("Nilai metrik validasi", fontsize=11)
    ax.set_ylim(min(values) - 1.5, 100.5)

    # Info teks di pojok kanan atas
    info_text = f"Validation loss: {val_loss:.4f} | Epoch terbaik: {best_epoch}"
    ax.text(0.98, 0.98, info_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color="gray")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=11)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Score bar chart tersimpan: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluasi model NER dan generate grafik")
    parser.add_argument("--model", required=True, help="Path ke folder model (final_model)")
    parser.add_argument("--data", required=True, help="Path ke data_siap_training_CLEAN.json")
    parser.add_argument("--output", required=True, help="Folder untuk menyimpan gambar grafik")
    args = parser.parse_args()

    model_path = args.model
    data_path = args.data
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    # --- 1. Baca trainer_state.json untuk mendapatkan best metrics ---
    # Cari trainer_state.json dari checkpoint terbaik
    trainer_state_path = None
    model_parent = Path(model_path).parent
    for cp in sorted(model_parent.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        ts = cp / "trainer_state.json"
        if ts.exists():
            trainer_state_path = ts

    if trainer_state_path is None:
        print("WARNING: trainer_state.json tidak ditemukan. Akan menggunakan hasil evaluasi langsung.")
        best_accuracy = best_precision = best_recall = best_f1 = 0
        best_loss = 0
        best_epoch = 0
    else:
        with open(trainer_state_path, "r") as f:
            state = json.load(f)
        # Ambil eval metrics dari log_history yang terakhir (best)
        best_f1 = state.get("best_metric", 0)
        best_epoch_step = state.get("best_global_step", 0)

        # Cari entry eval terbaik
        eval_entries = [e for e in state["log_history"] if "eval_f1" in e]
        best_eval = max(eval_entries, key=lambda e: e["eval_f1"]) if eval_entries else {}
        best_accuracy = best_eval.get("eval_accuracy", 0)
        best_precision = best_eval.get("eval_precision", 0)
        best_recall = best_eval.get("eval_recall", 0)
        best_f1 = best_eval.get("eval_f1", 0)
        best_loss = best_eval.get("eval_loss", 0)
        best_epoch = int(best_eval.get("epoch", 0))

        print(f"Metrics dari trainer_state (epoch {best_epoch}):")
        print(f"  Accuracy : {best_accuracy*100:.2f}%")
        print(f"  Precision: {best_precision*100:.2f}%")
        print(f"  Recall   : {best_recall*100:.2f}%")
        print(f"  F1       : {best_f1*100:.2f}%")
        print(f"  Val Loss : {best_loss:.4f}")

    # --- 2. Plot Score Bar ---
    score_path = os.path.join(output_dir, "score_validasi.png")
    plot_score_bar(best_accuracy, best_precision, best_recall, best_f1,
                   best_loss, best_epoch, score_path)

    # --- 3. Prediksi untuk confusion matrix ---
    print("\nMemuat model dan melakukan prediksi untuk confusion matrix...")
    y_true, y_pred = load_and_predict(model_path, data_path)

    # Filter: hanya entity yang ada di CM_ORDER
    entity_labels = CM_ORDER
    cm = compute_entity_confusion_matrix(y_true, y_pred, entity_labels)

    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plot_confusion_matrix(cm, entity_labels, cm_path)

    # --- 4. Print classification report ---
    print("\n--- Per-Entity Summary ---")
    for i, lbl in enumerate(entity_labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        total = cm[i, :].sum()
        print(f"  {lbl:15s}: P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}  (support={total})")

    print(f"\nSemua grafik tersimpan di: {output_dir}")


if __name__ == "__main__":
    main()
