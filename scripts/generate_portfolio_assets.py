"""
Generate clean, high-resolution (300 DPI) ML portfolio diagrams and empirical
charts from actual project datasets, trainer logs, and paper materials.

Outputs (saved under gambar/):
  1. flowchart_end_to_end.png        - End-to-end Dual IndoBERT inference flow
  2. flowchart_dataset_training.png  - Split-before-augmentation & training flow
  3. dataset_distributions.png       - Empirical NER entity & SPC pair counts
  4. training_loss_and_checkpoints.png - Actual Train/Eval loss & F1 curves
  5. ui_streamlit_preview.png        - Extracted Streamlit UI & Excel output preview
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
GAMBAR_DIR = ROOT_DIR / "gambar"
PAPER_DOCX = ROOT_DIR / "paper" / "DRAFT+JURNAL+-+ALIF+HAIKAL+1.docx"

NAVY = "#0F172A"
NAVY_MID = "#1E3A5F"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#475569"
BORDER = "#CBD5E1"
BG_LIGHT = "#F8FAFC"
BG_CARD = "#FFFFFF"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["axes.edgecolor"] = "#94A3B8"


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = BG_CARD,
    edgecolor: str = NAVY_MID,
    title_color: str = NAVY,
    sub_color: str = SLATE,
    lw: float = 1.6,
    title_fs: float = 9.5,
    sub_fs: float = 7.8,
    header_fill: str | None = None,
):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)

    if header_fill:
        hh = min(h * 0.36, 0.055)
        hdr = FancyBboxPatch(
            (x, y + h - hh),
            w,
            hh,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor=header_fill,
            edgecolor=edgecolor,
            linewidth=lw,
            zorder=4,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2,
            y + h - hh / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color="white",
            zorder=5,
        )
        if subtitle:
            ax.text(
                x + w / 2,
                y + (h - hh) / 2,
                subtitle,
                ha="center",
                va="center",
                fontsize=sub_fs,
                color=sub_color,
                linespacing=1.35,
                zorder=5,
            )
    else:
        if subtitle:
            ax.text(
                x + w / 2,
                y + h * 0.65,
                title,
                ha="center",
                va="center",
                fontsize=title_fs,
                fontweight="bold",
                color=title_color,
                zorder=5,
            )
            ax.text(
                x + w / 2,
                y + h * 0.30,
                subtitle,
                ha="center",
                va="center",
                fontsize=sub_fs,
                color=sub_color,
                linespacing=1.3,
                zorder=5,
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=title_fs,
                fontweight="bold",
                color=title_color,
                zorder=5,
            )


def _arrow(ax, x1, y1, x2, y2, color=NAVY_MID, lw=1.7, label="", lx=None, ly=None, rad=0.0):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.55",
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=4,
    )
    if label:
        tx = lx if lx is not None else (x1 + x2) / 2
        ty = ly if ly is not None else (y1 + y2) / 2
        ax.text(
            tx,
            ty,
            label,
            ha="center",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=BORDER, lw=0.9),
            zorder=6,
        )


def generate_flowchart_end_to_end():
    """Adapts Paper Gambar 4 into a crisp two-stage inference flowchart."""
    fig, ax = plt.subplots(figsize=(14, 6.8))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.955,
        "End-to-End Dual IndoBERT Pipeline (Input -> Extraction -> Reconciliation -> Output)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.5,
        0.912,
        "Two-stage decoupled Transformer architecture with deterministic post-processing & business rule guards",
        ha="center",
        va="center",
        fontsize=9.2,
        color=SLATE,
    )

    # Row 1: Ingestion & Stage 1 NER (clear horizontal gaps of 0.045)
    y1, h1 = 0.65, 0.20
    _draw_box(
        ax, 0.02, y1, 0.205, h1,
        "1. Raw WhatsApp Chat",
        "Pesan order multi-unit,\ntypo label, format bebas",
        header_fill=SLATE, edgecolor=SLATE,
    )
    _draw_box(
        ax, 0.27, y1, 0.205, h1,
        "2. Preprocessing & Split",
        "Smart header/unit chunking,\nfilter noise, norm +62 -> 0",
        header_fill=NAVY_MID, edgecolor=NAVY_MID,
    )
    _draw_box(
        ax, 0.52, y1, 0.215, h1,
        "3. Stage 1: IndoBERT NER",
        "indobert-base-uncased\n20 tag BIO (max_len=128)",
        header_fill=BLUE, edgecolor=BLUE,
    )
    _draw_box(
        ax, 0.78, y1, 0.20, h1,
        "4. Post-Processing",
        "Gabung subword '##'\n& 10 atribut entitas",
        header_fill=NAVY_MID, edgecolor=NAVY_MID,
    )

    _arrow(ax, 0.228, y1 + h1 / 2, 0.267, y1 + h1 / 2)
    _arrow(ax, 0.478, y1 + h1 / 2, 0.517, y1 + h1 / 2)
    _arrow(ax, 0.738, y1 + h1 / 2, 0.777, y1 + h1 / 2)

    # Row 2: Routing, Stage 2 SPC & Output (bottom channel reserved at y=0.02..0.14)
    _draw_box(
        ax, 0.78, 0.44, 0.20, 0.13,
        "Order Induk Terbuka?",
        "Cek kandidat aktif di DB",
        facecolor="#FEF3C7", edgecolor=AMBER, title_color="#92400E", sub_color="#78350F",
    )
    _arrow(ax, 0.88, y1 - 0.003, 0.88, 0.573)

    y2, h2 = 0.17, 0.21
    _draw_box(
        ax, 0.52, y2, 0.215, h2,
        "5. Stage 2: IndoBERT SPC",
        "indobert-base-p2 Cross-Encoder\nPair (State, Chat) max_len=256",
        header_fill=TEAL, edgecolor=TEAL,
    )
    _draw_box(
        ax, 0.27, y2, 0.205, h2,
        "6. Hybrid Decision Gate",
        "Threshold 0.85 / 0.50 / 0.20\n+ cek konflik Tgl RO & slot",
        header_fill=NAVY, edgecolor=NAVY,
    )
    _draw_box(
        ax, 0.02, y2, 0.205, h2,
        "7. DB & Export Output",
        "MATCH -> Merge slot\nNO_MATCH -> Order Baru\nPreview UI & Excel",
        header_fill=NAVY_MID, edgecolor=NAVY_MID,
    )

    _arrow(ax, 0.777, 0.505, 0.63, y2 + h2 + 0.003, color=TEAL, label="Ya (Kandidat Ada)", lx=0.68, ly=0.475)
    _arrow(ax, 0.517, y2 + h2 / 2, 0.478, y2 + h2 / 2, color=TEAL)
    _arrow(ax, 0.267, y2 + h2 / 2, 0.228, y2 + h2 / 2, color=NAVY)

    # Orthogonal clean bypass channel along bottom (no box intersection!)
    ax.plot([0.88, 0.88, 0.122], [0.437, 0.075, 0.075], color=AMBER, lw=1.7, zorder=2)
    _arrow(ax, 0.122, 0.075, 0.122, y2 - 0.003, color=AMBER, lw=1.7)
    ax.text(
        0.50,
        0.075,
        "Tidak ada kandidat terbuka -> Simpan langsung sebagai Order Baru",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec=AMBER, lw=1.0),
        zorder=6,
    )

    out_path = GAMBAR_DIR / "flowchart_end_to_end.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_flowchart_dataset_training():
    """Adapts Paper Gambar 2 into a crisp Split-Before-Augmentation & Dual-Training flowchart."""
    fig, ax = plt.subplots(figsize=(13.5, 8.4))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5, 0.96,
        "Data Engineering & Dual-Model Training Flow (Zero Cross-Split Leakage)",
        ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY,
    )
    ax.text(
        0.5, 0.922,
        "Split-before-augmentation at raw block level guarantees 0% overlap between training and validation partitions",
        ha="center", va="center", fontsize=9, color=SLATE,
    )

    # Tier 1: Base & Split
    _draw_box(
        ax, 0.28, 0.785, 0.44, 0.105,
        "Raw Corpus: DATASET_MENTAH.TXT",
        "200 blok pesan WhatsApp operasional (100 Induk + 100 Susulan)",
        header_fill=NAVY, edgecolor=NAVY,
    )
    _draw_box(
        ax, 0.25, 0.635, 0.50, 0.105,
        "Isolated Raw Split 80:20 (seed=42)",
        "Train Raw: 160 blok   |   Val Raw: 40 blok   (0% Cross-Split Overlap)",
        facecolor="#ECFDF5", edgecolor=TEAL, title_color="#065F46", sub_color="#047857",
    )
    _arrow(ax, 0.50, 0.782, 0.50, 0.743)

    # Tier 2: Branching
    _draw_box(
        ax, 0.04, 0.405, 0.43, 0.18,
        "Jalur 1: NER Dataset Pipeline",
        "1. Probabilistic Regex Aug: 160 -> 800 train, 40 -> 200 val\n"
        "2. Weak Supervision Regex (auto_label_ner.py)\n"
        "3. WordPiece BIO Alignment (20 tag, convert_to_bio.py)",
        header_fill=BLUE, edgecolor=BLUE,
    )
    _draw_box(
        ax, 0.53, 0.405, 0.43, 0.18,
        "Jalur 2: SPC Pair Pipeline (Intra-Partisi)",
        "1. Hard-Negative Mining (prepare_revision_matcher_dataset.py)\n"
        "2. Train: 11,875 pairs (4,000 MATCH / 7,875 NO_MATCH)\n"
        "3. Val: 2,955 pairs (1,000 MATCH / 1,955 NO_MATCH)",
        header_fill=TEAL, edgecolor=TEAL,
    )

    _arrow(ax, 0.37, 0.632, 0.255, 0.588, color=BLUE)
    _arrow(ax, 0.63, 0.632, 0.745, 0.588, color=TEAL)

    # Tier 3: Fine-tuning
    _draw_box(
        ax, 0.04, 0.20, 0.43, 0.155,
        "Fine-Tuning: IndoBERT-Base-Uncased",
        "5 Epoch | Batch 8 | AdamW lr=2e-5 | FP16 | max_len=128\n"
        "Best Checkpoint: Step 500 -> F1 99.88% (Val Loss 0.00116)",
        header_fill=NAVY_MID, edgecolor=NAVY_MID,
    )
    _draw_box(
        ax, 0.53, 0.20, 0.43, 0.155,
        "Fine-Tuning: IndoBERT-Base-p2",
        "4 Epoch | Batch 8 | AdamW lr=2e-5 | FP16 | max_len=256\n"
        "Best Checkpoint: Step 4455 -> F1_match 99.95% (Val Loss 0.00324)",
        header_fill=NAVY_MID, edgecolor=NAVY_MID,
    )

    _arrow(ax, 0.255, 0.402, 0.255, 0.358, color=BLUE)
    _arrow(ax, 0.745, 0.402, 0.745, 0.358, color=TEAL)

    # Tier 4: Export & Eval
    _draw_box(
        ax, 0.18, 0.025, 0.64, 0.125,
        "Evaluasi Terisolasi & Ekspor Artefak Final",
        "load_best_model_at_end=True (berbasis F1) + Confusion Matrix + Uji Stres OOD\n"
        "Artefak: models/indobert_NER_proper_split & models/indobert_spc_proper_split",
        header_fill=NAVY, edgecolor=NAVY,
    )
    _arrow(ax, 0.255, 0.197, 0.36, 0.153, color=NAVY_MID)
    _arrow(ax, 0.745, 0.197, 0.64, 0.153, color=NAVY_MID)

    out_path = GAMBAR_DIR / "flowchart_dataset_training.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_dataset_distributions():
    """Empirical NER entity spans & SPC pair distributions read directly from JSON splits."""
    ner_train = json.loads((ROOT_DIR / "dataset_train/split/NER/ner_train.json").read_text(encoding="utf-8"))
    ner_val = json.loads((ROOT_DIR / "dataset_train/split/NER/ner_val.json").read_text(encoding="utf-8"))
    spc_train = json.loads((ROOT_DIR / "dataset_train/split/SPC/spc_train_proper.json").read_text(encoding="utf-8"))
    spc_val = json.loads((ROOT_DIR / "dataset_train/split/SPC/spc_val_proper.json").read_text(encoding="utf-8"))

    c_train = Counter(t[2:] for row in ner_train for t in row["ner_tags"] if t.startswith("B-"))
    c_val = Counter(t[2:] for row in ner_val for t in row["ner_tags"] if t.startswith("B-"))

    entities = sorted(c_train.keys(), key=lambda k: c_train[k])
    label_map = {
        "DRIVER": "DRIVER",
        "PLATE": "PLATE",
        "PHONE": "PHONE",
        "TIME": "TIME",
        "DESTINATION": "DESTINATION",
        "RO_DATE": "RO_DATE",
        "UNIT_QTY": "UNIT_QTY",
        "UNIT_TYPE": "UNIT_TYPE",
        "ORIGIN": "ORIGIN",
        "LOAD_DATE": "LOAD_DATE",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))
    fig.patch.set_facecolor("white")

    # Panel 1: NER Entity Spans
    y = np.arange(len(entities))
    h = 0.38
    tr_vals = [c_train[e] for e in entities]
    va_vals = [c_val[e] for e in entities]

    ax1.barh(y + h / 2, tr_vals, height=h, color=NAVY_MID, label=f"Train ({len(ner_train)} teks)")
    ax1.barh(y - h / 2, va_vals, height=h, color=TEAL, label=f"Val ({len(ner_val)} teks)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([label_map.get(e, e) for e in entities], fontsize=9, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Jumlah Kemunculan Span Entitas (Tag B-*)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_title("Distribusi Aktual Entitas NER (Proper Split)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax1.set_xlim(0, max(tr_vals) * 1.18)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.8)

    for idx, (tv, vv) in enumerate(zip(tr_vals, va_vals)):
        ax1.text(tv + 40, idx + h / 2, f"{tv:,}", va="center", fontsize=8, fontweight="bold", color=NAVY_MID)
        ax1.text(vv + 40, idx - h / 2, f"{vv:,}", va="center", fontsize=8, fontweight="bold", color=TEAL)

    # Panel 2: SPC Pair Kind Composition
    kinds = ["positive_original", "positive_synthetic", "negative_hard", "negative_random"]
    kind_labels = ["Pos Original\n(MATCH)", "Pos Synthetic\n(MATCH)", "Hard Negative\n(NO_MATCH)", "Random Neg\n(NO_MATCH)"]
    sc_train = Counter(x["pair_kind"] for x in spc_train)
    sc_val = Counter(x["pair_kind"] for x in spc_val)

    x = np.arange(len(kinds))
    w = 0.36
    s_tr = [sc_train[k] for k in kinds]
    s_va = [sc_val[k] for k in kinds]

    b1 = ax2.bar(x - w / 2, s_tr, width=w, color=NAVY_MID, label=f"Train ({len(spc_train):,} pairs)")
    b2 = ax2.bar(x + w / 2, s_va, width=w, color=TEAL, label=f"Val ({len(spc_val):,} pairs)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(kind_labels, fontsize=8.8, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Jumlah Pasangan Teks", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.set_title("Komposisi Aktual Dataset SPC (MATCH 33.7% vs NO_MATCH 66.3%)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax2.set_ylim(0, max(s_tr) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.8)

    for bar in list(b1) + list(b2):
        val = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 80,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=NAVY,
        )

    fig.suptitle(
        "Audit Empiris Distribusi Dataset Proper Split (Dibaca Langsung dari JSON Split)",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )
    plt.tight_layout()
    out_path = GAMBAR_DIR / "dataset_distributions.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def _extract_series(trainer_state_path: Path):
    ts = json.loads(trainer_state_path.read_text(encoding="utf-8"))
    hist = ts["log_history"]
    tr_ep = [x["epoch"] for x in hist if "loss" in x]
    tr_loss = [x["loss"] for x in hist if "loss" in x]
    evals = [x for x in hist if "eval_loss" in x]
    ev_ep = [x["epoch"] for x in evals]
    ev_loss = [x["eval_loss"] for x in evals]
    ev_f1 = [x.get("eval_f1", x.get("eval_f1_match")) for x in evals]
    return ts, tr_ep, tr_loss, ev_ep, ev_loss, ev_f1


def generate_training_loss_and_checkpoints():
    """Actual train/val loss curves and checkpoint F1 scores from trainer_state.json."""
    ner_200 = _extract_series(ROOT_DIR / "models/indobert_NER_200/checkpoint-100/trainer_state.json")
    ner_prop = _extract_series(ROOT_DIR / "models/indobert_NER_proper_split/checkpoint-500/trainer_state.json")
    spc_15k = _extract_series(ROOT_DIR / "models/indobenchmark/indobert-base-p2_15k/checkpoint-7500/trainer_state.json")
    spc_prop = _extract_series(ROOT_DIR / "models/indobert_spc_proper_split/checkpoint-5940/trainer_state.json")

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.8))
    fig.patch.set_facecolor("white")

    # 1. NER Loss
    ax = axes[0, 0]
    ax.plot(ner_200[1], ner_200[2], color=CORAL, linestyle=":", linewidth=1.6, alpha=0.85, label="NER 200 Train Loss")
    ax.plot(ner_200[3], ner_200[4], color=CORAL, marker="o", linewidth=2.0, label="NER 200 Val Loss (0.0445)")
    ax.plot(ner_prop[1], ner_prop[2], color=BLUE, linestyle="--", linewidth=1.4, alpha=0.8, label="NER Proper Train Loss")
    ax.plot(ner_prop[3], ner_prop[4], color=NAVY, marker="s", linewidth=2.2, label="NER Proper Val Loss (0.0012)")
    ax.set_title("NER: Training vs Validation Loss (5 Epoch)", fontsize=10.8, fontweight="bold", color=NAVY)
    ax.set_xlabel("Epoch", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Cross-Entropy Loss", fontsize=9.2, fontweight="bold")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.2, frameon=True, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 2. SPC Loss
    ax = axes[0, 1]
    # Smooth SPC noisy step train loss with rolling mean for readability while keeping exact eval points
    win = 15
    spc_prop_smooth = np.convolve(spc_prop[2], np.ones(win) / win, mode="valid")
    spc_prop_ep_sm = spc_prop[1][win - 1 :]
    spc_15k_smooth = np.convolve(spc_15k[2], np.ones(win) / win, mode="valid")
    spc_15k_ep_sm = spc_15k[1][win - 1 :]

    ax.plot(spc_15k_ep_sm, spc_15k_smooth, color=CORAL, linestyle=":", linewidth=1.5, alpha=0.85, label="SPC Legacy 15k Train Loss (MA)")
    ax.plot(spc_15k[3], spc_15k[4], color=CORAL, marker="o", linewidth=2.0, label="SPC Legacy 15k Val Loss (overfit -> 0.401)")
    ax.plot(spc_prop_ep_sm, spc_prop_smooth, color=TEAL, linestyle="--", linewidth=1.5, alpha=0.85, label="SPC Proper Train Loss (MA)")
    ax.plot(spc_prop[3], spc_prop[4], color=NAVY, marker="s", linewidth=2.2, label="SPC Proper Val Loss (0.0032)")
    ax.set_title("SPC: Training vs Validation Loss (4-5 Epoch)", fontsize=10.8, fontweight="bold", color=NAVY)
    ax.set_xlabel("Epoch", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Cross-Entropy Loss", fontsize=9.2, fontweight="bold")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.2, frameon=True, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 3. NER F1 & Best Checkpoint
    ax = axes[1, 0]
    f1_200 = [v * 100 for v in ner_200[5]]
    f1_prop = [v * 100 for v in ner_prop[5]]
    ax.plot(ner_200[3], f1_200, color=CORAL, marker="o", linewidth=2.0, label="NER 200 Baseline (Final 97.81%)")
    ax.plot(ner_prop[3], f1_prop, color=BLUE, marker="s", linewidth=2.3, label="NER Proper Split (Final 99.88%)")
    best_ep = ner_prop[3][-1]
    best_val = f1_prop[-1]
    ax.scatter([best_ep], [best_val], s=180, color=AMBER, marker="*", zorder=6, label="Best Ckpt: Step 500 (Ep 5.0)")
    ax.annotate(
        f"Best: {best_val:.2f}%\n(Step 500)",
        xy=(best_ep, best_val),
        xytext=(best_ep - 1.1, best_val - 12),
        fontsize=8.5,
        fontweight="bold",
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF3C7", ec=AMBER),
    )
    ax.set_title("NER: Validation Seqeval F1-Score per Epoch", fontsize=10.8, fontweight="bold", color=NAVY)
    ax.set_xlabel("Epoch", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("F1-Score (%)", fontsize=9.2, fontweight="bold")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(40, 104)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.2, frameon=True, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 4. SPC F1_match & Best Checkpoint
    ax = axes[1, 1]
    sf1_15k = [v * 100 for v in spc_15k[5]]
    sf1_prop = [v * 100 for v in spc_prop[5]]
    ax.plot(spc_15k[3], sf1_15k, color=CORAL, marker="o", linewidth=2.0, label="SPC Legacy 15k (Best 91.58%)")
    ax.plot(spc_prop[3], sf1_prop, color=TEAL, marker="s", linewidth=2.3, label="SPC Proper Split (Best 99.95%)")
    best_idx = int(np.argmax(sf1_prop))
    s_best_ep = spc_prop[3][best_idx]
    s_best_val = sf1_prop[best_idx]
    ax.scatter([s_best_ep], [s_best_val], s=180, color=AMBER, marker="*", zorder=6, label="Best Ckpt: Step 4455 (Ep 3.0)")
    ax.annotate(
        f"Best: {s_best_val:.2f}%\n(Step 4455)",
        xy=(s_best_ep, s_best_val),
        xytext=(s_best_ep - 0.9, s_best_val - 7.5),
        fontsize=8.5,
        fontweight="bold",
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF3C7", ec=AMBER),
    )
    ax.set_title("SPC: Validation F1-Match per Epoch", fontsize=10.8, fontweight="bold", color=NAVY)
    ax.set_xlabel("Epoch", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("F1-Match (%)", fontsize=9.2, fontweight="bold")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(75, 103)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.2, frameon=True, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Kurva Pelatihan & Pemilihan Checkpoint Terbaik (Sumber: models/*/trainer_state.json Aktual)",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        y=1.01,
    )
    plt.tight_layout()
    out_path = GAMBAR_DIR / "training_loss_and_checkpoints.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def extract_ui_preview():
    """Extract clean Streamlit UI & Excel preview figure (Gambar 13) from paper docx."""
    if not PAPER_DOCX.exists():
        print("Paper docx not found; skipping UI preview extraction.")
        return
    with zipfile.ZipFile(PAPER_DOCX) as z:
        data = z.read("word/media/image15.png")
    out_path = GAMBAR_DIR / "ui_streamlit_preview.png"
    out_path.write_bytes(data)
    print(f"Saved {out_path}")


def main():
    GAMBAR_DIR.mkdir(parents=True, exist_ok=True)
    generate_flowchart_end_to_end()
    generate_flowchart_dataset_training()
    generate_dataset_distributions()
    generate_training_loss_and_checkpoints()
    extract_ui_preview()


if __name__ == "__main__":
    main()
