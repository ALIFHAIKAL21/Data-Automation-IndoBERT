"""
split_and_prepare.py
====================
Orchestration script that:
1. Parses 200 raw WhatsApp message blocks from DATASET_MENTAH.TXT
2. Splits 80:20 at the RAW block level (160 train, 40 val) with seed=42
3. Runs NER augmentation SEPARATELY on each partition
4. Runs auto-labeling and BIO conversion on each partition
5. Builds SPC pairs ONLY from intra-partition blocks
6. Produces ready-to-train files:
   - NER: ner_train.json, ner_val.json
   - SPC: spc_train.json, spc_val.json

Usage:
    python dataset_train/split_and_prepare.py
"""

import json
import os
import random
import re
import sys
from pathlib import Path

# ── Setup import path ──────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT_DIR))

# ── Constants ──────────────────────────────────────────────────────────────
RAW_FILE = ROOT_DIR / "dataset jan-mar" / "DATASET_MENTAH.TXT"
SPLIT_DIR = SCRIPT_DIR / "split"
NER_SPLIT_DIR = SPLIT_DIR / "NER"
SPC_SPLIT_DIR = SPLIT_DIR / "SPC"

SEED = 42
TRAIN_RATIO = 0.8  # 80 % train, 20 % val

# Augmentation targets
NER_TRAIN_COUNT = 800
NER_VAL_COUNT = 200
SPC_TRAIN_COUNT = 12000
SPC_VAL_COUNT = 3000


# ============================================================================
# PHASE 1 — Parse & Split Raw Blocks
# ============================================================================

def parse_raw_blocks(filepath: Path) -> list[str]:
    """
    Parse DATASET_MENTAH.TXT into individual message blocks.
    Each block starts with a line matching REQUEST/REQEST/REQUER/REQUESTT/REQUESR etc.
    """
    content = filepath.read_text(encoding="utf-8")
    # Split on newline followed by a line starting with REQ
    blocks = re.split(r"\n(?=REQ)", "\n" + content)
    blocks = [b.strip() for b in blocks if b.strip() and len(b.strip()) > 30]
    return blocks


def split_blocks(blocks: list[str], seed: int, train_ratio: float):
    """
    Shuffle and split blocks into train and val partitions.
    Returns (train_blocks, val_blocks).
    """
    rng = random.Random(seed)
    indices = list(range(len(blocks)))
    rng.shuffle(indices)

    n_train = int(len(indices) * train_ratio)
    train_indices = sorted(indices[:n_train])
    val_indices = sorted(indices[n_train:])

    train_blocks = [blocks[i] for i in train_indices]
    val_blocks = [blocks[i] for i in val_indices]

    return train_blocks, val_blocks


def save_blocks_txt(blocks: list[str], filepath: Path):
    """Save blocks back as a text file (blocks joined by double newline)."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text("\n".join(blocks), encoding="utf-8")


# ============================================================================
# PHASE 2 — NER Augmentation (reuses logic from augment_ner.py)
# ============================================================================

MONTHS = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
REPLACEMENT_MONTHS = ["Januari", "Februari", "Maret", "Jan", "Feb", "Mar"]


def _augment_ner_text(text: str, rng: random.Random) -> str:
    """Procedural augmentation: randomise dates, times, nopol, phones, qty."""
    # 1. Random Date
    date_pattern = r"\b\d{1,2}[\s-]+(?:" + "|".join(MONTHS) + r")[\s-]+\d{2,4}\b"
    def repl_date(_m):
        return f"{rng.randint(1,28):02d} {rng.choice(REPLACEMENT_MONTHS).upper()} {rng.choice([2025, 2026, 2027])}"
    text = re.sub(date_pattern, repl_date, text, flags=re.IGNORECASE)

    # 2. Random Time
    def repl_time(_m):
        return f"{rng.randint(0,23):02d}:00"
    text = re.sub(r"\b\d{2}[:.]\d{2}\b", repl_time, text)

    # 3. Random Nopol
    def repl_nopol(_m):
        plat = rng.choice(["B","D","F","L","W","N","S","BK","BM","BE","AD","AB"])
        num = rng.randint(1000, 9999)
        suf = rng.choice(["AA","BB","CC","DD","EE","AB","XYZ","U","TX","RX"])
        return f"{plat} {num} {suf}"
    text = re.sub(r"\b[A-Z]{1,2} \d{1,4} [A-Z]{1,3}\b", repl_nopol, text)

    # 4. Random Phone
    def repl_phone(_m):
        return f"08{rng.randint(100000000, 9999999999)}"
    text = re.sub(r"\b08\d{8,11}\b", repl_phone, text)

    def repl_phone2(_m):
        return f"+62 8{rng.randint(10,99)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
    text = re.sub(r"\+62 \d{3}-\d{4}-\d{3,4}", repl_phone2, text)

    # 5. Random QTY
    def repl_qty(_m):
        return str(rng.randint(1, 15))
    text = re.sub(r"\b\d{1,2}(?=\s+UNIT)", repl_qty, text, flags=re.IGNORECASE)

    return text


def generate_ner_augmented(blocks: list[str], target_count: int, seed: int, id_offset: int = 0) -> list[dict]:
    """
    Generate augmented NER dataset from blocks.
    Returns list of dicts with {id, data: {text}}.
    """
    rng = random.Random(seed)
    templates = blocks  # Each block is a template
    if not templates:
        raise ValueError("No templates found for NER augmentation!")

    dataset = []
    for i in range(target_count):
        base = rng.choice(templates)
        augmented = _augment_ner_text(base, rng)
        dataset.append({
            "id": 5001 + id_offset + i,
            "data": {"text": augmented},
        })
    return dataset


# ============================================================================
# PHASE 3 — Auto-labeling + BIO conversion (reused from existing scripts)
# ============================================================================

def run_auto_label(input_json_path: Path, output_json_path: Path):
    """Run auto_label_ner.py as a subprocess."""
    import subprocess
    python = sys.executable
    script = SCRIPT_DIR / "auto_label_ner.py"
    cmd = [python, str(script), "--input", str(input_json_path), "--output", str(output_json_path)]
    print(f"  ➜ Auto-labeling: {input_json_path.name} → {output_json_path.name}")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT_DIR))
    if result.returncode != 0:
        print(f"  ✗ auto_label_ner failed:\n{result.stderr}")
        raise RuntimeError("auto_label_ner failed")
    print(f"  ✓ Auto-labeling done")


def run_convert_to_bio(input_json_path: Path, output_json_path: Path):
    """Run convert_to_bio.py as a subprocess."""
    import subprocess
    python = sys.executable
    script = SCRIPT_DIR / "convert_to_bio.py"
    cmd = [python, str(script), "--input", str(input_json_path), "--output", str(output_json_path)]
    print(f"  ➜ BIO conversion: {input_json_path.name} → {output_json_path.name}")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT_DIR))
    if result.returncode != 0:
        print(f"  ✗ convert_to_bio failed:\n{result.stderr}")
        raise RuntimeError("convert_to_bio failed")
    print(f"  ✓ BIO conversion done")


# ============================================================================
# PHASE 4 — SPC Pair Generation (intra-partition only)
# ============================================================================

def _augment_spc_pair(text_a: str, text_b: str, rng: random.Random):
    """Augment SPC pair — ensures consistent replacement across both texts."""
    pair_text = text_a + " ||| " + text_b

    # 1. Dates (word format)
    date_pattern_word = r"\b\d{1,2}[\s-]+(?:" + "|".join(MONTHS) + r")[\s-]+\d{2,4}\b"
    dates_found = list(set(re.findall(date_pattern_word, pair_text, flags=re.IGNORECASE)))

    # 2. Dates (digit format)
    date_pattern_digit = r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b"
    dates_digit_found = list(set(re.findall(date_pattern_digit, pair_text)))

    date_map = {}
    for d in dates_found:
        date_map[d] = f"{rng.randint(1,28):02d} {rng.choice(REPLACEMENT_MONTHS).upper()} {rng.choice([2025,2026,2027])}"
    for d in dates_digit_found:
        date_map[d] = f"{rng.randint(1,28):02d}-{rng.randint(1,3):02d}-{rng.choice([2025,2026,2027])}"

    for old in sorted(date_map, key=len, reverse=True):
        new = date_map[old]
        text_a = re.sub(re.escape(old), new, text_a, flags=re.IGNORECASE)
        text_b = re.sub(re.escape(old), new, text_b, flags=re.IGNORECASE)

    # 3. Times
    times_found = list(set(re.findall(r"\b\d{2}[:\.]\d{2}\b", pair_text)))
    time_map = {t: f"{rng.randint(0,23):02d}:00" for t in times_found}
    for old in sorted(time_map, key=len, reverse=True):
        text_a = text_a.replace(old, time_map[old])
        text_b = text_b.replace(old, time_map[old])

    # 4. Nopol
    nopols_found = list(set(re.findall(r"\b[A-Z]{1,2} \d{1,4} [A-Z]{1,3}\b", pair_text)))
    nopol_map = {}
    for n in nopols_found:
        plat = rng.choice(["B","D","F","L","W","N","S","BK","BM","BE","AD","AB"])
        num = rng.randint(1000, 9999)
        suf = rng.choice(["AA","BB","CC","DD","EE","AB","XYZ","U","TX","RX"])
        nopol_map[n] = f"{plat} {num} {suf}"
    for old in sorted(nopol_map, key=len, reverse=True):
        text_a = text_a.replace(old, nopol_map[old])
        text_b = text_b.replace(old, nopol_map[old])

    # 5. Phones
    phones_found = list(set(re.findall(r"\b08\d{8,11}\b", pair_text)))
    phone_map = {p: f"08{rng.randint(100000000, 9999999999)}" for p in phones_found}
    for old in sorted(phone_map, key=len, reverse=True):
        text_a = text_a.replace(old, phone_map[old])
        text_b = text_b.replace(old, phone_map[old])

    phones2 = list(set(re.findall(r"\+62 \d{3}-\d{4}-\d{3,4}", pair_text)))
    phone_map2 = {p: f"+62 8{rng.randint(10,99)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}" for p in phones2}
    for old in sorted(phone_map2, key=len, reverse=True):
        text_a = text_a.replace(old, phone_map2[old])
        text_b = text_b.replace(old, phone_map2[old])

    return text_a, text_b


def _parse_blocks_to_spc_templates(blocks: list[str]) -> list[dict]:
    """
    Parse a list of raw message blocks into SPC pair templates.
    Uses the same logic as augment_spc.py: split blocks in half,
    pair induk with susulan via zip.
    """
    half = len(blocks) // 2
    induk_blocks = blocks[:half]
    susulan_blocks = blocks[half:]

    data = []
    for a, b in zip(induk_blocks, susulan_blocks):
        # Extract date
        date_match = re.search(r"(?i)ON\s*CALL\s+(.*)", a)
        ro_date = date_match.group(1).strip() if date_match else "UNKNOWN DATE"

        # Extract qty & truck
        unit_match = re.search(r"(?i)(\d+)[ \t]+UNIT[ \t]+(.*?)(?=\n|$)", a)
        target_qty = int(unit_match.group(1)) if unit_match else 0
        truck_type = unit_match.group(2).strip() if unit_match else "UNKNOWN TRUCK"

        # Extract pickup
        pickup_match = re.search(r"(?i)Lok.*?:\s*(.*?)(?=\n|$)", a)
        pickup = pickup_match.group(1).strip() if pickup_match else "UNKNOWN LOKASI"

        # Extract route
        route_match = re.search(r"(?i)Rute.*?:\s*(.*?)(?=\n|$)", a)
        route = route_match.group(1).strip() if route_match else "UNKNOWN RUTE"

        # Extract existing drivers
        drivers = []
        driver_blocks = re.findall(
            r"(?i)(?:Waktu|Jam|lOADING).*?:\s*(.*?)\n.*?(?:NAMA|DRIVER|Driverr).*?:\s*(.*?)\n.*?Nopol.*?:\s*(.*?)\n.*?No\s*(?:HP|tLP|tELPON).*?:\s*(.*?)(?=\n|$)",
            a,
        )
        for db in driver_blocks:
            waktu, nama, nopol, hp = [x.strip() for x in db]
            drivers.append(f"{waktu} {nama} {nopol} {hp}")

        complete = len(drivers)
        empty = target_qty - complete
        existing_drivers_str = " | ".join(drivers) if drivers else "None"

        text_a = (
            f"ORDER_STATE | RO={ro_date}; target={target_qty}; complete={complete}; "
            f"empty={empty}; truck={truck_type}; pickup={pickup}; route={route}; "
            f"existing_driver={existing_drivers_str}"
        )

        data.append({
            "text_a": text_a,
            "text_b": b.replace("\n", " "),
            "label": "MATCH",
        })

    return data


def generate_spc_pairs(
    blocks: list[str],
    target_count: int,
    seed: int,
    pair_id_prefix: str = "aug_spc",
) -> list[dict]:
    """
    Generate SPC dataset pairs from blocks — INTRA-PARTITION ONLY.
    Builds templates from blocks, then augments to reach target_count.
    Also generates NO_MATCH pairs by mismatching within the same partition.
    """
    rng = random.Random(seed)
    templates = _parse_blocks_to_spc_templates(blocks)

    if not templates:
        print(f"  ⚠ No SPC templates found from {len(blocks)} blocks")
        return []

    print(f"  → {len(templates)} base SPC templates from {len(blocks)} blocks")

    # We want ~50% MATCH, ~50% NO_MATCH
    match_count = target_count // 2
    no_match_count = target_count - match_count

    pairs = []

    # Generate MATCH pairs
    for i in range(match_count):
        item = rng.choice(templates)
        aug_a, aug_b = _augment_spc_pair(item["text_a"], item["text_b"], rng)
        pairs.append({
            "pair_id": f"{pair_id_prefix}_{i+1:05d}_match",
            "text_a": aug_a,
            "text_b": aug_b,
            "label": "MATCH",
        })

    # Generate NO_MATCH pairs (mismatch within same partition)
    for i in range(no_match_count):
        idx_a = rng.randint(0, len(templates) - 1)
        idx_b = rng.randint(0, len(templates) - 1)
        # Ensure different templates for NO_MATCH
        while idx_b == idx_a and len(templates) > 1:
            idx_b = rng.randint(0, len(templates) - 1)

        item_a = templates[idx_a]
        item_b = templates[idx_b]
        aug_a, aug_b = _augment_spc_pair(item_a["text_a"], item_b["text_b"], rng)
        pairs.append({
            "pair_id": f"{pair_id_prefix}_{i+1:05d}_nomatch",
            "text_a": aug_a,
            "text_b": aug_b,
            "label": "NO_MATCH",
        })

    rng.shuffle(pairs)
    return pairs


# ============================================================================
# PHASE 5 — Verification
# ============================================================================

def verify_no_leak_ner(train_path: Path, val_path: Path):
    """Assert that no original_text appears in both train and val."""
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(val_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    train_texts = {item.get("original_text", "") for item in train_data}
    val_texts = {item.get("original_text", "") for item in val_data}
    overlap = train_texts & val_texts
    # Remove empty string from overlap check
    overlap.discard("")

    if overlap:
        print(f"  ✗ DATA LEAK! {len(overlap)} texts appear in both train and val!")
        for t in list(overlap)[:3]:
            print(f"    → {t[:80]}...")
        return False
    else:
        print(f"  ✓ No NER data leakage detected (train={len(train_data)}, val={len(val_data)})")
        return True


def verify_no_leak_spc(train_path: Path, val_path: Path):
    """Assert that no pair_id prefix appears in both train and val."""
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(val_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    # Check text_a overlap
    train_texts_a = {item.get("text_a", "") for item in train_data}
    val_texts_a = {item.get("text_a", "") for item in val_data}
    overlap_a = train_texts_a & val_texts_a
    overlap_a.discard("")

    # Check text_b overlap
    train_texts_b = {item.get("text_b", "") for item in train_data}
    val_texts_b = {item.get("text_b", "") for item in val_data}
    overlap_b = train_texts_b & val_texts_b
    overlap_b.discard("")

    from collections import Counter
    train_labels = Counter(item["label"] for item in train_data)
    val_labels = Counter(item["label"] for item in val_data)

    if overlap_a or overlap_b:
        print(f"  ✗ SPC LEAK! text_a overlap={len(overlap_a)}, text_b overlap={len(overlap_b)}")
        return False
    else:
        print(f"  ✓ No SPC data leakage detected")
        print(f"    Train: {len(train_data)} pairs — {dict(train_labels)}")
        print(f"    Val:   {len(val_data)} pairs — {dict(val_labels)}")
        return True


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("  PROPER TRAIN/VAL SPLIT PIPELINE")
    print("  Split BEFORE augmentation — no data leakage")
    print("=" * 60)

    # ── Phase 1: Parse & Split ──────────────────────────────────────────────
    print(f"\n📂 Phase 1: Parsing raw blocks from {RAW_FILE.name}")
    blocks = parse_raw_blocks(RAW_FILE)
    print(f"  → Found {len(blocks)} raw message blocks")

    train_blocks, val_blocks = split_blocks(blocks, SEED, TRAIN_RATIO)
    print(f"  → Split: {len(train_blocks)} train, {len(val_blocks)} val")

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    save_blocks_txt(train_blocks, SPLIT_DIR / "train_raw.txt")
    save_blocks_txt(val_blocks, SPLIT_DIR / "val_raw.txt")
    print(f"  ✓ Saved raw split files to {SPLIT_DIR}")

    # ── Phase 2: NER Augmentation ───────────────────────────────────────────
    print(f"\n🏷️  Phase 2: NER Augmentation")
    NER_SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    # 2a. Augment train
    print(f"  → Generating {NER_TRAIN_COUNT} NER train samples from {len(train_blocks)} blocks...")
    ner_train_raw = generate_ner_augmented(train_blocks, NER_TRAIN_COUNT, seed=SEED, id_offset=0)
    ner_train_raw_path = NER_SPLIT_DIR / "ner_train_raw.json"
    with open(ner_train_raw_path, "w", encoding="utf-8") as f:
        json.dump(ner_train_raw, f, indent=2, ensure_ascii=False)
    print(f"  ✓ NER train raw: {len(ner_train_raw)} samples")

    # 2b. Augment val
    print(f"  → Generating {NER_VAL_COUNT} NER val samples from {len(val_blocks)} blocks...")
    ner_val_raw = generate_ner_augmented(val_blocks, NER_VAL_COUNT, seed=SEED + 1, id_offset=10000)
    ner_val_raw_path = NER_SPLIT_DIR / "ner_val_raw.json"
    with open(ner_val_raw_path, "w", encoding="utf-8") as f:
        json.dump(ner_val_raw, f, indent=2, ensure_ascii=False)
    print(f"  ✓ NER val raw: {len(ner_val_raw)} samples")

    # 2c. Auto-label train
    ner_train_labeled_path = NER_SPLIT_DIR / "ner_train_labeled.json"
    run_auto_label(ner_train_raw_path, ner_train_labeled_path)

    # 2d. Auto-label val
    ner_val_labeled_path = NER_SPLIT_DIR / "ner_val_labeled.json"
    run_auto_label(ner_val_raw_path, ner_val_labeled_path)

    # 2e. Convert to BIO — train
    ner_train_bio_path = NER_SPLIT_DIR / "ner_train.json"
    run_convert_to_bio(ner_train_labeled_path, ner_train_bio_path)

    # 2f. Convert to BIO — val
    ner_val_bio_path = NER_SPLIT_DIR / "ner_val.json"
    run_convert_to_bio(ner_val_labeled_path, ner_val_bio_path)

    # ── Phase 3: SPC Pair Generation ────────────────────────────────────────
    print(f"\n🔗 Phase 3: SPC Pair Generation (intra-partition only)")
    SPC_SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    # 3a. Train pairs
    print(f"  → Generating {SPC_TRAIN_COUNT} SPC train pairs from {len(train_blocks)} blocks...")
    spc_train_pairs = generate_spc_pairs(
        train_blocks, SPC_TRAIN_COUNT, seed=SEED, pair_id_prefix="train_spc"
    )
    spc_train_path = SPC_SPLIT_DIR / "spc_train.json"
    with open(spc_train_path, "w", encoding="utf-8") as f:
        json.dump(spc_train_pairs, f, indent=2, ensure_ascii=False)
    print(f"  ✓ SPC train: {len(spc_train_pairs)} pairs")

    # 3b. Val pairs
    print(f"  → Generating {SPC_VAL_COUNT} SPC val pairs from {len(val_blocks)} blocks...")
    spc_val_pairs = generate_spc_pairs(
        val_blocks, SPC_VAL_COUNT, seed=SEED + 1, pair_id_prefix="val_spc"
    )
    spc_val_path = SPC_SPLIT_DIR / "spc_val.json"
    with open(spc_val_path, "w", encoding="utf-8") as f:
        json.dump(spc_val_pairs, f, indent=2, ensure_ascii=False)
    print(f"  ✓ SPC val: {len(spc_val_pairs)} pairs")

    # ── Phase 4: Verification ───────────────────────────────────────────────
    print(f"\n🔍 Phase 4: Verification")
    leak_ok_ner = verify_no_leak_ner(ner_train_bio_path, ner_val_bio_path)
    leak_ok_spc = verify_no_leak_spc(spc_train_path, spc_val_path)

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Raw blocks      : {len(blocks)} total → {len(train_blocks)} train + {len(val_blocks)} val")
    print(f"  NER train       : {ner_train_bio_path}")
    print(f"  NER val         : {ner_val_bio_path}")
    print(f"  SPC train       : {spc_train_path}")
    print(f"  SPC val         : {spc_val_path}")
    print(f"  NER leak-free   : {'✓' if leak_ok_ner else '✗'}")
    print(f"  SPC leak-free   : {'✓' if leak_ok_spc else '✗'}")
    print(f"{'=' * 60}")

    if not leak_ok_ner or not leak_ok_spc:
        print("  ⚠ DATA LEAKAGE DETECTED — please investigate!")
        sys.exit(1)
    else:
        print("  ✅ All clean! Ready for training.")


if __name__ == "__main__":
    main()
