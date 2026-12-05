import json
import re
import argparse
import os


# ============================================================================
# REGEX PATTERNS
# ============================================================================

MONTHS = (
    "JANUARI|FEBRUARI|MARET|APRIL|MEI|JUNI|JULI|AGUSTUS|SEPTEMBER|OKTOBER|NOVEMBER|DESEMBER"
    "|JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC"
    "|JANUARY|FEBRUARY|MARCH|JUNE|JULY|AUGUST|OCTOBER|DECEMBER"
    "|FEBUARY"
)

# RO_DATE: tanggal di baris pertama, format: "24 Jan 26", "26 FEBRUARI 2026", "23-03-25", "14-03-26"
RO_DATE_PATTERNS = [
    # "07 JANUARI 2025", "26 FEBRUARI 2026", "15 MAR 2025"
    rf'\b(\d{{1,2}})\s+({MONTHS})\s+(\d{{2,4}})\b',
    # "23-03-25", "14-03-26" (dd-mm-yy or dd-mm-yyyy)
    r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b',
]

# TIME: waktu loading (jam:menit atau SEGERA)
TIME_PATTERN_CLOCK = r'\b(\d{1,2}\s*[:.]\s*\d{2})\b'
TIME_PATTERN_SEGERA = r'\b(SEGERA)\b'

# LOAD_DATE: tanggal loading spesifik dd-mm-yyyy atau dd/mm/yyyy (muncul setelah jam di baris loading)
LOAD_DATE_PATTERN = r'\b(\d{2}[-/]\d{2}[-/]\d{4})\b'

# UNIT_QTY + UNIT_TYPE: "2 UNIT TWB 50 CBM", "1 unit CDDL 24/cbm"
UNIT_LINE_PATTERN = r'\b(\d{1,2})\s+[Uu][Nn][Ii][Tt]\s+([A-Za-z]+)'

# ORIGIN: lokasi pickup/asal
ORIGIN_KEYWORDS = [
    r'[Ll]ok(?:asi|sai)?\s*(?:pICKUP|[Pp]ickup|[Ll]oading)?\s*:\s*(.+)',
    r'LOKASI\s+PICKUP\s*:\s*(.+)',
    r'[Ll]okasi\s*:\s*(.+)',
    r'pICKUP\s*:\s*(.+)',
    r'PICKUP\s*:\s*(.+)',
]

# DESTINATION: rute/tujuan
DEST_KEYWORDS = [
    r'[Rr]ute(?:/[Tt]ujuan)?\s*:\s*(.+)',
    r'RUTE/TUJUAN\s*:\s*(.+)',
    r'RUTE\s*:\s*(.+)',
    r'TUJUAN\s*:\s*(.+)',
    r'[Dd]estinasi\s*:\s*(.+)',
    r'[Rr]ute\s*/?\s*[Tt]uj(?:uan)?\s*:\s*(.+)',
]

# DRIVER: nama driver
DRIVER_KEYWORDS = [
    r'[Dd]river[r]?\s*:\s*(.+)',
    r'DRIVER\s*:\s*(.+)',
    r'[Dd]rivr\s*:\s*(.+)',
    r'[Nn]ama\s+[Dd]river\s*:\s*(.+)',
    r'nAMA\s+[Dd]river\s*:\s*(.+)',
    r'NAMA\s+DRIVER\s*:\s*(.+)',
    r'NAMA\s*:\s*(.+)',
]

# PLATE: nomor polisi
PLATE_PATTERN = r'\b([A-Z]{1,2})\s+(\d{1,4})\s+([A-Z]{1,4})\b'
PLATE_KEYWORDS = [
    r'[Nn]o(?:mor)?\s*[Pp]ol(?:isi)?\s*:\s*(.+)',
    r'[Nn]opol\s*:\s*(.+)',
    r'[Nn]op0l\s*:\s*(.+)',
    r'No\s+pOLISI\s*:\s*(.+)',
    r'NOPOL\s*:\s*(.+)',
]

# PHONE: nomor telepon
PHONE_KEYWORDS = [
    r'[Nn]o\s*(?:[Hh][Pp]|[Tt](?:e?)[Ll](?:[Pp]|[Ee][Pp][Oo][Nn])?)\s*:\s*(.+)',
    r'[Hh][Pp]\s*:\s*(.+)',
    r'No\s+tELPON\s*:\s*(.+)',
    r'No\s+tLP\s*:\s*(.+)',
    r'NOHP\s*:\s*(.+)',
    r'NO\s*HP\s*:\s*(.+)',
]

# Phone number formats
PHONE_PATTERNS = [
    r'(\+62\s*\d{1,3}[-\s]?\d{3,4}[-\s]?\d{3,4})',
    r'(628\d{8,12})',
    r'(08\d{8,12})',
    r'(\d{4}[-]\d{4}[-]\d{3,4})',
]

# Loading time keywords
TIME_KEYWORDS = [
    r'[Ww]aktu\s*(?:lOADING|[Ll]oading|LOADINGu|mUAT|[Mm]uat)?\s*:\s*(.+)',
    r'lOADING\s*:\s*(.+)',
    r'LOADING\s*:\s*(.+)',
    r'[Ll]oading\s*:\s*(.+)',
]


def find_in_text(text, substring, start_from=0):
    """Cari posisi substring dalam text, return (start, end) atau None."""
    idx = text.find(substring, start_from)
    if idx == -1:
        return None
    return idx, idx + len(substring)


def extract_ro_date(text):
    """Ekstrak RO_DATE dari baris pertama text."""
    results = []
    # Ambil baris pertama saja (atau 2 baris pertama jika perlu)
    first_lines = text.split('\n')[:2]
    first_text = '\n'.join(first_lines)

    for pattern in RO_DATE_PATTERNS:
        for m in re.finditer(pattern, first_text, re.IGNORECASE):
            matched = m.group(0)
            start = m.start()
            end = m.end()
            results.append({
                'text': matched,
                'start': start,
                'end': end,
                'label': 'RO_DATE'
            })
            return results  # Ambil hanya satu RO_DATE

    return results


def extract_load_dates(text):
    """Ekstrak LOAD_DATE (tanggal spesifik loading dd-mm-yyyy) dari text."""
    results = []
    # LOAD_DATE biasanya muncul setelah waktu di baris loading
    for m in re.finditer(LOAD_DATE_PATTERN, text):
        matched = m.group(1)
        start = m.start(1)
        end = m.end(1)
        # Pastikan ini bukan bagian dari RO_DATE (yang di baris pertama)
        first_line_end = text.find('\n')
        if first_line_end == -1:
            first_line_end = len(text)
        if start > first_line_end:
            results.append({
                'text': matched,
                'start': start,
                'end': end,
                'label': 'LOAD_DATE'
            })
    return results


def extract_unit_info(text):
    """Ekstrak UNIT_QTY dan UNIT_TYPE."""
    results = []
    m = re.search(UNIT_LINE_PATTERN, text, re.IGNORECASE)
    if m:
        qty = m.group(1)
        utype = m.group(2).upper()
        # UNIT_QTY
        qty_start = m.start(1)
        qty_end = m.end(1)
        results.append({
            'text': qty,
            'start': qty_start,
            'end': qty_end,
            'label': 'UNIT_QTY'
        })
        # UNIT_TYPE
        type_start = m.start(2)
        type_end = m.end(2)
        results.append({
            'text': m.group(2),
            'start': type_start,
            'end': type_end,
            'label': 'UNIT_TYPE'
        })
    return results


def extract_by_keyword_line(text, keywords, label, extract_value=True):
    """Ekstrak entitas berdasarkan keyword di awal baris."""
    results = []
    lines = text.split('\n')
    pos = 0

    for line in lines:
        for kw_pattern in keywords:
            m = re.match(kw_pattern, line.strip(), re.IGNORECASE)
            if m:
                value = m.group(1).strip()
                if not value:
                    break
                # Cari posisi value dalam text keseluruhan
                # Harus mencari di posisi yang benar
                line_start = text.find(line, pos)
                if line_start == -1:
                    break
                value_in_line = line.find(value, m.start(1))
                if value_in_line == -1:
                    # Coba cari di stripped line
                    stripped = line.strip()
                    value_in_stripped = stripped.find(value, m.start(1))
                    # Hitung offset dari strip
                    strip_offset = len(line) - len(line.lstrip())
                    value_start = line_start + strip_offset + value_in_stripped
                else:
                    value_start = line_start + value_in_line
                value_end = value_start + len(value)

                # Validasi
                actual = text[value_start:value_end]
                if actual == value:
                    results.append({
                        'text': value,
                        'start': value_start,
                        'end': value_end,
                        'label': label
                    })
                break
        pos = text.find(line, pos)
        if pos != -1:
            pos += len(line)

    return results


def extract_time_values(text):
    """Ekstrak TIME dari baris-baris loading."""
    results = []
    lines = text.split('\n')
    pos = 0
    processed_positions = set()

    for line in lines:
        line_start = text.find(line, pos)
        if line_start == -1:
            pos += 1
            continue

        is_time_line = False
        for kw_pattern in TIME_KEYWORDS:
            if re.match(kw_pattern, line.strip(), re.IGNORECASE):
                is_time_line = True
                m = re.match(kw_pattern, line.strip(), re.IGNORECASE)
                time_value_raw = m.group(1).strip()
                break

        if is_time_line:
            # Cek SEGERA
            segera_m = re.search(TIME_PATTERN_SEGERA, time_value_raw, re.IGNORECASE)
            if segera_m:
                val = segera_m.group(1)
                real_pos = text.find(val, line_start)
                if real_pos != -1 and real_pos not in processed_positions:
                    processed_positions.add(real_pos)
                    results.append({
                        'text': val,
                        'start': real_pos,
                        'end': real_pos + len(val),
                        'label': 'TIME'
                    })
            else:
                # Cek clock time (HH:MM atau HH.MM)
                clock_m = re.search(r'(\d{1,2}\s*[:.]\s*\d{2})', time_value_raw)
                if clock_m:
                    val = clock_m.group(1)
                    # Cari di text asli dari line_start
                    search_start = line_start
                    real_pos = text.find(val, search_start)
                    if real_pos != -1 and real_pos not in processed_positions:
                        processed_positions.add(real_pos)
                        results.append({
                            'text': val,
                            'start': real_pos,
                            'end': real_pos + len(val),
                            'label': 'TIME'
                        })

                # Cek apakah ada LOAD_DATE setelah jam
                ld_m = re.search(LOAD_DATE_PATTERN, time_value_raw)
                if ld_m:
                    ld_val = ld_m.group(1)
                    real_pos = text.find(ld_val, line_start)
                    if real_pos != -1 and real_pos not in processed_positions:
                        processed_positions.add(real_pos)
                        results.append({
                            'text': ld_val,
                            'start': real_pos,
                            'end': real_pos + len(ld_val),
                            'label': 'LOAD_DATE'
                        })

        pos = line_start + len(line)

    return results


def extract_phones(text):
    """Ekstrak PHONE dari baris-baris telepon."""
    results = []
    lines = text.split('\n')
    pos = 0
    processed_positions = set()

    for line in lines:
        line_start = text.find(line, pos)
        if line_start == -1:
            pos += 1
            continue

        is_phone_line = False
        phone_value_raw = ""
        for kw_pattern in PHONE_KEYWORDS:
            m = re.match(kw_pattern, line.strip(), re.IGNORECASE)
            if m:
                is_phone_line = True
                phone_value_raw = m.group(1).strip()
                break

        if is_phone_line and phone_value_raw:
            # Cari phone number di value
            found = False
            for pp in PHONE_PATTERNS:
                pm = re.search(pp, phone_value_raw)
                if pm:
                    val = pm.group(1)
                    real_pos = text.find(val, line_start)
                    if real_pos != -1 and real_pos not in processed_positions:
                        processed_positions.add(real_pos)
                        results.append({
                            'text': val,
                            'start': real_pos,
                            'end': real_pos + len(val),
                            'label': 'PHONE'
                        })
                        found = True
                        break
            if not found and phone_value_raw:
                # Fallback: gunakan seluruh value jika terlihat seperti nomor
                cleaned = re.sub(r'[\s\-]', '', phone_value_raw)
                if re.match(r'^[\d+]{8,}$', cleaned):
                    real_pos = text.find(phone_value_raw, line_start)
                    if real_pos != -1 and real_pos not in processed_positions:
                        processed_positions.add(real_pos)
                        results.append({
                            'text': phone_value_raw,
                            'start': real_pos,
                            'end': real_pos + len(phone_value_raw),
                            'label': 'PHONE'
                        })

        pos = line_start + len(line)

    return results


def extract_plates(text):
    """Ekstrak PLATE dari baris-baris nopol."""
    results = []
    lines = text.split('\n')
    pos = 0
    processed_positions = set()

    for line in lines:
        line_start = text.find(line, pos)
        if line_start == -1:
            pos += 1
            continue

        is_plate_line = False
        plate_value_raw = ""
        for kw_pattern in PLATE_KEYWORDS:
            m = re.match(kw_pattern, line.strip(), re.IGNORECASE)
            if m:
                is_plate_line = True
                plate_value_raw = m.group(1).strip()
                break

        if is_plate_line and plate_value_raw:
            # Cari plate number pattern
            pm = re.search(PLATE_PATTERN, plate_value_raw)
            if pm:
                val = pm.group(0)
                real_pos = text.find(val, line_start)
                if real_pos != -1 and real_pos not in processed_positions:
                    processed_positions.add(real_pos)
                    results.append({
                        'text': val,
                        'start': real_pos,
                        'end': real_pos + len(val),
                        'label': 'PLATE'
                    })
            elif plate_value_raw:
                # Fallback: gunakan seluruh value jika ada huruf+angka
                if re.search(r'[A-Z]', plate_value_raw) and re.search(r'\d', plate_value_raw):
                    real_pos = text.find(plate_value_raw, line_start)
                    if real_pos != -1 and real_pos not in processed_positions:
                        processed_positions.add(real_pos)
                        results.append({
                            'text': plate_value_raw,
                            'start': real_pos,
                            'end': real_pos + len(plate_value_raw),
                            'label': 'PLATE'
                        })

        pos = line_start + len(line)

    return results


def extract_drivers(text):
    """Ekstrak DRIVER dari baris-baris driver."""
    results = []
    lines = text.split('\n')
    pos = 0
    processed_positions = set()

    for line in lines:
        line_start = text.find(line, pos)
        if line_start == -1:
            pos += 1
            continue

        for kw_pattern in DRIVER_KEYWORDS:
            m = re.match(kw_pattern, line.strip(), re.IGNORECASE)
            if m:
                value = m.group(1).strip()
                if not value:
                    break
                # Filter: hindari false positive dari baris NAMA DRIVER yg sebenarnya keyword lain
                # Pastikan value bukan keyword lain
                if re.match(r'^(Nopol|No\s|Hp|NOPOL|nop|nAMA|pICKUP|lOADING|LOADING|Waktu|RUTE|Rute|Lokasi|LOKASI)', value, re.IGNORECASE):
                    break

                # Cari posisi
                stripped_line = line.strip()
                value_in_stripped = stripped_line.find(value, m.start(1))
                strip_offset = len(line) - len(line.lstrip())
                value_start = line_start + strip_offset + value_in_stripped
                value_end = value_start + len(value)

                actual = text[value_start:value_end]
                if actual == value and value_start not in processed_positions:
                    processed_positions.add(value_start)
                    results.append({
                        'text': value,
                        'start': value_start,
                        'end': value_end,
                        'label': 'DRIVER'
                    })
                break

        pos = line_start + len(line)

    return results


def extract_origin(text):
    """Ekstrak ORIGIN (lokasi pickup)."""
    results = []
    lines = text.split('\n')
    pos = 0
    found = False

    for line in lines:
        if found:
            break
        line_start = text.find(line, pos)
        if line_start == -1:
            pos += 1
            continue

        for kw_pattern in ORIGIN_KEYWORDS:
            m = re.match(kw_pattern, line.strip(), re.IGNORECASE)
            if m:
                value = m.group(1).strip()
                if not value:
                    break
                # Cari posisi
                real_pos = text.find(value, line_start)
                if real_pos != -1:
                    results.append({
                        'text': value,
                        'start': real_pos,
                        'end': real_pos + len(value),
                        'label': 'ORIGIN'
                    })
                    found = True
                break

        pos = line_start + len(line)

    return results


def extract_destinations(text):
    """Ekstrak DESTINATION (rute/tujuan)."""
    results = []
    lines = text.split('\n')
    pos = 0
    processed_positions = set()

    for line in lines:
        line_start = text.find(line, pos)
        if line_start == -1:
            pos += 1
            continue

        for kw_pattern in DEST_KEYWORDS:
            m = re.match(kw_pattern, line.strip(), re.IGNORECASE)
            if m:
                value = m.group(1).strip()
                if not value:
                    break
                real_pos = text.find(value, line_start)
                if real_pos != -1 and real_pos not in processed_positions:
                    processed_positions.add(real_pos)
                    results.append({
                        'text': value,
                        'start': real_pos,
                        'end': real_pos + len(value),
                        'label': 'DESTINATION'
                    })
                break

        pos = line_start + len(line)

    return results


def classify_intent(text):
    """Klasifikasi intent: NEW_ORDER atau UPDATE."""
    upper = text.upper()
    # Keywords for UPDATE
    update_keywords = ['UPDATE', 'REVISI', 'GANTI NOPOL', 'GANTI DRIVER', 'KOREKSI', 'UBAH']
    for kw in update_keywords:
        if kw in upper:
            return 'UPDATE'
    return 'NEW_ORDER'


def build_label_result(entity):
    """Bangun satu result entry untuk label (NER) sesuai format Label Studio."""
    return {
        "from_name": "label",
        "to_name": "text",
        "type": "labels",
        "value": {
            "start": entity['start'],
            "end": entity['end'],
            "text": entity['text'],
            "labels": [entity['label']]
        }
    }


def build_intent_result(intent):
    """Bangun result entry untuk intent (classification) sesuai format Label Studio."""
    return {
        "from_name": "intent",
        "to_name": "text",
        "type": "choices",
        "value": {
            "start": 0,
            "end": 0,
            "text": "",
            "choices": [intent]
        }
    }


def validate_entity(text, entity):
    """Validasi bahwa entity cocok dengan text asli."""
    actual = text[entity['start']:entity['end']]
    if actual != entity['text']:
        # Coba cari ulang
        pos = text.find(entity['text'])
        if pos != -1:
            entity['start'] = pos
            entity['end'] = pos + len(entity['text'])
            return True
        return False
    return True


def label_single_text(text):
    """Label satu teks secara otomatis. Return list of result entries."""
    all_entities = []

    # 1. RO_DATE (dari baris pertama)
    all_entities.extend(extract_ro_date(text))

    # 2. TIME + LOAD_DATE (dari baris loading/waktu)
    all_entities.extend(extract_time_values(text))

    # 3. UNIT_QTY + UNIT_TYPE
    all_entities.extend(extract_unit_info(text))

    # 4. ORIGIN
    all_entities.extend(extract_origin(text))

    # 5. DESTINATION
    all_entities.extend(extract_destinations(text))

    # 6. DRIVER
    all_entities.extend(extract_drivers(text))

    # 7. PLATE
    all_entities.extend(extract_plates(text))

    # 8. PHONE
    all_entities.extend(extract_phones(text))

    # Validasi semua entity
    valid_entities = []
    for ent in all_entities:
        if validate_entity(text, ent):
            valid_entities.append(ent)

    # Hapus duplikat (berdasarkan start position)
    seen = set()
    unique_entities = []
    for ent in valid_entities:
        key = (ent['start'], ent['end'], ent['label'])
        if key not in seen:
            seen.add(key)
            unique_entities.append(ent)

    # Bangun result list
    intent = classify_intent(text)
    results = [build_intent_result(intent)]

    for ent in unique_entities:
        results.append(build_label_result(ent))

    return results


def auto_label_dataset(input_file, output_file, model_version="auto_label_from_reference"):
    """Proses seluruh dataset raw dan hasilkan file berlabel."""
    with open(input_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    print(f"Memproses {len(raw_data)} data dari {input_file}...")

    labeled_data = []
    stats = {
        'total': len(raw_data),
        'labeled': 0,
        'labels_count': {},
        'intents_count': {'NEW_ORDER': 0, 'UPDATE': 0}
    }

    for item in raw_data:
        text = item['data']['text']
        results = label_single_text(text)

        # Hitung statistik
        for r in results:
            if r['type'] == 'choices':
                intent = r['value']['choices'][0]
                stats['intents_count'][intent] += 1
            elif r['type'] == 'labels':
                lbl = r['value']['labels'][0]
                stats['labels_count'][lbl] = stats['labels_count'].get(lbl, 0) + 1

        labeled_item = {
            "id": item['id'],
            "data": {
                "text": text
            },
            "annotations": [
                {
                    "model_version": model_version,
                    "score": 0.99,
                    "result": results
                }
            ]
        }
        labeled_data.append(labeled_item)
        stats['labeled'] += 1

    # Tulis output
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(labeled_data, f, indent=2, ensure_ascii=False)

    # Print statistik
    print(f"\n{'='*60}")
    print(f"HASIL AUTO-LABELING")
    print(f"{'='*60}")
    print(f"Total data     : {stats['total']}")
    print(f"Berhasil label : {stats['labeled']}")
    print(f"\nIntent distribution:")
    for intent, count in stats['intents_count'].items():
        print(f"  {intent:15s}: {count}")
    print(f"\nLabel distribution:")
    for lbl in sorted(stats['labels_count'].keys()):
        print(f"  {lbl:15s}: {stats['labels_count'][lbl]}")
    print(f"\nOutput: {output_file}")
    print(f"{'='*60}")

    return labeled_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Auto-labeling NER dataset berdasarkan pola dari data_siap_import_NER.json"
    )
    parser.add_argument(
        '--input', type=str, required=True,
        help="Path ke file raw.json (unlabeled)"
    )
    parser.add_argument(
        '--output', type=str, required=True,
        help="Path ke file output berlabel (.json)"
    )
    parser.add_argument(
        '--model-version', type=str, default="auto_label_from_reference",
        help="Nama model version untuk predictions (default: auto_label_from_reference)"
    )
    args = parser.parse_args()

    auto_label_dataset(args.input, args.output, args.model_version)
