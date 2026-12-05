import json
import argparse
import os
# pyrefly: ignore [missing-import]
from transformers import AutoTokenizer

# Model yang digunakan untuk tokenizer
MODEL_CHECKPOINT = "indolem/indobert-base-uncased"

def align_labels_with_tokens(tokenizer, text, labels_raw):
    # Lakukan tokenisasi. is_split_into_words=False karena input berupa text utuh
    tokenized_inputs = tokenizer(text, truncation=True, is_split_into_words=False, return_offsets_mapping=True)
    tokens = tokenizer.convert_ids_to_tokens(tokenized_inputs["input_ids"])
    offset_mapping = tokenized_inputs["offset_mapping"]
    
    # Inisialisasi label "O" (Outside)
    aligned_labels = ["O"] * len(tokens)
    
    # Mapping karakter dari Label Studio ke token IndoBERT
    for label_info in labels_raw:
        if 'labels' not in label_info:
            continue
        
        label_name = label_info['labels'][0]
        start_char = label_info['start']
        end_char = label_info['end']
        
        found_start = False
        for i, (offset_start, offset_end) in enumerate(offset_mapping):
            # Abaikan token spesial seperti [CLS] dan [SEP] (offset_start == offset_end == 0)
            if offset_start == 0 and offset_end == 0:
                continue 
            
            # Jika token berada di dalam span anotasi
            if offset_start >= start_char and offset_end <= end_char:
                if not found_start:
                    aligned_labels[i] = f"B-{label_name}"
                    found_start = True
                else:
                    aligned_labels[i] = f"I-{label_name}"

    return tokens, aligned_labels

def main(input_path, output_path):
    print(" Memulai konversi data BIO...")
    print(f" Input  : {input_path}")
    print(f" Output : {output_path}")
    
    if not os.path.exists(input_path):
        print(f" ERROR: File input tidak ditemukan: {input_path}")
        return

    # 1. Load Data JSON
    with open(input_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    # 2. Siapkan Tokenizer
    print(f"  Loading tokenizer dari {MODEL_CHECKPOINT}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    
    processed_data = []
    
    # 3. Loop setiap data
    print(f" Memproses {len(raw_data)} data...")
    for item in raw_data:
        if 'data' in item and 'text' in item['data']:
            text = item['data']['text']
        else:
            continue 

        # Ambil label (bisa dari annotations atau predictions)
        labels_raw = []
        if 'annotations' in item and len(item['annotations']) > 0:
            labels_raw = [
                x['value'] for x in item['annotations'][0]['result'] 
                if x['type'] == 'labels'
            ]
        elif 'predictions' in item and len(item['predictions']) > 0:
            labels_raw = [
                x['value'] for x in item['predictions'][0]['result'] 
                if x['type'] == 'labels'
            ]

        # 4. Lakukan Alignment Token <-> Label
        tokens, ner_tags = align_labels_with_tokens(tokenizer, text, labels_raw)
        
        processed_data.append({
            "id": item['id'],
            "tokens": tokens,
            "ner_tags": ner_tags,
            "original_text": text
        })

    # 5. Simpan Hasil
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, indent=2, ensure_ascii=False)
        
    print(f"\n SELESAI! {len(processed_data)} data berhasil dikonversi.")
    print(f" File hasil training tersimpan di: {output_path}")
    
    # Preview Singkat
    if len(processed_data) > 0:
        print("\n Preview Data Pertama (ID: {}):".format(processed_data[0]['id']))
        for t, l in zip(processed_data[0]['tokens'][:15], processed_data[0]['ner_tags'][:15]):
            print(f"{t:15s} : {l}")
        print("...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Konversi data Label Studio JSON ke BIO tokens untuk training NER")
    parser.add_argument('--input', type=str, required=True, help="Path ke file input (contoh: NER/200/raw/raw_labeled.json)")
    parser.add_argument('--output', type=str, required=True, help="Path ke file output (contoh: NER/200/processed/data_siap_training_CLEAN.json)")
    
    args = parser.parse_args()
    main(args.input, args.output)
