import os
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification, AutoModelForSequenceClassification
import torch

# Paths
ner_model_path = "./models/indobert_NER/final_model"
spc_model_path = "./models/indobert_spc_proper_split/final_model"
test_file = "./dataset jan-mar/DATASET_MENTAH.TXT"

print("Loading NER model...")
ner_tokenizer = AutoTokenizer.from_pretrained(ner_model_path)
ner_model = AutoModelForTokenClassification.from_pretrained(ner_model_path)
nlp = pipeline("ner", model=ner_model, tokenizer=ner_tokenizer, aggregation_strategy="simple")

# Read text file
with open(test_file, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Group lines into blocks
blocks = []
current_block = []
for line in lines:
    line = line.strip()
    if not line:
        continue
    if ("REQUEST" in line.upper() or "REQ" in line.upper()) and current_block:
        blocks.append(" ".join(current_block))
        current_block = [line]
    else:
        current_block.append(line)
if current_block:
    blocks.append(" ".join(current_block))

print(f"Total blocks found: {len(blocks)}")

print("\n--- SAMPLE NER ERRORS / LOW CONFIDENCE ---")
error_found = False
for i, block in enumerate(blocks[:20]):  # check first 20 blocks
    preds = nlp(block)
    for p in preds:
        if p['score'] < 0.95:  # Look for uncertainty
            error_found = True
            print(f"\n[Block {i}] Low Confidence Extraction:")
            print(f"  Text Snippet: {block[:100]}...")
            print(f"  Entity: {p['entity_group']} -> '{p['word']}' (Score: {p['score']:.4f})")

if not error_found:
    print("No low confidence predictions found in first 20 blocks!")
