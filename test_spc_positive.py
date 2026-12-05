import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

spc_model_path = "./models/indobert_spc_proper_split/final_model"
test_file = "./data_uji/positife_combine.txt"

print("Loading SPC model...")
spc_tokenizer = AutoTokenizer.from_pretrained(spc_model_path)
spc_model = AutoModelForSequenceClassification.from_pretrained(spc_model_path)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
spc_model.to(device)

def predict_spc(text_a, text_b):
    inputs = spc_tokenizer(text_a, text_b, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        outputs = spc_model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    pred_class = torch.argmax(probs, dim=1).item()
    confidence = probs[0][pred_class].item()
    labels = ["NO_MATCH", "MATCH"]
    return labels[pred_class], confidence

with open(test_file, 'r', encoding='utf-8') as f:
    text = f.read()

# Split blocks by "[05" or "Akbar Rafay:" or "REQUEST"
import re
blocks = re.split(r'(?:\[\d\d\.\d\d.*?\] )?Akbar Rafay: ', text)
blocks = [b.strip() for b in blocks if b.strip()]

print(f"Total blocks found: {len(blocks)}")

print("\n--- SAMPLE SPC ERRORS / LOW CONFIDENCE ---")
error_count = 0
for i, block in enumerate(blocks):
    lines = block.split('\n')
    lines = [l.strip() for l in lines if l.strip()]
    if not lines: continue
    
    # Simple heuristic to split parent and child within the block
    # Parent is usually the top part (REQUEST ORDER up to some point)
    # Child is usually the bottom part (Driver/Nopol/etc)
    mid = len(lines) // 2
    parent = " ".join(lines[:mid])
    child = " ".join(lines[mid:])
    
    pred, conf = predict_spc(parent, child)
    
    # Since these are from "positife_combine.txt", ground truth is likely MATCH.
    # We want to find cases where it predicts NO_MATCH (False Negative) or has low confidence on MATCH
    if pred == "NO_MATCH" or conf < 0.99:
        error_count += 1
        print(f"\n[Block {i}] Prediction: {pred} (Confidence: {conf:.4f})")
        print(f"  Parent: {parent[:100]}...")
        print(f"  Child: {child[:100]}...")
        if error_count >= 10:  # Just show top 10 errors
            break

if error_count == 0:
    print("All tested blocks predicted MATCH with >99% confidence!")
