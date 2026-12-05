import json
import os
import sys
import numpy as np
from sklearn.metrics import classification_report
import torch
from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments, DataCollatorForTokenClassification

# --- Config
NER_VAL_DATA = "dataset_train/split/NER/ner_val.json"
NER_MODEL_DIR = "models/indobert_NER_proper_split/final_model"

def main():
    if not os.path.exists(NER_MODEL_DIR):
        print("NER model not found.")
        return
    
    tokenizer = AutoTokenizer.from_pretrained(NER_MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(NER_MODEL_DIR)
    
    with open(NER_VAL_DATA, "r", encoding="utf-8") as f:
        val_data = json.load(f)
        
    label_list_set = set()
    for item in val_data:
        label_list_set.update(item["ner_tags"])
    label_list = sorted(list(label_list_set))
    if "O" in label_list:
        label_list.remove("O")
        label_list.insert(0, "O")
        
    label2id = {l: i for i, l in enumerate(label_list)}
    
    def tokenize_and_align_labels(examples):
        tokenized_inputs = {}
        
        labels = []
        for i, label_raw in enumerate(examples["ner_tags"]):
            label_ids = [label2id[l] for l in label_raw]
            if len(label_ids) < 128:
                label_ids += [-100] * (128 - len(label_ids))
            else:
                label_ids = label_ids[:128]
            labels.append(label_ids)
            
        final_input_ids = []
        for tokens in examples["tokens"]:
            ids = tokenizer.convert_tokens_to_ids(tokens)
            if len(ids) < 128:
                ids += [tokenizer.pad_token_id] * (128 - len(ids))
            else:
                ids = ids[:128]
            final_input_ids.append(ids)
            
        attention_mask = []
        for ids in final_input_ids:
            attention_mask.append([1 if i != tokenizer.pad_token_id else 0 for i in ids])
            
        tokenized_inputs["input_ids"] = final_input_ids
        tokenized_inputs["attention_mask"] = attention_mask
        tokenized_inputs["labels"] = labels
        return tokenized_inputs
        
    val_ds = Dataset.from_list(val_data)
    val_tokenized = val_ds.map(tokenize_and_align_labels, batched=True)
    
    data_collator = DataCollatorForTokenClassification(tokenizer)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="tmp", per_device_eval_batch_size=8),
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    predictions, labels, _ = trainer.predict(val_tokenized)
    predictions = np.argmax(predictions, axis=2)
    
    true_predictions = [
        [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    
    y_true_flat = [item for sublist in true_labels for item in sublist]
    y_pred_flat = [item for sublist in true_predictions for item in sublist]
    
    print("\n=== CLASSIFICATION REPORT (MACRO AVG) ===")
    print(classification_report(y_true_flat, y_pred_flat, digits=4))

if __name__ == "__main__":
    main()
