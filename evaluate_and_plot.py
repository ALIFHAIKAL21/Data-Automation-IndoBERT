import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import torch
from pathlib import Path
from datasets import Dataset

# --- Add to Path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR))

# --- Config
NER_VAL_DATA = "dataset_train/split/NER/ner_val.json"
SPC_VAL_DATA = "dataset_train/split/SPC/spc_val_proper.json"
NER_MODEL_DIR = "models/indobert_NER_proper_split/final_model"
SPC_MODEL_DIR = "models/indobert_spc_proper_split/final_model"

def plot_confusion_matrix(y_true, y_pred, labels, title, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(11.5, 9))
    cax = ax.matshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(cax, shrink=0.85)
    
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.xaxis.set_ticks_position('bottom')
    
    cell_fs = 7.5 if len(labels) > 10 else 11
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), va='center', ha='center', fontsize=cell_fs,
                    color="white" if cm[i, j] > cm.max()/2 else "black")
            
    plt.title(title, pad=20)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved {save_path}")

def evaluate_ner():
    if not os.path.exists(NER_MODEL_DIR):
        print("NER model not found.")
        return
    
    print("Evaluating NER...")
    from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
    tokenizer = AutoTokenizer.from_pretrained(NER_MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(NER_MODEL_DIR)
    device = 0 if torch.cuda.is_available() else -1
    nlp = pipeline("ner", model=model, tokenizer=tokenizer, device=device, aggregation_strategy="simple")
    
    with open(NER_VAL_DATA, "r", encoding="utf-8") as f:
        val_data = json.load(f)
        
    y_true_all = []
    y_pred_all = []
    
    # We will do token-level evaluation, but for simplicity, we can just use evaluate library or construct it from val_data
    # Actually, a simpler way is to just use the Trainer's predict method.
    from src.training.train_bert import MODEL_CHECKPOINT
    # We will just construct a simple evaluation if needed, but since we already have metrics, we just want the CM.
    # To get CM perfectly matching the val script, we can instantiate Trainer.
    from transformers import Trainer, TrainingArguments, DataCollatorForTokenClassification
    
    # Load dataset
    label_list_set = set()
    for item in val_data:
        label_list_set.update(item["ner_tags"])
    label_list = sorted(list(label_list_set))
    if "O" in label_list:
        label_list.remove("O")
        label_list.insert(0, "O")
        
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for i, l in enumerate(label_list)}
    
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
    
    # MENGGABUNGKAN WAKTU DAN TANGGAL MENJADI SATU ENTITAS (9 ENTITAS)
    def merge_time_to_load_date(label):
        if label == "B-TIME": return "B-LOAD_DATE"
        if label == "I-TIME": return "I-LOAD_DATE"
        return label
        
    y_true_merged = [merge_time_to_load_date(l) for l in y_true_flat]
    y_pred_merged = [merge_time_to_load_date(l) for l in y_pred_flat]
    
    merged_label_list = sorted(list(set(y_true_merged + y_pred_merged)))
    if "O" in merged_label_list:
        merged_label_list.remove("O")
        merged_label_list.insert(0, "O")
    
    plot_confusion_matrix(y_true_merged, y_pred_merged, merged_label_list, 'Confusion Matrix NER IndoBERT-base-uncased (Setelah Augmentasi)', "confusion_matrix_ner.png")

def evaluate_spc():
    if not os.path.exists(SPC_MODEL_DIR):
        print("SPC model not found.")
        return
        
    print("Evaluating SPC...")
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
    tokenizer = AutoTokenizer.from_pretrained(SPC_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(SPC_MODEL_DIR)
    
    with open(SPC_VAL_DATA, "r", encoding="utf-8") as f:
        val_rows = json.load(f)
        
    val_rows = [r for r in val_rows if str(r.get("text_a","")).strip() and str(r.get("text_b","")).strip() and str(r.get("label","")).strip().upper() in ["NO_MATCH", "MATCH"]]
    label2id = {"NO_MATCH": 0, "MATCH": 1}
    id2label = {0: "NO_MATCH", 1: "MATCH"}
    
    val_data = [{"text_a": str(r["text_a"]), "text_b": str(r["text_b"]), "label_id": label2id[str(r["label"]).strip().upper()]} for r in val_rows]
    val_ds = Dataset.from_list(val_data)
    
    def tokenize_function(examples):
        return tokenizer(examples["text_a"], examples["text_b"], padding="max_length", truncation=True, max_length=256)
        
    val_tokenized = val_ds.map(tokenize_function, batched=True)
    val_tokenized = val_tokenized.rename_column("label_id", "labels")
    
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="tmp", per_device_eval_batch_size=8),
        tokenizer=tokenizer,
    )
    
    predictions, labels, _ = trainer.predict(val_tokenized)
    preds = np.argmax(predictions, axis=1)
    
    y_true = [id2label[l] for l in labels]
    y_pred = [id2label[p] for p in preds]
    
    plot_confusion_matrix(y_true, y_pred, ["NO_MATCH", "MATCH"], 'Confusion Matrix IndoBERT-base-p2 (Setelah Augmentasi)', "confusion_matrix_spc.png")

if __name__ == "__main__":
    evaluate_ner()
    evaluate_spc()
