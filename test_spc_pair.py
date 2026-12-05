import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

spc_model_path = "./models/indobenchmark/indobert-base-p2_15k/final_model"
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

parent_text = """[05.31, 7/5/2026] Akbar Rafay: Request Unit On Call Tgl 02 Mei 26

3 UNIT TWB 50 CBM
Lokasi : JNE SRG
Waktu lodng : 07:00 03-05-2026
Rute/tujuan : SUB-CGK
DRVER : Dedi
Nopol : AB 1448 JJ
No hpp : 08151207919

noted pak, ini data masuk dari lapangan
Waktu lodng : 08:00 04-05-2026
Rute/tujuan : SUB-CGK
DRVER :
Nopol :
No hpp :

Waktu lodng : 09:00
Rute/tujuan : SUB-CGK
DRVER :
Nopol :
No hpp :"""

child_text = """REQUEST ORDER ULANG ONCALL 2 MAY 26

3 UNT TWB 50 CBM
Lokasi : JNE SERANG
Waktu lodng : 07:00 03-05-2026
Rute/tujuan : SUB-CGK
DRVER : Dedi
Nopol : AB 1448 JJ
No hpp : 08151207919

TAMBAHAN DATA NYA 
Waktu lodng : 08:00 04-05-2026
Rute/tujuan : SUB-CGK
DRIVER : GIO
Nopol : B 9629 SCO
No hpp : 085210290072

Waktu lodng : 09:00
Rute/tujuan : SUB-CGK
DRIVER : Purnomo
Nopol : G 8176 BE
No hpp :081217911859"""

print("\n--- HASIL INFERENSI SPC ---")
pred, conf = predict_spc(parent_text, child_text)
print(f"Prediksi   : {pred}")
print(f"Confidence : {conf:.4f}")
