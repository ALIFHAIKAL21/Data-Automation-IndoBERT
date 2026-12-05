from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
import warnings
warnings.filterwarnings("ignore")

ner_model_path = "./models/indobert_NER/final_model"
print("Loading NER model...")
ner_tokenizer = AutoTokenizer.from_pretrained(ner_model_path)
ner_model = AutoModelForTokenClassification.from_pretrained(ner_model_path)
nlp = pipeline("ner", model=ner_model, tokenizer=ner_tokenizer, aggregation_strategy="simple")

text_data = """[22:26, 02/08/2026] Akbar Rafay: DATA UNIT SUPPORT JNT 02 AUGUST 2026

KOSAMBI - JAMBI (BKO)
NOPOL : B 9312 KEU
DRIVER 1 : MOKO
HP : +62 857-6982-1561
DRIVER 2 : WARIS
HP :+62 896-0287-6681
===========================
DATA UNIT SUPPORT JNT 02 AUGUST 2026

KOSAMBI - JAMBI (BKO)
NO POL : BE 8693 NU
DRIVER 1 : TRI ERWIYANTO
NO HP : 082278637329
DRIVER 2 : IPAN
NO HP : 087895318089
[22:26, 02/08/2026] Akbar Rafay: DATA UNIT SUPPORT JNT 03 AUGUST 2026

KOSAMBI - JAMBI (BKO)
NOPOL : BE 8407 AUB
DRIVER 1 : MUKORIN
HP : +62 895-3983-24865
DRIVER 2 : DEDEK
HP : 085717161095
===========================
DATA UNIT SUPPORT JNT 03 AUGUST 2026

KOSAMBI - JAMBI (BKO)
NO POL : BE 8075 UT
DRIVER 1 :  REFIANSYAHRI
NO HP  : +62 821-7685-7107
DRIVER 2 : YUDA
NO HP : +62 853-6982-2771
===========================
DATA UNIT SUPPORT JNT 03 AUGUST 2026

KOSAMBI - JAMBI (BKO)
NOPOL : BE 8386 AUB
DRIVER 1 : AGUS ANDRIANTO
NO HP : +62 877-2939-6306
DRIVER 2 : SUMBODO
NO HP : 081953410111
===========================
DATA UNIT SUPPORT JNT 03 AUG 2026

KOSAMBI - JAMBI (BKO)
NOPOL : B 9789 PCK
DRIVER 1 : RAVERIO DANDI
HP : 082118205252
DRIVER 2 : BUDI
HP : 085880981025"""

# Split by the separator or the timestamp to evaluate block by block
blocks = text_data.split("===========================")

print("\n--- HASIL INFERENSI NER (DATA AGUSTUS 2026) ---")
for i, block in enumerate(blocks):
    print(f"\n[BLOK {i+1}] Teks: {block[:50].strip().replace(chr(10), ' ')}...")
    preds = nlp(block)
    
    if len(preds) == 0:
        print("  (Tidak ada entitas terdeteksi)")
    
    for p in preds:
        print(f"  {p['entity_group'].ljust(15)} : {p['word']} (Confidence: {p['score']:.4f})")
