$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# Gunakan data 200 hasil generate yang baru
$env:TRAIN_DATA_CLEAN_PATH = Join-Path $root "dataset_train\NER\200\processed\data_siap_training_CLEAN.json"

# Simpan model di folder baru agar tidak menimpa model 1000 dataset
$env:BERT_OUTPUT_DIR_PATH = Join-Path $root "models\indobert_NER_200"

Write-Host "========================================="
Write-Host "🚀 Training NER Model (Dataset 200)"
Write-Host "========================================="
Write-Host "Input Data :" $env:TRAIN_DATA_CLEAN_PATH
Write-Host "Output Dir :" $env:BERT_OUTPUT_DIR_PATH
Write-Host "========================================="

.\venv\Scripts\python.exe -m src.training.train_bert
