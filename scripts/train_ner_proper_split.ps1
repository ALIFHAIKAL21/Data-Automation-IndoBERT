$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$env:TRAIN_DATA_CLEAN_PATH     = Join-Path $root "dataset_train\split\NER\ner_train.json"
$env:TRAIN_DATA_CLEAN_VAL_PATH = Join-Path $root "dataset_train\split\NER\ner_val.json"
$env:BERT_OUTPUT_DIR_PATH      = Join-Path $root "models\indobert_NER_proper_split"

Write-Host "========================================="
Write-Host "Training NER Model (Proper Split)"
Write-Host "========================================="
Write-Host "Train Data :" $env:TRAIN_DATA_CLEAN_PATH
Write-Host "Val Data   :" $env:TRAIN_DATA_CLEAN_VAL_PATH
Write-Host "Output Dir :" $env:BERT_OUTPUT_DIR_PATH
Write-Host "========================================="

.\venv\Scripts\python.exe -m src.training.train_bert
