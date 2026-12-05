$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "========================================="
Write-Host "STEP 1: Split & Prepare Dataset"
Write-Host "========================================="

& .\venv\Scripts\python.exe dataset_train\split_and_prepare.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: split_and_prepare.py failed!"
    exit 1
}

Write-Host ""
Write-Host "========================================="
Write-Host "STEP 2: Train NER Model (Proper Split)"
Write-Host "========================================="

$env:TRAIN_DATA_CLEAN_PATH     = Join-Path $root "dataset_train\split\NER\ner_train.json"
$env:TRAIN_DATA_CLEAN_VAL_PATH = Join-Path $root "dataset_train\split\NER\ner_val.json"
$env:BERT_OUTPUT_DIR_PATH      = Join-Path $root "models\indobert_NER_proper_split"

Write-Host "Train Data :" $env:TRAIN_DATA_CLEAN_PATH
Write-Host "Val Data   :" $env:TRAIN_DATA_CLEAN_VAL_PATH
Write-Host "Output Dir :" $env:BERT_OUTPUT_DIR_PATH

& .\venv\Scripts\python.exe -m src.training.train_bert

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: NER training failed!"
    exit 1
}

Write-Host ""
Write-Host "========================================="
Write-Host "STEP 3: Train SPC Model (Proper Split)"
Write-Host "========================================="

$env:REVISION_MATCH_TRAIN_DATA_PATH = Join-Path $root "dataset_train\split\SPC\spc_train.json"
$env:REVISION_MATCH_VAL_DATA_PATH   = Join-Path $root "dataset_train\split\SPC\spc_val.json"
$env:REVISION_MATCH_OUTPUT_DIR_PATH = Join-Path $root "models\indobert_spc_proper_split"
$env:REVISION_MATCH_MODEL_CHECKPOINT = "indobenchmark/indobert-base-p2"

Write-Host "Train Data :" $env:REVISION_MATCH_TRAIN_DATA_PATH
Write-Host "Val Data   :" $env:REVISION_MATCH_VAL_DATA_PATH
Write-Host "Output Dir :" $env:REVISION_MATCH_OUTPUT_DIR_PATH
Write-Host "Checkpoint :" $env:REVISION_MATCH_MODEL_CHECKPOINT

& .\venv\Scripts\python.exe -m src.training.train_revision_matcher

Write-Host ""
Write-Host "========================================="
Write-Host "ALL DONE!"
Write-Host "========================================="
