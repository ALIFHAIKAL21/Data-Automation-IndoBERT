$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$env:REVISION_MATCH_TRAIN_DATA_PATH = Join-Path $root "dataset_train\split\SPC\spc_train.json"
$env:REVISION_MATCH_VAL_DATA_PATH   = Join-Path $root "dataset_train\split\SPC\spc_val.json"
$env:REVISION_MATCH_OUTPUT_DIR_PATH = Join-Path $root "models\indobert_spc_proper_split"
$env:REVISION_MATCH_MODEL_CHECKPOINT = "indobenchmark/indobert-base-p2"

Write-Host "========================================="
Write-Host "Training SPC Model (Proper Split)"
Write-Host "========================================="
Write-Host "Train Data :" $env:REVISION_MATCH_TRAIN_DATA_PATH
Write-Host "Val Data   :" $env:REVISION_MATCH_VAL_DATA_PATH
Write-Host "Output Dir :" $env:REVISION_MATCH_OUTPUT_DIR_PATH
Write-Host "Checkpoint :" $env:REVISION_MATCH_MODEL_CHECKPOINT
Write-Host "========================================="

.\venv\Scripts\python.exe -m src.training.train_revision_matcher
