param(
    [Parameter(Mandatory = $true)]
    [string]$MimicPath,
  [int]$BatchSize = 64,
  [int]$SamplingRate = 500,
  [int]$DurationSec = 10,
  [switch]$VariableLength
)

$ErrorActionPreference = "Stop"

$resultDir = ".\\logs\\stage1_benchmark"
New-Item -ItemType Directory -Force -Path $resultDir | Out-Null

Write-Host "[1/3] Running quick benchmark (sanity run)..."
$varLenFlag = ""
if ($VariableLength) { $varLenFlag = "--variable-ecg-length" }

python -m training.stage1_retrieval_benchmark `
  --mimic-iv-ecg-path "$MimicPath" `
  --sampling-rate $SamplingRate `
  --duration $DurationSec `
  $varLenFlag `
  --epochs 1 `
  --batch-size $BatchSize `
  --workers 4 `
  --lr 1e-4 `
  --wd 0.1 `
  --precision amp `
  --max-train-steps-per-epoch 50 `
  --max-eval-steps 100 `
  --output "$resultDir/quick.json"

Write-Host "[2/3] Running full benchmark..."
python -m training.stage1_retrieval_benchmark `
  --mimic-iv-ecg-path "$MimicPath" `
  --sampling-rate $SamplingRate `
  --duration $DurationSec `
  $varLenFlag `
  --epochs 3 `
  --batch-size $BatchSize `
  --workers 4 `
  --lr 1e-4 `
  --wd 0.1 `
  --precision amp `
  --output "$resultDir/full.json"

Write-Host "[3/3] Generating markdown summary..."
python -m training.summarize_stage1_benchmark `
  --quick "$resultDir/quick.json" `
  --full "$resultDir/full.json" `
  --output "$resultDir/summary.md"

Write-Host "Done. Results:"
Write-Host "  - $resultDir/quick.json"
Write-Host "  - $resultDir/full.json"
Write-Host "  - $resultDir/summary.md"
