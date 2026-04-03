param(
    [Parameter(Mandatory = $true)]
    [string]$MimicPath,
    [int]$InitialBatchSize = 64,
    [int]$MinBatchSize = 4,
    [int]$Workers = 4,
    [int]$SamplingRate = 500,
    [int]$DurationSec = 10,
    [switch]$VariableLength,
    [int]$MaxEvalSteps = 1000,
    [int]$MaxTrainStepsPerEpoch = 0,
    [string]$Output = ".\\logs\\stage1_benchmark\\safe_full.json"
)

$ErrorActionPreference = "Stop"

$varLenFlag = ""
if ($VariableLength) { $varLenFlag = "--variable-ecg-length" }

python -m training.safe_stage1_runner `
  --mimic-iv-ecg-path "$MimicPath" `
  --initial-batch-size $InitialBatchSize `
  --min-batch-size $MinBatchSize `
  --workers $Workers `
  --sampling-rate $SamplingRate `
  --duration $DurationSec `
  $varLenFlag `
  --max-train-steps-per-epoch $MaxTrainStepsPerEpoch `
  --max-eval-steps $MaxEvalSteps `
  --output "$Output"
