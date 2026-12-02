param (
    [int]$Port = 8085,
    [string]$Project = "unme",
    [int]$RollingWindow = 0,
    [switch]$NoMemory,
    [switch]$NoQml,
    [switch]$UseUncertaintyProbe,
    [double]$AdaptiveTier3Threshold = 0.0,
    [int]$AdaptiveTier3Window = 12
)

$env:LLAMA_MOE_ARENA = "off"
$env:GGML_CUDA_GRAPH_OPT = "1"
$env:GGML_Q8_TURBO3_MMA_FUSED = "1"
$env:GGML_CUDA_FA_I8QK = "1"

$engine = "C:\Users\bj_iv\Desktop\llamAmpere-Ultra\build-sm86\bin\Release\llama-server.exe"
if (-not (Test-Path $engine)) {
    $engine = "C:\Users\bj_iv\Desktop\llamAmpere-Ultra\bin\Release\llama-server.exe"
}

$modelPath = if (Test-Path "D:\models\Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0-noPLE.gguf") { "D:\models\Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0-noPLE.gguf" } else { "D:\models\Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0.gguf" }
$plePath = "D:\models\Qwen3.8-Flash-Next-PLE-Q8_0.gguf"
$qmlWeights = "D:\Latent-Memory-Lab\experiments\results\gyro_coder_l16\adapter_null\gyro-coder-hc4-l14-l16-v1-null.qmlw"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Iniciando Gyro-Coder TQ2_0 (Ingeniero de Codigo)" -ForegroundColor Green
Write-Host " Hardware: RTX 3090 (24GB VRAM) - 100% Offload en GPU" -ForegroundColor Yellow
Write-Host " Contexto: 96K (98,304 tokens) | KV Cache: Q8_0" -ForegroundColor Magenta
Write-Host " Velocidad Sostenida Verificada: 53.54 tok/s | Prefill: 219 tok/s" -ForegroundColor Green
Write-Host " Modelo: $modelPath" -ForegroundColor Gray
if (Test-Path $plePath) {
    Write-Host " Tabla PLE Modular: $plePath" -ForegroundColor Gray
}
Write-Host "==========================================================" -ForegroundColor Cyan

$serverArgs = @("-m", $modelPath)
if (Test-Path $plePath) {
    $serverArgs += @("--ple", $plePath)
}
$serverArgs += @(
    "-ngl", "999",
    "-c", "98304",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "-b", "2048",
    "-ub", "512",
    "-t", "8",
    "-tb", "8",
    "-fa", "on",
    "--jinja",
    "--ctx-checkpoints", "0",
    "--parallel", "1",
    "--prio", "3",
    "--moe-profile", "python",
    "--temp", "0.6",
    "--top-p", "0.95",
    "--min-p", "0.05",
    "--alias", "Qwen3.8-Flash-Next-Gyro-Coder-Baseline"
)

& "$PSScriptRoot\scripts\launch-with-memory.ps1" `
    -Engine $engine `
    -ServerArgs $serverArgs `
    -PublicPort $Port `
    -QmlWeights $qmlWeights `
    -Project $Project `
    -RollingWindow $RollingWindow `
    -NoMemory:$NoMemory `
    -UncertaintyProbe $(if ($UseUncertaintyProbe) { "D:\Latent-Memory-Lab\experiments\results\adr003_uncertainty_probe\probes\uncertainty_probe_gyro.json" } else { "" }) `
    -AdaptiveTier3Threshold $AdaptiveTier3Threshold `
    -AdaptiveTier3Window $AdaptiveTier3Window `
    -NoQml:$NoQml
