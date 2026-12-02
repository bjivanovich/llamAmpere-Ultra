param (
    [int]$Port = 8080,
    [string]$Project = "unme",
    [int]$RollingWindow = 0,
    [switch]$NoMemory,
    [switch]$NoQml,
    [switch]$UseUncertaintyProbe,
    [double]$AdaptiveTier3Threshold = 0.0,
    [int]$AdaptiveTier3Window = 12
)

$env:GGML_Q8_TURBO3_MMA_FUSED = "1"
$env:GGML_CUDA_GRAPH_OPT = "1"
$env:GGML_CUDA_FA_I8QK = "1"
$env:LLAMA_SPEC_CHAIN = "1"
$env:LLAMA_SPEC_CHAIN_SAMPLED = "1"
$env:LLAMA_SPEC_PQ = "1"
$env:LLAMA_SPEC_ADAPT_COST = "1"

$engine = "C:\Users\bj_iv\Desktop\llamAmpere-Ultra\build-sm86\bin\Release\llama-server.exe"
if (-not (Test-Path $engine)) {
    $engine = "C:\Users\bj_iv\Desktop\llamAmpere-Ultra\bin\Release\llama-server.exe"
}

$modelPath = "D:\models\ATX-Swift-1.5-Qwen3.8-27B-Uncensored-MTP-i1-Q5_K_M.gguf"
$mmprojPath = "D:\models\mmproj-BF16.gguf"
$qmlWeights = "D:\Latent-Memory-Lab\experiments\results\qwen38_dense_l16\adapter_v2_null\qwen38-27b-l14-l16-v2-null.qmlw"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Iniciando ATX-Swift 1.5 27B Q5_K_M (Arquitecto de Software)" -ForegroundColor Green
Write-Host " Hardware: RTX 3090 (24GB VRAM) - 100% Offload en GPU" -ForegroundColor Yellow
Write-Host " Modelo  : $modelPath" -ForegroundColor White
Write-Host " Contexto: 64K (65,536 tokens) | KV: turbo5 / turbo4 unificado" -ForegroundColor Magenta
Write-Host " Puerto  : $Port | VMM Swap Ready (RAM liberada post-carga)" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Cyan

if (-not (Test-Path $mmprojPath)) {
    Write-Host "FALTA el mmproj: $mmprojPath" -ForegroundColor Red
    exit 1
}

$serverArgs = @(
    "-m", $modelPath,
    "--mmproj", $mmprojPath,
    "-ngl", "99",
    "-c", "65536",
    "-b", "4096",
    "-ub", "1024",
    "-t", "16",
    "-tb", "8",
    "-fa", "on",
    "-ctk", "turbo5",
    "-ctv", "turbo4",
    "--kv-unified",
    "--cache-ram", "0",
    "--prio", "3",
    "--parallel", "1",
    "--jinja",
    "--alias", "atx-swift-1.5-i1-q5_k_m"
)

& "$PSScriptRoot\scripts\launch-with-memory.ps1" `
    -Engine $engine `
    -ServerArgs $serverArgs `
    -PublicPort $Port `
    -QmlWeights $qmlWeights `
    -Project $Project `
    -RollingWindow $RollingWindow `
    -NoMemory:$NoMemory `
    -UncertaintyProbe $(if ($UseUncertaintyProbe) { "D:\Latent-Memory-Lab\experiments\results\adr003_uncertainty_probe\probes\uncertainty_probe_qwen38.json" } else { "" }) `
    -AdaptiveTier3Threshold $AdaptiveTier3Threshold `
    -AdaptiveTier3Window $AdaptiveTier3Window `
    -NoQml:$NoQml
