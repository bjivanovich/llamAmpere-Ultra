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

$modelPath = "C:/Users/bj_iv/Downloads/LLM/bjivanovich/Qwen3.8-27B-Uncensored-Cyber-ATX-MTP-GGUF/Qwen3.8-27B-Uncensored-Cyber-ATX-i1-Q5_K_M.gguf"
$vocabMap = "D:\llamAmpere\docs\mtp-vocab\atx_65536.txt"
$qmlWeights = "D:\Latent-Memory-Lab\experiments\results\qwen38_dense_l16\adapter_v2_null\qwen38-27b-l14-l16-v2-null.qmlw"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Iniciando Swift-1.5 Cyber-ATX 27B Q5_K_M (Coder Especializado)" -ForegroundColor Green
Write-Host " Hardware: RTX 3090 (24GB VRAM) - 100% Offload en GPU" -ForegroundColor Yellow
Write-Host " Contexto: 160K (163,840 tokens) | KV: turbo5 / turbo4 unificado" -ForegroundColor Magenta
Write-Host " Velocidad Sostenida: 46.73 tok/s | Pico Maximo: 74.16 tok/s" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Cyan

$serverArgs = @(
    "-m", $modelPath,
    "-ngl", "99",
    "-c", "163840",
    "-b", "4096",
    "-ub", "1024",
    "-t", "20",
    "-tb", "8",
    "-fa", "on",
    "-ctk", "turbo5",
    "-ctv", "turbo4",
    "--kv-unified",
    "--prio", "3",
    "--parallel", "1",
    "--jinja",
    "--fit", "off",
    "--reasoning_effort", "madium",
    "--cache-prompt",
    "--ctx-checkpoints", "24",
    "--checkpoint-min-step", "10240",
    "--spec-draft-vocab-map", $vocabMap,
    "--reasoning-format", "none",
    "--temp", "1.0",
    "--top-p", "0.90",
    "--top-k", "40",
    "--min-p", "0.05",
    "--repeat-last-n", "256",
    "--alias", "Swift-1.5-Qwen3.8-27B-Uncensored-Q5_K_M"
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
