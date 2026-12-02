# Inkling 2 Mini ATX 5.4 bpw - 385,024 ctx (maximo medido para 24 GB, README v0.7.5)
param (
    [int]$Port = 18000,
    [string]$Project = "unme",
    [int]$RollingWindow = 0,
    [switch]$Mmproj,
    [switch]$NoMemory,
    [switch]$NoQml,
    [switch]$UseUncertaintyProbe,
    [double]$AdaptiveTier3Threshold = 0.0,
    [int]$AdaptiveTier3Window = 12
)

# Fork llamAmpere (Ampere): optimizaciones del engine
$env:GGML_Q8_TURBO3_MMA_FUSED = "1"
$env:GGML_CUDA_GRAPH_OPT = "1"
$env:GGML_CUDA_FA_I8QK = "1"
# Decodificacion especulativa (drafter DSpark)
$env:LLAMA_SPEC_CHAIN = "1"
$env:LLAMA_SPEC_CHAIN_SAMPLED = "1"
$env:LLAMA_SPEC_PQ = "1"
$env:LLAMA_SPEC_ADAPT_COST = "1"

$engine = "C:\Users\bj_iv\Desktop\llamAmpere-Ultra\build-sm86\bin\Release\llama-server.exe"
if (-not (Test-Path $engine)) {
    $engine = "C:\Users\bj_iv\Desktop\llamAmpere-Ultra\bin\Release\llama-server.exe"
}

$model = "D:\models\Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf"
$drafter = "D:\models\Inkling-2-Mini-ATX-Drafter-Q8_0.gguf"
$mmprojPath = "D:\models\mmproj-Inkling-2-Mini-F16.gguf"
$qmlWeights = "D:\Latent-Memory-Lab\experiments\results\inkling_l5\adapter_v3_null\inkling-2-mini-l5-prelude-v3-null.qmlw"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Inkling 2 Mini bliterated-Aggressive-UD-Q4_K_XL (385,024 ctx, max 24 GB)" -ForegroundColor Green
Write-Host " Hardware: RTX 3090 (24GB VRAM) - modelo completo en GPU" -ForegroundColor Yellow
Write-Host " Modelo  : $model" -ForegroundColor White
Write-Host " Drafter : $drafter" -ForegroundColor White
Write-Host " KV: sjkvarn4/sjkvarn4 (preset 24ink) | Puerto: $Port" -ForegroundColor Magenta
Write-Host " Nota: con el desktop usando ~1.4GB el fit deja ~2.3GB de margen" -ForegroundColor DarkGray
Write-Host "==========================================================" -ForegroundColor Cyan

if (-not (Test-Path $model))   { Write-Host "FALTA el modelo: $model" -ForegroundColor Red; exit 1 }
if (-not (Test-Path $drafter)) { Write-Host "FALTA el drafter: $drafter" -ForegroundColor Red; exit 1 }

$serverArgs = @(
    "--preset", "24ink",
    "-m", $model,
    "-md", $drafter,
    "-c", "385024",
    "-t", "16",
    "-tb", "8",
    "--jinja",
    "--prio", "3",
    "--cache-prompt",
    "--ctx-checkpoints", "24",
    "--checkpoint-min-step", "10240",
    "--alias", "385k-Inkling-2-Mini-Uncensored-AD-IQ4_XS"
)
if ($Mmproj) {
    if (-not (Test-Path $mmprojPath)) { Write-Host "FALTA el mmproj: $mmprojPath" -ForegroundColor Red; exit 1 }
    $serverArgs += @("--mmproj", $mmprojPath)
}

& "$PSScriptRoot\scripts\launch-with-memory.ps1" `
    -Engine $engine `
    -ServerArgs $serverArgs `
    -PublicPort $Port `
    -QmlWeights $qmlWeights `
    -Project $Project `
    -RollingWindow $RollingWindow `
    -NoMemory:$NoMemory `
    -UncertaintyProbe $(if ($UseUncertaintyProbe) { "D:\Latent-Memory-Lab\experiments\results\adr003_uncertainty_probe\probes\uncertainty_probe_inkling.json" } else { "" }) `
    -AdaptiveTier3Threshold $AdaptiveTier3Threshold `
    -AdaptiveTier3Window $AdaptiveTier3Window `
    -NoQml:$NoQml
