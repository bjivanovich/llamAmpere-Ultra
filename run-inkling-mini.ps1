# Runner script for Inkling 2 Mini on RTX 3090 (24GB VRAM) via Maya-ik2 Engine
$ErrorActionPreference = "Stop"

$mayaDir = "C:\Users\bj_iv\Desktop\maya-inkling-mini"
$tokenizerDir = "$mayaDir\ik2\tokenizer"
$configDir = "$mayaDir\configs"
$configFile = "$configDir\inkling-2-mini.json"

# Detect model file in D:\models
$candidateModels = @(
    "D:\models\Inkling-2-Mini-UD-Q4_K_XL-Abliterated.gguf",
    "D:\models\Inkling-2-Mini-UD-Q4_K_XL.gguf",
    "D:\models\Inkling-2-Mini-UD-Q8_K_XL-Abliterated.gguf",
    "D:\models\Inkling-2-Mini-Q5_K_M.gguf"
)

$modelPath = $null
foreach ($m in $candidateModels) {
    if (Test-Path $m) {
        $modelPath = $m
        break
    }
}

if (-not $modelPath) {
    Write-Host "[ERROR] No se encontro ningun modelo Inkling en D:\models\" -ForegroundColor Red
    Write-Host "Ejecuta primero: .\download-inkling-mini.ps1" -ForegroundColor Yellow
    exit 1
}

$draftPath = "D:\models\mtp.safetensors"
$hasDraft = Test-Path $draftPath

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Iniciando Inkling 2 Mini (26B Looped MoE - Maya Engine)" -ForegroundColor Green
Write-Host " Hardware: RTX 3090 (24GB VRAM) - 100% en VRAM (sm_86)" -ForegroundColor Yellow
Write-Host " Modelo detectado: $(Split-Path $modelPath -Leaf)" -ForegroundColor Green
if ($hasDraft) {
    Write-Host " Contexto: 262K (262,144 tokens) | KV: FP8 | Drafter: DSpark MTP" -ForegroundColor Magenta
    Write-Host " Velocidad Esperada: 150-210 tok/s con Drafter especulativo" -ForegroundColor Green
} else {
    Write-Host " Contexto: 262K (262,144 tokens) | KV: FP8 | Drafter: Desactivado" -ForegroundColor Magenta
    Write-Host " Velocidad Esperada: ~128 tok/s decode puro en VRAM" -ForegroundColor Green
}
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Generar tokenizer si no existe
if (!(Test-Path "$tokenizerDir\tokenizer.json")) {
    Write-Host "[INFO] Generando tokenizer para Inkling 2..." -ForegroundColor Cyan
    python "$mayaDir\tools\strata_tokenizer.py" --gguf $modelPath --out "$mayaDir\ik2" --chat-template "$mayaDir\tools\ik2\chat_template.jinja" --check
}

# 2. Configurar args dinamicamente segun la presencia de modelo y drafter
$modelPathForward = $modelPath.Replace('\', '/')
$engineArgs = @(
    "--model", $modelPathForward,
    "--max-context", "262144"
)

if ($hasDraft) {
    $draftPathForward = $draftPath.Replace('\', '/')
    $engineArgs += @("--draft", $draftPathForward)
}

$configObj = @{
    "exe" = "C:/Users/bj_iv/Desktop/maya-inkling-mini/build/Release/maya-ik2.exe"
    "args" = $engineArgs
    "env" = @{
        "IK2_KV" = "fp8"
        "IK2_GATE_TILE" = "64"
        "IK2_GATE_BF16" = "1"
        "IK2_Q8_UNROLL" = "1"
        "IK2_BATCH_PREFILL" = "1"
        "IK2_DRAFT_CTX" = "65536"
    }
    "tokenizer" = "C:/Users/bj_iv/Desktop/maya-inkling-mini/ik2/tokenizer"
    "model_name" = "inkling-2-mini"
}

if (!(Test-Path $configDir)) {
    New-Item -ItemType Directory -Path $configDir -Force | Out-Null
}

$configJson = $configObj | ConvertTo-Json -Depth 5
[System.IO.File]::WriteAllText($configFile, $configJson, [System.Text.Encoding]::UTF8)

# 3. Lanzar el servidor API OpenAI / Anthropic
Write-Host "[INFO] Iniciando servidor en http://127.0.0.1:18000 ..." -ForegroundColor Green
python "$mayaDir\serve\server.py" --engine maya --config $configFile --host 127.0.0.1 --port 18000
