# Runner script for Inkling 2 Mini on RTX 3090 (24GB VRAM)
# pi-coding-agent integration: ~/.pi/agent/models.json must have inkling-2-mini ONLY
# under the "inkling-local" provider (port 18000). Do NOT add it to "local-llm" (port 8080)
# or pi will route requests to the wrong port.
param (
    [ValidateSet("auto", "q4", "q5", "q8")]
    [string]$Variant = "auto",
    [int]$Port = 18000
)

$ErrorActionPreference = "Stop"

$mayaDir = "C:\Users\bj_iv\Desktop\maya-inkling-mini"

# Use the maya venv python (has jinja2, regex, numpy, pillow, aiohttp, etc.)
# Falls back to system python if the venv does not exist yet.
$mayaPython = "$mayaDir\.venv\Scripts\python.exe"
if (-not (Test-Path $mayaPython)) {
    $mayaPython = (Get-Command python -ErrorAction Stop).Source
}
$tokenizerDir = "$mayaDir\ik2\tokenizer"
$configDir = "$mayaDir\configs"
$configFile = "$configDir\inkling-2-mini.json"

# Model paths in D:\models
$modelQ4 = "D:\models\Inkling-2-Mini-UD-Q4_K_XL-Abliterated.gguf"
$modelQ8 = "D:\models\Inkling-2-Mini-UD-Q8_K_XL-Abliterated.gguf"
$modelQ5 = "D:\models\Inkling-2-Mini-Q5_K_M.gguf"

# Selection logic
$selectedModel = $null
if ($Variant -eq "q4") {
    $selectedModel = $modelQ4
} elseif ($Variant -eq "q8") {
    $selectedModel = $modelQ8
} elseif ($Variant -eq "q5") {
    $selectedModel = $modelQ5
} else {
    # Auto: default to Q4 if available (the only format fitting 100% in 24GB VRAM with NVFP4)
    if (Test-Path $modelQ4) {
        $selectedModel = $modelQ4
    } elseif (Test-Path $modelQ5) {
        $selectedModel = $modelQ5
    } elseif (Test-Path $modelQ8) {
        $selectedModel = $modelQ8
    }
}

if (-not (Test-Path $selectedModel)) {
    Write-Host "[ERROR] El modelo seleccionado no existe: $selectedModel" -ForegroundColor Red
    exit 1
}

$modelLeaf = Split-Path $selectedModel -Leaf

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Inkling 2 Mini Runner - RTX 3090 (24GB VRAM)" -ForegroundColor Green
Write-Host " Modelo Seleccionado: $modelLeaf" -ForegroundColor Yellow
Write-Host "==========================================================" -ForegroundColor Cyan

# Check engine compatibility for Q5 / Q8
if ($modelLeaf -like "*Q5_K*") {
    Write-Host "[AVISO TECNICO] La variante Q5_K_M utiliza bloques de 256 elementos (Q5_K)" -ForegroundColor Yellow
    Write-Host "La dimension intermedia de los expertos en Inkling es 1152 (no divisible por 256)." -ForegroundColor Yellow
    Write-Host "El motor maya-ik2 requiere alineacion exacta a bloques NVFP4 (64) o Q8 (32)." -ForegroundColor Yellow
    Write-Host "Para utilizar Q5 se requiere el backend generico de llama.cpp." -ForegroundColor Yellow
    Write-Host "Se recomienda utilizar la version UD-Q4_K_XL para 128 tok/s en VRAM." -ForegroundColor Green
    exit 1
}

if ($modelLeaf -like "*Q8_K*") {
    Write-Host "[AVISO TECNICO] La variante UD-Q8_K_XL incluye capas y pesos en BF16" -ForegroundColor Yellow
    Write-Host "El motor maya-ik2 esta optimizado exclusivamente para bloques cuantizados." -ForegroundColor Yellow
    Write-Host "Tanto Q4 como Q8 comparten exactamente los mismos expertos NVFP4 originales." -ForegroundColor Yellow
    Write-Host "Se recomienda utilizar la version UD-Q4_K_XL para 128 tok/s en VRAM." -ForegroundColor Green
    exit 1
}

$draftPath = "D:\models\mtp.safetensors"
$hasDraft = Test-Path $draftPath

if ($hasDraft) {
    Write-Host " Contexto: 262K (262,144 tokens) | KV: FP8 | Drafter: DSpark MTP" -ForegroundColor Magenta
    Write-Host " Velocidad Esperada: 150-210 tok/s con Drafter especulativo" -ForegroundColor Green
} else {
    Write-Host " Contexto: 262K (262,144 tokens) | KV: FP8 | Drafter: Desactivado" -ForegroundColor Magenta
    Write-Host " Velocidad Esperada: ~128 tok/s decode puro en VRAM" -ForegroundColor Green
}
Write-Host " Integrado con: Paseo / pi-coding-agent (puerto $Port)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Generar tokenizer si no existe
if (!(Test-Path "$tokenizerDir\tokenizer.json")) {
    Write-Host "[INFO] Generando tokenizer para Inkling 2..." -ForegroundColor Cyan
    & $mayaPython "$mayaDir\tools\strata_tokenizer.py" --gguf $selectedModel --out "$mayaDir\ik2" --chat-template "$mayaDir\tools\ik2\chat_template.jinja" --check
}

# 2. Configurar args dinamicamente segun la presencia de modelo y drafter
$modelPathForward = $selectedModel.Replace('\', '/')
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
Write-Host "[INFO] Iniciando servidor en http://127.0.0.1:$Port ..." -ForegroundColor Green
& $mayaPython "$mayaDir\serve\server.py" --engine maya --config $configFile --host 127.0.0.1 --port $Port
