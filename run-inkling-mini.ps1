# Runner script for Inkling 2 Mini on RTX 3090 (24GB VRAM) via Maya-ik2 Engine
$ErrorActionPreference = "Stop"

$modelPath = "D:\models\Inkling-2-Mini-UD-Q4_K_XL.gguf"
$draftPath = "D:\models\mtp.safetensors"
$mayaDir = "C:\Users\bj_iv\Desktop\maya-inkling-mini"
$tokenizerDir = "$mayaDir\ik2\tokenizer"
$configFile = "$mayaDir\configs\inkling-2-mini.json"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Iniciando Inkling 2 Mini (26B Looped MoE - Maya Engine)" -ForegroundColor Green
Write-Host " Hardware: RTX 3090 (24GB VRAM) - 100% en VRAM (sm_86)" -ForegroundColor Yellow
Write-Host " Contexto: 262K (262,144 tokens) | KV: FP8 | Drafter: DSpark MTP" -ForegroundColor Magenta
Write-Host " Velocidad Esperada: 128 tok/s base | 150-210 tok/s con Drafter" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Verificar si los modelos existen
if (!(Test-Path $modelPath)) {
    Write-Host "[ERROR] No se encontro el modelo $modelPath" -ForegroundColor Red
    Write-Host "Ejecuta primero: .\download-inkling-mini.ps1" -ForegroundColor Yellow
    exit 1
}

# 2. Generar el tokenizer si no existe
if (!(Test-Path "$tokenizerDir\tokenizer.json")) {
    Write-Host "[INFO] Generando tokenizer para Inkling 2..." -ForegroundColor Cyan
    python "$mayaDir\tools\strata_tokenizer.py" --gguf $modelPath --out "$mayaDir\ik2" --chat-template "$mayaDir\tools\ik2\chat_template.jinja" --check
}

# 3. Lanzar el servidor API OpenAI / Anthropic
Write-Host "[INFO] Iniciando servidor en http://127.0.0.1:18000 ..." -ForegroundColor Green
python "$mayaDir\serve\server.py" --engine maya --config $configFile --host 127.0.0.1 --port 18000
