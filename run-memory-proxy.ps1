# OpenAI-Compatible Multi-Project Memory Proxy for llamAmpere-Ultra
# Connects to any running llama-server.exe (8080 Qwen3.8, 8085 Gyro-Coder, 18000 Inkling)
# and automatically uses native C++ /qml/gate when --qml-weights is loaded.
param (
    [int]$UpstreamPort = 8080,
    [int]$Port = 8088,
    [string]$Project = "unme",
    [string]$Registry = "D:\Latent-Memory-Lab\experiments\results\cartridges_registry.json",
    [int]$AutosaveTurns = 8,
    [int]$AutosaveTokens = 6000,
    [int]$RollingWindow = 0,
    [switch]$DisableAutosave,
    [switch]$DisableNativeGate
)

$pythonExe = "C:\Users\bj_iv\AppData\Local\Programs\Python\Python314\python.exe"
$proxyScript = "D:\Latent-Memory-Lab\tools\memory_proxy_server.py"
$upstream = "http://127.0.0.1:$UpstreamPort"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Qwen-Memory-Lab / UNME Memory Proxy Server" -ForegroundColor Green
Write-Host " Upstream : $upstream" -ForegroundColor Yellow
Write-Host " Proxy URL: http://127.0.0.1:$Port/v1" -ForegroundColor Green
Write-Host " Project  : $Project | Registry: $Registry" -ForegroundColor White
Write-Host "==========================================================" -ForegroundColor Cyan

$extraArgs = @()
if ($DisableAutosave) { $extraArgs += "--disable-autosave" }
if ($DisableNativeGate) { $extraArgs += "--disable-native-gate" }

& $pythonExe $proxyScript `
  --registry $Registry `
  --upstream $upstream `
  --port $Port `
  --default-project $Project `
  --autosave-turns $AutosaveTurns `
  --autosave-tokens $AutosaveTokens `
  --rolling-window $RollingWindow `
  @extraArgs
