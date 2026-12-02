# Unified 1-Command / 1-URL Launcher for llamAmpere-Ultra + Qwen-Memory-Lab Proxy.
# Keeps the user's existing public port (8080 / 8085 / 18000) unchanged by running:
#   [Client / Paseo] -> [Memory Proxy on PublicPort] -> [llama-server.exe on PublicPort+10000]
# Pressing Ctrl+C flushes any buffered turns cleanly while llama-server is still alive,
# then terminates llama-server.exe so no VRAM is leaked.
param (
    [Parameter(Mandatory = $true)]
    [string]$Engine,

    [Parameter(Mandatory = $true)]
    [string[]]$ServerArgs,

    [Parameter(Mandatory = $true)]
    [int]$PublicPort,

    [string]$QmlWeights = "",
    [string]$Project = "unme",
    [string]$Registry = "D:\Latent-Memory-Lab\experiments\results\cartridges_registry.json",
    [int]$AutosaveTurns = 8,
    [int]$AutosaveTokens = 6000,
    [int]$RollingWindow = 0,
    [string]$UncertaintyProbe = "",
    [double]$AdaptiveTier3Threshold = 0.0,
    [int]$AdaptiveTier3Window = 12,
    [switch]$NoMemory,
    [switch]$NoQml
)

$ErrorActionPreference = "Stop"

# Attach native C++ Stage-1 latent gate adapter when enabled and present
$finalServerArgs = @($ServerArgs)
if (-not $NoQml -and $QmlWeights -and (Test-Path $QmlWeights)) {
    $finalServerArgs += @("--qml-weights", $QmlWeights)
}

# Raw mode (-NoMemory): launch llama-server.exe directly on PublicPort with zero proxy
if ($NoMemory) {
    Write-Host " Modo    : RAW sin capa de memoria (-NoMemory) en http://127.0.0.1:$PublicPort/v1" -ForegroundColor DarkYellow
    & $Engine @finalServerArgs --host 127.0.0.1 --port $PublicPort
    exit $LASTEXITCODE
}

$pythonExe = "C:\Users\bj_iv\AppData\Local\Programs\Python\Python314\python.exe"
$proxyScript = "D:\Latent-Memory-Lab\tools\memory_proxy_server.py"
if (-not (Test-Path $pythonExe)) {
    Write-Host "ERROR: No se encontro Python en $pythonExe" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path $proxyScript)) {
    Write-Host "ERROR: No se encontro el proxy en $proxyScript" -ForegroundColor Red
    exit 1
}

$internalPort = $PublicPort + 10000
if ($internalPort -gt 65000) {
    $internalPort = $PublicPort + 1000
}

$logDir = "C:\Users\bj_iv\Desktop\llamAmpere-Ultra\logs"
if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
}
$outLog = Join-Path $logDir "llama-server-$PublicPort.out.log"
$errLog = Join-Path $logDir "llama-server-$PublicPort.err.log"

$internalArgs = @($finalServerArgs) + @("--host", "127.0.0.1", "--port", "$internalPort")
$argLine = ($internalArgs | ForEach-Object {
    if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
}) -join " "

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Memoria : ACTIVA (1 comando, 1 sola URL)" -ForegroundColor Green
Write-Host " URL     : http://127.0.0.1:$PublicPort/v1  (la misma de siempre)" -ForegroundColor Green
Write-Host " Proyecto: $Project | Auto-save cada $AutosaveTurns turnos / $AutosaveTokens tok" -ForegroundColor Yellow
if ($RollingWindow -gt 0) {
    Write-Host " Ventana : Rolling Window ON (ultimos $RollingWindow turnos + memoria largo plazo)" -ForegroundColor Magenta
} else {
    Write-Host " Ventana : Historial completo (pasa -RollingWindow 6 para modo ventana deslizante)" -ForegroundColor DarkGray
}
if (-not $NoQml -and $QmlWeights -and (Test-Path $QmlWeights)) {
    Write-Host " Gate C++: ON ($QmlWeights)" -ForegroundColor Cyan
}
if (-not $NoQml -and $UncertaintyProbe -and (Test-Path $UncertaintyProbe)) {
    Write-Host " Sonda   : ADR-003 ON ($UncertaintyProbe)" -ForegroundColor Cyan
}
if ($AdaptiveTier3Threshold -gt 0.0) {
    Write-Host " Tier-3  : Adaptativo ON (H > $AdaptiveTier3Threshold, ventana $AdaptiveTier3Window tok)" -ForegroundColor Magenta
}
Write-Host " Motor   : interno en 127.0.0.1:$internalPort | Log: $errLog" -ForegroundColor DarkGray
Write-Host " Cierre  : Ctrl+C guarda buffer pendiente y apaga la GPU" -ForegroundColor DarkGray
Write-Host "==========================================================" -ForegroundColor Cyan

# Start llama-server.exe in a separate hidden process so Ctrl+C hits ONLY the proxy first,
# allowing the proxy to flush buffered turns into llama-server before we stop llama-server.
$srvProc = Start-Process -FilePath $Engine `
    -ArgumentList $argLine `
    -WindowStyle Hidden `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError $errLog `
    -PassThru

try {
    Write-Host "[Launcher] Cargando modelo en GPU (esperando /health en :$internalPort)..." -ForegroundColor Yellow
    $ready = $false
    $deadline = (Get-Date).AddSeconds(240)
    while ((Get-Date) -lt $deadline) {
        if ($srvProc.HasExited) {
            Write-Host "[Launcher] ERROR: llama-server.exe cerro inesperadamente (codigo $($srvProc.ExitCode))." -ForegroundColor Red
            if (Test-Path $errLog) {
                Write-Host "--- Ultimas lineas de $errLog ---" -ForegroundColor Red
                Get-Content $errLog -Tail 25
            }
            exit 1
        }
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$internalPort/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 1000
        }
    }

    if (-not $ready) {
        Write-Host "[Launcher] ERROR: Timeout esperando a llama-server.exe en :$internalPort" -ForegroundColor Red
        exit 1
    }

    Write-Host "[Launcher] GPU lista. Levantando capa de memoria en http://127.0.0.1:$PublicPort/v1 ..." -ForegroundColor Green
    $proxyArgs = @(
        $proxyScript,
        "--registry", $Registry,
        "--upstream", "http://127.0.0.1:$internalPort",
        "--port", "$PublicPort",
        "--default-project", $Project,
        "--autosave-turns", "$AutosaveTurns",
        "--autosave-tokens", "$AutosaveTokens",
        "--rolling-window", "$RollingWindow"
    )
    if ($NoQml) {
        $proxyArgs += "--disable-native-gate"
    } elseif ($UncertaintyProbe -and (Test-Path $UncertaintyProbe)) {
        $proxyArgs += @("--uncertainty-probe", $UncertaintyProbe)
    }
    if ($AdaptiveTier3Threshold -gt 0.0) {
        $proxyArgs += @(
            "--adaptive-tier3-threshold", "$AdaptiveTier3Threshold",
            "--adaptive-tier3-window", "$AdaptiveTier3Window"
        )
    }
    & $pythonExe @proxyArgs
}
finally {
    if ($srvProc -and -not $srvProc.HasExited) {
        Write-Host "[Launcher] Apagando llama-server.exe (PID $($srvProc.Id)) y liberando VRAM..." -ForegroundColor Yellow
        Stop-Process -Id $srvProc.Id -Force -ErrorAction SilentlyContinue
    }
}
