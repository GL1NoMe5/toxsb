<#
.SYNOPSIS
  Launch ToxSB OpenAI-compatible local server on native Windows (no WSL required).

.EXAMPLE
  .\run_toxsb.ps1
  .\run_toxsb.ps1 -Model gen4 -Quant auto -Port 8000
  .\run_toxsb.ps1 -Model gen4 -NoUI
#>
param(
    [string]$Model = "gen4",
    [ValidateSet("auto", "int4", "int4_g32", "nf4", "int8", "bf16")]
    [string]$Quant = "auto",
    [string]$Device = "auto",
    [int]$Port = 8000,
    [string]$HostAddr = "0.0.0.0",
    [string]$ApiKey = "",
    [string]$VenvDir = ".venv-win",
    [switch]$QuantVision,
    [switch]$NoUI,
    [switch]$NoCudaGraph
)

$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([System.IO.Path]::IsPathRooted($VenvDir)) {
    $VenvPath = $VenvDir
} else {
    $VenvPath = Join-Path $ScriptRoot $VenvDir
}

$flags = @("--quant", $Quant, "--device", $Device, "--host", $HostAddr, "--port", "$Port")
if ($ApiKey) { $flags += @("--api-key", $ApiKey) }
if ($QuantVision) { $flags += "--quant-vision" }
if ($NoUI) { $flags += "--no-ui" }
if ($NoCudaGraph) { $flags += "--no-cuda-graph" }

$nativeExe = Join-Path $VenvPath "Scripts\toxsb.exe"
$globalExe = Get-Command toxsb -ErrorAction SilentlyContinue

function Show-Banner([string]$RuntimeLabel) {
    Write-Host "Starting ToxSB [$RuntimeLabel] ($Model | quant=$Quant | device=$Device | port=$Port)..." -ForegroundColor Cyan
    if (-not $NoUI) {
        Write-Host "  Web Chat UI : http://127.0.0.1:$Port/" -ForegroundColor Green
    }
    Write-Host "  OpenAI API  : http://127.0.0.1:$Port/v1/chat/completions" -ForegroundColor Green
}

if (Test-Path $nativeExe) {
    Show-Banner "Native Windows"
    & $nativeExe serve $Model @flags
    exit $LASTEXITCODE
}

if ($globalExe) {
    Show-Banner "Native Windows (PATH)"
    & $globalExe.Source serve $Model @flags
    exit $LASTEXITCODE
}

Write-Host "[ToxSB] Native Windows environment not found at '$nativeExe'." -ForegroundColor Yellow
Write-Host "Run the 1-command native Windows installer first (no WSL, no MSVC):" -ForegroundColor White
Write-Host "  .\install.ps1" -ForegroundColor Green
exit 1
