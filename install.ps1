<#
.SYNOPSIS
  One-command native Windows installer for ToxSB (no WSL, no Visual Studio / MSVC required).

.EXAMPLE
  .\install.ps1
  .\install.ps1 -VenvDir .venv-win -CacheDir D:\toxsb-cache
  .\install.ps1 -Backend cpu
#>
param(
    [string]$VenvDir = ".venv-win",
    [ValidateSet("auto", "cuda", "cpu")]
    [string]$Backend = "auto",
    [string]$CudaIndex = "cu128",
    [string]$PythonVersion = "3.12",
    [string]$CacheDir = "",
    [switch]$Wheel,
    [switch]$NoInstallUv
)

$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([System.IO.Path]::IsPathRooted($VenvDir)) {
    $VenvPath = $VenvDir
} else {
    $VenvPath = Join-Path $ScriptRoot $VenvDir
}

if ($CacheDir) {
    New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
    $env:UV_CACHE_DIR = Join-Path $CacheDir "uv"
    $env:PIP_CACHE_DIR = Join-Path $CacheDir "pip"
    Write-Host "[ToxSB] Using custom package cache: $CacheDir" -ForegroundColor DarkGray
}

# 1. Detect GPU backend
$resolvedBackend = $Backend
if ($resolvedBackend -eq "auto") {
    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvidiaSmi) {
        try {
            $gpuLine = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
            if ($LASTEXITCODE -eq 0 -and $gpuLine) {
                Write-Host "[ToxSB] Detected NVIDIA GPU: $gpuLine" -ForegroundColor Green
                $resolvedBackend = "cuda"
            } else {
                $resolvedBackend = "cpu"
            }
        } catch {
            $resolvedBackend = "cpu"
        }
    } else {
        Write-Host "[ToxSB] No NVIDIA GPU detected via nvidia-smi; selecting CPU backend." -ForegroundColor Yellow
        $resolvedBackend = "cpu"
    }
}

# 2. Locate uv (install cleanly if missing, or fall back to python -m venv)
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd -and -not $NoInstallUv) {
    Write-Host "[ToxSB] 'uv' not found — installing uv (fast zero-MSVC Python installer)..." -ForegroundColor Cyan
    try {
        powershell -ExecutionPolicy ByPass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
        $localBin = Join-Path $env:USERPROFILE ".local\bin"
        $cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
        $env:PATH = "$localBin;$cargoBin;$env:PATH"
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    } catch {
        Write-Host "[ToxSB] Could not auto-install uv ($($_.Exception.Message)); falling back to python -m venv." -ForegroundColor Yellow
    }
}

$venvPython = Join-Path $VenvPath "Scripts\python.exe"
$toxsbExe = Join-Path $VenvPath "Scripts\toxsb.exe"
$torchIndexUrl = if ($resolvedBackend -eq "cuda") {
    "https://download.pytorch.org/whl/$CudaIndex"
} else {
    "https://download.pytorch.org/whl/cpu"
}

Write-Host "[ToxSB] Creating native Windows virtual environment at: $VenvPath" -ForegroundColor Cyan

if ($uvCmd) {
    & uv venv --python $PythonVersion --seed $VenvPath
    if ($LASTEXITCODE -ne 0) { throw "uv venv failed with exit code $LASTEXITCODE" }

    Write-Host "[ToxSB] Installing PyTorch ($resolvedBackend via $torchIndexUrl)..." -ForegroundColor Cyan
    & uv pip install --python $venvPython --index-url $torchIndexUrl torch
    if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed with exit code $LASTEXITCODE" }

    Write-Host "[ToxSB] Installing ToxSB package (no MSVC required)..." -ForegroundColor Cyan
    if ($Wheel) {
        & uv pip install --python $venvPython $ScriptRoot
    } else {
        & uv pip install --python $venvPython -e $ScriptRoot
    }
    if ($LASTEXITCODE -ne 0) { throw "ToxSB package install failed with exit code $LASTEXITCODE" }
} else {
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) { $pyCmd = Get-Command py -ErrorAction SilentlyContinue }
    if (-not $pyCmd) {
        throw "Neither 'uv' nor 'python' was found on PATH. Install Python 3.10-3.13 or uv and re-run .\install.ps1."
    }
    if ($pyCmd.Name -eq "py.exe") {
        & py -3 -m venv $VenvPath
    } else {
        & python -m venv $VenvPath
    }
    if ($LASTEXITCODE -ne 0) { throw "python -m venv failed with exit code $LASTEXITCODE" }

    & $venvPython -m pip install --upgrade pip setuptools wheel
    Write-Host "[ToxSB] Installing PyTorch ($resolvedBackend via $torchIndexUrl)..." -ForegroundColor Cyan
    & $venvPython -m pip install --index-url $torchIndexUrl torch
    if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed with exit code $LASTEXITCODE" }

    Write-Host "[ToxSB] Installing ToxSB package..." -ForegroundColor Cyan
    if ($Wheel) {
        & $venvPython -m pip install $ScriptRoot
    } else {
        & $venvPython -m pip install -e $ScriptRoot
    }
    if ($LASTEXITCODE -ne 0) { throw "ToxSB package install failed with exit code $LASTEXITCODE" }
}

# 3. Best-effort Triton on Native Windows CUDA (bundles TinyCC + ptxas, zero MSVC/CUDA Toolkit required!)
if ($resolvedBackend -eq "cuda") {
    $tritonSpec = (& $venvPython -c "import torch; p=torch.__version__.split('+')[0].split('.'); mj,mn=int(p[0]),int(p[1]); m={(2,8):'triton-windows>=3.4.0,<3.5.0',(2,9):'triton-windows>=3.5.0,<3.6.0',(2,10):'triton-windows>=3.6.0,<3.7.0',(2,11):'triton-windows>=3.6.0,<3.7.0',(2,12):'triton-windows>=3.7.0,<3.8.0',(2,13):'triton-windows>=3.7.0,<3.8.0'}; print(m.get((mj,mn),'triton-windows>=3.3.0'))" 2>$null | Select-Object -First 1)
    if (-not $tritonSpec) { $tritonSpec = "triton-windows>=3.3.0" }
    Write-Host "[ToxSB] Installing $tritonSpec for fused GPU kernels (zero MSVC required)..." -ForegroundColor Cyan
    try {
        if ($uvCmd) {
            & uv pip install --python $venvPython $tritonSpec
        } else {
            & $venvPython -m pip install $tritonSpec
        }
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[ToxSB] Optional triton-windows install skipped (exit $LASTEXITCODE); ToxSB will use built-in PyTorch fallback." -ForegroundColor Yellow
        }
    } catch {
        Write-Host "[ToxSB] Optional triton-windows install skipped ($($_.Exception.Message)); ToxSB will use built-in PyTorch fallback." -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "[ToxSB] Running hardware & kernel self-check..." -ForegroundColor Cyan
& $toxsbExe check
if ($LASTEXITCODE -ne 0) { throw "toxsb check failed with exit code $LASTEXITCODE" }

Write-Host ""
Write-Host "=== ToxSB Native Windows Install Complete! ===" -ForegroundColor Green
Write-Host "  Start server:           .\run_toxsb.ps1" -ForegroundColor White
Write-Host "  Or directly via CLI:    $toxsbExe serve gen4" -ForegroundColor White
Write-Host "  List generations:       $toxsbExe models" -ForegroundColor White
Write-Host "  Generate OpenCode cfg:  $toxsbExe config opencode --write" -ForegroundColor White
