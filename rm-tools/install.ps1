param(
    [switch]$Global
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$RmTools = $PSScriptRoot

Write-Host "=== rmt CLI Installer ===" -ForegroundColor Cyan

# Step 1: Check if rmath-py is installed
Write-Host "[1/3] Checking rmath-py..." -ForegroundColor Yellow
try {
    python -c "import rmath; print(f'rmath v{rmath.__version__}')" 2>$null
    if ($LASTEXITCODE -ne 0) { throw }
    Write-Host "  rmath is available" -ForegroundColor Green
} catch {
    Write-Host "  Installing rmath from local source..." -ForegroundColor Yellow
    pushd $RepoRoot
    pip install -e . 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  Failed to install rmath. Try: pip install -e $RepoRoot" -ForegroundColor Red
        popd
        exit 1
    }
    popd
    Write-Host "  rmath installed" -ForegroundColor Green
}

# Step 2: Install rm-tools
Write-Host "[2/3] Installing rmt CLI..." -ForegroundColor Yellow
pip install -e $RmTools 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "  Failed to install rmt. Try: pip install -e $RmTools" -ForegroundColor Red
    exit 1
}
Write-Host "  rmt installed" -ForegroundColor Green

# Step 3: Verify PATH
Write-Host "[3/3] Verifying installation..." -ForegroundColor Yellow
$rmtPath = (Get-Command rmt -ErrorAction SilentlyContinue).Source
if ($rmtPath) {
    Write-Host "  rmt found at: $rmtPath" -ForegroundColor Green
    $ver = & rmt --help 2>&1 | Select-Object -First 1
    Write-Host "  $ver" -ForegroundColor Green
} else {
    Write-Host "  rmt not in PATH. Checking Python Scripts directory..." -ForegroundColor Yellow
    $scriptsDir = & python -c "import sys, os; print(os.path.join(sys.prefix, 'Scripts'))" 2>$null
    if ($scriptsDir -and (Test-Path "$scriptsDir\rmt.exe")) {
        Write-Host "  Found at: $scriptsDir\rmt.exe" -ForegroundColor Green
        $currentPath = [Environment]::GetEnvironmentVariable("Path", "User")
        if ($currentPath -notlike "*$scriptsDir*") {
            if ($Global) {
                [Environment]::SetEnvironmentVariable("Path", "$currentPath;$scriptsDir", "User")
                Write-Host "  Added to PATH (user). Restart terminal or run: `$env:Path = [Environment]::GetEnvironmentVariable('Path','User')" -ForegroundColor Green
            } else {
                Write-Host "  Re-run with -Global to auto-add to PATH, or add manually:" -ForegroundColor Yellow
                Write-Host "    [Environment]::SetEnvironmentVariable('Path', `$env:Path + ';$scriptsDir', 'User')"
            }
        } else {
            Write-Host "  Scripts directory already in PATH" -ForegroundColor Green
        }
    } else {
        Write-Host "  Install may have succeeded but rmt.exe not found. Try running in a new terminal." -ForegroundColor Yellow
    }
}

Write-Host "=== Done ===" -ForegroundColor Cyan
Write-Host "Run 'rmt --help' to get started." -ForegroundColor Green
