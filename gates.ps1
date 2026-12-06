# gates.ps1 — run all verification gates after `maturin develop --release`
# Usage:  .\gates.ps1            (all gates)
#         .\gates.ps1 -Quick     (tests + oracle only, skip benches/smoke)
param([switch]$Quick)

$ErrorActionPreference = "Continue"
$python = ".\venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
$script:fail = @()

function Run-Gate($name, $cmd) {
    Write-Host "`n==== $name ====" -ForegroundColor Cyan
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "GATE FAILED: $name (exit $LASTEXITCODE)" -ForegroundColor Red
        $script:fail += $name
    } else {
        Write-Host "GATE OK: $name" -ForegroundColor Green
    }
}

# 1. main test suite (includes new test_vector_int32.py)
Run-Gate "pytest py_test" "$python -m pytest py_test -q"

# 2. nan semantics
Run-Gate "pytest nan_semantics" "$python -m pytest py_test\test_nan_semantics.py -q"

# 3. test/ directory
Run-Gate "pytest test" "$python -m pytest test -q"

# 4. API oracle: MISSING must be 0; new classes/members are reported, not failed
Run-Gate "api oracle" "$python check_oracle.py"

if (-not $Quick) {
    # 5. benchmarks (167/167 expected, exit 0)
    Run-Gate "benchmarks" "$python benchmarks\benchmark_vector.py"

    # 6. smoke: parity + int32 promotion + in-place rules
    Run-Gate "smoke" "$python smoke_int32.py"
}

Write-Host "`n================ GATE SUMMARY ================" -ForegroundColor Cyan
if ($fail.Count -eq 0) {
    Write-Host "ALL GATES PASSED" -ForegroundColor Green
    exit 0
} else {
    Write-Host "FAILED: $($fail -join ', ')" -ForegroundColor Red
    exit 1
}
